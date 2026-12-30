"""Tests for FieldLens hierarchical taxonomy, open-world outcomes, detection honesty,
dataset PlantVillage extraction, disagreement detection, validation, and active learning.
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from agent import answer_question
from engine import ClassificationResult, LatencyBreakdown, RankedPrediction, load_trained_probes
from fieldlens.active_learning import (
    approve_correction,
    export_approved_retraining_bundle,
    get_uncertain_queue,
    save_consented_prediction,
)
from fieldlens.datasets import (
    extract_plantvillage_sublabel,
    filter_records,
    load_manifest_records,
    load_quality_report,
    summarize_dataset,
)
from fieldlens.detection import detect_objects, probe_detector_availability
from fieldlens.open_world import OpenWorldCandidate, decide_open_world_outcome
from fieldlens.orchestrator import (
    build_copyable_summary,
    detect_model_disagreement,
    validate_image_bytes,
)
from fieldlens.taxonomy import VALID_SUPPORT_STATUSES, load_taxonomy


def _cand(
    name: str,
    rel: float,
    *,
    domain: str = "animals",
    status: str = "ZERO-SHOT",
    sig: float | None = None,
    lineage: str | None = None,
) -> OpenWorldCandidate:
    return OpenWorldCandidate(
        id=name.lower().replace(" ", "_"),
        canonical_name=name,
        domain=domain,
        lineage_text=lineage or f"{domain.title()} → {name}",
        support_status=status,
        relative_score=rel,
        cosine_similarity=0.25,
        siglip_sigmoid=sig,
    )


def test_taxonomy_integrity_and_exact_19_trained_classes() -> None:
    tax = load_taxonomy()
    assert set(tax.domain_meta.keys()) == {"animals", "crops", "fruits", "general_objects", "plants", "roads"}
    assert len(tax.nodes) >= 200

    # Zero dangling parents or cycles; valid statuses only
    for node in tax.nodes.values():
        assert node.support_status in VALID_SUPPORT_STATUSES
        if node.parent is not None:
            assert node.parent in tax.nodes, f"Missing parent {node.parent} for {node.id}"
        chain = tax.lineage(node.id)
        assert chain[0].parent is None
        assert chain[-1].id == node.id

    # Exact 19 TRAINED nodes matching real committed .npz specialist heads
    probes = load_trained_probes()
    expected = set()
    for dom in ("animals", "crops", "fruits", "roads"):
        for lbl in probes[dom]["classes"]:
            expected.add((dom, str(lbl)))
    actual = {(str(n.specialist_domain), str(n.specialist_label)) for n in tax.trained_nodes()}
    assert len(actual) == 19
    assert actual == expected

    # Lineage & search checks
    parrot_hits = tax.search("parrot", domain="animals")
    assert any(n.canonical_name == "Parrot" for n in parrot_hits)
    parrot = next(n for n in parrot_hits if n.canonical_name == "Parrot")
    assert "Birds" in tax.lineage_text(parrot.id)
    assert parrot.support_status == "ZERO-SHOT"


def test_open_world_five_outcomes_synthetic_logits() -> None:
    # A. Confident
    code, lbl, _, lineage, _ = decide_open_world_outcome(
        [_cand("Parrot", 0.78, lineage="Animals → Birds → Parrot"), _cand("Macaw", 0.12)],
        [_cand("Birds", 0.85, lineage="Animals → Birds")],
        entropy_norm=0.22,
    )
    assert code == "confident"
    assert lbl == "Parrot"
    assert "Birds" in lineage

    # B. Likely -> uses "Possible identification:"
    code, lbl, headline, _, _ = decide_open_world_outcome(
        [_cand("Macaw", 0.48, lineage="Animals → Birds → Parrot → Macaw"), _cand("Parrot", 0.31)],
        [_cand("Birds", 0.75)],
        entropy_norm=0.45,
    )
    assert code == "likely"
    assert lbl.startswith("Possible identification:")
    assert headline.startswith("Possible identification:")

    # C. Several plausible alternatives
    code, _, headline, _, _ = decide_open_world_outcome(
        [_cand("Peach", 0.28, domain="fruits"), _cand("Apricot", 0.26, domain="fruits"), _cand("Plum", 0.22, domain="fruits")],
        [_cand("Fruits", 0.30, domain="fruits")],
        entropy_norm=0.68,
    )
    assert code == "alternatives"
    assert "plausible" in headline.lower()

    # D. General category only
    code, lbl, _, _, _ = decide_open_world_outcome(
        [_cand("Kingfisher", 0.24), _cand("Woodpecker", 0.21)],
        [_cand("Birds", 0.62, lineage="Animals → Birds")],
        entropy_norm=0.72,
    )
    assert code == "general_only"
    assert lbl == "Birds"

    # E. Unsupported (low SigLIP sigmoid or empty list)
    code_sig, _, _, _, _ = decide_open_world_outcome(
        [_cand("Parrot", 0.30, sig=0.04)],
        [_cand("Birds", 0.22)],
        entropy_norm=0.92,
        siglip_max_sigmoid=0.04,
    )
    assert code_sig == "unsupported"
    code_empty, _, _, _, _ = decide_open_world_outcome([], [], 1.0)
    assert code_empty == "unsupported"


def test_disagreement_detection_parrot_vs_sheep_and_compatibility() -> None:
    tax = load_taxonomy()
    conflict = detect_model_disagreement(
        specialist_top1=("Sheep", 0.91),
        open_world_top1=("Parrot", 0.84),
        taxonomy=tax,
    )
    assert conflict is not None
    assert "Sheep" in conflict and "Parrot" in conflict

    agree = detect_model_disagreement(
        specialist_top1=("Dog", 0.98),
        open_world_top1=("dog", 0.88),
        taxonomy=tax,
    )
    assert agree is None


def test_detector_unavailable_is_honest() -> None:
    rep = probe_detector_availability()
    if not rep.available:
        assert rep.backend == "none"
        assert rep.objects == []
        assert "unavailable" in rep.status_message.lower()
    img = Image.new("RGB", (64, 64), (100, 140, 180))
    run_rep = detect_objects(img)
    if not run_rep.available:
        assert run_rep.objects == []


def test_dataset_plantvillage_sublabels_and_filters() -> None:
    parsed = extract_plantvillage_sublabel("dataset/raw/crops/Diseased/Apple___Apple_scab__0340dc.JPG")
    assert parsed == ("Apple", "Apple scab", "Apple · Apple scab")
    parsed_tm = extract_plantvillage_sublabel("dataset/raw/crops/Diseased/Tomato___Tomato_mosaic_virus__abc.JPG")
    assert parsed_tm == ("Tomato", "Tomato mosaic virus", "Tomato · Tomato mosaic virus")
    # Non-PlantVillage filename returns None (never guessed)
    assert extract_plantvillage_sublabel("dataset/raw/animals/Dog/OIP-1234.jpg") is None

    records = load_manifest_records()
    assert len(records) == 10499
    summary = summarize_dataset(records, load_quality_report())
    assert summary["plantvillage_sublabel_count"] == 38
    assert summary["fruits_100x100"] == 1503
    assert summary["fruits_non_100x100"] == 496

    crops_ver = filter_records(records, domain="crops", licence_mode="verified", limit=20)
    assert len(crops_ver) == 20
    assert all(r.domain == "crops" and r.sub_label is not None for r in crops_ver)


def test_image_validation_formats_corrupt_and_empty() -> None:
    assert not validate_image_bytes(b"", "empty.jpg").ok
    assert not validate_image_bytes(b"not an image at all", "broken.jpg").ok
    tiny = io.BytesIO()
    Image.new("RGB", (8, 8), (0, 0, 0)).save(tiny, format="PNG")
    assert not validate_image_bytes(tiny.getvalue(), "tiny.png").ok

    for fmt, mode in [("JPEG", "RGB"), ("PNG", "RGBA"), ("WEBP", "RGB")]:
        buf = io.BytesIO()
        Image.new(mode, (48, 48), (120, 140, 160)).save(buf, format=fmt)
        val = validate_image_bytes(buf.getvalue(), f"ok.{fmt.lower()}")
        assert val.ok and val.image is not None


def test_agent_empty_timm_top5_no_crash_and_summary() -> None:
    empty_res = ClassificationResult(
        device="CPU (PyTorch)",
        backbone_id="convnext_base",
        clip_model_id="ViT-B-32/laion2b_s34b_b79k",
        domain_mode="All Domains (Auto)",
        image_width=100,
        image_height=100,
        input_mode="RGB",
        clip_top5=[],
        timm_top5=[],
        clip_entropy_norm=1.0,
        timm_entropy_norm=1.0,
        is_uncertain=True,
        uncertainty_reason="No candidates",
        primary_label="Unrecognized",
        primary_confidence=0.0,
        primary_source="OpenCLIP Zero-Shot",
        reference_image_path=None,
        latency=LatencyBreakdown(1.0, 1.0, 1.0, 0.0, 3.0),
        outcome_code="unsupported",
        lineage_text="Unclassified",
        detector_status="Unavailable offline",
    )
    ans, _ = answer_question("compare all 3 models", empty_res, None, None)
    assert "unavailable" in ans.lower()
    cam_ans, _ = answer_question("where is grad-cam looking?", empty_res, None, None)
    assert "turned off" in cam_ans.lower()
    txt = build_copyable_summary(empty_res.to_json_dict())
    assert "FieldLens Visual Recognition Summary" in txt
    assert "unsupported" in txt


def test_active_learning_consent_gate_and_export(tmp_path: Path) -> None:
    db = tmp_path / "al.sqlite3"
    # No consent -> nothing persisted
    assert (
        save_consented_prediction(
            consent_granted=False,
            filename="secret.jpg",
            primary_label="Parrot",
            primary_confidence=0.6,
            primary_source="OpenCLIP",
            is_uncertain=True,
            db_path=db,
        )
        is None
    )
    rid = save_consented_prediction(
        consent_granted=True,
        filename="bird.jpg",
        primary_label="Macaw",
        primary_confidence=0.45,
        primary_source="OpenCLIP",
        is_uncertain=True,
        db_path=db,
    )
    assert rid is not None
    q = get_uncertain_queue(db_path=db)
    assert len(q) == 1
    approve_correction(rid, "Parrot", notes="verified by user", mark_retrain=True, db_path=db)
    bundle = export_approved_retraining_bundle(db_path=db)
    assert bundle["approved_count"] == 1
    assert '"auto_train_allowed": false' in bundle["json_text"]
    assert "Parrot" in bundle["csv_text"]
