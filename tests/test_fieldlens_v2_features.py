"""Unit tests for FieldLens 2.0 modular intelligence features."""

from __future__ import annotations

import numpy as np
from PIL import Image

from engine import ClassificationResult, LatencyBreakdown, RankedPrediction, RetrievalNeighbor
from fieldlens.blind_spots import compute_blind_spot_insights
from fieldlens.consistency import run_consistency_test
from fieldlens.evidence_explorer import compare_full_vs_region, crop_image_pct, inspect_alternative_evidence
from fieldlens.image_comparison import compare_images, make_image_variant
from fieldlens.model_debate import build_model_debate
from fieldlens.reference_matching import match_approved_references
from fieldlens.taxonomy import load_taxonomy
from fieldlens.uncertainty import analyze_image_quality, analyze_uncertainty


def _sample_result(
    primary_label: str = "Dog",
    clip_label: str = "Dog",
    timm_label: str = "golden retriever",
    outcome: str = "confident",
    verdict_kind: str = "trained_match",
) -> ClassificationResult:
    return ClassificationResult(
        device="CPU (PyTorch)",
        backbone_id="mobilenetv3_large_100.ra_in1k",
        clip_model_id="ViT-B-32/laion2b_s34b_b79k",
        domain_mode="All Domains (Auto)",
        image_width=256,
        image_height=256,
        input_mode="RGB",
        clip_top5=[RankedPrediction(clip_label, 0.78, 78.0), RankedPrediction("Wolf", 0.14, 14.0)],
        timm_top5=[RankedPrediction(timm_label, 0.65, 65.0), RankedPrediction("Labrador retriever", 0.20, 20.0)],
        clip_entropy_norm=0.25,
        timm_entropy_norm=0.35,
        is_uncertain=(outcome != "confident"),
        uncertainty_reason=None if outcome == "confident" else "Low margin",
        primary_label=primary_label,
        primary_confidence=0.92 if outcome == "confident" else 0.42,
        primary_source="Trained animals model" if verdict_kind == "trained_match" else "OpenCLIP Zero-Shot",
        reference_image_path=None,
        latency=LatencyBreakdown(5.0, 40.0, 30.0, 0.0, 75.0),
        trained_domain="animals",
        trained_ood_distance=0.18,
        trained_is_ood=False,
        trained_top5=[RankedPrediction(primary_label, 0.92, 92.0), RankedPrediction("Cat", 0.05, 5.0)],
        cam_method="Grad-CAM++",
        cam_target_label=timm_label,
        outcome_code=outcome,
        verdict_kind=verdict_kind,
        neighbors=[
            RetrievalNeighbor("samples/dog.jpg", "animals", "Dog", "Animals-10", 0.91, True),
            RetrievalNeighbor("samples/mango.jpg", "fruits", "Mango", "Fruits-360", 0.22, True),
        ],
    )


def test_model_debate_agreement_and_disagreement() -> None:
    tax = load_taxonomy()
    agree = build_model_debate(_sample_result("Dog", "Dog", "Dog"), taxonomy=tax)
    assert agree.agreement_status == "agree"
    assert len(agree.entries) == 3

    conflict = build_model_debate(_sample_result("Sheep", "Parrot", "espresso"), taxonomy=tax)
    assert conflict.agreement_status == "disagree"
    assert "conflict" in conflict.summary.lower()


def test_uncertainty_quality_and_no_fake_percentage() -> None:
    flat = Image.new("RGB", (64, 64), (20, 20, 20))
    q = analyze_image_quality(flat)
    assert q.width == 64 and q.blur_score == 0.0
    assert len(q.warnings) >= 3  # low-res, blurry, dark, low-contrast

    rep = analyze_uncertainty(flat, _sample_result(outcome="unsupported", verdict_kind="open_world"), debate_status="disagree")
    assert rep.rejection_explanation is not None
    assert "could not be established" in rep.rejection_explanation.lower()
    assert len(rep.separate_scores) >= 2


def test_evidence_explorer_crop_and_compare() -> None:
    img = Image.new("RGB", (200, 100), (100, 120, 140))
    cropped, box = crop_image_pct(img, 10, 20, 60, 80)
    assert box == (10, 20, 60, 80)
    assert cropped.size == (100, 60)

    r_full = _sample_result("Dog")
    r_crop = _sample_result("Cat")
    cmp_res = compare_full_vs_region(r_full, r_crop, box)
    assert cmp_res.label_changed is True
    assert "shifted" in cmp_res.summary.lower()

    ev = inspect_alternative_evidence("Wolf", r_full)
    assert any("rank #2" in h for h in ev["model_hits"])


def test_image_comparison_and_variants() -> None:
    a = Image.new("RGB", (120, 120), (40, 80, 120))
    b = make_image_variant(a, "Brightness +25%")
    rep = compare_images(a, b, clip_bundle=None)
    assert rep.embedding_cosine_sim is None
    assert rep.luminance_shift > 0
    assert rep.diff_heatmap_rgb.shape == (256, 256, 3)


def test_consistency_test_synthetic() -> None:
    img = Image.fromarray(np.full((80, 80, 3), 128, dtype=np.uint8))
    calls = {"n": 0}

    def fake_classify(_pil):
        calls["n"] += 1
        lbl = "Mango" if calls["n"] <= 5 else "Apple"
        return _sample_result(primary_label=lbl)

    rep = run_consistency_test(img, fake_classify)
    assert rep.total_variants == 7
    assert rep.stable_count < 7
    assert len(rep.rows) == 7


def test_reference_matching_filter() -> None:
    res = _sample_result()
    matches, _ = match_approved_references(
        res.neighbors, domain_filter="animals", min_similarity=0.5, include_approved_history_labels=False
    )
    assert len(matches) == 1
    assert matches[0].label == "Dog"


def test_blind_spots_from_real_metrics() -> None:
    dummy_metrics = {
        "domains": {
            "roads": {
                "classes": ["Cracks", "Normal_Roads", "Potholes"],
                "confusion_matrix": [[10, 5, 0], [2, 15, 3], [1, 4, 8]],
                "test_accuracy": 0.68,
                "shortcut_baselines": {"metadata_only": 0.64, "image_size_only": 0.35, "mean_rgb_only": 0.40},
                "ece_raw": 0.05,
                "ece_calibrated": 0.03,
                "brier": 0.44,
                "n_test": 48,
            }
        }
    }
    dummy_ds = {"class_counts": [{"domain": "roads", "label": "Potholes", "count": 400}]}
    out = compute_blind_spot_insights(dummy_metrics, dummy_ds)
    assert out["top_confusions"][0]["actual"] == "Cracks"
    assert out["top_confusions"][0]["predicted"] == "Normal Roads"
    assert out["top_confusions"][0]["count"] == 5


def test_text_flipping_board_component_wired() -> None:
    from pathlib import Path

    init_src = Path("fieldlens/components/__init__.py").read_text(encoding="utf-8")
    assert "def render_text_flipping_board(" in init_src
    assert '"fieldlens_text_flipping_board"' in init_src

    html_path = Path("fieldlens/components/text_flipping_board/index.html")
    assert html_path.is_file()
    src = html_path.read_text(encoding="utf-8")
    assert "BOARD_ROWS = 6" in src
    assert "BOARD_COLS = 22" in src
    assert "prefers-reduced-motion: reduce" in src
    assert "streamlit:componentReady" in src


def test_text_hover_effect_component_wired() -> None:
    from pathlib import Path

    init_src = Path("fieldlens/components/__init__.py").read_text(encoding="utf-8")
    assert "def render_text_hover_effect(" in init_src
    assert '"fieldlens_text_hover_effect"' in init_src

    html_path = Path("fieldlens/components/text_hover_effect/index.html")
    assert html_path.is_file()
    src = html_path.read_text(encoding="utf-8")
    assert "flTextGradient" in src
    assert "flRevealMask" in src
    assert "prefers-reduced-motion: reduce" in src
    assert "#eab308" in src and "#8b5cf6" in src


def test_background_ripple_effect_component_wired() -> None:
    from pathlib import Path

    init_src = Path("fieldlens/components/__init__.py").read_text(encoding="utf-8")
    assert "def render_background_ripple_effect(" in init_src
    assert '"fieldlens_background_ripple_effect"' in init_src

    html_path = Path("fieldlens/components/background_ripple_effect/index.html")
    assert html_path.is_file()
    src = html_path.read_text(encoding="utf-8")
    assert "Math.hypot" in src
    assert "distance * 55" in src
    assert "prefers-reduced-motion: reduce" in src
    assert "streamlit:componentReady" in src


def test_pointer_highlight_component_wired() -> None:
    from pathlib import Path

    init_src = Path("fieldlens/components/__init__.py").read_text(encoding="utf-8")
    assert "def render_pointer_highlight_header(" in init_src
    assert '"fieldlens_pointer_highlight"' in init_src

    html_path = Path("fieldlens/components/pointer_highlight/index.html")
    assert html_path.is_file()
    src = html_path.read_text(encoding="utf-8")
    assert "M14.082 2.182" in src
    assert "#3b82f6" in src
    assert "rotate(-90deg)" in src
    assert "prefers-reduced-motion: reduce" in src


def test_globe_component_wired() -> None:
    from pathlib import Path

    init_src = Path("fieldlens/components/__init__.py").read_text(encoding="utf-8")
    assert "def render_globe(" in init_src
    assert '"fieldlens_globe"' in init_src

    html_path = Path("fieldlens/components/globe/index.html")
    assert html_path.is_file()
    src = html_path.read_text(encoding="utf-8")
    assert "hexToRgb" in src and "genRandomNumbers" in src
    assert "#062056" in src and "#06b6d4" in src
    assert "India" in src and "Norway" in src and "Czech Republic" in src
    assert "prefers-reduced-motion: reduce" in src
