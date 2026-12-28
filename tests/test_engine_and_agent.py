"""Comprehensive unit tests for engine, agent, history_store, and committed JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from agent import answer_question, get_quick_prompts
from engine import (
    ClassificationResult,
    LatencyBreakdown,
    RankedPrediction,
    _compute_cam_stats,
    _score_probe,
    load_retrieval_index,
    load_trained_probes,
    normalize_to_rgb,
    query_nearest_neighbors,
)
from history_store import (
    delete_prediction,
    export_history_csv,
    get_tracking_summary,
    list_predictions,
    log_prediction,
    update_feedback,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _dummy_result(primary_source: str = "Trained fruits model (clip linear)") -> ClassificationResult:
    return ClassificationResult(
        device="CPU (PyTorch)",
        backbone_id="convnext_base.fb_in22k_ft_in1k_384",
        clip_model_id="ViT-B-32/laion2b_s34b_b79k",
        domain_mode="All Domains (Auto)",
        image_width=224,
        image_height=224,
        input_mode="RGB",
        clip_top5=[RankedPrediction("mango", 0.72, 72.0), RankedPrediction("apple", 0.18, 18.0)],
        timm_top5=[RankedPrediction("orange", 0.30, 30.0)],
        clip_entropy_norm=0.28,
        timm_entropy_norm=0.51,
        is_uncertain=False,
        uncertainty_reason=None,
        primary_label="Mango",
        primary_confidence=0.99,
        primary_source=primary_source,
        reference_image_path="samples/classes/fruits/Mango.jpg",
        latency=LatencyBreakdown(10.0, 120.0, 50.0, 200.0, 380.0),
        trained_domain="fruits",
        trained_domain_prob=0.99,
        trained_ood_distance=0.12,
        trained_is_ood=False,
        trained_top5=[RankedPrediction("Mango", 0.99, 99.0)],
        trained_warning="test caveat",
        cam_stats={
            "peak_x_pct": 52.0,
            "peak_y_pct": 48.0,
            "peak_quadrant": "Middle-center",
            "focus_area_pct": 18.5,
            "center_vs_border_ratio": 1.45,
        },
        cam_method="Grad-CAM++",
        cam_target_label="orange",
    )


def test_normalize_to_rgb_handles_modes() -> None:
    for mode, color in [
        ("RGB", (10, 20, 30)),
        ("RGBA", (10, 20, 30, 128)),
        ("LA", (120, 200)),
        ("L", 180),
        ("CMYK", (10, 20, 30, 40)),
    ]:
        img = Image.new(mode, (32, 24), color)
        rgb, orig = normalize_to_rgb(img)
        assert rgb.mode == "RGB"
        assert rgb.size == (32, 24)
        assert orig == mode


def test_compute_cam_stats_identifies_peak() -> None:
    arr = np.zeros((16, 16), dtype=np.float32)
    arr[2:5, 2:5] = 1.0  # upper-left hotspot
    stats = _compute_cam_stats(arr)
    assert stats["peak_quadrant"] == "Upper-left"
    assert float(stats["focus_area_pct"]) > 0.0
    assert float(stats["center_vs_border_ratio"]) >= 0.0


def test_score_probe_linear_and_mlp_and_ood() -> None:
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    lin_probe = {
        "model_kind": "linear",
        "classes": ["Apple", "Mango"],
        "temperature": 1.0,
        "coef": np.array([[0.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        "intercept": np.array([0.0, 0.0], dtype=np.float32),
        "centroids": np.array([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        "ood_max_cos_dist": 0.2,
    }
    top5, dist, is_ood = _score_probe(emb, lin_probe)
    assert top5[0].label == "Mango"
    assert dist == 0.0
    assert is_ood is False

    # Distant vector triggers OOD flag
    ood_emb = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    _, dist_ood, flag_ood = _score_probe(ood_emb, lin_probe)
    assert dist_ood == 1.0
    assert flag_ood is True

    mlp_probe = {
        "model_kind": "mlp",
        "classes": ["Diseased", "Healthy"],
        "temperature": 1.0,
        "w1": np.eye(4, dtype=np.float32),
        "b1": np.zeros(4, dtype=np.float32),
        "ln_w": np.ones(4, dtype=np.float32),
        "ln_b": np.zeros(4, dtype=np.float32),
        "w2": np.array([[3.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        "b2": np.zeros(2, dtype=np.float32),
        "centroids": np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
        "ood_max_cos_dist": 0.5,
    }
    m_top5, _, m_ood = _score_probe(emb, mlp_probe)
    assert m_top5[0].label == "Diseased"
    assert m_ood is False


def test_agent_reports_actual_primary_source_and_gradcam_plus_plus() -> None:
    res = _dummy_result()
    fallback_ans, badge = answer_question("hello world", res, None, None)
    assert "Trained fruits model" in fallback_ans
    assert "via OpenCLIP" not in fallback_ans
    assert "Deterministic" in badge

    cam_ans, _ = answer_question("where is grad-cam looking?", res, None, None)
    assert "Grad-CAM++" in cam_ans
    assert "Middle-center" in cam_ans
    assert "not proof of causal understanding" in cam_ans
    assert len(get_quick_prompts()) == 6


def test_history_store_crud_and_csv_export(tmp_path: Path) -> None:
    db = tmp_path / "hist.sqlite3"
    rid = log_prediction(
        filename="<script>mango.jpg",
        primary_label="Mango",
        primary_confidence=0.985,
        primary_source="Trained fruits model",
        clip_top1="mango",
        timm_top1="orange",
        trained_domain="fruits",
        ood_distance=0.11,
        is_ood=False,
        is_uncertain=False,
        latency_ms=420.5,
        backbone_id="convnext_base",
        image_sha256="abc123",
        db_path=db,
    )
    rows = list_predictions(db_path=db)
    assert len(rows) == 1
    assert rows[0]["id"] == rid

    update_feedback(rid, feedback_status="corrected", human_label="Papaya", notes="blushed skin", db_path=db)
    filtered = list_predictions(search="Papaya", status_filter="corrected", db_path=db)
    assert len(filtered) == 1
    assert filtered[0]["human_label"] == "Papaya"

    csv_text = export_history_csv(filtered)
    assert "Papaya" in csv_text
    assert "blushed skin" in csv_text

    summary = get_tracking_summary(db_path=db)
    assert summary["total_logged"] == 1
    assert summary["reviewed_count"] == 1
    assert summary["status_counts"]["corrected"] == 1
    assert summary["agreement_rate"] == 0.0

    delete_prediction(rid, db_path=db)
    assert list_predictions(db_path=db) == []


def test_quality_report_and_retrieval_index_zero_leakage() -> None:
    q_path = PROJECT_ROOT / "data" / "dataset_quality_report.json"
    assert q_path.exists()
    q = json.loads(q_path.read_text(encoding="utf-8"))
    assert q["totals"]["manifest_images"] == 10499
    assert q["totals"]["corrupted_or_missing"] == 0
    assert (PROJECT_ROOT / q["contact_sheet"]).exists()

    # Retrieval index must contain train-split rows only (zero val/test leakage)
    bundle = load_retrieval_index()
    assert bundle is not None
    emb, meta = bundle
    assert meta["split"] == "train_only"
    assert emb.shape[0] == meta["count"] == 7400

    # Self-query against row 0 yields similarity ~1.0
    hits = query_nearest_neighbors(emb[0], bundle, top_k=3)
    assert len(hits) == 3
    assert hits[0].similarity >= 0.99

    # Real committed .npz probes load cleanly (regression guard for lazy NpzFile allow_pickle bug)
    probes = load_trained_probes()
    assert {"animals", "crops", "fruits", "roads", "router"}.issubset(set(probes.keys()))

    # CNN benchmark JSON exists and covers all 5 classic backbones
    cnn_path = PROJECT_ROOT / "data" / "cnn_benchmark.json"
    assert cnn_path.exists()
    cnn = json.loads(cnn_path.read_text(encoding="utf-8"))
    assert len(cnn["backbones"]) == 5
    assert set(cnn["domains"].keys()) == {"animals", "crops", "fruits", "roads"}
