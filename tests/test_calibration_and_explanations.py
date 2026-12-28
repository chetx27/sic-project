"""Unit tests for calibration, abstention, CAM sanity, and ONNX parity checks."""

from __future__ import annotations

import numpy as np

from src.calibration import (
    AbstentionThresholds,
    bootstrap_metric_ci,
    compute_risk_coverage,
    decide_abstention,
    fit_temperature,
    select_threshold_for_error_rate,
    softmax,
)
from src.explanations import (
    compute_gap_cam,
    compute_occlusion_sensitivity,
    verify_cam_head_randomization_sanity,
)
from src.onnx_export import verify_probability_parity


def test_softmax_and_temperature_scaling() -> None:
    rng = np.random.default_rng(0)
    labels = np.array([0, 1, 2, 0, 1, 2] * 10)
    # Overconfident logits (too sharp)
    logits = rng.normal(0, 1, size=(len(labels), 3))
    logits[np.arange(len(labels)), labels] += 2.0
    logits *= 3.0

    probs_t1 = softmax(logits, 1.0)
    assert np.allclose(probs_t1.sum(axis=1), 1.0)
    nll_t1 = float(-np.mean(np.log(np.clip(probs_t1[np.arange(len(labels)), labels], 1e-12, 1.0))))

    best_t = fit_temperature(logits, labels)
    probs_cal = softmax(logits, best_t)
    nll_cal = float(-np.mean(np.log(np.clip(probs_cal[np.arange(len(labels)), labels], 1e-12, 1.0))))
    assert nll_cal <= nll_t1 + 1e-9


def test_abstention_and_risk_coverage() -> None:
    thr = AbstentionThresholds(min_calibrated_prob=0.70, max_ood_distance=0.45)
    assert decide_abstention([0.90, 0.05, 0.05], ood_distance=0.20, thresholds=thr) == "accepted"
    assert decide_abstention([0.55, 0.30, 0.15], ood_distance=0.20, thresholds=thr) == "unsure"
    assert decide_abstention([0.95, 0.03, 0.02], ood_distance=0.80, thresholds=thr) == "outside_domain"

    confs = np.array([0.95, 0.90, 0.80, 0.55, 0.40])
    corr = np.array([1, 1, 1, 0, 0], dtype=np.float64)
    curve = compute_risk_coverage(confs, corr, num_thresholds=11)
    assert curve[0]["coverage"] == 1.0
    assert select_threshold_for_error_rate(confs, corr, target_error_rate=0.05) <= 0.85


def test_bootstrap_ci_bounds() -> None:
    mean, lo, hi = bootstrap_metric_ci([1, 1, 1, 0, 1, 0, 1, 1], n_boot=200, seed=7)
    assert 0.0 <= lo <= mean <= hi <= 1.0


def test_gap_cam_and_head_randomization_sanity() -> None:
    rng = np.random.default_rng(1)
    feat = rng.uniform(0.0, 1.0, size=(7, 7, 16)).astype(np.float32)
    weights = rng.normal(0.0, 1.0, size=(16, 4)).astype(np.float32)
    cam = compute_gap_cam(feat, weights, class_index=2)
    assert cam.shape == (7, 7)
    assert 0.0 <= float(cam.min()) <= float(cam.max()) <= 1.0
    assert verify_cam_head_randomization_sanity(feat, weights, class_index=2, seed=42) is True


def test_occlusion_sensitivity_highlights_target_patch() -> None:
    img = np.zeros((64, 64, 3), dtype=np.float32)
    img[16:48, 16:48, 0] = 1.0  # bright object in centre

    def mock_prob(arr: np.ndarray) -> float:
        return float(arr[16:48, 16:48, 0].mean())

    sens = compute_occlusion_sensitivity(img, mock_prob, patch_size=16, stride=16, baseline_value=0.0)
    assert sens.shape == (64, 64)
    assert sens[24, 24] > sens[4, 4]


def test_onnx_parity_helper() -> None:
    ok = verify_probability_parity(np.array([[0.2, 0.8]]), np.array([[0.205, 0.795]]), tolerance=0.01)
    assert ok["passed"] is True
    bad = verify_probability_parity(np.array([[0.2, 0.8]]), np.array([[0.25, 0.75]]), tolerance=0.01)
    assert bad["passed"] is False
