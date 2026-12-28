"""Calibration, bootstrap CIs, risk-coverage curves, and OOD abstention utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray, grid: np.ndarray | None = None) -> float:
    """Fit post-hoc temperature scalar on validation logits only (minimizing NLL)."""
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.int64)
    candidates = grid if grid is not None else np.linspace(0.3, 4.0, 75)
    best_t = 1.0
    best_nll = float("inf")
    rows = np.arange(len(labels))
    for temp in candidates:
        probs = softmax(logits, float(temp))
        nll = float(-np.mean(np.log(np.clip(probs[rows, labels], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(temp)
    return round(best_t, 4)


def compute_risk_coverage(
    confidences: np.ndarray,
    correctness: np.ndarray,
    num_thresholds: int = 21,
) -> List[Dict[str, float]]:
    """Compute coverage vs empirical error rate across acceptance thresholds."""
    confs = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correctness, dtype=np.float64)
    n = max(1, len(confs))
    curve: List[Dict[str, float]] = []
    for thr in np.linspace(0.0, 1.0, num_thresholds):
        mask = confs >= thr
        covered = int(mask.sum())
        coverage = covered / n
        error_rate = float(1.0 - corr[mask].mean()) if covered > 0 else 0.0
        curve.append(
            {
                "threshold": round(float(thr), 3),
                "coverage": round(coverage, 4),
                "error_rate": round(error_rate, 4),
                "count": covered,
            }
        )
    return curve


def bootstrap_metric_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return (mean, ci95_low, ci95_high) using non-parametric bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        raise ValueError("Cannot bootstrap empty sequence.")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, len(arr), size=len(arr))
        means[i] = float(arr[idx].mean())
    low, high = np.percentile(means, [2.5, 97.5])
    return round(float(arr.mean()), 4), round(float(low), 4), round(float(high), 4)


@dataclass(frozen=True)
class AbstentionThresholds:
    min_calibrated_prob: float
    max_ood_distance: float


def decide_abstention(
    calibrated_probs: Sequence[float],
    ood_distance: float,
    thresholds: AbstentionThresholds,
) -> str:
    """Return one of 'accepted', 'unsure', or 'outside_domain'."""
    if ood_distance > thresholds.max_ood_distance:
        return "outside_domain"
    max_prob = float(np.max(calibrated_probs))
    if max_prob < thresholds.min_calibrated_prob:
        return "unsure"
    return "accepted"


def select_threshold_for_error_rate(
    val_confidences: np.ndarray,
    val_correctness: np.ndarray,
    target_error_rate: float = 0.05,
) -> float:
    """Pick the lowest probability threshold achieving <= target_error_rate on validation."""
    curve = compute_risk_coverage(val_confidences, val_correctness, num_thresholds=101)
    for point in curve:
        if point["count"] > 0 and point["error_rate"] <= target_error_rate:
            return point["threshold"]
    return 1.0
