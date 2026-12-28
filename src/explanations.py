"""True Class Activation Maps (CAM), occlusion sensitivity, and sanity tests."""

from __future__ import annotations

from typing import Callable

import numpy as np


def compute_gap_cam(
    feature_map_hwc: np.ndarray,
    linear_weights_ck: np.ndarray,
    class_index: int,
) -> np.ndarray:
    """Compute a true Class Activation Map for GAP + linear head models.

    Args:
        feature_map_hwc: Last conv spatial tensor shaped (H, W, C).
        linear_weights_ck: Classifier head kernel shaped (C, K).
        class_index: Target class index in [0, K-1].

    Returns:
        Normalized [0, 1] 2D activation map shaped (H, W).
    """
    if feature_map_hwc.ndim != 3:
        raise ValueError(f"Expected (H, W, C) feature map, got {feature_map_hwc.shape}")
    if linear_weights_ck.ndim != 2:
        raise ValueError(f"Expected (C, K) weights, got {linear_weights_ck.shape}")
    if feature_map_hwc.shape[2] != linear_weights_ck.shape[0]:
        raise ValueError("Channel count mismatch between feature map and head weights.")

    w = linear_weights_ck[:, class_index]
    cam = np.tensordot(feature_map_hwc, w, axes=([2], [0]))
    cam = np.maximum(cam, 0.0)
    max_val = float(cam.max())
    if max_val > 1e-12:
        cam = cam / max_val
    return cam.astype(np.float32)


def compute_occlusion_sensitivity(
    image_hwc: np.ndarray,
    predict_prob_fn: Callable[[np.ndarray], float],
    patch_size: int = 32,
    stride: int = 16,
    baseline_value: float = 0.0,
) -> np.ndarray:
    """Compute progressive patch-occlusion sensitivity map for target class probability."""
    h, w, _c = image_hwc.shape
    base_prob = float(predict_prob_fn(image_hwc))
    sens = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)

    for y in range(0, max(1, h - patch_size + 1), stride):
        for x in range(0, max(1, w - patch_size + 1), stride):
            occluded = image_hwc.copy()
            occluded[y : y + patch_size, x : x + patch_size, :] = baseline_value
            drop = base_prob - float(predict_prob_fn(occluded))
            sens[y : y + patch_size, x : x + patch_size] += drop
            counts[y : y + patch_size, x : x + patch_size] += 1.0

    valid = counts > 0
    sens[valid] /= counts[valid]
    sens = np.maximum(sens, 0.0)
    max_val = float(sens.max())
    if max_val > 1e-12:
        sens /= max_val
    return sens


def verify_cam_head_randomization_sanity(
    feature_map_hwc: np.ndarray,
    trained_weights_ck: np.ndarray,
    class_index: int,
    seed: int = 0,
) -> bool:
    """Sanity check (Adebayo et al.): randomizing head weights must change the CAM."""
    orig_cam = compute_gap_cam(feature_map_hwc, trained_weights_ck, class_index)
    rng = np.random.default_rng(seed)
    rand_weights = rng.normal(size=trained_weights_ck.shape).astype(trained_weights_ck.dtype)
    rand_cam = compute_gap_cam(feature_map_hwc, rand_weights, class_index)
    l1_diff = float(np.mean(np.abs(orig_cam - rand_cam)))
    return l1_diff > 1e-3
