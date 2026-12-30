"""Uncertainty Intelligence — pixel quality, ambiguity, OOD & calibration diagnostics.

Builds directly on FieldLens's existing 5 outcome states without altering
engine.py predictions or fabricating a composite reliability percentage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from PIL import Image


@dataclass
class ImageQualityReport:
    width: int
    height: int
    blur_score: float  # Laplacian variance proxy (higher = sharper)
    mean_brightness: float  # 0..255
    contrast_std: float  # luminance std 0..128
    warnings: List[str] = field(default_factory=list)


@dataclass
class UncertaintyReport:
    outcome_code: str
    rejection_explanation: Optional[str]
    signals: List[Dict[str, str]]  # [{"name", "value", "status", "detail"}]
    quality: ImageQualityReport
    calibration_note: str
    threshold_analysis: str
    separate_scores: List[Dict[str, str]]


def analyze_image_quality(image: Image.Image) -> ImageQualityReport:
    """Estimate basic pixel-level sharpness, exposure, and contrast using numpy only."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    # Downsample to <= 512px for fast, resolution-consistent Laplacian variance
    scale = min(1.0, 512.0 / max(1, max(w, h)))
    sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    small = np.asarray(rgb.resize((sw, sh), Image.BILINEAR), dtype=np.float32)
    lum = 0.2126 * small[..., 0] + 0.7152 * small[..., 1] + 0.0722 * small[..., 2]

    mean_b = float(lum.mean())
    std_b = float(lum.std())

    # 2D discrete Laplacian variance (no cv2 dependency needed)
    if sh >= 3 and sw >= 3:
        lap = (
            lum[:-2, 1:-1]
            + lum[2:, 1:-1]
            + lum[1:-1, :-2]
            + lum[1:-1, 2:]
            - 4.0 * lum[1:-1, 1:-1]
        )
        blur_var = float(lap.var())
    else:
        blur_var = 0.0

    warnings: List[str] = []
    if min(w, h) < 160:
        warnings.append(f"Low resolution ({w}×{h} px): fine textures may be lost after resizing.")
    if blur_var < 35.0:
        warnings.append(f"Soft/blurry frame detected (sharpness proxy {blur_var:.0f}; sharp photos usually >80).")
    if mean_b < 42.0:
        warnings.append(f"Underexposed / dark image (mean brightness {mean_b:.0f}/255).")
    elif mean_b > 220.0:
        warnings.append(f"Overexposed / washed-out image (mean brightness {mean_b:.0f}/255).")
    if std_b < 22.0:
        warnings.append(f"Very low contrast (luminance std {std_b:.0f}); subject may blend into background.")

    return ImageQualityReport(
        width=w,
        height=h,
        blur_score=round(blur_var, 1),
        mean_brightness=round(mean_b, 1),
        contrast_std=round(std_b, 1),
        warnings=warnings,
    )


def analyze_uncertainty(
    image: Image.Image,
    result,
    *,
    trained_metrics: Optional[dict] = None,
    debate_status: Optional[str] = None,
) -> UncertaintyReport:
    """Produce honest multi-signal uncertainty diagnostics (never a fake single %)."""
    quality = analyze_image_quality(image)
    outcome = str(getattr(result, "outcome_code", "unsupported"))
    signals: List[Dict[str, str]] = []

    # 1. Ambiguity / Top-1 vs Top-2 margin on active ranking
    active_list = result.trained_top5 if (getattr(result, "verdict_kind", "") == "trained_match" and result.trained_top5) else result.clip_top5
    if active_list and len(active_list) >= 2:
        gap = float(active_list[0].probability - active_list[1].probability)
        st_lbl = "clear" if gap >= 0.25 else ("moderate" if gap >= 0.10 else "ambiguous")
        signals.append(
            {
                "name": "Candidate margin (#1 − #2)",
                "value": f"{gap * 100:.1f} pts",
                "status": st_lbl,
                "detail": f"Gap between '{active_list[0].label}' and '{active_list[1].label}' on the active scale.",
            }
        )
    elif active_list:
        signals.append(
            {
                "name": "Candidate margin",
                "value": "n/a",
                "status": "moderate",
                "detail": "Only one candidate returned.",
            }
        )

    # 2. Unfamiliar-category / OOD check
    ood_dist = getattr(result, "trained_ood_distance", None)
    is_ood = bool(getattr(result, "trained_is_ood", False))
    if ood_dist is not None:
        signals.append(
            {
                "name": "Training-centroid OOD distance",
                "value": f"{ood_dist:.3f}",
                "status": "warning" if is_ood else "clear",
                "detail": "Outside 99th-percentile training bound." if is_ood else "Inside known training feature radius.",
            }
        )
    else:
        signals.append(
            {
                "name": "Training-centroid OOD distance",
                "value": "n/a",
                "status": "info",
                "detail": "Active open-world model does not share the ViT-B-32 specialist centroid space.",
            }
        )

    # 3. Entropy & similarity threshold
    ent = float(getattr(result, "clip_entropy_norm", 0.0))
    sig_max = getattr(result, "siglip_max_sigmoid", None)
    signals.append(
        {
            "name": "Open-world entropy",
            "value": f"{ent:.2f}",
            "status": "warning" if ent >= 0.72 else ("moderate" if ent >= 0.45 else "clear"),
            "detail": "0.00 = sharp single peak across candidates; 1.00 = flat guess.",
        }
    )
    if sig_max is not None:
        threshold_txt = (
            f"SigLIP max sigmoid is {sig_max * 100:.1f}% (below 8% rejection floor -> unsupported; >=45% strong match)."
        )
        signals.append(
            {
                "name": "SigLIP presence score",
                "value": f"{sig_max * 100:.1f}%",
                "status": "warning" if sig_max < 0.12 else ("clear" if sig_max >= 0.40 else "moderate"),
                "detail": "Independent per-label sigmoid score (separate from relative softmax).",
            }
        )
    else:
        threshold_txt = (
            "CLIP-family models apply a raw cosine-similarity floor (<0.20 -> unsupported) plus "
            "relative-score margin rules (>=0.65 & gap >=0.18 -> confident)."
        )

    # 4. Disagreement signal
    if debate_status:
        d_stat = "clear" if debate_status == "agree" else ("warning" if debate_status == "disagree" else "moderate")
        signals.append(
            {
                "name": "Model disagreement",
                "value": debate_status.title(),
                "status": d_stat,
                "detail": getattr(result, "disagreement_note", None) or "Cross-model top predictions evaluated.",
            }
        )

    # 5. Image quality signal
    signals.append(
        {
            "name": "Image quality",
            "value": f"{len(quality.warnings)} warning(s)" if quality.warnings else "Adequate",
            "status": "warning" if quality.warnings else "clear",
            "detail": f"{quality.width}×{quality.height}px · sharpness {quality.blur_score:.0f} · brightness {quality.mean_brightness:.0f}/255.",
        }
    )

    # Real validation calibration lookup (never fabricated)
    t_dom = getattr(result, "trained_domain", None)
    if t_dom and trained_metrics and t_dom in trained_metrics.get("domains", {}):
        dm = trained_metrics["domains"][t_dom]
        cal_note = (
            f"Validation-calibrated {t_dom} specialist: ECE {dm['ece_raw']:.4f} → {dm['ece_calibrated']:.4f}, "
            f"Brier {dm['brier']:.4f}, held-out test accuracy {dm['test_accuracy'] * 100:.1f}% (n={dm['n_test']})."
        )
    else:
        cal_note = (
            "Zero-shot open-world predictions are not temperature-calibrated on your domain. "
            "Relative scores change whenever the candidate list changes."
        )

    # Separate score readout (no single composite %)
    separate_scores: List[Dict[str, str]] = []
    if getattr(result, "trained_top5", None):
        separate_scores.append(
            {
                "engine": f"Specialist ({t_dom})",
                "scale": "classifier_probability",
                "value": f"{result.trained_top5[0].label.replace('_', ' ')} ({result.trained_top5[0].percentage:.1f}%)",
            }
        )
    if getattr(result, "clip_top5", None):
        separate_scores.append(
            {
                "engine": f"Open-World ({result.clip_model_id})",
                "scale": "zero_shot_relative_score",
                "value": f"{result.clip_top5[0].label} ({result.clip_top5[0].percentage:.1f}%)",
            }
        )
    if sig_max is not None:
        separate_scores.append(
            {
                "engine": "SigLIP Max Sigmoid",
                "scale": "siglip_sigmoid",
                "value": f"{sig_max * 100:.1f}%",
            }
        )
    if getattr(result, "timm_top5", None):
        separate_scores.append(
            {
                "engine": f"ImageNet-1K ({result.backbone_id})",
                "scale": "imagenet_softmax",
                "value": f"{result.timm_top5[0].label} ({result.timm_top5[0].percentage:.1f}%)",
            }
        )

    rejection: Optional[str] = None
    if outcome in ("unsupported", "alternatives", "general_only", "likely") or quality.warnings:
        if outcome == "unsupported":
            rejection = (
                "An exact identification could not be established. Available models produced insufficient "
                "or conflicting visual evidence."
            )
        elif outcome in ("alternatives", "general_only"):
            rejection = (
                "Multiple interpretations remained plausible or only the broad category stood out. "
                "Inspect Model Debate and try cropping tightly around the main subject."
            )
        elif outcome == "likely":
            rejection = (
                "Moderate evidence supports the leading candidate, but not enough to mark it confirmed."
            )

    return UncertaintyReport(
        outcome_code=outcome,
        rejection_explanation=rejection,
        signals=signals,
        quality=quality,
        calibration_note=cal_note,
        threshold_analysis=threshold_txt,
        separate_scores=separate_scores,
    )
