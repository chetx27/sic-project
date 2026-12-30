"""Visual Evidence Explorer — interactive region cropping, delta & candidate evidence.

Lets users crop a region of an uploaded photo, re-analyze that region cleanly,
compare full-image vs. region predictions, and inspect where alternative
candidates appear across available models — never claiming activation heatmaps
prove causality.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw

from fieldlens.orchestrator import _normalize_label


@dataclass
class RegionComparison:
    full_label: str
    full_score: float
    full_outcome: str
    crop_label: str
    crop_score: float
    crop_outcome: str
    label_changed: bool
    score_delta_pts: float
    crop_box_pct: Tuple[int, int, int, int]
    summary: str


def crop_image_pct(
    image: Image.Image,
    x0_pct: int,
    y0_pct: int,
    x1_pct: int,
    y1_pct: int,
) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """Safely crop an image using percentage bounds (clamped to >=16px)."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    lx0, lx1 = sorted((max(0, min(95, int(x0_pct))), max(5, min(100, int(x1_pct)))))
    ly0, ly1 = sorted((max(0, min(95, int(y0_pct))), max(5, min(100, int(y1_pct)))))
    if lx1 - lx0 < 10:
        lx1 = min(100, lx0 + 10)
        lx0 = max(0, lx1 - 10)
    if ly1 - ly0 < 10:
        ly1 = min(100, ly0 + 10)
        ly0 = max(0, ly1 - 10)
    px0 = int(round(w * lx0 / 100.0))
    py0 = int(round(h * ly0 / 100.0))
    px1 = max(px0 + 16, min(w, int(round(w * lx1 / 100.0))))
    py1 = max(py0 + 16, min(h, int(round(h * ly1 / 100.0))))
    return rgb.crop((px0, py0, px1, py1)), (lx0, ly0, lx1, ly1)


def render_crop_preview(image: Image.Image, box_pct: Tuple[int, int, int, int]) -> Image.Image:
    """Draw the selected crop region cleanly onto a dimmed preview copy."""
    rgb = image.convert("RGB").copy()
    w, h = rgb.size
    x0, y0, x1, y1 = box_pct
    px0, py0 = int(w * x0 / 100.0), int(h * y0 / 100.0)
    px1, py1 = int(w * x1 / 100.0), int(h * y1 / 100.0)
    draw = ImageDraw.Draw(rgb)
    width_px = max(2, min(6, int(min(w, h) * 0.008)))
    draw.rectangle([px0, py0, px1, py1], outline="#D7F36A", width=width_px)
    return rgb


def compare_full_vs_region(full_result, crop_result, box_pct: Tuple[int, int, int, int]) -> RegionComparison:
    """Compare full-image verdict against selected-region verdict honestly."""
    fl = full_result.primary_label.replace("_", " ")
    cl = crop_result.primary_label.replace("_", " ")
    changed = _normalize_label(fl) != _normalize_label(cl)
    delta = (float(crop_result.primary_confidence) - float(full_result.primary_confidence)) * 100.0
    if changed:
        summary = (
            f"Zooming into [{box_pct[0]}%–{box_pct[2]}%, {box_pct[1]}%–{box_pct[3]}%] shifted the top prediction "
            f"from '{fl}' to '{cl}'. The background or secondary objects may be influencing the full-frame result."
        )
    else:
        direction = "rose" if delta > 1.0 else ("dropped" if delta < -1.0 else "remained stable")
        summary = (
            f"Prediction '{cl}' stayed consistent inside the selected region ({direction} by {abs(delta):.1f} pts)."
        )
    return RegionComparison(
        full_label=fl,
        full_score=float(full_result.primary_confidence),
        full_outcome=str(full_result.outcome_code),
        crop_label=cl,
        crop_score=float(crop_result.primary_confidence),
        crop_outcome=str(crop_result.outcome_code),
        label_changed=changed,
        score_delta_pts=round(delta, 1),
        crop_box_pct=box_pct,
        summary=summary,
    )


def inspect_alternative_evidence(candidate_label: str, result) -> Dict[str, object]:
    """Gather all real evidence available for one chosen alternative candidate."""
    target = _normalize_label(candidate_label)
    hits: List[str] = []

    if getattr(result, "trained_top5", None):
        for rank, p in enumerate(result.trained_top5, 1):
            if _normalize_label(p.label) == target:
                hits.append(f"Specialist ({result.trained_domain}): rank #{rank} · {p.percentage:.1f}% classifier probability")
    if getattr(result, "clip_top5", None):
        for rank, p in enumerate(result.clip_top5, 1):
            if _normalize_label(p.label) == target:
                hits.append(f"Open-World ({result.clip_model_id}): rank #{rank} · {p.percentage:.1f}% relative zero-shot score")
    if getattr(result, "timm_top5", None):
        for rank, p in enumerate(result.timm_top5, 1):
            if _normalize_label(p.label) == target or target in _normalize_label(p.label):
                hits.append(f"ImageNet-1K ({result.backbone_id}): rank #{rank} · {p.percentage:.1f}% softmax")

    neighbors = [
        f"{nb.label.replace('_', ' ')} (cos {nb.similarity:.3f})"
        for nb in (getattr(result, "neighbors", None) or [])
        if _normalize_label(nb.label) == target
    ]
    return {
        "candidate": candidate_label,
        "model_hits": hits or ["Not present in top-5 lists of the other active engines."],
        "matching_neighbors": neighbors,
        "cam_caveat": (
            f"Note: the {result.cam_method} heatmap targets ImageNet-1K class '{result.cam_target_label}' "
            "and shows backbone activation only — not causal proof for this alternative."
        ),
    }
