"""Prediction Consistency Test — measure stability under controlled perturbations.

Tests non-destructive variations (brightness, contrast, resize, crop, mild JPEG
compression) using the already-loaded active model bundle. Never mutates the
original uploaded image or stored prediction history.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Callable, List, Optional

from PIL import Image, ImageEnhance

from fieldlens.orchestrator import _normalize_label


@dataclass
class ConsistencyRow:
    variant: str
    predicted_label: str
    score_pct: float
    score_kind: str
    score_delta_pts: float
    outcome_code: str
    consistent: bool


@dataclass
class ConsistencyReport:
    baseline_label: str
    baseline_score_pct: float
    stable_count: int
    total_variants: int
    rows: List[ConsistencyRow]
    summary: str


def build_controlled_variants(image: Image.Image) -> List[tuple[str, Image.Image]]:
    """Generate 7 controlled, non-destructive visual variants of an image."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    dx, dy = int(w * 0.10), int(h * 0.10)
    crop_80 = rgb.crop((dx, dy, max(dx + 16, w - dx), max(dy + 16, h - dy)))

    resized = rgb.resize((max(16, w // 2), max(16, h // 2)), Image.BILINEAR).resize((w, h), Image.BILINEAR)

    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=35)
    buf.seek(0)
    compressed = Image.open(buf).convert("RGB").copy()

    return [
        ("Original", rgb.copy()),
        ("Brightness +25%", ImageEnhance.Brightness(rgb).enhance(1.25)),
        ("Brightness -25%", ImageEnhance.Brightness(rgb).enhance(0.75)),
        ("Contrast +30%", ImageEnhance.Contrast(rgb).enhance(1.30)),
        ("Center Crop (80%)", crop_80),
        ("Resize (50% → 100%)", resized),
        ("JPEG Compression (Q=35)", compressed),
    ]


def run_consistency_test(
    image: Image.Image,
    classify_fn: Callable[[Image.Image], object],
    *,
    baseline_result: Optional[object] = None,
) -> ConsistencyReport:
    """Evaluate controlled image perturbations using a caller-supplied classify_fn(pil_img)."""
    variants = build_controlled_variants(image)
    rows: List[ConsistencyRow] = []

    base_res = baseline_result if baseline_result is not None else classify_fn(variants[0][1])
    base_lbl = str(base_res.primary_label).replace("_", " ")
    base_pct = round(float(base_res.primary_confidence) * 100.0, 1)
    base_norm = _normalize_label(base_lbl)

    for idx, (v_name, v_img) in enumerate(variants):
        res = base_res if (idx == 0 and baseline_result is not None) else classify_fn(v_img)
        p_lbl = str(res.primary_label).replace("_", " ")
        p_pct = round(float(res.primary_confidence) * 100.0, 1)
        sk = "classifier_prob" if getattr(res, "verdict_kind", "") == "trained_match" else "relative_zero_shot"
        is_same = _normalize_label(p_lbl) == base_norm
        rows.append(
            ConsistencyRow(
                variant=v_name,
                predicted_label=p_lbl,
                score_pct=p_pct,
                score_kind=sk,
                score_delta_pts=round(p_pct - base_pct, 1),
                outcome_code=str(getattr(res, "outcome_code", "")),
                consistent=is_same,
            )
        )

    stable = sum(1 for r in rows if r.consistent)
    total = len(rows)
    if stable == total:
        summary = f"High stability: '{base_lbl}' remained unchanged across all {total} controlled perturbations."
    elif stable >= total - 2:
        summary = f"Moderate stability: '{base_lbl}' held on {stable}/{total} variants; minor lighting/crop shifts affected borderline cases."
    else:
        summary = f"Low stability: prediction flipped on {total - stable}/{total} variants. Rely on multiple views and inspect Model Debate."

    return ConsistencyReport(
        baseline_label=base_lbl,
        baseline_score_pct=base_pct,
        stable_count=stable,
        total_variants=total,
        rows=rows,
        summary=summary,
    )
