"""Image Comparison Lab — visual embedding similarity & pixel difference metrics.

Reuses the already-loaded OpenCLIP/SigLIP model bundle (never forces duplicate
model loads) and strictly distinguishes visual similarity from confirmed class
or object identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance


@dataclass
class ComparisonReport:
    size_a: Tuple[int, int]
    size_b: Tuple[int, int]
    aspect_delta: float
    mean_abs_pixel_diff: float  # 0..255 on aligned 256x256 RGB
    luminance_shift: float  # B minus A (-255..+255)
    embedding_cosine_sim: Optional[float]  # -1..+1 when model provided
    similarity_interpretation: str
    diff_heatmap_rgb: np.ndarray  # uint8 visualization of pixel difference
    caveat: str


def make_image_variant(image: Image.Image, variant: str) -> Image.Image:
    """Create a controlled modified version of an image without mutating the original."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    if variant == "Center Crop (80%)":
        dx, dy = int(w * 0.10), int(h * 0.10)
        return rgb.crop((dx, dy, max(dx + 16, w - dx), max(dy + 16, h - dy)))
    if variant == "Resize (50%)":
        return rgb.resize((max(16, w // 2), max(16, h // 2)), Image.BILINEAR)
    if variant == "Brightness +25%":
        return ImageEnhance.Brightness(rgb).enhance(1.25)
    if variant == "Brightness -25%":
        return ImageEnhance.Brightness(rgb).enhance(0.75)
    if variant == "Contrast +30%":
        return ImageEnhance.Contrast(rgb).enhance(1.30)
    return rgb.copy()


def _encode_clip_vec(image: Image.Image, clip_bundle, device: str) -> np.ndarray:
    import torch

    model, preprocess, _ = clip_bundle
    x = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model.encode_image(x)
        feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return feat[0].cpu().numpy().astype(np.float32)


def compare_images(
    image_a: Image.Image,
    image_b: Image.Image,
    *,
    clip_bundle=None,
    device: str = "cpu",
) -> ComparisonReport:
    """Compute real pixel difference heatmap & optional OpenCLIP/SigLIP cosine similarity."""
    a_rgb = image_a.convert("RGB")
    b_rgb = image_b.convert("RGB")
    sa, sb = a_rgb.size, b_rgb.size
    aspect_a = sa[0] / max(1, sa[1])
    aspect_b = sb[0] / max(1, sb[1])
    aspect_delta = abs(aspect_a - aspect_b)

    # Pixel diff on common 256x256 canvas
    arr_a = np.asarray(a_rgb.resize((256, 256), Image.BILINEAR), dtype=np.float32)
    arr_b = np.asarray(b_rgb.resize((256, 256), Image.BILINEAR), dtype=np.float32)
    diff = np.abs(arr_a - arr_b)
    mean_diff = float(diff.mean())
    lum_a = 0.2126 * arr_a[..., 0] + 0.7152 * arr_a[..., 1] + 0.0722 * arr_a[..., 2]
    lum_b = 0.2126 * arr_b[..., 0] + 0.7152 * arr_b[..., 1] + 0.0722 * arr_b[..., 2]
    lum_shift = float(lum_b.mean() - lum_a.mean())

    # Simple high-contrast difference visualization (mineral lime highlights changed pixels)
    mag = np.clip(diff.mean(axis=-1) / 140.0, 0.0, 1.0)
    heat = np.zeros((256, 256, 3), dtype=np.float32)
    heat[..., 0] = mag * 215.0 + (1.0 - mag) * 14.0
    heat[..., 1] = mag * 243.0 + (1.0 - mag) * 16.0
    heat[..., 2] = mag * 106.0 + (1.0 - mag) * 15.0

    cos_sim: Optional[float] = None
    if clip_bundle is not None:
        va = _encode_clip_vec(a_rgb, clip_bundle, device)
        vb = _encode_clip_vec(b_rgb, clip_bundle, device)
        cos_sim = round(float(np.dot(va, vb)), 4)
        if cos_sim >= 0.90:
            interp = "Very high visual similarity (near-identical appearance or strong framing overlap)."
        elif cos_sim >= 0.75:
            interp = "High visual similarity (shared style, lighting, texture, or subject type)."
        elif cos_sim >= 0.55:
            interp = "Moderate similarity (some shared visual cues; check labels independently)."
        else:
            interp = "Low visual similarity (substantially different scenes or subjects)."
    else:
        interp = "Pixel-only comparison (embedding model not loaded)."

    return ComparisonReport(
        size_a=sa,
        size_b=sb,
        aspect_delta=round(aspect_delta, 3),
        mean_abs_pixel_diff=round(mean_diff, 2),
        luminance_shift=round(lum_shift, 1),
        embedding_cosine_sim=cos_sim,
        similarity_interpretation=interp,
        diff_heatmap_rgb=np.clip(heat, 0, 255).astype(np.uint8),
        caveat=(
            "Visual similarity is NOT confirmed identity: two different objects against the same "
            "background can score high, while one object under different lighting can score lower."
        ),
    )
