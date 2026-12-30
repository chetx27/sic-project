"""Orchestration helpers for validation, disagreement checks, and honest explanations."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageOps, UnidentifiedImageError

from fieldlens.taxonomy import Taxonomy

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class ImageValidation:
    ok: bool
    image: Optional[Image.Image] = None
    error_message: Optional[str] = None
    width: int = 0
    height: int = 0
    original_format: str = ""
    size_mb: float = 0.0


def validate_image_bytes(
    raw_bytes: bytes,
    filename: str = "upload.jpg",
    max_mb: float = 20.0,
) -> ImageValidation:
    """Safely validate uploaded image bytes without exposing raw stack traces."""
    if not raw_bytes:
        return ImageValidation(ok=False, error_message="The uploaded file is empty. Please choose a valid image.")
    size_mb = len(raw_bytes) / (1024.0 * 1024.0)
    if size_mb > max_mb:
        return ImageValidation(
            ok=False,
            size_mb=round(size_mb, 2),
            error_message=f"File is {size_mb:.1f} MB, which exceeds the {max_mb:.0f} MB upload limit. Resize or compress it first.",
        )
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            fmt = (im.format or "").upper()
            transposed = ImageOps.exif_transpose(im).copy()
            if transposed.width < 16 or transposed.height < 16:
                return ImageValidation(
                    ok=False,
                    width=transposed.width,
                    height=transposed.height,
                    original_format=fmt,
                    size_mb=round(size_mb, 2),
                    error_message=f"Image is too small ({transposed.width}×{transposed.height} px). Upload at least 16×16 px.",
                )
            return ImageValidation(
                ok=True,
                image=transposed,
                width=transposed.width,
                height=transposed.height,
                original_format=fmt,
                size_mb=round(size_mb, 2),
            )
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return ImageValidation(
            ok=False,
            size_mb=round(size_mb, 2),
            error_message=(
                f"Could not read '{filename}' as a supported image ({type(exc).__name__}). "
                "Try a JPG, PNG, WebP, or TIFF file."
            ),
        )


def _normalize_label(label: str) -> str:
    return label.lower().replace("_", " ").replace("-", " ").strip()


def _labels_compatible(a: str, b: str, taxonomy: Optional[Taxonomy]) -> bool:
    na, nb = _normalize_label(a), _normalize_label(b)
    if not na or not nb:
        return True
    if na == nb or na in nb or nb in na:
        return True
    # Shared significant word (e.g. "pothole" in "pothole in an asphalt road", or "golden retriever" vs "retriever")
    stop = {"a", "an", "the", "in", "of", "on", "with", "or", "and", "plant", "leaf", "road", "possible", "identification"}
    wa = {w for w in na.split() if len(w) > 2 and w not in stop}
    wb = {w for w in nb.split() if len(w) > 2 and w not in stop}
    if wa & wb:
        return True
    if taxonomy is not None:
        # Check synonym or shared immediate parent/lineage overlap
        hits_a = [n for n in taxonomy.nodes.values() if _normalize_label(n.canonical_name) == na or na in [_normalize_label(s) for s in n.synonyms]]
        hits_b = [n for n in taxonomy.nodes.values() if _normalize_label(n.canonical_name) == nb or nb in [_normalize_label(s) for s in n.synonyms]]
        for ha in hits_a:
            la = {n.id for n in taxonomy.lineage(ha.id)}
            for hb in hits_b:
                lb = {n.id for n in taxonomy.lineage(hb.id)}
                if ha.id in lb or hb.id in la:
                    return True
                # Same specific parent (excluding generic root)
                if ha.parent and ha.parent == hb.parent and taxonomy.nodes.get(ha.parent) and taxonomy.nodes[ha.parent].parent is not None:
                    return True
    return False


def detect_model_disagreement(
    *,
    specialist_top1: Optional[Tuple[str, float]],
    open_world_top1: Optional[Tuple[str, float]],
    timm_top1: Optional[Tuple[str, float]] = None,
    taxonomy: Optional[Taxonomy] = None,
) -> Optional[str]:
    """Return a concise plain-language disagreement alert when engines meaningfully conflict."""
    notes: List[str] = []
    if specialist_top1 and open_world_top1:
        s_lbl, s_score = specialist_top1
        o_lbl, o_score = open_world_top1
        if not _labels_compatible(s_lbl, o_lbl, taxonomy):
            notes.append(
                f"Specialist model predicted '{s_lbl.replace('_', ' ')}' ({s_score*100:.0f}% classifier probability), "
                f"while open-world recognition favored '{o_lbl}' ({o_score*100:.0f}% relative score)."
            )
    if open_world_top1 and timm_top1 and not specialist_top1:
        o_lbl, o_score = open_world_top1
        t_lbl, t_score = timm_top1
        if t_score >= 0.45 and not _labels_compatible(o_lbl, t_lbl, taxonomy):
            notes.append(
                f"Open-world recognition favored '{o_lbl}' ({o_score*100:.0f}% relative) while the ImageNet-1K backbone "
                f"suggested '{t_lbl}' ({t_score*100:.0f}% softmax)."
            )
    if not notes:
        return None
    return " ".join(notes) + " Review alternatives carefully before trusting either label."


def score_type_explanation() -> Dict[str, str]:
    """Honest definitions keeping distinct mathematical score scales separate."""
    return {
        "classifier_probability": "Calibrated softmax probability from a domain-trained specialist head (only valid across that domain's trained classes).",
        "zero_shot_relative_score": "Softmax share across the currently scored open-world candidate list — changes when the label list changes.",
        "siglip_sigmoid": "Independent per-label SigLIP match score (0–100%); better indicator of whether an object is present at all.",
        "cosine_similarity": "Raw normalized embedding dot-product (-1 to +1) used for nearest-neighbor image retrieval.",
        "ood_distance": "1 − cosine similarity to the nearest training class centroid; higher values mean the photo looks unfamiliar.",
    }


def build_copyable_summary(result_dict: Dict[str, object]) -> str:
    """Plain-text summary safe to copy or paste into reports."""
    lines = [
        "FieldLens Visual Recognition Summary",
        f"Identification: {result_dict.get('primary_label', 'Unknown')}",
        f"Outcome: {result_dict.get('outcome_code', 'unknown')}",
        f"Lineage: {result_dict.get('lineage_text', '') or 'N/A'}",
        f"Engine: {result_dict.get('primary_source', '')}",
        f"Primary Score: {float(result_dict.get('primary_confidence') or 0.0)*100:.1f}%",
    ]
    if result_dict.get("siglip_max_sigmoid") is not None:
        lines.append(f"SigLIP Max Sigmoid: {float(result_dict['siglip_max_sigmoid'])*100:.1f}%")
    if result_dict.get("plain_explanation"):
        lines.append(f"Explanation: {result_dict['plain_explanation']}")
    if result_dict.get("disagreement_note"):
        lines.append(f"Model Disagreement: {result_dict['disagreement_note']}")
    if result_dict.get("trained_warning"):
        lines.append(f"Dataset Caveat: {result_dict['trained_warning']}")
    det = result_dict.get("detector_status")
    if det:
        lines.append(f"Object Detection: {det}")
    return "\n".join(lines)
