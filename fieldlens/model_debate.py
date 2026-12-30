"""Model Debate — independent multi-model comparison and disagreement analysis.

Strictly separates score scales (classifier_probability, zero_shot_relative_score,
siglip_sigmoid, imagenet_softmax), never invents model conversations, and only
reports models that actually produced real outputs for the image.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from fieldlens.orchestrator import _labels_compatible, _normalize_label
from fieldlens.taxonomy import Taxonomy


@dataclass
class DebateEntry:
    model_name: str
    role: str
    score_kind: str  # "classifier_probability" | "zero_shot_relative_score" | "siglip_sigmoid" | "imagenet_softmax"
    top1_label: str
    top1_score: float  # 0..1 on this model's own scale ONLY
    alternatives: List[Tuple[str, float]] = field(default_factory=list)
    note: str = ""
    extra_sigmoid: Optional[float] = None


@dataclass
class DebateReport:
    entries: List[DebateEntry]
    agreement_status: str  # "agree" | "partial" | "disagree" | "insufficient"
    headline: str
    summary: str
    ranking_differences: List[str] = field(default_factory=list)
    unavailable_notes: List[str] = field(default_factory=list)


def build_model_debate(
    result,
    *,
    taxonomy: Optional[Taxonomy] = None,
    extra_vlm_result: Optional[Tuple[str, List[Tuple[str, float]], Optional[float]]] = None,
) -> DebateReport:
    """Build a strictly factual comparison from real ClassificationResult outputs.

    Args:
        result: Active engine.ClassificationResult.
        taxonomy: Optional loaded Taxonomy for lineage/synonym compatibility checks.
        extra_vlm_result: Optional tuple (model_label, [(lbl, score), ...], siglip_max_sigmoid)
            from an additional user-triggered open-world model (e.g. SigLIP / SigLIP 2).
    """
    entries: List[DebateEntry] = []
    unavailable: List[str] = []

    if getattr(result, "trained_top5", None):
        dom = getattr(result, "trained_domain", None) or "domain"
        top = result.trained_top5
        entries.append(
            DebateEntry(
                model_name=f"Specialist ({dom.title()} probe)",
                role="Dataset-trained classifier (19 classes)",
                score_kind="classifier_probability",
                top1_label=top[0].label.replace("_", " "),
                top1_score=float(top[0].probability),
                alternatives=[(p.label.replace("_", " "), float(p.probability)) for p in top[1:4]],
                note="Calibrated softmax restricted to this domain's trained classes.",
            )
        )
    else:
        unavailable.append(
            "Specialist probe inactive (runs on ViT-B-32 when image routes inside the 4 trained domains; fusion heads need ConvNeXt-Base)."
        )

    if getattr(result, "clip_top5", None):
        clip_id = str(getattr(result, "clip_model_id", "OpenCLIP"))
        is_siglip = "siglip" in clip_id.lower()
        top = result.clip_top5
        entries.append(
            DebateEntry(
                model_name=("SigLIP 2" if "siglip2" in clip_id.lower() else ("SigLIP" if is_siglip else "OpenCLIP")),
                role=f"Open-world VLM ({clip_id})",
                score_kind="zero_shot_relative_score",
                top1_label=top[0].label,
                top1_score=float(top[0].probability),
                alternatives=[(p.label, float(p.probability)) for p in top[1:4]],
                note=(
                    "Relative softmax across active taxonomy candidates; SigLIP sigmoid shown separately."
                    if is_siglip
                    else "Relative softmax across active taxonomy candidates (not a calibrated probability)."
                ),
                extra_sigmoid=getattr(result, "siglip_max_sigmoid", None),
            )
        )

    if extra_vlm_result is not None:
        ext_name, ext_top, ext_sig = extra_vlm_result
        if ext_top:
            entries.append(
                DebateEntry(
                    model_name=ext_name,
                    role="Second-opinion open-world VLM",
                    score_kind="zero_shot_relative_score",
                    top1_label=ext_top[0][0],
                    top1_score=float(ext_top[0][1]),
                    alternatives=[(lbl, float(sc)) for lbl, sc in ext_top[1:4]],
                    note="Optional independent comparison on separate scale.",
                    extra_sigmoid=ext_sig,
                )
            )
    else:
        unavailable.append(
            "Additional VLM (e.g. SigLIP / SigLIP 2 / ViT-L-14) not run automatically to save RAM. Trigger it on demand below if cached or online."
        )

    if getattr(result, "timm_top5", None):
        top = result.timm_top5
        entries.append(
            DebateEntry(
                model_name="ImageNet-1K Backbone",
                role=str(getattr(result, "backbone_id", "timm")),
                score_kind="imagenet_softmax",
                top1_label=top[0].label,
                top1_score=float(top[0].probability),
                alternatives=[(p.label, float(p.probability)) for p in top[1:4]],
                note="ImageNet-1K vocabulary omits classes such as plain mango and crop diseases.",
            )
        )

    if len(entries) < 2:
        return DebateReport(
            entries=entries,
            agreement_status="insufficient",
            headline="Single-model readout",
            summary="Only one model produced output for this image; cross-model agreement cannot be assessed.",
            unavailable_notes=unavailable,
        )

    # Pairwise compatibility check (exact vs taxonomy lineage vs conflict)
    exact_pairs = 0
    compat_pairs = 0
    total_pairs = 0
    conflicts: List[str] = []
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            a, b = entries[i], entries[j]
            total_pairs += 1
            na, nb = _normalize_label(a.top1_label), _normalize_label(b.top1_label)
            if na == nb:
                exact_pairs += 1
                compat_pairs += 1
            elif _labels_compatible(a.top1_label, b.top1_label, taxonomy):
                compat_pairs += 1
            else:
                conflicts.append(
                    f"{a.model_name} ranked '{a.top1_label}' #1 while {b.model_name} ranked '{b.top1_label}' #1."
                )

    # Candidate ranking differences (where model A's #1 sits inside model B's top-4)
    ranking_diffs: List[str] = []
    for a in entries:
        for b in entries:
            if a is b:
                continue
            b_list = [b.top1_label] + [lbl for lbl, _ in b.alternatives]
            b_norm = [_normalize_label(x) for x in b_list]
            a_norm = _normalize_label(a.top1_label)
            if a_norm in b_norm:
                rank_b = b_norm.index(a_norm) + 1
                if rank_b > 1:
                    ranking_diffs.append(f"'{a.top1_label}' is #1 in {a.model_name}, but #{rank_b} in {b.model_name}.")

    if exact_pairs == total_pairs:
        status = "agree"
        headline = "Strong cross-model agreement"
        summary = f"All {len(entries)} available models placed '{entries[0].top1_label}' at #1 on their own scales."
    elif compat_pairs == total_pairs:
        status = "partial"
        headline = "Broad agreement, different specificity"
        summary = (
            "Available models agree on the broad visual category or compatible taxonomy lineage, "
            "but differ on exact label wording or granularity."
        )
    elif compat_pairs > 0:
        status = "partial"
        headline = "Partial agreement with conflicts"
        summary = (
            "Available models show partial agreement on some pairings but conflict on the specific identification. "
            "Further inspection (region crop or second-opinion VLM) is recommended."
        )
    else:
        status = "disagree"
        headline = "Models disagree"
        summary = (
            "Available models produced conflicting top predictions on separate scales. "
            "Do not treat any single score as confirmed identity."
        )

    return DebateReport(
        entries=entries,
        agreement_status=status,
        headline=headline,
        summary=summary,
        ranking_differences=ranking_diffs[:6],
        unavailable_notes=unavailable,
    )


def score_kind_caption(score_kind: str) -> str:
    labels: Dict[str, str] = {
        "classifier_probability": "Calibrated probability",
        "zero_shot_relative_score": "Relative zero-shot score",
        "siglip_sigmoid": "SigLIP sigmoid match",
        "imagenet_softmax": "ImageNet-1K softmax",
    }
    return labels.get(score_kind, score_kind)
