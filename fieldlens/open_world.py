"""Hierarchical open-world vision-language recognition engine for FieldLens.

Encodes coarse taxonomy branches and fine-grained leaf candidates with
OpenCLIP / SigLIP / SigLIP 2, caches text embeddings across images, keeps
CLIP relative softmax and SigLIP sigmoid scores strictly separate, and emits
honest 5-state outcomes: confident, likely, alternatives, general_only, or
unsupported.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from fieldlens.taxonomy import Taxonomy, TaxonNode

VALID_OUTCOMES = ("confident", "likely", "alternatives", "general_only", "unsupported")

OPEN_WORLD_TEMPLATES: Tuple[str, ...] = (
    "a crisp photo of {}",
    "a clear photograph showing {}",
    "a close-up image of {}",
    "a real-world photo of {}",
)

# In-memory text-embedding cache keyed by (model_id, taxonomy_hash, device, mode_tag, custom_tuple)
_TEXT_CACHE: Dict[Tuple[str, str, str, str, Tuple[str, ...]], Tuple[List[str], List[Optional[str]], np.ndarray]] = {}


@dataclass
class OpenWorldCandidate:
    id: str
    canonical_name: str
    domain: str
    lineage_text: str
    support_status: str
    relative_score: float  # Softmax across active candidate set (0..1)
    cosine_similarity: float  # Raw cosine similarity img·txt (-1..1)
    siglip_sigmoid: Optional[float] = None  # Independent SigLIP sigmoid (0..1), if model supports it
    scientific_name: Optional[str] = None
    description: str = ""
    is_custom: bool = False


@dataclass
class TaskAssessment:
    task_name: str
    label: str
    status: str  # "TRAINED", "ZERO-SHOT", "EXPERIMENTAL", "NOT_YET_SUPPORTED"
    score: Optional[float]
    score_kind: str  # "classifier_probability", "zero_shot_relative_score", "siglip_sigmoid", "none"
    note: str = ""


@dataclass
class OpenWorldResult:
    outcome_code: str  # confident | likely | alternatives | general_only | unsupported
    display_label: str
    headline: str
    lineage_text: str
    plain_explanation: str
    broad_branch: Optional[OpenWorldCandidate]
    candidates: List[OpenWorldCandidate] = field(default_factory=list)
    alternatives: List[OpenWorldCandidate] = field(default_factory=list)
    branch_top3: List[OpenWorldCandidate] = field(default_factory=list)
    entropy_norm: float = 0.0
    siglip_max_sigmoid: Optional[float] = None
    used_taxonomy_stage: bool = True
    task_breakdown: List[TaskAssessment] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _article(phrase: str) -> str:
    clean = phrase.strip()
    if not clean:
        return "an object"
    if " " in clean:
        return clean
    return f"an {clean}" if clean[0].lower() in "aeiou" else f"a {clean}"


def build_node_prompts(node: TaxonNode) -> List[str]:
    """Construct concise, disambiguating prompt phrases from a taxonomy node."""
    phrases: List[str] = [_article(node.canonical_name.lower())]
    for syn in node.synonyms[:2]:
        s_clean = syn.strip().lower()
        if s_clean and s_clean != node.canonical_name.lower():
            phrases.append(_article(s_clean))
    prompts: List[str] = []
    for p in phrases[:2]:
        prompts.append(OPEN_WORLD_TEMPLATES[0].format(p))
        prompts.append(OPEN_WORLD_TEMPLATES[1].format(p))
    if node.description:
        short_desc = node.description.strip().rstrip(".")
        if len(short_desc) <= 95:
            prompts.append(f"a photograph of {node.canonical_name.lower()}, {short_desc.lower()}")
    return prompts[:4]


def _taxonomy_hash(nodes: Sequence[TaxonNode]) -> str:
    h = hashlib.sha1()
    for n in sorted(nodes, key=lambda x: x.id):
        h.update(f"{n.id}|{n.canonical_name}|{','.join(n.synonyms[:2])}|{n.description[:95]}".encode("utf-8"))
    return h.hexdigest()[:12]


def _encode_prompt_matrix(
    clip_model,
    clip_tokenizer,
    nodes: Sequence[TaxonNode],
    custom_labels: Sequence[str],
    device: str,
    model_id: str,
    mode_tag: str,
    batch_size: int = 128,
) -> Tuple[List[str], List[Optional[str]], np.ndarray]:
    """Encode and L2-normalize text prototypes with in-memory caching."""
    import torch

    custom_tuple = tuple(c.strip() for c in custom_labels if c.strip())
    key = (model_id, _taxonomy_hash(nodes), device, mode_tag, custom_tuple)
    cached = _TEXT_CACHE.get(key)
    if cached is not None:
        return cached

    labels: List[str] = []
    node_ids: List[Optional[str]] = []
    prompt_groups: List[Tuple[int, str]] = []

    idx = 0
    for c in custom_tuple:
        labels.append(c)
        node_ids.append(None)
        phrase = _article(c)
        for tpl in OPEN_WORLD_TEMPLATES[:3]:
            prompt_groups.append((idx, tpl.format(phrase)))
        idx += 1

    for n in nodes:
        labels.append(n.canonical_name)
        node_ids.append(n.id)
        for pr in build_node_prompts(n):
            prompt_groups.append((idx, pr))
        idx += 1

    if not labels:
        empty = np.zeros((0, 1), dtype=np.float32)
        return [], [], empty

    all_prompts = [p for _, p in prompt_groups]
    encoded_chunks: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(all_prompts), batch_size):
            batch_prompts = all_prompts[start : start + batch_size]
            tokens = clip_tokenizer(batch_prompts).to(device)
            feats = clip_model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            encoded_chunks.append(feats.cpu().numpy().astype(np.float32))
    all_vecs = np.concatenate(encoded_chunks, axis=0)
    dim = all_vecs.shape[1]

    prototypes = np.zeros((len(labels), dim), dtype=np.float32)
    counts = np.zeros((len(labels),), dtype=np.float32)
    for (g_idx, _), vec in zip(prompt_groups, all_vecs):
        prototypes[g_idx] += vec
        counts[g_idx] += 1.0
    counts = np.maximum(counts, 1.0)[:, None]
    prototypes = prototypes / counts
    norms = np.linalg.norm(prototypes, axis=1, keepdims=True)
    prototypes = prototypes / np.maximum(norms, 1e-8)

    # Keep cache bounded
    if len(_TEXT_CACHE) > 24:
        _TEXT_CACHE.clear()
    _TEXT_CACHE[key] = (labels, node_ids, prototypes)
    return labels, node_ids, prototypes


def _softmax(x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return x
    shifted = x - float(np.max(x))
    exps = np.exp(shifted)
    return exps / np.maximum(float(np.sum(exps)), 1e-12)


def _norm_entropy(probs: np.ndarray) -> float:
    k = len(probs)
    if k <= 1:
        return 0.0
    ent = -float(np.sum(np.where(probs > 0, probs * np.log(np.maximum(probs, 1e-12)), 0.0)))
    return float(min(1.0, max(0.0, ent / float(np.log(k)))))


def _score_matrix(
    img_vec: np.ndarray,
    prototypes: np.ndarray,
    logit_scale: float,
    logit_bias: Optional[float],
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Return (relative_softmax, raw_cosine, optional_siglip_sigmoid)."""
    if len(prototypes) == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return empty, empty, None
    cos = prototypes @ img_vec.astype(np.float32)
    scaled = min(float(logit_scale), 100.0) * cos
    sigmoids: Optional[np.ndarray] = None
    if logit_bias is not None:
        scaled = scaled + float(logit_bias)
        sigmoids = 1.0 / (1.0 + np.exp(-np.clip(scaled, -40.0, 40.0)))
    rel = _softmax(scaled)
    return rel, cos, sigmoids


def decide_open_world_outcome(
    candidates: Sequence[OpenWorldCandidate],
    branch_top3: Sequence[OpenWorldCandidate],
    entropy_norm: float,
    siglip_max_sigmoid: Optional[float] = None,
) -> Tuple[str, str, str, str, str]:
    """Classify an open-world ranking into one of 5 strictly honest outcomes.

    Returns (outcome_code, display_label, headline, lineage_text, plain_explanation).
    """
    if not candidates:
        return (
            "unsupported",
            "No candidate available",
            "Insufficient visual evidence",
            "Unclassified",
            "No recognition candidates could be scored for this image. Check model availability or provide custom labels.",
        )

    top1 = candidates[0]
    top2 = candidates[1] if len(candidates) > 1 else None
    gap = float(top1.relative_score - (top2.relative_score if top2 else 0.0))
    sig1 = top1.siglip_sigmoid
    sig_gap = float((sig1 - top2.siglip_sigmoid) if (sig1 is not None and top2 and top2.siglip_sigmoid is not None) else gap)
    best_branch = branch_top3[0] if branch_top3 else None

    # Very weak SigLIP activation, low raw CLIP cosine similarity, or near-uniform distribution
    low_siglip = siglip_max_sigmoid is not None and siglip_max_sigmoid < 0.08
    low_clip_cos = siglip_max_sigmoid is None and top1.cosine_similarity < 0.20
    if low_siglip or low_clip_cos or (top1.relative_score < 0.14 and entropy_norm >= 0.88 and (not best_branch or best_branch.relative_score < 0.30)):
        branch_hint = f" Closest broad group was {best_branch.canonical_name} ({best_branch.relative_score*100:.0f}%)." if best_branch else ""
        return (
            "unsupported",
            "Unrecognized / low evidence",
            "Insufficient visual evidence for a reliable match",
            best_branch.lineage_text if best_branch else "Unclassified",
            "None of the active taxonomy labels produced a strong visual match."
            f"{branch_hint} Try uploading a clearer crop, adding custom labels, or switching to SigLIP 2.",
        )

    # Outcome A: Strong clear identification
    strong_clip = top1.relative_score >= 0.65 and gap >= 0.18
    strong_siglip = sig1 is not None and sig1 >= 0.45 and sig_gap >= 0.12
    if strong_clip or strong_siglip:
        support_phrase = (
            "Matched via a calibrated dataset-trained specialist class."
            if top1.support_status == "TRAINED"
            else "Matched via open-vocabulary vision-language comparison (zero-shot, not dataset-trained)."
        )
        return (
            "confident",
            top1.canonical_name,
            top1.canonical_name,
            top1.lineage_text,
            f"Clear visual match for {top1.canonical_name}. {support_phrase}",
        )

    # Outcome B: Likely / possible identification
    likely_clip = top1.relative_score >= 0.40 and gap >= 0.08
    likely_siglip = sig1 is not None and sig1 >= 0.22
    if likely_clip or likely_siglip:
        alt_note = (
            f" Next closest: {top2.canonical_name} ({top2.relative_score*100:.0f}%)."
            if top2
            else ""
        )
        return (
            "likely",
            f"Possible identification: {top1.canonical_name}",
            f"Possible identification: {top1.canonical_name}",
            top1.lineage_text,
            f"Moderate visual evidence points toward {top1.canonical_name}, though it is not certain.{alt_note} "
            "Verify against the alternatives or switch to a larger model (SigLIP 2 / ViT-L-14).",
        )

    # Outcome D: Broad category recognizable, exact fine class unclear
    if best_branch and best_branch.relative_score >= 0.35 and (top2 is None or top1.relative_score < 0.32):
        return (
            "general_only",
            best_branch.canonical_name,
            f"General category: {best_branch.canonical_name}",
            best_branch.lineage_text,
            f"The broad category appears to be {best_branch.canonical_name}, but the exact species or item could not be confirmed confidently. "
            f"Closest fine-grained candidate was {top1.canonical_name} ({top1.relative_score*100:.0f}% relative).",
        )

    # Outcome C: Several plausible alternatives
    if top2 is not None and top1.relative_score >= 0.16:
        top_names = ", ".join(c.canonical_name for c in candidates[:3])
        return (
            "alternatives",
            f"Possible: {top1.canonical_name} or {top2.canonical_name}",
            "Several plausible candidates",
            best_branch.lineage_text if best_branch else top1.lineage_text,
            f"Visual evidence is split among similar candidates ({top_names}). "
            "Do not treat the top entry as a confirmed identity.",
        )

    return (
        "unsupported",
        "Unrecognized / low evidence",
        "Insufficient visual evidence for a reliable match",
        best_branch.lineage_text if best_branch else "Unclassified",
        "Scores are spread thinly across candidates. Provide a closer photo, pick a domain filter, or enter custom labels.",
    )


def _node_to_candidate(
    idx: int,
    labels: Sequence[str],
    node_ids: Sequence[Optional[str]],
    rel: np.ndarray,
    cos: np.ndarray,
    sigmoids: Optional[np.ndarray],
    taxonomy: Taxonomy,
) -> OpenWorldCandidate:
    nid = node_ids[idx]
    node = taxonomy.get(nid) if nid else None
    if node is None:
        lbl = labels[idx]
        return OpenWorldCandidate(
            id=f"custom:{lbl.lower().replace(' ', '_')}",
            canonical_name=lbl,
            domain="custom",
            lineage_text=f"Custom label → {lbl}",
            support_status="ZERO-SHOT",
            relative_score=round(float(rel[idx]), 4),
            cosine_similarity=round(float(cos[idx]), 4),
            siglip_sigmoid=round(float(sigmoids[idx]), 4) if sigmoids is not None else None,
            is_custom=True,
        )
    return OpenWorldCandidate(
        id=node.id,
        canonical_name=node.canonical_name,
        domain=node.domain,
        lineage_text=taxonomy.lineage_text(node.id),
        support_status=node.support_status,
        relative_score=round(float(rel[idx]), 4),
        cosine_similarity=round(float(cos[idx]), 4),
        siglip_sigmoid=round(float(sigmoids[idx]), 4) if sigmoids is not None else None,
        scientific_name=node.scientific_name,
        description=node.description,
    )


def build_crop_task_breakdown(
    img_vec: np.ndarray,
    clip_model,
    clip_tokenizer,
    taxonomy: Taxonomy,
    device: str,
    model_id: str,
    logit_scale: float,
    logit_bias: Optional[float],
    specialist_top1: Optional[Tuple[str, float]] = None,
) -> List[TaskAssessment]:
    """Separate Crops analysis into species, health, experimental symptom, and caution."""
    tasks: List[TaskAssessment] = []
    # Task A: Host plant species guess (zero-shot)
    species_nodes = [
        n for n in taxonomy.nodes.values()
        if n.domain == "plants" and n.parent in {"crops_plants", "trees", "flowers", "indoor_medicinal"}
    ]
    if not species_nodes:
        species_nodes = [n for n in taxonomy.nodes.values() if n.domain == "plants" and n.parent is not None][:24]
    if species_nodes:
        sp_labels, sp_ids, sp_proto = _encode_prompt_matrix(
            clip_model, clip_tokenizer, species_nodes, (), device, model_id, "crop_species"
        )
        rel, cos, sig = _score_matrix(img_vec, sp_proto, logit_scale, logit_bias)
        best = int(np.argmax(rel))
        cand = _node_to_candidate(best, sp_labels, sp_ids, rel, cos, sig, taxonomy)
        tasks.append(
            TaskAssessment(
                task_name="Host plant species (preliminary)",
                label=cand.canonical_name,
                status="ZERO-SHOT",
                score=cand.siglip_sigmoid if cand.siglip_sigmoid is not None else cand.relative_score,
                score_kind="siglip_sigmoid" if cand.siglip_sigmoid is not None else "zero_shot_relative_score",
                note="Estimated via open-vocabulary matching; not trained per-species on our dataset.",
            )
        )

    # Task B: Health assessment (specialist if available)
    if specialist_top1:
        tasks.append(
            TaskAssessment(
                task_name="Leaf health status",
                label=specialist_top1[0],
                status="TRAINED",
                score=round(float(specialist_top1[1]), 4),
                score_kind="classifier_probability",
                note="Calibrated Crops probe (PlantVillage lab-background leaves; 72.1% held-out accuracy).",
            )
        )
    else:
        health_nodes = [n for n in taxonomy.nodes.values() if n.id in {"healthy_crop", "diseased_crop"}]
        if health_nodes:
            hl, hi, hp = _encode_prompt_matrix(
                clip_model, clip_tokenizer, health_nodes, (), device, model_id, "crop_health"
            )
            rel, cos, sig = _score_matrix(img_vec, hp, logit_scale, logit_bias)
            best = int(np.argmax(rel))
            tasks.append(
                TaskAssessment(
                    task_name="Leaf health status",
                    label=hl[best],
                    status="ZERO-SHOT",
                    score=round(float(sig[best] if sig is not None else rel[best]), 4),
                    score_kind="siglip_sigmoid" if sig is not None else "zero_shot_relative_score",
                    note="Zero-shot estimate; discoloration does not always indicate infection.",
                )
            )

    # Task C: Experimental visual symptom / disease candidate
    disease_nodes = [n for n in taxonomy.nodes.values() if n.domain == "crops" and n.support_status == "EXPERIMENTAL"]
    if disease_nodes:
        dl, di, dp = _encode_prompt_matrix(
            clip_model, clip_tokenizer, disease_nodes, (), device, model_id, "crop_diseases"
        )
        rel, cos, sig = _score_matrix(img_vec, dp, logit_scale, logit_bias)
        best = int(np.argmax(rel))
        cand = _node_to_candidate(best, dl, di, rel, cos, sig, taxonomy)
        tasks.append(
            TaskAssessment(
                task_name="Visual symptom pattern",
                label=f"Possible: {cand.canonical_name}",
                status="EXPERIMENTAL",
                score=cand.siglip_sigmoid if cand.siglip_sigmoid is not None else cand.relative_score,
                score_kind="siglip_sigmoid" if cand.siglip_sigmoid is not None else "zero_shot_relative_score",
                note="Experimental visual pattern match only — verify host species and never treat as confirmed pathology.",
            )
        )

    # Task D: Mandatory agricultural caution
    tasks.append(
        TaskAssessment(
            task_name="Diagnostic caveat",
            label="Preliminary screening only",
            status="NOT_YET_SUPPORTED",
            score=None,
            score_kind="none",
            note="Image-based predictions are not a substitute for an agronomist or lab test.",
        )
    )
    return tasks


def build_road_task_breakdown(
    img_vec: np.ndarray,
    clip_model,
    clip_tokenizer,
    taxonomy: Taxonomy,
    device: str,
    model_id: str,
    logit_scale: float,
    logit_bias: Optional[float],
    specialist_top1: Optional[Tuple[str, float]] = None,
    detector_available: bool = False,
) -> List[TaskAssessment]:
    """Separate Roads inspection into surface/damage, extended defects, localization, and severity."""
    tasks: List[TaskAssessment] = []
    if specialist_top1:
        tasks.append(
            TaskAssessment(
                task_name="Road surface & core damage",
                label=specialist_top1[0].replace("_", " "),
                status="TRAINED",
                score=round(float(specialist_top1[1]), 4),
                score_kind="classifier_probability",
                note="Calibrated Roads probe (68.2% held-out; drops steeply across unseen countries).",
            )
        )
    defect_nodes = [
        n for n in taxonomy.nodes.values()
        if n.domain == "roads" and n.support_status in {"ZERO-SHOT", "EXPERIMENTAL"} and n.parent is not None
    ]
    if defect_nodes:
        dl, di, dp = _encode_prompt_matrix(
            clip_model, clip_tokenizer, defect_nodes, (), device, model_id, "road_defects"
        )
        rel, cos, sig = _score_matrix(img_vec, dp, logit_scale, logit_bias)
        best = int(np.argmax(rel))
        cand = _node_to_candidate(best, dl, di, rel, cos, sig, taxonomy)
        tasks.append(
            TaskAssessment(
                task_name="Specific defect type",
                label=cand.canonical_name,
                status=cand.support_status,
                score=cand.siglip_sigmoid if cand.siglip_sigmoid is not None else cand.relative_score,
                score_kind="siglip_sigmoid" if cand.siglip_sigmoid is not None else "zero_shot_relative_score",
                note="Open-vocabulary road defect comparison; verify visually.",
            )
        )
    tasks.append(
        TaskAssessment(
            task_name="Damage localization",
            label="Bounding boxes active" if detector_available else "Whole-image only",
            status="EXPERIMENTAL" if detector_available else "NOT_YET_SUPPORTED",
            score=None,
            score_kind="none",
            note=(
                "Detector weights available."
                if detector_available
                else "No local object detector weights installed; Grad-CAM shows activation only, not exact defect polygons."
            ),
        )
    )
    tasks.append(
        TaskAssessment(
            task_name="Severity estimation",
            label="Not supported",
            status="NOT_YET_SUPPORTED",
            score=None,
            score_kind="none",
            note="The current dataset lacks calibrated severity annotations (depth, width, or repair grade).",
        )
    )
    return tasks


def run_hierarchical_open_world(
    img_vec: np.ndarray,
    clip_model,
    clip_tokenizer,
    taxonomy: Taxonomy,
    *,
    device: str = "cpu",
    model_id: str = "ViT-B-32",
    domain_hint: Optional[str] = None,
    custom_labels: Sequence[str] = (),
    top_k: int = 6,
) -> OpenWorldResult:
    """Two-stage hierarchical open-world recognition over the full YAML taxonomy."""
    import torch

    with torch.no_grad():
        logit_scale = float(clip_model.logit_scale.exp().clamp(max=100.0).item())
        lb = getattr(clip_model, "logit_bias", None)
        logit_bias: Optional[float] = float(lb.item()) if lb is not None else None

    # Stage 1: Coarse branch routing across all 6 domains
    branch_nodes = taxonomy.branch_roots()
    if domain_hint and domain_hint != "all":
        filtered_branches = [b for b in branch_nodes if b.domain == domain_hint]
        if filtered_branches:
            branch_nodes = filtered_branches

    b_labels, b_ids, b_proto = _encode_prompt_matrix(
        clip_model, clip_tokenizer, branch_nodes, (), device, model_id, f"branches:{domain_hint or 'all'}"
    )
    b_rel, b_cos, b_sig = _score_matrix(img_vec, b_proto, logit_scale, logit_bias)
    b_order = np.argsort(b_rel)[::-1][:3] if len(b_rel) else []
    branch_top3 = [
        _node_to_candidate(int(i), b_labels, b_ids, b_rel, b_cos, b_sig, taxonomy)
        for i in b_order
    ]

    # Stage 2: Fine-grained candidates (top domains + custom labels, or scoped domain hint)
    if domain_hint and domain_hint != "all":
        cand_nodes = taxonomy.zero_shot_candidates(domain=domain_hint)
        stage_tag = f"fine:{domain_hint}"
    else:
        # Score candidates across top 2 predicted domains + keep compact general coverage
        top_domains = list(dict.fromkeys(b.domain for b in branch_top3[:2]))
        cand_nodes = []
        for d in top_domains:
            cand_nodes.extend(taxonomy.zero_shot_candidates(domain=d))
        if not cand_nodes:
            cand_nodes = taxonomy.zero_shot_candidates()
        stage_tag = "fine:" + ",".join(sorted(top_domains))

    # Avoid scoring pure container nodes when children exist
    has_child = {n.parent for n in cand_nodes if n.parent}
    leaf_nodes = [n for n in cand_nodes if n.id not in has_child] or cand_nodes

    f_labels, f_ids, f_proto = _encode_prompt_matrix(
        clip_model, clip_tokenizer, leaf_nodes, custom_labels, device, model_id, stage_tag
    )
    f_rel, f_cos, f_sig = _score_matrix(img_vec, f_proto, logit_scale, logit_bias)
    f_order = np.argsort(f_rel)[::-1][: max(top_k, 5)] if len(f_rel) else []
    candidates = [
        _node_to_candidate(int(i), f_labels, f_ids, f_rel, f_cos, f_sig, taxonomy)
        for i in f_order
    ]
    ent = _norm_entropy(f_rel)
    sig_max = float(np.max(f_sig)) if (f_sig is not None and len(f_sig)) else None

    outcome_code, display_lbl, headline, lineage, explanation = decide_open_world_outcome(
        candidates, branch_top3, ent, siglip_max_sigmoid=sig_max
    )
    return OpenWorldResult(
        outcome_code=outcome_code,
        display_label=display_lbl,
        headline=headline,
        lineage_text=lineage,
        plain_explanation=explanation,
        broad_branch=branch_top3[0] if branch_top3 else None,
        candidates=candidates,
        alternatives=candidates[1:5],
        branch_top3=branch_top3,
        entropy_norm=round(ent, 4),
        siglip_max_sigmoid=round(sig_max, 4) if sig_max is not None else None,
        used_taxonomy_stage=True,
    )
