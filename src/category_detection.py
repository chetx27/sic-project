"""
Zero-shot Hugging Face domain router with out-of-distribution (OOD) rejection.

Uses pretrained vision-language models from Hugging Face Hub:
  - Default: `google/siglip-base-patch16-224`
  - Alternative: `openai/clip-vit-base-patch32`

Why zero-shot routing?
- No extra domain-router model training required.
- Rejects unsupported images cleanly (e.g., laptops, selfies, receipts) via
  confidence + margin thresholds.
- New domains can be added dynamically with `register_domain()` without retraining.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

from src.preprocessing import convert_to_rgb

DEFAULT_MODELS: Dict[str, str] = {
    "siglip": "google/siglip-base-patch16-224",
    "clip": "openai/clip-vit-base-patch32",
}

DEFAULT_DOMAIN_PROMPTS: Dict[str, List[str]] = {
    "animals": [
        "a photo of an animal",
        "wildlife photography of a mammal, bird, spider, or butterfly",
        "a close-up of a dog, cat, cow, horse, sheep, chicken, squirrel, or elephant",
    ],
    "crops": [
        "a close-up photo of a plant leaf showing crop health or disease",
        "agricultural crop leaf with spots, blight, or healthy green foliage",
        "a botanical photo of a single plant leaf",
    ],
    "fruits": [
        "a photo of fresh fruit such as apple, banana, mango, or orange",
        "ripe whole fruit on a clean or natural background",
        "close-up of edible orchard fruit",
    ],
    "roads": [
        "a photo of a road surface with asphalt cracks or potholes",
        "street pavement condition showing normal road, crack, or pothole",
        "damaged highway asphalt road surface",
    ],
}

# Distractor / negative prompts improve OOD rejection accuracy
DEFAULT_OOD_PROMPTS: List[str] = [
    "a screenshot of software, text document, or webpage",
    "a human selfie, portrait, or indoor furniture",
    "a vehicle interior, electronic gadget, or abstract graphic",
]


@dataclass
class DetectionResult:
    """Structured routing decision returned by CategoryDetector."""

    category: str
    confidence: float
    scores: Dict[str, float]
    is_supported: bool
    rejection_reason: Optional[str] = None
    matched_prompt: Optional[str] = None
    backend: str = "siglip"
    model_id: str = DEFAULT_MODELS["siglip"]
    latency_ms: float = 0.0
    metadata: Dict[str, object] = field(default_factory=dict)


def decide_routing(
    domain_scores: Dict[str, float],
    ood_score: float = 0.0,
    min_confidence: float = 0.35,
    min_margin: float = 0.08,
) -> Tuple[str, float, bool, Optional[str]]:
    """
    Pure-Python routing gate with confidence, margin, and OOD checks.

    Returns:
        (best_category, best_score, is_supported, rejection_reason)
    """
    if not domain_scores:
        return "unsupported", 0.0, False, "No domain prompts are registered."

    ranked = sorted(domain_scores.items(), key=lambda kv: kv[1], reverse=True)
    best_cat, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = best_score - second_score

    if ood_score > best_score:
        return (
            "unsupported",
            round(float(best_score), 4),
            False,
            f"Image resembles an unsupported category (OOD score {ood_score:.2f} > {best_cat} score {best_score:.2f}).",
        )
    if best_score < min_confidence:
        return (
            "unsupported",
            round(float(best_score), 4),
            False,
            f"Top domain '{best_cat}' confidence ({best_score:.2f}) is below threshold ({min_confidence:.2f}).",
        )
    if len(ranked) > 1 and margin < min_margin:
        second_cat = ranked[1][0]
        return (
            best_cat,
            round(float(best_score), 4),
            False,
            f"Ambiguous between '{best_cat}' ({best_score:.2f}) and '{second_cat}' ({second_score:.2f}).",
        )

    return best_cat, round(float(best_score), 4), True, None


class CategoryDetector:
    """Lazy-loading Hugging Face zero-shot router for multi-domain images."""

    def __init__(
        self,
        backend: str = "siglip",
        model_id: Optional[str] = None,
        domain_prompts: Optional[Dict[str, List[str]]] = None,
        ood_prompts: Optional[List[str]] = None,
        min_confidence: float = 0.35,
        min_margin: float = 0.08,
        device: Optional[str] = None,
    ) -> None:
        if backend not in DEFAULT_MODELS:
            raise ValueError(f"Unsupported backend '{backend}'. Choose from: {', '.join(DEFAULT_MODELS)}")
        self.backend = backend
        self.model_id = model_id or DEFAULT_MODELS[backend]
        self.domain_prompts: Dict[str, List[str]] = {
            k: list(v) for k, v in (domain_prompts or DEFAULT_DOMAIN_PROMPTS).items()
        }
        self.ood_prompts: List[str] = list(ood_prompts if ood_prompts is not None else DEFAULT_OOD_PROMPTS)
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        self.device = device
        self._pipeline = None

    def register_domain(self, domain_name: str, prompts: List[str]) -> None:
        """Dynamically add a new routable domain without retraining."""
        if not domain_name.strip() or not prompts:
            raise ValueError("domain_name and prompts must be non-empty.")
        self.domain_prompts[domain_name.strip().lower()] = list(prompts)

    def _ensure_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        try:
            from transformers import pipeline  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Hugging Face `transformers` (and `torch`) are required for zero-shot routing. "
                "Install in Colab/venv with: pip install transformers torch"
            ) from exc

        kwargs = {"model": self.model_id}
        if self.device is not None:
            kwargs["device"] = self.device
        self._pipeline = pipeline("zero-shot-image-classification", **kwargs)
        return self._pipeline

    def detect(self, image_input: Image.Image | Path | str) -> DetectionResult:
        """Classify an image into a supported domain or reject as unsupported."""
        start = time.perf_counter()
        if isinstance(image_input, (str, Path)):
            with Image.open(image_input) as raw:
                img = convert_to_rgb(raw)
        else:
            img = convert_to_rgb(image_input)

        all_labels: List[str] = []
        prompt_to_domain: Dict[str, str] = {}
        for domain, prompts in self.domain_prompts.items():
            for p in prompts:
                all_labels.append(p)
                prompt_to_domain[p] = domain
        for p in self.ood_prompts:
            all_labels.append(p)
            prompt_to_domain[p] = "__ood__"

        clf = self._ensure_pipeline()
        raw_results = clf(img, candidate_labels=all_labels)

        domain_max: Dict[str, float] = {d: 0.0 for d in self.domain_prompts}
        best_prompt_per_domain: Dict[str, str] = {}
        ood_max = 0.0

        for item in raw_results:
            label = item["label"]
            score = float(item["score"])
            owner = prompt_to_domain.get(label, "__ood__")
            if owner == "__ood__":
                ood_max = max(ood_max, score)
            elif score >= domain_max[owner]:
                domain_max[owner] = score
                best_prompt_per_domain[owner] = label

        # Normalize domain scores for clean display
        rounded_scores = {k: round(v, 4) for k, v in sorted(domain_max.items(), key=lambda kv: kv[1], reverse=True)}
        best_cat, best_conf, is_supported, reason = decide_routing(
            domain_scores=domain_max,
            ood_score=ood_max,
            min_confidence=self.min_confidence,
            min_margin=self.min_margin,
        )

        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        return DetectionResult(
            category=best_cat,
            confidence=best_conf,
            scores=rounded_scores,
            is_supported=is_supported,
            rejection_reason=reason,
            matched_prompt=best_prompt_per_domain.get(best_cat),
            backend=self.backend,
            model_id=self.model_id,
            latency_ms=latency_ms,
            metadata={"ood_score": round(ood_max, 4)},
        )
