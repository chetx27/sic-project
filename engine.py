"""Pure-Python inference engine: PyTorch timm backbone + OpenCLIP zero-shot + Grad-CAM.

Handles EXIF rotation, RGBA/CMYK/grayscale -> RGB conversion, aspect-preserving
bicubic resize + center crop, ImageNet normalization, entropy/uncertainty calculation,
and real Grad-CAM overlays with exact per-stage latency timings.
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

from fieldlens.detection import detect_objects, probe_detector_availability
from fieldlens.open_world import (
    build_crop_task_breakdown,
    build_road_task_breakdown,
    run_hierarchical_open_world,
)
from fieldlens.orchestrator import (
    build_copyable_summary,
    detect_model_disagreement,
    score_type_explanation,
)
from fieldlens.taxonomy import Taxonomy, load_taxonomy

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATASET_DIR = PROJECT_ROOT / "dataset" / "raw"

DEFAULT_OPENCLIP_MODEL = "ViT-B-32"
DEFAULT_OPENCLIP_PRETRAINED = "laion2b_s34b_b79k"

OPENCLIP_CHOICES: Dict[str, Tuple[str, str]] = {
    "ViT-B-32 · Fast + Trained 19-class probes": ("ViT-B-32", "laion2b_s34b_b79k"),
    "SigLIP 2 Base · Sharp open-world (HF)": ("ViT-B-16-SigLIP2", "webli"),
    "SigLIP Base · Balanced open-world (HF)": ("ViT-B-16-SigLIP", "webli"),
    "ViT-L-14 · High accuracy (DataComp-XL)": ("ViT-L-14", "datacomp_xl_s13b_b90k"),
    "SigLIP SO400M-384 · Highest accuracy (heavy)": ("ViT-SO400M-14-SigLIP-384", "webli"),
}

MODELS_DIR = PROJECT_ROOT / "models" / "classifiers"
RETRIEVAL_INDEX_PATH = PROJECT_ROOT / "models" / "retrieval_index.npz"
RETRIEVAL_META_PATH = PROJECT_ROOT / "models" / "retrieval_meta.json"

CAM_METHODS: Tuple[str, ...] = ("Grad-CAM", "Grad-CAM++")

SHORTCUT_CAVEATS: Dict[str, str] = {
    "roads": "Dataset caveat: Roads accuracy sits close to the country-metadata shortcut baseline and drops steeply on unseen countries (LOCO). Not a professional road inspection.",
    "crops": "Dataset caveat: Crops accuracy sits close to the mean-RGB shortcut baseline; PlantVillage uses detached lab-background leaves. Not an agronomic diagnosis.",
    "fruits": "Dataset caveat: 75.2% of Fruits training images are 100×100 cut-outs; held-out phone-photo accuracy is not yet measured.",
    "animals": "Dataset caveat: Animals-10 per-image licences remain unverified; filename origin correlates with class.",
}

CLIP_TEMPLATES: Tuple[str, ...] = (
    "a crisp photo of {}",
    "a close-up photograph of {}",
    "a clear picture of {}",
    "a photograph showing {}",
)

BACKBONE_CHOICES: Dict[str, Tuple[str, int]] = {
    "ConvNeXt-Base (IN22K→1K, 384px)": ("convnext_base.fb_in22k_ft_in1k_384", 384),
    "ConvNeXt-Small (IN22K→1K, 384px)": ("convnext_small.fb_in22k_ft_in1k_384", 384),
    "EfficientNetV2-S (IN21K→1K, 384px)": ("tf_efficientnetv2_s.in21k_ft_in1k", 384),
    "MobileNetV3-Large (16 MB · Fast CPU, 224px)": ("mobilenetv3_large_100.ra_in1k", 224),
}

# Broad 95+ everyday open-world label bank so FieldLens answers accurately for
# virtually any real-world photo instead of forcing unlisted objects into 19 classes.
DOMAIN_LABELS: Dict[str, List[str]] = {
    "All Domains (Auto)": [
        # Trained dataset: Fruits (4) + broader produce & fruits
        "mango", "apple", "banana", "orange",
        "strawberry", "papaya", "pineapple", "watermelon", "grapes", "pomegranate",
        "guava", "lemon", "lime", "pear", "peach", "plum", "kiwi", "avocado",
        "blueberry", "cherry", "coconut", "fig", "lychee", "tomato", "potato",
        "onion", "carrot", "broccoli", "chili pepper", "corn cob", "cucumber",
        # Trained dataset: Roads (3) + broader street scenes
        "pothole in an asphalt road", "cracks in an asphalt road", "normal clean paved road",
        "flooded street", "dirt or gravel road", "crosswalk on a street", "traffic sign", "speed bump",
        # Trained dataset: Crops (2) + broader plants
        "diseased plant leaf with brown spots, yellowing, or blight",
        "healthy undamaged green plant leaf",
        "flower", "tree", "grass lawn", "potted houseplant", "mushroom",
        # Trained dataset: Animals (10) + broader pets & wildlife
        "butterfly", "cat", "chicken", "cow", "dog", "elephant", "horse", "sheep", "spider", "squirrel",
        "tiger", "lion", "bear", "deer", "monkey", "rabbit", "bird", "duck", "owl",
        "eagle", "fish", "snake", "turtle", "frog", "goat", "pig", "fox", "zebra", "giraffe", "panda", "wolf",
        # Everyday objects, vehicles, people & scenes
        "human portrait", "group of people", "car", "motorcycle", "bicycle", "bus", "truck",
        "airplane", "train", "boat", "building exterior", "indoor room", "chair or sofa",
        "laptop or computer", "smartphone", "book or printed document", "chart or screenshot",
        "cooked food dish", "pizza", "burger or sandwich", "cake or dessert", "coffee cup or drink",
        "shoe or sneaker", "clothing", "watch", "backpack or bag", "glasses", "headphones",
        "mountain or landscape", "beach or ocean", "sunset sky",
    ],
    "Fruits": [
        "mango", "apple", "banana", "orange", "strawberry", "papaya", "pineapple",
        "watermelon", "grapes", "pomegranate", "guava", "lemon", "lime", "pear",
        "peach", "plum", "kiwi", "avocado", "blueberry", "cherry", "coconut", "fig", "lychee",
    ],
    "Roads": [
        "cracks in an asphalt road",
        "normal clean paved road without damage",
        "pothole in an asphalt road",
        "flooded street",
        "dirt or gravel road",
    ],
    "Crops": [
        "diseased plant leaf with brown spots, yellowing, or blight",
        "healthy undamaged green plant leaf",
    ],
    "Animals": [
        "butterfly", "cat", "chicken", "cow", "dog", "elephant", "horse", "sheep", "spider", "squirrel",
        "tiger", "lion", "bear", "deer", "monkey", "rabbit", "bird", "duck", "goat", "pig", "fox", "wolf",
    ],
}

REFERENCE_MAP: Dict[str, str] = {
    "mango": "fruits/Mango",
    "apple": "fruits/Apple",
    "banana": "fruits/Banana",
    "orange": "fruits/Orange",
    "cracks in an asphalt road": "roads/Cracks",
    "normal clean paved road without damage": "roads/Normal_Roads",
    "normal clean paved road": "roads/Normal_Roads",
    "pothole in an asphalt road": "roads/Potholes",
    "diseased plant leaf with brown spots, yellowing, or blight": "crops/Diseased",
    "diseased plant leaf with spots, rust, or blight": "crops/Diseased",
    "diseased plant leaf with spots or blight": "crops/Diseased",
    "healthy undamaged green plant leaf": "crops/Healthy",
    "healthy green plant leaf": "crops/Healthy",
    "butterfly": "animals/Butterfly",
    "cat": "animals/Cat",
    "chicken": "animals/Chicken",
    "cow": "animals/Cow",
    "dog": "animals/Dog",
    "elephant": "animals/Elephant",
    "horse": "animals/Horse",
    "sheep": "animals/Sheep",
    "spider": "animals/Spider",
    "squirrel": "animals/Squirrel",
}

COLORMAPS: Dict[str, str] = {
    "Viridis": "COLORMAP_VIRIDIS",
    "Inferno": "COLORMAP_INFERNO",
    "Jet": "COLORMAP_JET",
}


@dataclass
class RankedPrediction:
    label: str
    probability: float
    percentage: float


@dataclass
class LatencyBreakdown:
    preprocess_ms: float
    timm_forward_ms: float
    clip_forward_ms: float
    gradcam_ms: float
    total_ms: float


@dataclass
class RetrievalNeighbor:
    path: str
    domain: str
    label: str
    source: str
    similarity: float
    exists_locally: bool


@dataclass
class ClassificationResult:
    device: str
    backbone_id: str
    clip_model_id: str
    domain_mode: str
    image_width: int
    image_height: int
    input_mode: str
    clip_top5: List[RankedPrediction]
    timm_top5: List[RankedPrediction]
    clip_entropy_norm: float
    timm_entropy_norm: float
    is_uncertain: bool
    uncertainty_reason: Optional[str]
    primary_label: str
    primary_confidence: float
    primary_source: str
    reference_image_path: Optional[str]
    latency: LatencyBreakdown
    gradcam_error: Optional[str] = None
    trained_domain: Optional[str] = None
    trained_domain_prob: Optional[float] = None
    trained_ood_distance: Optional[float] = None
    trained_is_ood: bool = False
    trained_top5: Optional[List[RankedPrediction]] = None
    trained_warning: Optional[str] = None
    cam_stats: Optional[Dict[str, object]] = None
    cam_method: str = "Grad-CAM"
    cam_target_label: Optional[str] = None
    neighbors: Optional[List[RetrievalNeighbor]] = None
    image_sha256: Optional[str] = None
    verdict_kind: str = "trained_match"
    open_world_outside_trained: bool = False
    siglip_max_sigmoid: Optional[float] = None
    outcome_code: str = "confident"
    lineage_text: str = ""
    plain_explanation: str = ""
    disagreement_note: Optional[str] = None
    task_breakdown: Optional[List[Dict[str, object]]] = None
    detector_status: str = ""
    detector_available: bool = False
    detector_objects: Optional[List[Dict[str, object]]] = None
    branch_top3: Optional[List[Dict[str, object]]] = None
    score_type_note: Optional[Dict[str, str]] = None
    copyable_summary: str = ""

    def to_json_dict(self) -> Dict[str, object]:
        return asdict(self)


_CACHED_TAXONOMY: Optional[Taxonomy] = None


def get_taxonomy() -> Taxonomy:
    global _CACHED_TAXONOMY
    if _CACHED_TAXONOMY is None:
        _CACHED_TAXONOMY = load_taxonomy()
    return _CACHED_TAXONOMY


def get_best_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_label(device: str) -> str:
    import torch

    if device == "cuda":
        return f"CUDA ({torch.cuda.get_device_name(0)})"
    if device == "mps":
        return "Apple Silicon MPS"
    return "CPU (PyTorch)"


def normalize_to_rgb(image: Image.Image) -> Tuple[Image.Image, str]:
    """Fix EXIF orientation and safely convert RGBA, CMYK, palette, or grayscale to RGB."""
    original_mode = image.mode
    img = ImageOps.exif_transpose(image)
    if img.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", img.size, (12, 16, 22))
        alpha = img.split()[-1]
        bg.paste(img.convert("RGB"), mask=alpha)
        return bg, original_mode
    if img.mode != "RGB":
        return img.convert("RGB"), original_mode
    return img, original_mode


def preprocess_for_timm(rgb: Image.Image, input_size: int = 384):
    """Aspect-ratio-preserving bicubic resize + center crop + ImageNet normalization."""
    import torch
    from torchvision import transforms

    resize_short = int(round(input_size / 0.875))
    tf = transforms.Compose(
        [
            transforms.Resize(resize_short, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    tensor = tf(rgb).unsqueeze(0)
    # Visual RGB copy matching the exact cropped tensor geometry for Grad-CAM blending.
    vis_tf = transforms.Compose(
        [
            transforms.Resize(resize_short, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(input_size),
        ]
    )
    cropped_rgb = np.asarray(vis_tf(rgb), dtype=np.float32) / 255.0
    return tensor.to(dtype=torch.float32), cropped_rgb


def normalized_entropy(probs: Sequence[float]) -> float:
    k = len(probs)
    if k <= 1:
        return 0.0
    ent = -sum(p * math.log(max(p, 1e-12)) for p in probs if p > 0.0)
    return float(min(1.0, max(0.0, ent / math.log(k))))


def find_reference_image(label: str) -> Optional[Path]:
    """Return a real dataset image matching the label, or None if not in repo dataset."""
    rel = REFERENCE_MAP.get(label.lower().strip())
    if not rel:
        return None
    class_preview = PROJECT_ROOT / "samples" / "classes" / f"{rel}.jpg"
    if class_preview.exists():
        return class_preview
    folder = RAW_DATASET_DIR / rel
    if not folder.exists():
        return None
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            return p
    return None


def _pick_cam_target_layer(model) -> object:
    """Select the final spatial convolutional stage (before global pooling)."""
    if hasattr(model, "stages") and len(model.stages) > 0:
        last_stage = model.stages[-1]
        if hasattr(last_stage, "blocks") and len(last_stage.blocks) > 0:
            last_block = last_stage.blocks[-1]
            if hasattr(last_block, "conv_dw"):
                return last_block.conv_dw
            return last_block
        return last_stage
    # MobileNetV3 applies global_pool BEFORE conv_head, so target blocks[-1] for a real 7x7 map
    if type(model).__name__.lower().startswith("mobilenetv3") and hasattr(model, "blocks") and len(model.blocks) > 0:
        return model.blocks[-1]
    if hasattr(model, "conv_head"):
        return model.conv_head
    if hasattr(model, "blocks") and len(model.blocks) > 0:
        return model.blocks[-1]
    raise ValueError(f"Could not locate Grad-CAM target layer for {type(model).__name__}.")


def load_timm_bundle(model_name: str, device: str):
    import timm
    import torch

    if device == "cpu":
        torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    model = timm.create_model(model_name, pretrained=True)
    model.eval()
    model.to(device)
    data_cfg = timm.data.resolve_model_data_config(model)
    cfg_labels = getattr(model, "pretrained_cfg", {}).get("label_names")
    if cfg_labels:
        labels = list(cfg_labels)
    else:
        from timm.data import ImageNetInfo

        info = ImageNetInfo()
        labels = [info.index_to_description(i) for i in range(model.num_classes)]
    gc.collect()
    return model, labels, data_cfg


def _load_npz_safe(npz_path: Path) -> Dict[str, np.ndarray]:
    """Load NPZ eagerly preferring allow_pickle=False; fall back only for legacy object arrays."""
    try:
        with np.load(npz_path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except ValueError:
        with np.load(npz_path, allow_pickle=True) as z:
            return {k: z[k] for k in z.files}


def load_trained_probes() -> Dict[str, Dict[str, object]]:
    """Load portable calibrated linear/MLP heads from models/classifiers/*.npz."""
    probes: Dict[str, Dict[str, object]] = {}
    if not MODELS_DIR.exists():
        return probes
    for npz_path in sorted(MODELS_DIR.glob("*.npz")):
        data = _load_npz_safe(npz_path)
        kind = str(data["model_kind"].tolist()) if "model_kind" in data else "linear"
        fmode = str(data["feature_mode"].tolist()) if "feature_mode" in data else "clip"
        entry: Dict[str, object] = {
            "model_kind": kind,
            "feature_mode": fmode,
            "classes": [str(c) for c in data["classes"].tolist()],
            "temperature": float(data["temperature"]),
            "centroids": data["centroids"].astype(np.float32),
            "ood_max_cos_dist": float(data["ood_max_cos_dist"]),
            "backbone": str((data["clip_backbone"] if "clip_backbone" in data else data["backbone"]).tolist()),
            "convnext_size": int(data["convnext_size"]) if "convnext_size" in data else 224,
        }
        if kind == "mlp":
            for k in ("w1", "b1", "ln_w", "ln_b", "w2", "b2"):
                entry[k] = data[k].astype(np.float32)
        else:
            entry["coef"] = data["coef"].astype(np.float32)
            entry["intercept"] = data["intercept"].astype(np.float32)
        probes[npz_path.stem] = entry
    return probes


def load_retrieval_index() -> Optional[Tuple[np.ndarray, Dict[str, object]]]:
    """Load training-split-only OpenCLIP retrieval index if present."""
    if not RETRIEVAL_INDEX_PATH.exists() or not RETRIEVAL_META_PATH.exists():
        return None
    emb = np.load(RETRIEVAL_INDEX_PATH, allow_pickle=False)["embeddings"].astype(np.float32)
    meta = json.loads(RETRIEVAL_META_PATH.read_text(encoding="utf-8"))
    return emb, meta


def query_nearest_neighbors(
    query_vec: np.ndarray,
    retrieval_bundle: Optional[Tuple[np.ndarray, Dict[str, object]]],
    top_k: int = 5,
) -> List[RetrievalNeighbor]:
    """Return top-K most similar training-split images by cosine similarity."""
    if retrieval_bundle is None:
        return []
    emb, meta = retrieval_bundle
    q = query_vec.astype(np.float32)
    q = q / max(float(np.linalg.norm(q)), 1e-8)
    sims = emb @ q
    k = max(1, min(top_k, len(sims)))
    idxs = np.argsort(sims)[::-1][:k]
    paths = meta["paths"]
    domains = meta["domains"]
    labels = meta["labels"]
    sources = meta["sources"]
    out: List[RetrievalNeighbor] = []
    for i in idxs:
        rel = str(paths[int(i)])
        out.append(
            RetrievalNeighbor(
                path=rel,
                domain=str(domains[int(i)]),
                label=str(labels[int(i)]),
                source=str(sources[int(i)]),
                similarity=round(float(sims[int(i)]), 4),
                exists_locally=(PROJECT_ROOT / rel).exists(),
            )
        )
    return out


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x**3))))


def _score_probe(emb: np.ndarray, probe: Dict[str, object]) -> Tuple[List[RankedPrediction], float, bool]:
    temp = max(1e-4, float(probe["temperature"]))
    if probe.get("model_kind") == "mlp":
        h = emb @ probe["w1"].T + probe["b1"]
        mean = h.mean()
        var = h.var()
        h = ((h - mean) / np.sqrt(var + 1e-5)) * probe["ln_w"] + probe["ln_b"]
        h = _gelu(h)
        logits = (h @ probe["w2"].T + probe["b2"]) / temp
    else:
        logits = (emb @ probe["coef"].T + probe["intercept"]) / temp
    logits = logits - logits.max()
    exps = np.exp(logits)
    probs = exps / exps.sum()
    classes = probe["classes"]
    order = np.argsort(probs)[::-1][:5]
    top5 = [
        RankedPrediction(
            label=classes[int(i)],
            probability=round(float(probs[int(i)]), 4),
            percentage=round(float(probs[int(i)]) * 100.0, 2),
        )
        for i in order
    ]
    centroids = probe["centroids"]
    min_dist = float(1.0 - float((emb @ centroids.T).max()))
    is_ood = min_dist > float(probe["ood_max_cos_dist"])
    return top5, round(min_dist, 4), is_ood


def _extract_convnext_vec(timm_model, rgb: Image.Image, device: str, size: int = 224) -> np.ndarray:
    """Extract L2-normalized spatial feature vector from the active ConvNeXt backbone."""
    import torch
    from torchvision import transforms

    tf = transforms.Compose(
        [
            transforms.Resize(int(round(size / 0.875)), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    x = tf(rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        if hasattr(timm_model, "forward_features"):
            feat = timm_model.forward_features(x)
            if hasattr(timm_model, "forward_head"):
                feat = timm_model.forward_head(feat, pre_logits=True)
            elif feat.ndim == 4:
                feat = feat.mean(dim=(-2, -1))
        else:
            feat = timm_model(x)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat[0].cpu().numpy().astype(np.float32)


def load_openclip_bundle(
    model_name: str = DEFAULT_OPENCLIP_MODEL,
    pretrained: str = DEFAULT_OPENCLIP_PRETRAINED,
    device: str = "cpu",
):
    import open_clip
    import torch

    if device == "cpu":
        torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    model.eval()
    model.to(device)
    tokenizer = open_clip.get_tokenizer(model_name)
    gc.collect()
    return model, preprocess, tokenizer


def _compute_cam_stats(grayscale_cam: np.ndarray) -> Dict[str, object]:
    """Compute real spatial summary statistics directly from a Grad-CAM activation array."""
    h, w = grayscale_cam.shape[:2]
    max_idx = int(np.argmax(grayscale_cam))
    py, px = divmod(max_idx, w)
    px_pct = (px / max(1, w - 1)) * 100.0
    py_pct = (py / max(1, h - 1)) * 100.0
    vert = "Upper" if py_pct < 33.3 else ("Middle" if py_pct < 66.7 else "Lower")
    horiz = "left" if px_pct < 33.3 else ("center" if px_pct < 66.7 else "right")
    focus_area_pct = float((grayscale_cam >= 0.75).mean() * 100.0)

    cy0, cy1 = int(h * 0.25), int(h * 0.75)
    cx0, cx1 = int(w * 0.25), int(w * 0.75)
    center_mask = np.zeros_like(grayscale_cam, dtype=bool)
    center_mask[cy0:cy1, cx0:cx1] = True
    center_mean = float(grayscale_cam[center_mask].mean())
    border_mean = float(grayscale_cam[~center_mask].mean())
    ratio = center_mean / max(border_mean, 1e-5)

    return {
        "peak_x_pct": round(px_pct, 1),
        "peak_y_pct": round(py_pct, 1),
        "peak_quadrant": f"{vert}-{horiz}",
        "focus_area_pct": round(focus_area_pct, 1),
        "center_vs_border_ratio": round(ratio, 2),
    }


def run_gradcam(
    model,
    input_tensor,
    cropped_rgb: np.ndarray,
    target_class_idx: int,
    colormap_name: str = "Viridis",
    alpha: float = 0.45,
    method: str = "Grad-CAM",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Compute true Grad-CAM or Grad-CAM++ activation map, real focus stats, and RGB overlay."""
    from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    target_layer = _pick_cam_target_layer(model)
    cam_cls = GradCAMPlusPlus if method == "Grad-CAM++" else GradCAM
    with cam_cls(model=model, target_layers=[target_layer]) as cam:
        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=[ClassifierOutputTarget(int(target_class_idx))],
        )[0]

    import cv2

    stats = _compute_cam_stats(grayscale_cam)
    gray_u8 = np.uint8(np.clip(grayscale_cam * 255.0, 0, 255))
    cmap_attr = COLORMAPS.get(colormap_name, "COLORMAP_VIRIDIS")
    cmap = getattr(cv2, cmap_attr, cv2.COLORMAP_VIRIDIS)
    heat_bgr = cv2.applyColorMap(gray_u8, cmap)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blended = np.clip((1.0 - alpha) * cropped_rgb + alpha * heat_rgb, 0.0, 1.0)
    return (blended * 255.0).astype(np.uint8), (cropped_rgb * 255.0).astype(np.uint8), stats


def classify_image(
    image: Image.Image,
    timm_bundle,
    clip_bundle,
    backbone_id: str,
    input_size: int,
    domain_mode: str,
    custom_labels: Sequence[str],
    device: str,
    enable_gradcam: bool = True,
    colormap_name: str = "Viridis",
    cam_alpha: float = 0.45,
    clip_model_label: str = f"{DEFAULT_OPENCLIP_MODEL}/{DEFAULT_OPENCLIP_PRETRAINED}",
    trained_probes: Optional[Dict[str, Dict[str, object]]] = None,
    cam_method: str = "Grad-CAM",
    cam_target_rank: int = 0,
    retrieval_bundle: Optional[Tuple[np.ndarray, Dict[str, object]]] = None,
    image_sha256: Optional[str] = None,
    taxonomy: Optional[Taxonomy] = None,
    enable_detector: bool = True,
) -> Tuple[ClassificationResult, Optional[np.ndarray], np.ndarray]:
    """Run timm ImageNet-1K, hierarchical open-world VLM, trained probes, detector check, retrieval, and Grad-CAM/++."""
    import torch

    t_total0 = time.perf_counter()

    # 1. Robust preprocessing
    t0 = time.perf_counter()
    rgb, input_mode = normalize_to_rgb(image)
    timm_tensor, cropped_rgb = preprocess_for_timm(rgb, input_size=input_size)
    timm_tensor = timm_tensor.to(device)
    preprocess_ms = (time.perf_counter() - t0) * 1000.0

    # 2. timm ConvNeXt / EfficientNetV2 forward pass (ImageNet-1K softmax)
    timm_model, timm_labels, _ = timm_bundle
    t1 = time.perf_counter()
    with torch.no_grad():
        logits = timm_model(timm_tensor)
        probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
    timm_forward_ms = (time.perf_counter() - t1) * 1000.0

    top_idx = np.argsort(probs)[::-1][:5]
    timm_top5 = [
        RankedPrediction(
            label=timm_labels[int(i)].split(",")[0].strip(),
            probability=round(float(probs[int(i)]), 4),
            percentage=round(float(probs[int(i)]) * 100.0, 2),
        )
        for i in top_idx
    ]
    timm_ent = normalized_entropy(probs.tolist())

    # 3. Open-world vision-language pass (hierarchical taxonomy with fallback to DOMAIN_LABELS)
    clip_model, clip_preprocess, clip_tokenizer = clip_bundle
    tax = taxonomy if taxonomy is not None else get_taxonomy()
    extra = [c.strip() for c in custom_labels if c.strip()]
    domain_hint_map = {
        "Fruits": "fruits",
        "Roads": "roads",
        "Crops": "crops",
        "Animals": "animals",
        "Plants": "plants",
        "General Objects": "general_objects",
    }
    dom_hint = domain_hint_map.get(domain_mode)

    t2 = time.perf_counter()
    clip_img = clip_preprocess(rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        img_feat = clip_model.encode_image(clip_img)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
    clip_vec_np = img_feat[0].cpu().numpy().astype(np.float32)

    ow_res = None
    siglip_max_sigmoid: Optional[float] = None
    if tax.nodes:
        ow_res = run_hierarchical_open_world(
            clip_vec_np,
            clip_model,
            clip_tokenizer,
            tax,
            device=device,
            model_id=clip_model_label,
            domain_hint=dom_hint,
            custom_labels=extra,
            top_k=5,
        )
        siglip_max_sigmoid = ow_res.siglip_max_sigmoid
        clip_top5 = [
            RankedPrediction(
                label=c.canonical_name,
                probability=c.relative_score,
                percentage=round(c.relative_score * 100.0, 2),
            )
            for c in ow_res.candidates[:5]
        ]
        clip_ent = ow_res.entropy_norm
    else:
        base_labels = list(DOMAIN_LABELS.get(domain_mode, DOMAIN_LABELS["All Domains (Auto)"]))
        candidate_labels = list(dict.fromkeys(extra + base_labels)) if extra else base_labels
        with torch.no_grad():
            text_embs = []
            for lbl in candidate_labels:
                phrase = lbl if " " in lbl else (f"an {lbl}" if lbl[0].lower() in "aeiou" else f"a {lbl}")
                templated = [tpl.format(phrase) for tpl in CLIP_TEMPLATES]
                tokens = clip_tokenizer(templated).to(device)
                feats = clip_model.encode_text(tokens)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                mean_feat = feats.mean(dim=0)
                mean_feat = mean_feat / mean_feat.norm(dim=-1, keepdim=True)
                text_embs.append(mean_feat)
            txt_feat = torch.stack(text_embs, dim=0)
            logit_scale = clip_model.logit_scale.exp().clamp(max=100.0)
            raw_logits = logit_scale * img_feat @ txt_feat.T
            logit_bias = getattr(clip_model, "logit_bias", None)
            if logit_bias is not None:
                raw_logits = raw_logits + logit_bias
                siglip_max_sigmoid = round(float(torch.sigmoid(raw_logits[0]).max().item()), 4)
            clip_probs = raw_logits.softmax(dim=-1)[0].cpu().numpy()
        c_idx = np.argsort(clip_probs)[::-1][:5]
        clip_top5 = [
            RankedPrediction(
                label=candidate_labels[int(i)],
                probability=round(float(clip_probs[int(i)]), 4),
                percentage=round(float(clip_probs[int(i)]) * 100.0, 2),
            )
            for i in c_idx
        ]
        clip_ent = normalized_entropy(clip_probs.tolist())
    clip_forward_ms = (time.perf_counter() - t2) * 1000.0

    # 3b. Real calibrated winning domain model (respects explicit domain_mode override!)
    trained_domain: Optional[str] = None
    trained_domain_prob: Optional[float] = None
    trained_ood_distance: Optional[float] = None
    trained_is_ood = False
    trained_top5: Optional[List[RankedPrediction]] = None
    trained_warning: Optional[str] = None
    explicit_domain = domain_mode.lower() if domain_mode in ("Animals", "Fruits", "Crops", "Roads") else None
    if trained_probes and "router" in trained_probes:
        router_backbone = str(trained_probes["router"]["backbone"])
        if clip_model_label.startswith(f"{router_backbone}/"):
            clip_vec = img_feat[0].cpu().numpy().astype(np.float32)
            r_top5, r_dist, r_ood = _score_probe(clip_vec, trained_probes["router"])
            if explicit_domain and explicit_domain in trained_probes:
                trained_domain = explicit_domain
                trained_domain_prob = next((p.probability for p in r_top5 if p.label == explicit_domain), 1.0)
                trained_ood_distance = r_dist
                trained_is_ood = False
            else:
                trained_domain = r_top5[0].label
                trained_domain_prob = r_top5[0].probability
                trained_ood_distance = r_dist
                trained_is_ood = r_ood
            if trained_domain in trained_probes:
                d_probe = trained_probes[trained_domain]
                fmode = str(d_probe.get("feature_mode", "clip"))
                can_fuse = backbone_id.startswith("convnext_base")
                if fmode == "clip":
                    d_vec = clip_vec
                elif fmode in ("convnext", "fusion") and can_fuse:
                    cnx_vec = _extract_convnext_vec(
                        timm_model, rgb, device, int(d_probe.get("convnext_size", 224))
                    )
                    if fmode == "convnext":
                        d_vec = cnx_vec
                    else:
                        fused = np.concatenate([clip_vec, cnx_vec], axis=0)
                        d_vec = fused / max(np.linalg.norm(fused), 1e-8)
                else:
                    d_vec = None
                if d_vec is not None:
                    d_top5, d_dist, d_ood = _score_probe(d_vec, d_probe)
                    trained_top5 = d_top5
                    trained_ood_distance = d_dist if explicit_domain else max(r_dist, d_dist)
                    trained_is_ood = bool(d_ood if explicit_domain else (r_ood or d_ood))
                    trained_warning = SHORTCUT_CAVEATS.get(trained_domain)
                else:
                    trained_warning = (
                        f"Winning {trained_domain} model uses {fmode} features; switch Attribution Backbone to ConvNeXt-Base to activate it."
                    )

    # 3c. Similar training-split image retrieval (OpenCLIP ViT-B-32 space only)
    neighbors: List[RetrievalNeighbor] = []
    if retrieval_bundle is not None and clip_model_label.startswith(f"{retrieval_bundle[1]['backbone']}/"):
        clip_vec_ret = img_feat[0].cpu().numpy().astype(np.float32)
        neighbors = query_nearest_neighbors(clip_vec_ret, retrieval_bundle, top_k=5)

    # 3d. Honest optional multi-object detector probe (never fabricates bounding boxes)
    det_report = detect_objects(rgb) if enable_detector else probe_detector_availability()

    # 3e. Separate domain task breakdowns for Crops and Roads
    with torch.no_grad():
        ls_val = float(clip_model.logit_scale.exp().clamp(max=100.0).item())
        lb_obj = getattr(clip_model, "logit_bias", None)
        lb_val: Optional[float] = float(lb_obj.item()) if lb_obj is not None else None

    task_breakdown_dicts: List[Dict[str, object]] = []
    if tax.nodes:
        active_dom = explicit_domain or trained_domain or (ow_res.broad_branch.domain if (ow_res and ow_res.broad_branch) else "")
        sp_pair = (trained_top5[0].label, trained_top5[0].probability) if trained_top5 else None
        if active_dom == "crops":
            task_breakdown_dicts = [
                asdict(t)
                for t in build_crop_task_breakdown(
                    clip_vec_np, clip_model, clip_tokenizer, tax, device, clip_model_label, ls_val, lb_val,
                    specialist_top1=sp_pair if trained_domain == "crops" else None,
                )
            ]
        elif active_dom == "roads":
            task_breakdown_dicts = [
                asdict(t)
                for t in build_road_task_breakdown(
                    clip_vec_np, clip_model, clip_tokenizer, tax, device, clip_model_label, ls_val, lb_val,
                    specialist_top1=sp_pair if trained_domain == "roads" else None,
                    detector_available=det_report.available,
                )
            ]

    # 4. Real Grad-CAM / Grad-CAM++ on selected timm ImageNet-1K class (default: top-1)
    safe_rank = max(0, min(int(cam_target_rank), len(top_idx) - 1))
    cam_target_idx = int(top_idx[safe_rank])
    cam_target_label = timm_top5[safe_rank].label
    gradcam_overlay: Optional[np.ndarray] = None
    gradcam_error: Optional[str] = None
    cam_stats: Optional[Dict[str, object]] = None
    gradcam_ms = 0.0
    cropped_u8 = (cropped_rgb * 255.0).astype(np.uint8)
    if enable_gradcam:
        t3 = time.perf_counter()
        try:
            gradcam_overlay, cropped_u8, cam_stats = run_gradcam(
                model=timm_model,
                input_tensor=timm_tensor,
                cropped_rgb=cropped_rgb,
                target_class_idx=cam_target_idx,
                colormap_name=colormap_name,
                alpha=cam_alpha,
                method=cam_method,
            )
        except Exception as exc:  # Surface error transparently to UI
            gradcam_error = f"{type(exc).__name__}: {exc}"
        gradcam_ms = (time.perf_counter() - t3) * 1000.0

    # Disagreement check across Specialist vs Open-World vs ImageNet-1K
    disagreement_note = detect_model_disagreement(
        specialist_top1=(trained_top5[0].label, trained_top5[0].probability) if trained_top5 else None,
        open_world_top1=(clip_top5[0].label, clip_top5[0].probability) if clip_top5 else None,
        timm_top1=(timm_top5[0].label, timm_top5[0].probability) if timm_top5 else None,
        taxonomy=tax if tax.nodes else None,
    )

    # 5-outcome honest routing across Specialist + Hierarchical Open-World
    top_clip_lbl = clip_top5[0].label.lower().strip() if clip_top5 else ""
    top_ow_trained = bool(ow_res and ow_res.candidates and ow_res.candidates[0].support_status == "TRAINED")
    top_clip_in_trained = top_ow_trained or (top_clip_lbl in REFERENCE_MAP)
    open_world_override = (
        explicit_domain is None
        and not top_clip_in_trained
        and bool(clip_top5)
        and (
            clip_top5[0].probability >= 0.65
            or (siglip_max_sigmoid is not None and siglip_max_sigmoid >= 0.40)
        )
    )
    use_trained = (
        trained_top5 is not None
        and not trained_is_ood
        and not extra
        and not open_world_override
        and (explicit_domain is not None or (trained_domain_prob or 0.0) >= 0.70)
    )

    if use_trained:
        primary = trained_top5[0]
        primary_src = f"Trained {trained_domain} model ({trained_probes[trained_domain]['feature_mode']} {trained_probes[trained_domain]['model_kind']})"
        verdict_kind = "trained_match"
        outside_trained = False
        sp_node = tax.by_specialist.get((str(trained_domain).lower(), primary.label.lower())) if tax.nodes else None
        lineage_text = tax.lineage_text(sp_node.id) if sp_node else f"{str(trained_domain).title()} → {primary.label.replace('_', ' ')}"
        if primary.probability >= 0.80 and not disagreement_note:
            outcome_code = "confident"
            plain_explanation = (
                f"Clear match for {primary.label.replace('_', ' ')} using the calibrated {trained_domain} specialist model "
                f"({primary.percentage:.1f}% classifier probability)."
            )
        elif primary.probability >= 0.60:
            outcome_code = "likely"
            plain_explanation = (
                f"Likely {primary.label.replace('_', ' ')} ({primary.percentage:.1f}% classifier probability). "
                + (disagreement_note or "Verify against alternative classes and dataset caveats.")
            )
        else:
            outcome_code = "alternatives"
            alt_names = ", ".join(p.label.replace("_", " ") for p in trained_top5[:3])
            plain_explanation = (
                f"Split specialist confidence among {alt_names}. Review open-world candidates before deciding."
            )
    else:
        primary = clip_top5[0] if clip_top5 else RankedPrediction("Unrecognized", 0.0, 0.0)
        vlm_tag = "SigLIP" if "siglip" in clip_model_label.lower() else "OpenCLIP"
        primary_src = f"{vlm_tag} Zero-Shot ({clip_model_label})"
        outside_trained = not top_clip_in_trained
        verdict_kind = "open_world"
        if ow_res is not None:
            outcome_code = ow_res.outcome_code
            lineage_text = ow_res.lineage_text
            plain_explanation = ow_res.plain_explanation
        else:
            outcome_code = "likely" if primary.probability >= 0.40 else "alternatives"
            lineage_text = f"Open-World → {primary.label}"
            plain_explanation = f"Open-vocabulary relative match: {primary.label} ({primary.percentage:.1f}%)."

    conf_floor = 0.50 if verdict_kind == "open_world" else 0.60
    is_uncertain = primary.probability < conf_floor or outcome_code in {"likely", "alternatives", "general_only", "unsupported"}
    if siglip_max_sigmoid is not None and siglip_max_sigmoid < 0.08:
        is_uncertain = True
        outcome_code = "unsupported"
    if is_uncertain and verdict_kind == "trained_match":
        verdict_kind = "uncertain"
    elif outcome_code in {"alternatives", "general_only", "unsupported"}:
        verdict_kind = "uncertain"
    uncertainty_reason = (
        f"Outcome '{outcome_code}' — top score is {primary.percentage:.1f}% (threshold {int(conf_floor * 100)}%). "
        "Review alternatives, lineage, or try SigLIP 2 / Custom Labels."
        if is_uncertain
        else None
    )
    ref_path = find_reference_image(primary.label)
    total_ms = (time.perf_counter() - t_total0) * 1000.0

    result = ClassificationResult(
        device=device_label(device),
        backbone_id=backbone_id,
        clip_model_id=clip_model_label,
        domain_mode=domain_mode,
        image_width=rgb.width,
        image_height=rgb.height,
        input_mode=input_mode,
        clip_top5=clip_top5,
        timm_top5=timm_top5,
        clip_entropy_norm=round(clip_ent, 4),
        timm_entropy_norm=round(timm_ent, 4),
        is_uncertain=is_uncertain,
        uncertainty_reason=uncertainty_reason,
        primary_label=primary.label,
        primary_confidence=primary.probability,
        primary_source=primary_src,
        reference_image_path=str(ref_path.relative_to(PROJECT_ROOT)) if ref_path else None,
        latency=LatencyBreakdown(
            preprocess_ms=round(preprocess_ms, 1),
            timm_forward_ms=round(timm_forward_ms, 1),
            clip_forward_ms=round(clip_forward_ms, 1),
            gradcam_ms=round(gradcam_ms, 1),
            total_ms=round(total_ms, 1),
        ),
        gradcam_error=gradcam_error,
        trained_domain=trained_domain,
        trained_domain_prob=trained_domain_prob,
        trained_ood_distance=trained_ood_distance,
        trained_is_ood=trained_is_ood,
        trained_top5=trained_top5,
        trained_warning=trained_warning,
        cam_stats=cam_stats,
        cam_method=cam_method,
        cam_target_label=cam_target_label,
        neighbors=neighbors,
        image_sha256=image_sha256,
        verdict_kind=verdict_kind,
        open_world_outside_trained=outside_trained,
        siglip_max_sigmoid=siglip_max_sigmoid,
        outcome_code=outcome_code,
        lineage_text=lineage_text,
        plain_explanation=plain_explanation,
        disagreement_note=disagreement_note,
        task_breakdown=task_breakdown_dicts or None,
        detector_status=det_report.status_message,
        detector_available=det_report.available,
        detector_objects=[asdict(o) for o in det_report.objects] if det_report.objects else None,
        branch_top3=[asdict(b) for b in ow_res.branch_top3] if ow_res else None,
        score_type_note=score_type_explanation(),
    )
    result.copyable_summary = build_copyable_summary(result.to_json_dict())
    return result, gradcam_overlay, cropped_u8
