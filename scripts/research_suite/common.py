"""Shared utilities for the FieldLens reproducible research benchmark suite (E1-E6)."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"
MODELS_DIR = PROJECT_ROOT / "models" / "classifiers"
CACHE_DIR = PROJECT_ROOT / ".cache" / "research"
RESULTS_DIR = PROJECT_ROOT / "research_results"
FIGURES_DIR = RESULTS_DIR / "figures"

CLIP_BACKBONE = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"
CLIP_ALT_BACKBONE = "ViT-L-14"
CLIP_ALT_PRETRAINED = "datacomp_xl_s13b_b90k"
CNX_BACKBONE = "convnext_base.fb_in22k_ft_in1k_384"
CNX_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DOMAINS = ("animals", "crops", "fruits", "roads")
SEED = 42


def ensure_dirs() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> Tuple[List[Dict[str, str]], str]:
    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows, sha256_file(MANIFEST_PATH)


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im)
        if img.mode in ("RGBA", "LA"):
            bg = Image.new("RGB", img.size, (12, 16, 22))
            bg.paste(img.convert("RGB"), mask=img.split()[-1])
            return bg
        return img.convert("RGB") if img.mode != "RGB" else img.copy()


def l2_norm(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    denom = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.clip(denom, 1e-8, None)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x**3))))


def load_probe(name: str) -> Dict[str, Any]:
    path = MODELS_DIR / f"{name}.npz"
    z = np.load(path, allow_pickle=True)
    out: Dict[str, Any] = {k: z[k] for k in z.files}
    out["classes"] = [str(c) for c in out["classes"].tolist()]
    out["model_kind"] = str(out["model_kind"])
    out["feature_mode"] = str(out["feature_mode"])
    out["temperature"] = float(out["temperature"])
    out["ood_max_cos_dist"] = float(out["ood_max_cos_dist"])
    return out


def probe_logits(emb: np.ndarray, probe: Dict[str, Any]) -> np.ndarray:
    x = l2_norm(emb)
    if probe["model_kind"] == "linear":
        return x @ probe["coef"].T + probe["intercept"]
    h = x @ probe["w1"].T + probe["b1"]
    mean = h.mean(axis=-1, keepdims=True)
    var = h.var(axis=-1, keepdims=True)
    h = (h - mean) / np.sqrt(var + 1e-5)
    h = h * probe["ln_w"] + probe["ln_b"]
    h = gelu(h)
    return h @ probe["w2"].T + probe["b2"]


def get_probe_features(clip_emb: np.ndarray, cnx_emb: np.ndarray, feature_mode: str) -> np.ndarray:
    if feature_mode == "clip":
        return l2_norm(clip_emb)
    if feature_mode == "convnext":
        return l2_norm(cnx_emb)
    if feature_mode == "fusion":
        return l2_norm(np.concatenate([l2_norm(clip_emb), l2_norm(cnx_emb)], axis=-1))
    raise ValueError(f"Unknown feature_mode: {feature_mode}")


def extract_or_load_embeddings(
    rows: List[Dict[str, str]],
    manifest_sha: str,
    device: str,
    include_alt_clip_test: bool = True,
) -> Dict[str, np.ndarray]:
    """Extract and cache exact float32 embeddings for all 10,499 images (once)."""
    ensure_dirs()
    tag = manifest_sha[:12]
    clip_path = CACHE_DIR / f"clip_{CLIP_BACKBONE}_{tag}.npz"
    cnx_path = CACHE_DIR / f"cnx_base_{CNX_SIZE}_{tag}.npz"
    alt_path = CACHE_DIR / f"clip_{CLIP_ALT_BACKBONE}_test_{tag}.npz"

    result: Dict[str, np.ndarray] = {}

    if clip_path.exists():
        result["clip"] = np.load(clip_path)["embeddings"].astype(np.float32)
        print(f"[cache] Loaded CLIP ViT-B-32 embeddings: {result['clip'].shape}")
    else:
        import open_clip

        print(f"[extract] OpenCLIP {CLIP_BACKBONE}/{CLIP_PRETRAINED} on {device} ({len(rows)} imgs)...")
        model, _, preprocess = open_clip.create_model_and_transforms(CLIP_BACKBONE, pretrained=CLIP_PRETRAINED)
        model.eval().to(device)
        t0 = time.perf_counter()
        chunks = []
        bs = 64
        for s in range(0, len(rows), bs):
            batch = torch.stack([preprocess(load_rgb(PROJECT_ROOT / r["path"])) for r in rows[s : s + bs]]).to(device)
            with torch.no_grad():
                f = model.encode_image(batch)
                f = f / f.norm(dim=-1, keepdim=True)
            chunks.append(f.cpu().numpy().astype(np.float32))
            done = min(s + bs, len(rows))
            if done % 2048 == 0 or done == len(rows):
                print(f"  CLIP B-32 {done}/{len(rows)} ({time.perf_counter() - t0:.1f}s)")
        result["clip"] = np.concatenate(chunks, axis=0)
        np.savez_compressed(clip_path, embeddings=result["clip"])
        del model
        if device == "mps":
            torch.mps.empty_cache()

    if cnx_path.exists():
        result["cnx"] = np.load(cnx_path)["embeddings"].astype(np.float32)
        print(f"[cache] Loaded ConvNeXt-Base embeddings: {result['cnx'].shape}")
    else:
        import timm
        from torchvision import transforms

        print(f"[extract] ConvNeXt-Base ({CNX_SIZE}px) on {device} ({len(rows)} imgs)...")
        model = timm.create_model(CNX_BACKBONE, pretrained=True, num_classes=0).eval().to(device)
        tf = transforms.Compose(
            [
                transforms.Resize(int(round(CNX_SIZE / 0.875)), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(CNX_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        t0 = time.perf_counter()
        chunks = []
        bs = 32
        for s in range(0, len(rows), bs):
            batch = torch.stack([tf(load_rgb(PROJECT_ROOT / r["path"])) for r in rows[s : s + bs]]).to(device)
            with torch.no_grad():
                f = model(batch)
                f = f / f.norm(dim=-1, keepdim=True)
            chunks.append(f.cpu().numpy().astype(np.float32))
            done = min(s + bs, len(rows))
            if done % 1024 == 0 or done == len(rows):
                print(f"  ConvNeXt {done}/{len(rows)} ({time.perf_counter() - t0:.1f}s)")
        result["cnx"] = np.concatenate(chunks, axis=0)
        np.savez_compressed(cnx_path, embeddings=result["cnx"])
        del model
        if device == "mps":
            torch.mps.empty_cache()

    if include_alt_clip_test:
        test_idx = [i for i, r in enumerate(rows) if r["split"] == "test"]
        if alt_path.exists():
            result["clip_l14_test"] = np.load(alt_path)["embeddings"].astype(np.float32)
            print(f"[cache] Loaded CLIP ViT-L-14 test embeddings: {result['clip_l14_test'].shape}")
        else:
            import open_clip

            print(f"[extract] OpenCLIP {CLIP_ALT_BACKBONE}/{CLIP_ALT_PRETRAINED} test split ({len(test_idx)} imgs) on {device}...")
            model, _, preprocess = open_clip.create_model_and_transforms(CLIP_ALT_BACKBONE, pretrained=CLIP_ALT_PRETRAINED)
            model.eval().to(device)
            t0 = time.perf_counter()
            chunks = []
            bs = 32
            for s in range(0, len(test_idx), bs):
                batch_idx = test_idx[s : s + bs]
                batch = torch.stack([preprocess(load_rgb(PROJECT_ROOT / rows[i]["path"])) for i in batch_idx]).to(device)
                with torch.no_grad():
                    f = model.encode_image(batch)
                    f = f / f.norm(dim=-1, keepdim=True)
                chunks.append(f.cpu().numpy().astype(np.float32))
                done = min(s + bs, len(test_idx))
                if done % 512 == 0 or done == len(test_idx):
                    print(f"  CLIP L-14 test {done}/{len(test_idx)} ({time.perf_counter() - t0:.1f}s)")
            result["clip_l14_test"] = np.concatenate(chunks, axis=0)
            np.savez_compressed(alt_path, embeddings=result["clip_l14_test"])
            del model
            if device == "mps":
                torch.mps.empty_cache()

    return result


def compute_calibration_metrics(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> Dict[str, Any]:
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    y_true = np.asarray(y_true, dtype=np.int64)
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    corr = (preds == y_true).astype(np.float64)
    n = len(y_true)

    def _ece_ew(nb: int) -> Tuple[float, float, List[Dict[str, Any]]]:
        ece = 0.0
        mce = 0.0
        bins = []
        for i in range(nb):
            lo, hi = i / nb, (i + 1) / nb
            mask = (confs >= lo) & (confs <= hi if i == nb - 1 else confs < hi)
            cnt = int(mask.sum())
            if cnt > 0:
                ac = float(confs[mask].mean())
                acc = float(corr[mask].mean())
                gap = abs(acc - ac)
                ece += gap * (cnt / n)
                mce = max(mce, gap)
                bins.append(
                    {
                        "bin_start": round(lo, 3),
                        "bin_end": round(hi, 3),
                        "count": cnt,
                        "avg_confidence": round(ac, 4),
                        "accuracy": round(acc, 4),
                    }
                )
        return float(ece), float(mce), bins

    ece15, mce15, bins15 = _ece_ew(n_bins)
    ece10, _, bins10 = _ece_ew(10)

    # Adaptive equal-mass ECE (15 bins)
    order = np.argsort(confs)
    chunks = np.array_split(order, n_bins)
    aece = 0.0
    for ch in chunks:
        if len(ch) == 0:
            continue
        aece += abs(float(corr[ch].mean()) - float(confs[ch].mean())) * (len(ch) / n)

    idx = np.arange(n)
    nll = float(-np.mean(np.log(np.clip(probs[idx, y_true], 1e-12, 1.0))))
    onehot = np.zeros_like(probs)
    onehot[idx, y_true] = 1.0
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))

    # AURC (Area Under Risk-Coverage curve)
    desc = np.argsort(-confs)
    corr_sorted = corr[desc]
    cum_risk = 1.0 - (np.cumsum(corr_sorted) / np.arange(1, n + 1))
    aurc = float(np.mean(cum_risk))

    return {
        "accuracy": round(float(corr.mean()), 4),
        "ece_15": round(ece15, 4),
        "ece_10": round(ece10, 4),
        "adaptive_ece": round(float(aece), 4),
        "mce_15": round(mce15, 4),
        "nll": round(nll, 4),
        "brier": round(brier, 4),
        "aurc": round(aurc, 4),
        "bins_10": bins10,
        "bins_15": bins15,
    }


def compute_ood_metrics(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    n_boot: int = 500,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Higher score => more likely OOD (unknown)."""
    id_s = np.asarray(id_scores, dtype=np.float64)
    ood_s = np.asarray(ood_scores, dtype=np.float64)
    y = np.concatenate([np.zeros(len(id_s), dtype=np.int64), np.ones(len(ood_s), dtype=np.int64)])
    s = np.concatenate([id_s, ood_s])

    auroc = float(roc_auc_score(y, s))
    aupr = float(average_precision_score(y, s))
    fpr, tpr, thresholds = roc_curve(y, s)

    # FPR@95TPR (unknowns treated as positive class: TPR=0.95 unknown detection -> FPR=false rejection of ID)
    idx95 = int(np.searchsorted(tpr, 0.95, side="left"))
    idx95 = min(idx95, len(fpr) - 1)
    fpr95 = float(fpr[idx95])
    thr95 = float(thresholds[idx95]) if np.isfinite(thresholds[idx95]) else float(np.max(s))

    # Also compute Unknown False Acceptance Rate when keeping 95% of ID images (ID-TPR = 0.95)
    id_thr95 = float(np.quantile(id_s, 0.95))
    far_at_95id = float(np.mean(ood_s <= id_thr95))

    # Minimum balanced detection error: 0.5 * (FPR + (1 - TPR))
    det_err = float(np.min(0.5 * (fpr + (1.0 - tpr))))

    # Bootstrap 95% CI for AUROC
    rng = np.random.default_rng(seed)
    boot_aurocs = []
    for _ in range(n_boot):
        ii = rng.integers(0, len(id_s), len(id_s))
        oo = rng.integers(0, len(ood_s), len(ood_s))
        yb = np.concatenate([np.zeros(len(ii), dtype=np.int64), np.ones(len(oo), dtype=np.int64)])
        sb = np.concatenate([id_s[ii], ood_s[oo]])
        boot_aurocs.append(float(roc_auc_score(yb, sb)))
    ci_lo, ci_hi = np.percentile(boot_aurocs, [2.5, 97.5])

    # Downsample ROC curve for compact JSON serialization
    grid = np.linspace(0, 1, 101)
    tpr_interp = np.interp(grid, fpr, tpr)

    return {
        "auroc": round(auroc, 4),
        "auroc_ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "aupr_ood": round(aupr, 4),
        "fpr95": round(fpr95, 4),
        "far_at_95id": round(far_at_95id, 4),
        "detection_error": round(det_err, 4),
        "thr95_ood": round(thr95, 4),
        "roc_fpr": [round(float(v), 4) for v in grid],
        "roc_tpr": [round(float(v), 4) for v in tpr_interp],
    }


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def bootstrap_ci(values: Sequence[float], fn: Callable[[np.ndarray], float] = np.mean, n_boot: int = 1000, seed: int = SEED) -> List[float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    stats = [float(fn(arr[rng.integers(0, len(arr), len(arr))])) for _ in range(n_boot)]
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]
