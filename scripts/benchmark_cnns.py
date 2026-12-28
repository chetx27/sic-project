"""Benchmark 5 classic CNN backbones on the exact same leak-free group splits.

Compares:
  1. mobilenetv2_100          (MobileNetV2)
  2. mobilenetv3_large_100    (MobileNetV3-Large)
  3. efficientnet_b0          (EfficientNetB0)
  4. resnet50                 (ResNet50)
  5. densenet121              (DenseNet121)

Runtime note: TensorFlow is not installed in the local Python 3.11 macOS x86_64
environment, so this script runs in PyTorch + timm on Apple Silicon MPS (CUDA/CPU
fallback). Each backbone runs Stage-1-equivalent transfer learning: frozen pretrained
ImageNet features (224x224, cached under .cache/) + class-balanced regularized linear
head tuned on validation macro-F1 + validation-only temperature scaling. Test metrics
are computed once on the untouched test split and never leaked into model selection.

Outputs:
  - data/cnn_benchmark.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import timm
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import bootstrap_metric_ci, fit_temperature, softmax  # noqa: E402

MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"
CACHE_DIR = PROJECT_ROOT / ".cache"
OUT_JSON = PROJECT_ROOT / "data" / "cnn_benchmark.json"

SEED = 42
IMAGE_SIZE = 224
C_GRID = (0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)

BACKBONES: List[Dict[str, str]] = [
    {"id": "mobilenetv2_100", "label": "MobileNetV2"},
    {"id": "mobilenetv3_large_100", "label": "MobileNetV3-Large"},
    {"id": "efficientnet_b0", "label": "EfficientNetB0"},
    {"id": "resnet50", "label": "ResNet50"},
    {"id": "densenet121", "label": "DenseNet121"},
]


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im)
        if img.mode in ("RGBA", "LA"):
            bg = Image.new("RGB", img.size, (12, 16, 22))
            bg.paste(img.convert("RGB"), mask=img.split()[-1])
            return bg
        return img.convert("RGB") if img.mode != "RGB" else img.copy()


def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)


def measure_latency_ms(model: torch.nn.Module, device: str, size: int = IMAGE_SIZE, runs: int = 15) -> float:
    """Measure warm single-image forward latency in ms on `device`."""
    dummy = torch.randn(1, 3, size, size, device=device)
    with torch.no_grad():
        for _ in range(3):
            _ = model(dummy)
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy)
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t0) * 1000.0
    return round(elapsed / runs, 2)


def compute_ece_nll_brier(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10):
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true).astype(np.float64)
    n = len(y_true)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += abs(float(correct[mask].mean()) - float(confs[mask].mean())) * (cnt / n)
    rows = np.arange(n)
    nll = float(-np.mean(np.log(np.clip(probs[rows, y_true], 1e-12, 1.0))))
    oh = np.zeros_like(probs)
    oh[rows, y_true] = 1.0
    brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))
    return round(float(ece), 4), round(nll, 4), round(brier, 4)


def extract_backbone_embeddings(
    backbone_id: str,
    rows: List[Dict[str, str]],
    device: str,
    manifest_tag: str,
) -> Dict[str, object]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"cnn_{backbone_id}_{IMAGE_SIZE}_{manifest_tag}.npz"

    model = timm.create_model(backbone_id, pretrained=True, num_classes=0).eval()
    data_cfg = timm.data.resolve_model_data_config(model)
    mean = tuple(float(v) for v in data_cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(v) for v in data_cfg.get("std", (0.229, 0.224, 0.225)))

    params = sum(p.numel() for p in model.parameters())
    fp32_mb = round((params * 4) / (1024.0 * 1024.0), 2)

    # Measure CPU and active-device warm single-image latency
    cpu_ms = measure_latency_ms(model.to("cpu"), "cpu", runs=8)
    dev_ms = cpu_ms
    if device != "cpu":
        dev_ms = measure_latency_ms(model.to(device), device, runs=15)

    if cache_path.exists():
        emb = np.load(cache_path)["embeddings"].astype(np.float32)
        print(f"  [cache] {backbone_id}: {emb.shape}, params={params/1e6:.2f}M, {device}={dev_ms:.2f}ms, cpu={cpu_ms:.2f}ms")
        return {
            "embeddings": emb,
            "params": int(params),
            "fp32_size_mb": fp32_mb,
            "device_latency_ms": dev_ms,
            "cpu_latency_ms": cpu_ms,
            "extract_seconds": 0.0,
        }

    tf = transforms.Compose(
        [
            transforms.Resize(int(round(IMAGE_SIZE / 0.875)), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    bs = 64
    out = []
    t0 = time.perf_counter()
    print(f"  [extract] {backbone_id} on {device} (params={params/1e6:.2f}M, {fp32_mb:.1f} MB fp32)...")
    for s in range(0, len(rows), bs):
        batch = torch.stack([tf(load_rgb(PROJECT_ROOT / r["path"])) for r in rows[s : s + bs]]).to(device)
        with torch.no_grad():
            feat = model(batch)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        out.append(feat.cpu().numpy().astype(np.float32))
        done = min(s + bs, len(rows))
        if done % 2560 == 0 or done == len(rows):
            print(f"    {done}/{len(rows)} ({time.perf_counter() - t0:.1f}s)")
    elapsed = round(time.perf_counter() - t0, 1)
    emb = l2_norm(np.concatenate(out, axis=0)).astype(np.float32)
    np.savez_compressed(cache_path, embeddings=emb)
    return {
        "embeddings": emb,
        "params": int(params),
        "fp32_size_mb": fp32_mb,
        "device_latency_ms": dev_ms,
        "cpu_latency_ms": cpu_ms,
        "extract_seconds": elapsed,
    }


def eval_domain(emb: np.ndarray, tr: List[int], va: List[int], te: List[int], y_tr, y_va, y_te, n_classes: int):
    best_c = C_GRID[0]
    best_vf1 = -1.0
    best_clf = None
    for c in C_GRID:
        clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=SEED)
        clf.fit(emb[tr], y_tr)
        vf1 = float(f1_score(y_va, clf.predict(emb[va]), average="macro"))
        if vf1 > best_vf1:
            best_vf1 = vf1
            best_c = c
            best_clf = clf
    assert best_clf is not None

    def _logits(x: np.ndarray) -> np.ndarray:
        lg = best_clf.decision_function(x)
        if lg.ndim == 1:
            lg = np.stack([-lg / 2.0, lg / 2.0], axis=1)
        return lg

    va_lg = _logits(emb[va])
    te_lg = _logits(emb[te])
    temp = fit_temperature(va_lg, y_va)
    raw_p = softmax(te_lg, 1.0)
    cal_p = softmax(te_lg, temp)
    preds = cal_p.argmax(axis=1)
    corr = (preds == y_te).astype(np.float64)
    acc, lo, hi = bootstrap_metric_ci(corr, seed=SEED)
    mp, mr, mf1, _ = precision_recall_fscore_support(y_te, preds, average="macro", zero_division=0)
    wp, wr, wf1, _ = precision_recall_fscore_support(y_te, preds, average="weighted", zero_division=0)
    raw_ece, raw_nll, _ = compute_ece_nll_brier(raw_p, y_te)
    cal_ece, cal_nll, brier = compute_ece_nll_brier(cal_p, y_te)

    try:
        if n_classes == 2:
            roc_auc = round(float(roc_auc_score(y_te, cal_p[:, 1])), 4)
        else:
            roc_auc = round(float(roc_auc_score(y_te, cal_p, multi_class="ovr", average="macro")), 4)
    except ValueError:
        roc_auc = None

    return {
        "best_C": best_c,
        "temperature": round(float(temp), 4),
        "feature_dim": int(emb.shape[1]),
        "val_macro_f1": round(best_vf1, 4),
        "test_accuracy": round(acc, 4),
        "test_accuracy_ci95": [round(lo, 4), round(hi, 4)],
        "macro_precision": round(float(mp), 4),
        "macro_recall": round(float(mr), 4),
        "test_macro_f1": round(float(mf1), 4),
        "weighted_precision": round(float(wp), 4),
        "weighted_recall": round(float(wr), 4),
        "weighted_f1": round(float(wf1), 4),
        "roc_auc": roc_auc,
        "ece_raw": raw_ece,
        "ece_calibrated": cal_ece,
        "nll_calibrated": cal_nll,
        "brier": brier,
    }


def main() -> int:
    device = get_device()
    with MANIFEST_PATH.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    manifest_sha = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
    manifest_tag = manifest_sha[:16]

    by_domain: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_domain[r["domain"]].append(i)

    domains_out: Dict[str, Dict[str, object]] = {d: {} for d in sorted(by_domain)}
    backbone_meta: Dict[str, Dict[str, object]] = {}

    print(f"Benchmarking {len(BACKBONES)} CNN backbones on {device} (manifest {manifest_tag}, seed={SEED})")
    for spec in BACKBONES:
        bid = spec["id"]
        pack = extract_backbone_embeddings(bid, rows, device, manifest_tag)
        emb = pack["embeddings"]
        backbone_meta[bid] = {
            "label": spec["label"],
            "feature_dim": int(emb.shape[1]),  # type: ignore[union-attr]
            "params": pack["params"],
            "fp32_size_mb": pack["fp32_size_mb"],
            "device_latency_ms": pack["device_latency_ms"],
            "cpu_latency_ms": pack["cpu_latency_ms"],
            "extract_seconds": pack["extract_seconds"],
        }
        for dom in sorted(by_domain):
            idxs = by_domain[dom]
            classes = sorted({rows[i]["label"] for i in idxs})
            c2i = {c: j for j, c in enumerate(classes)}
            tr = [i for i in idxs if rows[i]["split"] == "train"]
            va = [i for i in idxs if rows[i]["split"] == "validation"]
            te = [i for i in idxs if rows[i]["split"] == "test"]
            y_tr = np.array([c2i[rows[i]["label"]] for i in tr])
            y_va = np.array([c2i[rows[i]["label"]] for i in va])
            y_te = np.array([c2i[rows[i]["label"]] for i in te])
            res = eval_domain(emb, tr, va, te, y_tr, y_va, y_te, len(classes))  # type: ignore[arg-type]
            domains_out[dom][bid] = {
                "label": spec["label"],
                **res,
                "params": pack["params"],
                "fp32_size_mb": pack["fp32_size_mb"],
                "device_latency_ms": pack["device_latency_ms"],
                "cpu_latency_ms": pack["cpu_latency_ms"],
            }
            print(
                f"    [{dom:7s}] acc={res['test_accuracy']*100:5.1f}% | "
                f"mF1={res['test_macro_f1']*100:5.1f}% | AUC={res['roc_auc']} | ECE={res['ece_calibrated']:.4f}"
            )

    payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest_sha,
        "seed": SEED,
        "device_used": device,
        "image_size": IMAGE_SIZE,
        "method": (
            "Stage-1-equivalent transfer benchmark in PyTorch + timm: frozen ImageNet-pretrained CNN backbone "
            "(224x224 bicubic center-crop) + class-balanced L2 logistic regression tuned on validation macro-F1 "
            "+ validation-only temperature scaling. TensorFlow/Keras is not installed locally; full Stage-2 "
            "end-to-end fine-tuning requires GPU/Colab."
        ),
        "backbones": backbone_meta,
        "domains": domains_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
