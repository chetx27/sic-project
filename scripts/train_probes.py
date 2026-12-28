"""Train real, calibrated, leak-free linear-probe classifiers on frozen OpenCLIP embeddings.

Reads data/manifest.csv (global per-domain group splits), extracts L2-normalized
ViT-B-32 (laion2b_s34b_b79k) embeddings on MPS/CUDA/CPU using the exact same RGB
preprocessing as engine.py, tunes regularization C and temperature scaling strictly
on validation data, evaluates once on test data (plus roads leave-one-country-out),
saves portable weights under models/classifiers/*.npz, and writes full metrics to
data/trained_model_metrics.json.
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
from typing import Dict, List, Tuple

import numpy as np
import open_clip
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import (  # noqa: E402
    bootstrap_metric_ci,
    compute_risk_coverage,
    fit_temperature,
    softmax,
)

MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"
SHORTCUT_PATH = PROJECT_ROOT / "data" / "shortcut_baselines.json"
MODELS_DIR = PROJECT_ROOT / "models" / "classifiers"
OUT_METRICS = PROJECT_ROOT / "data" / "trained_model_metrics.json"
CACHE_DIR = PROJECT_ROOT / ".cache"

BACKBONE = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"
SEED = 42
BATCH_SIZE = 64
C_GRID = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)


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


def extract_all_embeddings(rows: List[Dict[str, str]], device: str) -> np.ndarray:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest_sha = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()[:16]
    cache_path = CACHE_DIR / f"clip_{BACKBONE}_{PRETRAINED}_{manifest_sha}.npz"
    if cache_path.exists():
        data = np.load(cache_path)
        print(f"Loaded cached embeddings from {cache_path}: {data['embeddings'].shape}")
        return data["embeddings"].astype(np.float32)

    print(f"Loading OpenCLIP {BACKBONE}/{PRETRAINED} on {device}...")
    model, _, preprocess = open_clip.create_model_and_transforms(BACKBONE, pretrained=PRETRAINED)
    model.eval()
    model.to(device)

    embs: List[np.ndarray] = []
    t0 = time.perf_counter()
    n = len(rows)
    for start in range(0, n, BATCH_SIZE):
        batch_rows = rows[start : start + BATCH_SIZE]
        tensors = [preprocess(load_rgb(PROJECT_ROOT / r["path"])) for r in batch_rows]
        batch = torch.stack(tensors, dim=0).to(device)
        with torch.no_grad():
            feat = model.encode_image(batch)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        embs.append(feat.cpu().numpy().astype(np.float32))
        done = min(start + BATCH_SIZE, n)
        if done % 1024 == 0 or done == n:
            elapsed = time.perf_counter() - t0
            print(f"  Embedded {done}/{n} images ({elapsed:.1f}s)")

    all_embs = np.concatenate(embs, axis=0)
    np.savez_compressed(cache_path, embeddings=all_embs)
    print(f"Saved embedding cache to {cache_path}")
    return all_embs


def compute_ece_and_bins(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> Tuple[float, List[Dict[str, float]]]:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true).astype(np.float64)
    n = len(y_true)
    ece = 0.0
    bins_out: List[Dict[str, float]] = []
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(confs[mask].mean())
            acc = float(correct[mask].mean())
            ece += abs(acc - avg_conf) * (cnt / n)
            bins_out.append(
                {
                    "bin_start": round(lo, 2),
                    "bin_end": round(hi, 2),
                    "count": cnt,
                    "avg_confidence": round(avg_conf, 4),
                    "accuracy": round(acc, 4),
                }
            )
    return round(float(ece), 4), bins_out


def fit_probe_and_eval(
    name: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    classes: List[str],
    manifest_sha: str,
) -> Dict[str, object]:
    best_c = C_GRID[0]
    best_val_f1 = -1.0
    best_clf: LogisticRegression | None = None

    for c in C_GRID:
        clf = LogisticRegression(C=c, max_iter=2000, random_state=SEED)
        clf.fit(x_tr, y_tr)
        val_pred = clf.predict(x_va)
        vf1 = float(f1_score(y_va, val_pred, average="macro"))
        if vf1 > best_val_f1:
            best_val_f1 = vf1
            best_c = c
            best_clf = clf

    assert best_clf is not None
    # Fit temperature scaling strictly on validation logits
    val_logits = best_clf.decision_function(x_va)
    if val_logits.ndim == 1:
        val_logits = np.stack([-val_logits / 2.0, val_logits / 2.0], axis=1)
    temperature = fit_temperature(val_logits, y_va)

    # Evaluate once on held-out test split
    test_logits = best_clf.decision_function(x_te)
    if test_logits.ndim == 1:
        test_logits = np.stack([-test_logits / 2.0, test_logits / 2.0], axis=1)

    raw_probs = softmax(test_logits, temperature=1.0)
    cal_probs = softmax(test_logits, temperature=temperature)
    preds = cal_probs.argmax(axis=1)
    correct_arr = (preds == y_te).astype(np.float64)

    acc, acc_ci_lo, acc_ci_hi = bootstrap_metric_ci(correct_arr, seed=SEED)
    macro_f1 = float(f1_score(y_te, preds, average="macro"))
    raw_ece, _ = compute_ece_and_bins(raw_probs, y_te)
    cal_ece, rel_bins = compute_ece_and_bins(cal_probs, y_te)
    cm = confusion_matrix(y_te, preds, labels=list(range(len(classes)))).tolist()
    rep = classification_report(y_te, preds, target_names=classes, output_dict=True, zero_division=0)
    per_class = [
        {
            "class_name": c,
            "precision": round(float(rep[c]["precision"]), 4),
            "recall": round(float(rep[c]["recall"]), 4),
            "f1": round(float(rep[c]["f1-score"]), 4),
            "support": int(rep[c]["support"]),
        }
        for c in classes
    ]

    # Risk-coverage curve (using calibrated max prob)
    rc = compute_risk_coverage(cal_probs.max(axis=1), correct_arr)

    # Class centroids & 99th-percentile training cosine distance for OOD flagging
    centroids = []
    for idx in range(len(classes)):
        mu = x_tr[y_tr == idx].mean(axis=0)
        mu = mu / max(np.linalg.norm(mu), 1e-8)
        centroids.append(mu)
    centroids_arr = np.stack(centroids, axis=0).astype(np.float32)
    train_sims = x_tr @ centroids_arr.T
    train_min_dists = 1.0 - train_sims.max(axis=1)
    ood_max_cos_dist = float(np.percentile(train_min_dists, 99.0))

    # Expand binary coef/intercept to 2-row multiclass format so inference is uniform
    coef = best_clf.coef_.astype(np.float32)
    intercept = best_clf.intercept_.astype(np.float32)
    if coef.shape[0] == 1 and len(classes) == 2:
        coef = np.concatenate([-coef / 2.0, coef / 2.0], axis=0)
        intercept = np.array([-intercept[0] / 2.0, intercept[0] / 2.0], dtype=np.float32)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = MODELS_DIR / f"{name}.npz"
    np.savez_compressed(
        out_npz,
        coef=coef,
        intercept=intercept,
        classes=np.array(classes, dtype=object),
        temperature=np.float32(temperature),
        centroids=centroids_arr,
        ood_max_cos_dist=np.float32(ood_max_cos_dist),
        backbone=np.array(BACKBONE),
        pretrained=np.array(PRETRAINED),
        manifest_sha256=np.array(manifest_sha),
    )

    print(
        f"[{name:8s}] C={best_c:<4} T={temperature:.3f} | "
        f"val_F1={best_val_f1*100:5.1f}% | "
        f"test_acc={acc*100:5.1f}% ({acc_ci_lo*100:.1f}-{acc_ci_hi*100:.1f}%) | "
        f"macro_F1={macro_f1*100:5.1f}% | ECE={raw_ece:.4f}->{cal_ece:.4f} | saved {out_npz.name}"
    )

    return {
        "best_c": best_c,
        "temperature": round(float(temperature), 4),
        "val_macro_f1": round(best_val_f1, 4),
        "n_train": int(len(y_tr)),
        "n_validation": int(len(y_va)),
        "n_test": int(len(y_te)),
        "test_accuracy": round(acc, 4),
        "test_accuracy_ci95": [round(float(acc_ci_lo), 4), round(float(acc_ci_hi), 4)],
        "test_macro_f1": round(macro_f1, 4),
        "ece_raw": raw_ece,
        "ece_calibrated": cal_ece,
        "ood_max_cos_dist_p99": round(ood_max_cos_dist, 4),
        "classes": classes,
        "per_class": per_class,
        "confusion_matrix": cm,
        "reliability_bins": rel_bins,
        "risk_coverage": rc,
        "artifact": str(out_npz.relative_to(PROJECT_ROOT)),
    }


def eval_roads_loco_probe(
    rows: List[Dict[str, str]],
    embs: np.ndarray,
    best_c: float,
) -> Dict[str, object]:
    classes = sorted({r["label"] for r in rows})
    c2i = {c: i for i, c in enumerate(classes)}
    countries = sorted({r["loco_fold"] for r in rows})
    results = {}
    for held_out in countries:
        tr_idx = [i for i, r in enumerate(rows) if r["loco_fold"] != held_out]
        te_idx = [i for i, r in enumerate(rows) if r["loco_fold"] == held_out]
        xtr, ytr = embs[tr_idx], np.array([c2i[rows[i]["label"]] for i in tr_idx])
        xte, yte = embs[te_idx], np.array([c2i[rows[i]["label"]] for i in te_idx])
        clf = LogisticRegression(C=best_c, max_iter=2000, random_state=SEED)
        clf.fit(xtr, ytr)
        preds = clf.predict(xte)
        acc = float((preds == yte).mean())
        present = sorted({rows[i]["label"] for i in te_idx})
        results[held_out] = {
            "accuracy": round(acc, 4),
            "n_test": int(len(te_idx)),
            "classes_present": present,
        }
        print(f"  [roads LOCO {held_out:15s}] acc={acc*100:5.1f}% (n={len(te_idx)}, classes={present})")
    return results


def main() -> int:
    device = get_device()
    with MANIFEST_PATH.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    manifest_sha = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()

    embs = extract_all_embeddings(rows, device)

    # Load shortcut baselines for side-by-side comparison
    shortcuts = {}
    if SHORTCUT_PATH.exists():
        shortcuts = json.loads(SHORTCUT_PATH.read_text(encoding="utf-8")).get("domains", {})

    domain_metrics: Dict[str, object] = {}
    by_domain: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_domain[r["domain"]].append(i)

    for domain in sorted(by_domain):
        idxs = by_domain[domain]
        classes = sorted({rows[i]["label"] for i in idxs})
        c2i = {c: j for j, c in enumerate(classes)}
        tr = [i for i in idxs if rows[i]["split"] == "train"]
        va = [i for i in idxs if rows[i]["split"] == "validation"]
        te = [i for i in idxs if rows[i]["split"] == "test"]
        res = fit_probe_and_eval(
            name=domain,
            x_tr=embs[tr],
            y_tr=np.array([c2i[rows[i]["label"]] for i in tr]),
            x_va=embs[va],
            y_va=np.array([c2i[rows[i]["label"]] for i in va]),
            x_te=embs[te],
            y_te=np.array([c2i[rows[i]["label"]] for i in te]),
            classes=classes,
            manifest_sha=manifest_sha,
        )
        if domain in shortcuts:
            res["shortcut_baselines"] = {
                "chance": shortcuts[domain]["chance_accuracy"],
                "metadata_only": shortcuts[domain]["metadata_only"]["accuracy"],
                "image_size_only": shortcuts[domain]["image_size_only"]["accuracy"],
                "mean_rgb_only": shortcuts[domain]["mean_rgb_only"]["accuracy"],
            }
        if domain == "roads":
            road_rows = [rows[i] for i in idxs]
            res["leave_one_country_out"] = eval_roads_loco_probe(road_rows, embs[idxs], float(res["best_c"]))
        domain_metrics[domain] = res

    # Also train the 4-domain router probe
    dom_classes = sorted(by_domain.keys())
    d2i = {d: j for j, d in enumerate(dom_classes)}
    tr = [i for i, r in enumerate(rows) if r["split"] == "train"]
    va = [i for i, r in enumerate(rows) if r["split"] == "validation"]
    te = [i for i, r in enumerate(rows) if r["split"] == "test"]
    router_metrics = fit_probe_and_eval(
        name="router",
        x_tr=embs[tr],
        y_tr=np.array([d2i[rows[i]["domain"]] for i in tr]),
        x_va=embs[va],
        y_va=np.array([d2i[rows[i]["domain"]] for i in va]),
        x_te=embs[te],
        y_te=np.array([d2i[rows[i]["domain"]] for i in te]),
        classes=dom_classes,
        manifest_sha=manifest_sha,
    )

    payload = {
        "schema_version": "1.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "method": "L2-regularized linear probe on frozen OpenCLIP embeddings + validation temperature scaling",
        "backbone": BACKBONE,
        "pretrained": PRETRAINED,
        "device_used": device,
        "seed": SEED,
        "manifest_sha256": manifest_sha,
        "router": router_metrics,
        "domains": domain_metrics,
    }
    OUT_METRICS.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_METRICS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
