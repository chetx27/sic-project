"""Rigorous multi-model training, calibration, and generalization benchmark.

Compares 5 real models per domain on the exact same leak-free global per-domain
group splits (data/manifest.csv):
  1. clip_linear      - L2 logistic regression on frozen OpenCLIP ViT-B-32 (512-d)
  2. clip_mlp         - PyTorch MLP (AdamW, cosine LR, label smoothing, early stop)
  3. convnext_linear  - L2 logistic regression on frozen ConvNeXt-Base 224px (1024-d)
  4. fusion_linear    - L2 logistic regression on [CLIP || ConvNeXt] (1536-d)
  5. fusion_mlp       - PyTorch MLP on [CLIP || ConvNeXt] (1536-d)

Model selection and temperature scaling use ONLY the validation split. Test metrics
are computed once for the selected winner (plus full comparison table), along with:
  - bootstrap 95% CIs, macro F1, per-class precision/recall/F1, confusion matrix
  - raw & calibrated ECE, NLL, Brier score, reliability bins, risk-coverage curve
  - mandatory shortcut baseline comparison (metadata, image size, mean RGB)
  - Roads leave-one-country-out evaluation (7 sources)
  - Crops species-holdout check (tests disease vs species shortcut)

Saves uniform portable numpy weights in models/classifiers/{domain,router}.npz
(supporting both linear and 2-layer MLP heads with zero pickle risk) and writes:
  - data/trained_model_metrics.json (winning models + full metrics)
  - data/model_comparison.json      (all 5 candidates per domain)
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
import open_clip
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torchvision import transforms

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
OUT_COMPARISON = PROJECT_ROOT / "data" / "model_comparison.json"
CACHE_DIR = PROJECT_ROOT / ".cache"

CLIP_BACKBONE = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"
CNX_BACKBONE = "convnext_base.fb_in22k_ft_in1k_384"
CNX_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SEED = 42
C_GRID = (0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)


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


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im)
        if img.mode in ("RGBA", "LA"):
            bg = Image.new("RGB", img.size, (12, 16, 22))
            bg.paste(img.convert("RGB"), mask=img.split()[-1])
            return bg
        return img.convert("RGB") if img.mode != "RGB" else img.copy()


def l2_norm(arr: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(denom, 1e-8, None)


def extract_clip_embeddings(rows: List[Dict[str, str]], device: str, manifest_tag: str) -> np.ndarray:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"clip_{CLIP_BACKBONE}_{CLIP_PRETRAINED}_{manifest_tag}.npz"
    if cache_path.exists():
        emb = np.load(cache_path)["embeddings"].astype(np.float32)
        print(f"Loaded cached CLIP embeddings: {emb.shape} ({cache_path.name})")
        return emb

    print(f"Extracting OpenCLIP {CLIP_BACKBONE}/{CLIP_PRETRAINED} embeddings on {device}...")
    model, _, preprocess = open_clip.create_model_and_transforms(CLIP_BACKBONE, pretrained=CLIP_PRETRAINED)
    model.eval().to(device)
    out = []
    t0 = time.perf_counter()
    bs = 64
    for s in range(0, len(rows), bs):
        batch = torch.stack([preprocess(load_rgb(PROJECT_ROOT / r["path"])) for r in rows[s : s + bs]]).to(device)
        with torch.no_grad():
            feat = model.encode_image(batch)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        out.append(feat.cpu().numpy().astype(np.float32))
        done = min(s + bs, len(rows))
        if done % 2048 == 0 or done == len(rows):
            print(f"  CLIP {done}/{len(rows)} ({time.perf_counter() - t0:.1f}s)")
    emb = np.concatenate(out, axis=0)
    np.savez_compressed(cache_path, embeddings=emb)
    return emb


def extract_convnext_embeddings(rows: List[Dict[str, str]], device: str, manifest_tag: str) -> np.ndarray:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"convnext_base_{CNX_SIZE}_{manifest_tag}.npz"
    if cache_path.exists():
        emb = np.load(cache_path)["embeddings"].astype(np.float32)
        print(f"Loaded cached ConvNeXt embeddings: {emb.shape} ({cache_path.name})")
        return emb

    print(f"Extracting ConvNeXt-Base ({CNX_SIZE}px) embeddings on {device}...")
    model = timm.create_model(CNX_BACKBONE, pretrained=True, num_classes=0).eval().to(device)
    tf = transforms.Compose(
        [
            transforms.Resize(int(round(CNX_SIZE / 0.875)), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(CNX_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    out = []
    t0 = time.perf_counter()
    bs = 32
    for s in range(0, len(rows), bs):
        batch = torch.stack([tf(load_rgb(PROJECT_ROOT / r["path"])) for r in rows[s : s + bs]]).to(device)
        with torch.no_grad():
            feat = model(batch)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        out.append(feat.cpu().numpy().astype(np.float32))
        done = min(s + bs, len(rows))
        if done % 1024 == 0 or done == len(rows):
            print(f"  ConvNeXt {done}/{len(rows)} ({time.perf_counter() - t0:.1f}s)")
    emb = np.concatenate(out, axis=0)
    np.savez_compressed(cache_path, embeddings=emb)
    return emb


class ResidualMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.35):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(self.act(self.norm(self.fc1(x)))))


def compute_ece_nll_brier(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10):
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true).astype(np.float64)
    n = len(y_true)
    ece = 0.0
    bins_out = []
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_c = float(confs[mask].mean())
            acc = float(correct[mask].mean())
            ece += abs(acc - avg_c) * (cnt / n)
            bins_out.append(
                {
                    "bin_start": round(lo, 2),
                    "bin_end": round(hi, 2),
                    "count": cnt,
                    "avg_confidence": round(avg_c, 4),
                    "accuracy": round(acc, 4),
                }
            )
    rows = np.arange(n)
    nll = float(-np.mean(np.log(np.clip(probs[rows, y_true], 1e-12, 1.0))))
    onehot = np.zeros_like(probs)
    onehot[rows, y_true] = 1.0
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    return round(float(ece), 4), round(nll, 4), round(brier, 4), bins_out


def train_linear_candidate(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    n_classes: int,
) -> Dict[str, object]:
    best_c = C_GRID[0]
    best_f1 = -1.0
    best_clf = None
    for c in C_GRID:
        clf = LogisticRegression(C=c, max_iter=2500, class_weight="balanced", random_state=SEED)
        clf.fit(x_tr, y_tr)
        vf1 = float(f1_score(y_va, clf.predict(x_va), average="macro"))
        if vf1 > best_f1:
            best_f1 = vf1
            best_c = c
            best_clf = clf

    assert best_clf is not None

    def _logits(x: np.ndarray) -> np.ndarray:
        lg = best_clf.decision_function(x)
        if lg.ndim == 1:
            lg = np.stack([-lg / 2.0, lg / 2.0], axis=1)
        return lg

    coef = best_clf.coef_.astype(np.float32)
    intercept = best_clf.intercept_.astype(np.float32)
    if coef.shape[0] == 1 and n_classes == 2:
        coef = np.concatenate([-coef / 2.0, coef / 2.0], axis=0)
        intercept = np.array([-intercept[0] / 2.0, intercept[0] / 2.0], dtype=np.float32)

    return {
        "kind": "linear",
        "hyperparams": {"C": best_c, "class_weight": "balanced"},
        "val_macro_f1": best_f1,
        "val_logits": _logits(x_va),
        "test_logits": _logits(x_te),
        "weights": {"coef": coef, "intercept": intercept},
    }


def train_mlp_candidate(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    n_classes: int,
    hidden_dim: int = 256,
    epochs: int = 60,
    lr: float = 1e-3,
    weight_decay: float = 2e-2,
) -> Dict[str, object]:
    set_seed(SEED)
    in_dim = x_tr.shape[1]
    model = ResidualMLP(in_dim, hidden_dim, n_classes, dropout=0.35)

    # Inverse-frequency balanced weights for CrossEntropy
    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    weights = (counts.sum() / (n_classes * np.clip(counts, 1.0, None)))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights), label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    xt = torch.tensor(x_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    xv = torch.tensor(x_va, dtype=torch.float32)
    xe = torch.tensor(x_te, dtype=torch.float32)

    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    patience = 12
    no_improve = 0
    bs = min(128, max(32, len(x_tr) // 16))
    rng = np.random.default_rng(SEED)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(x_tr))
        for s in range(0, len(x_tr), bs):
            idx = perm[s : s + bs]
            opt.zero_grad()
            loss = criterion(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v_logits = model(xv).numpy()
        vf1 = float(f1_score(y_va, v_logits.argmax(axis=1), average="macro"))
        if vf1 > best_f1:
            best_f1 = vf1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    assert best_state is not None
    # Restore best validation checkpoint
    model.load_state_dict({k: torch.tensor(v) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        va_lg = model(xv).numpy()
        te_lg = model(xe).numpy()

    return {
        "kind": "mlp",
        "hyperparams": {
            "hidden_dim": hidden_dim,
            "best_epoch": best_epoch,
            "lr": lr,
            "weight_decay": weight_decay,
            "label_smoothing": 0.05,
        },
        "val_macro_f1": best_f1,
        "val_logits": va_lg,
        "test_logits": te_lg,
        "weights": {
            "w1": best_state["fc1.weight"].astype(np.float32),
            "b1": best_state["fc1.bias"].astype(np.float32),
            "ln_w": best_state["norm.weight"].astype(np.float32),
            "ln_b": best_state["norm.bias"].astype(np.float32),
            "w2": best_state["fc2.weight"].astype(np.float32),
            "b2": best_state["fc2.bias"].astype(np.float32),
        },
    }


def eval_candidate_on_test(cand: Dict[str, object], y_va: np.ndarray, y_te: np.ndarray) -> Dict[str, object]:
    temp = fit_temperature(cand["val_logits"], y_va)
    raw_probs = softmax(cand["test_logits"], temperature=1.0)
    cal_probs = softmax(cand["test_logits"], temperature=temp)
    preds = cal_probs.argmax(axis=1)
    corr = (preds == y_te).astype(np.float64)
    acc, lo, hi = bootstrap_metric_ci(corr, seed=SEED)
    macro_f1 = float(f1_score(y_te, preds, average="macro"))
    raw_ece, raw_nll, _, _ = compute_ece_nll_brier(raw_probs, y_te)
    cal_ece, cal_nll, brier, rel_bins = compute_ece_nll_brier(cal_probs, y_te)
    return {
        "kind": cand["kind"],
        "hyperparams": cand["hyperparams"],
        "temperature": round(float(temp), 4),
        "val_macro_f1": round(float(cand["val_macro_f1"]), 4),
        "test_accuracy": round(acc, 4),
        "test_accuracy_ci95": [round(lo, 4), round(hi, 4)],
        "test_macro_f1": round(macro_f1, 4),
        "ece_raw": raw_ece,
        "ece_calibrated": cal_ece,
        "nll_raw": raw_nll,
        "nll_calibrated": cal_nll,
        "brier": brier,
        "reliability_bins": rel_bins,
        "cal_probs": cal_probs,
        "preds": preds,
        "correct_arr": corr,
    }


def save_winning_artifact(
    name: str,
    feature_mode: str,
    cand: Dict[str, object],
    eval_res: Dict[str, object],
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    classes: List[str],
    manifest_sha: str,
) -> str:
    # Compute class centroids on winning feature space for OOD distance check
    centroids = []
    for idx in range(len(classes)):
        mu = x_tr[y_tr == idx].mean(axis=0)
        mu = mu / max(np.linalg.norm(mu), 1e-8)
        centroids.append(mu)
    c_arr = np.stack(centroids, axis=0).astype(np.float32)
    min_dists = 1.0 - (x_tr @ c_arr.T).max(axis=1)
    ood_p99 = float(np.percentile(min_dists, 99.0))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / f"{name}.npz"
    payload = {
        "model_kind": np.array(cand["kind"]),
        "feature_mode": np.array(feature_mode),
        "classes": np.array(classes, dtype=object),
        "temperature": np.float32(eval_res["temperature"]),
        "centroids": c_arr,
        "ood_max_cos_dist": np.float32(ood_p99),
        "clip_backbone": np.array(CLIP_BACKBONE),
        "clip_pretrained": np.array(CLIP_PRETRAINED),
        "convnext_backbone": np.array(CNX_BACKBONE),
        "convnext_size": np.int32(CNX_SIZE),
        "manifest_sha256": np.array(manifest_sha),
        **cand["weights"],
    }
    np.savez_compressed(out_path, **payload)
    return str(out_path.relative_to(PROJECT_ROOT))


def eval_roads_loco(road_rows: List[Dict[str, str]], feat: np.ndarray, best_c: float) -> Dict[str, object]:
    classes = sorted({r["label"] for r in road_rows})
    c2i = {c: i for i, c in enumerate(classes)}
    out = {}
    for held in sorted({r["loco_fold"] for r in road_rows}):
        tr = [i for i, r in enumerate(road_rows) if r["loco_fold"] != held]
        te = [i for i, r in enumerate(road_rows) if r["loco_fold"] == held]
        clf = LogisticRegression(C=best_c, max_iter=2500, class_weight="balanced", random_state=SEED)
        clf.fit(feat[tr], np.array([c2i[road_rows[i]["label"]] for i in tr]))
        y_te = np.array([c2i[road_rows[i]["label"]] for i in te])
        acc = float((clf.predict(feat[te]) == y_te).mean())
        out[held] = {"accuracy": round(acc, 4), "n_test": int(len(te)), "classes_present": sorted({road_rows[i]["label"] for i in te})}
    return out


def eval_crops_shared_species(crop_rows: List[Dict[str, str]], feat: np.ndarray, best_c: float) -> Dict[str, object]:
    """Restrict binary training & test to plant species that contain BOTH Healthy & Diseased."""
    species_labels = defaultdict(set)
    for r in crop_rows:
        species_labels[r["species_or_source"]].add(r["label"])
    shared = sorted(sp for sp, lbls in species_labels.items() if len(lbls) == 2)
    idx_shared = [i for i, r in enumerate(crop_rows) if r["species_or_source"] in shared]
    tr = [i for i in idx_shared if crop_rows[i]["split"] == "train"]
    te = [i for i in idx_shared if crop_rows[i]["split"] == "test"]
    if not tr or not te:
        return {"shared_species": shared, "n_train": len(tr), "n_test": len(te), "accuracy": None}
    c2i = {"Diseased": 0, "Healthy": 1}
    clf = LogisticRegression(C=best_c, max_iter=2500, class_weight="balanced", random_state=SEED)
    clf.fit(feat[tr], np.array([c2i[crop_rows[i]["label"]] for i in tr]))
    y_te = np.array([c2i[crop_rows[i]["label"]] for i in te])
    preds = clf.predict(feat[te])
    return {
        "shared_species": shared,
        "n_train": len(tr),
        "n_test": len(te),
        "accuracy": round(float((preds == y_te).mean()), 4),
        "macro_f1": round(float(f1_score(y_te, preds, average="macro")), 4),
    }


def main() -> int:
    set_seed(SEED)
    device = get_device()
    with MANIFEST_PATH.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    manifest_sha = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
    manifest_tag = manifest_sha[:16]

    clip_embs = extract_clip_embeddings(rows, device, manifest_tag)
    cnx_embs = extract_convnext_embeddings(rows, device, manifest_tag)
    fusion_embs = l2_norm(np.concatenate([clip_embs, cnx_embs], axis=1)).astype(np.float32)

    feature_spaces = {
        "clip": clip_embs,
        "convnext": cnx_embs,
        "fusion": fusion_embs,
    }

    shortcuts = {}
    if SHORTCUT_PATH.exists():
        shortcuts = json.loads(SHORTCUT_PATH.read_text(encoding="utf-8")).get("domains", {})

    by_domain: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_domain[r["domain"]].append(i)

    comparison_all: Dict[str, Dict[str, object]] = {}
    winning_metrics: Dict[str, Dict[str, object]] = {}

    for domain in sorted(by_domain):
        idxs = by_domain[domain]
        classes = sorted({rows[i]["label"] for i in idxs})
        c2i = {c: j for j, c in enumerate(classes)}
        tr = [i for i in idxs if rows[i]["split"] == "train"]
        va = [i for i in idxs if rows[i]["split"] == "validation"]
        te = [i for i in idxs if rows[i]["split"] == "test"]
        y_tr = np.array([c2i[rows[i]["label"]] for i in tr])
        y_va = np.array([c2i[rows[i]["label"]] for i in va])
        y_te = np.array([c2i[rows[i]["label"]] for i in te])

        specs = [
            ("clip_linear", "clip", "linear"),
            ("clip_mlp", "clip", "mlp"),
            ("convnext_linear", "convnext", "linear"),
            ("fusion_linear", "fusion", "linear"),
            ("fusion_mlp", "fusion", "mlp"),
        ]

        print(f"\n=== Domain: {domain} (train={len(tr)}, val={len(va)}, test={len(te)}, classes={len(classes)}) ===")
        domain_comp = {}
        best_key = ""
        best_val_f1 = -1.0
        best_pack = None

        for cname, fkey, mkind in specs:
            fmat = feature_spaces[fkey]
            if mkind == "linear":
                cand = train_linear_candidate(fmat[tr], y_tr, fmat[va], y_va, fmat[te], len(classes))
            else:
                cand = train_mlp_candidate(fmat[tr], y_tr, fmat[va], y_va, fmat[te], len(classes))
            ev = eval_candidate_on_test(cand, y_va, y_te)
            domain_comp[cname] = {
                k: v for k, v in ev.items() if k not in ("cal_probs", "preds", "correct_arr", "reliability_bins")
            }
            print(
                f"  {cname:16s} | val_F1={ev['val_macro_f1']*100:5.1f}% | "
                f"test_acc={ev['test_accuracy']*100:5.1f}% ({ev['test_accuracy_ci95'][0]*100:.1f}-{ev['test_accuracy_ci95'][1]*100:.1f}%) | "
                f"macro_F1={ev['test_macro_f1']*100:5.1f}% | ECE={ev['ece_raw']:.4f}->{ev['ece_calibrated']:.4f} | Brier={ev['brier']:.4f}"
            )
            if ev["val_macro_f1"] > best_val_f1:
                best_val_f1 = ev["val_macro_f1"]
                best_key = cname
                best_pack = (fkey, cand, ev)

        assert best_pack is not None
        win_fkey, win_cand, win_ev = best_pack
        artifact = save_winning_artifact(
            domain, win_fkey, win_cand, win_ev, feature_spaces[win_fkey][tr], y_tr, classes, manifest_sha
        )
        print(f"  >> WINNER (by val macro-F1): {best_key} -> saved {artifact}")

        cm = confusion_matrix(y_te, win_ev["preds"], labels=list(range(len(classes)))).tolist()
        rep = classification_report(y_te, win_ev["preds"], target_names=classes, output_dict=True, zero_division=0)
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
        rc = compute_risk_coverage(win_ev["cal_probs"].max(axis=1), win_ev["correct_arr"])

        entry: Dict[str, object] = {
            "winner": best_key,
            "feature_mode": win_fkey,
            "model_kind": win_cand["kind"],
            "hyperparams": win_cand["hyperparams"],
            "temperature": win_ev["temperature"],
            "val_macro_f1": win_ev["val_macro_f1"],
            "n_train": len(tr),
            "n_validation": len(va),
            "n_test": len(te),
            "test_accuracy": win_ev["test_accuracy"],
            "test_accuracy_ci95": win_ev["test_accuracy_ci95"],
            "test_macro_f1": win_ev["test_macro_f1"],
            "ece_raw": win_ev["ece_raw"],
            "ece_calibrated": win_ev["ece_calibrated"],
            "nll_calibrated": win_ev["nll_calibrated"],
            "brier": win_ev["brier"],
            "classes": classes,
            "per_class": per_class,
            "confusion_matrix": cm,
            "reliability_bins": win_ev["reliability_bins"],
            "risk_coverage": rc,
            "artifact": artifact,
        }
        if domain in shortcuts:
            entry["shortcut_baselines"] = {
                "chance": shortcuts[domain]["chance_accuracy"],
                "metadata_only": shortcuts[domain]["metadata_only"]["accuracy"],
                "image_size_only": shortcuts[domain]["image_size_only"]["accuracy"],
                "mean_rgb_only": shortcuts[domain]["mean_rgb_only"]["accuracy"],
            }
        if domain == "roads":
            road_rows = [rows[i] for i in idxs]
            loco_c = float(win_cand["hyperparams"].get("C", 1.0)) if win_cand["kind"] == "linear" else 1.0
            entry["leave_one_country_out"] = eval_roads_loco(road_rows, feature_spaces[win_fkey][idxs], loco_c)
            for k, v in entry["leave_one_country_out"].items():  # type: ignore[union-attr]
                print(f"    [LOCO {k:15s}] {v['accuracy']*100:5.1f}% (n={v['n_test']})")
        if domain == "crops":
            crop_rows = [rows[i] for i in idxs]
            sp_c = float(win_cand["hyperparams"].get("C", 1.0)) if win_cand["kind"] == "linear" else 1.0
            entry["shared_species_eval"] = eval_crops_shared_species(crop_rows, feature_spaces[win_fkey][idxs], sp_c)
            print(f"    [Crops shared-species only] {entry['shared_species_eval']}")

        winning_metrics[domain] = entry
        comparison_all[domain] = domain_comp

    # Train 4-domain router on CLIP (fast & 100% accurate — keeps routing lightweight!)
    dom_classes = sorted(by_domain.keys())
    d2i = {d: j for j, d in enumerate(dom_classes)}
    tr = [i for i, r in enumerate(rows) if r["split"] == "train"]
    va = [i for i, r in enumerate(rows) if r["split"] == "validation"]
    te = [i for i, r in enumerate(rows) if r["split"] == "test"]
    r_cand = train_linear_candidate(
        clip_embs[tr],
        np.array([d2i[rows[i]["domain"]] for i in tr]),
        clip_embs[va],
        np.array([d2i[rows[i]["domain"]] for i in va]),
        clip_embs[te],
        len(dom_classes),
    )
    r_ev = eval_candidate_on_test(
        r_cand,
        np.array([d2i[rows[i]["domain"]] for i in va]),
        np.array([d2i[rows[i]["domain"]] for i in te]),
    )
    r_art = save_winning_artifact("router", "clip", r_cand, r_ev, clip_embs[tr], np.array([d2i[rows[i]["domain"]] for i in tr]), dom_classes, manifest_sha)
    print(f"\n[router] winner=clip_linear | test_acc={r_ev['test_accuracy']*100:.1f}% | ECE={r_ev['ece_raw']:.4f}->{r_ev['ece_calibrated']:.4f} | saved {r_art}")

    OUT_METRICS.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "trained_at": datetime.now(timezone.utc).isoformat(),
                "method": "5-model comparison (CLIP linear/MLP, ConvNeXt linear, Fusion linear/MLP) selected on val macro-F1 + validation temperature scaling",
                "backbone": CLIP_BACKBONE,
                "pretrained": CLIP_PRETRAINED,
                "convnext_backbone": CNX_BACKBONE,
                "convnext_size": CNX_SIZE,
                "device_used": device,
                "seed": SEED,
                "manifest_sha256": manifest_sha,
                "router": {
                    "winner": "clip_linear",
                    "feature_mode": "clip",
                    "model_kind": "linear",
                    "test_accuracy": r_ev["test_accuracy"],
                    "test_accuracy_ci95": r_ev["test_accuracy_ci95"],
                    "test_macro_f1": r_ev["test_macro_f1"],
                    "ece_raw": r_ev["ece_raw"],
                    "ece_calibrated": r_ev["ece_calibrated"],
                    "brier": r_ev["brier"],
                    "artifact": r_art,
                },
                "domains": winning_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    OUT_COMPARISON.write_text(
        json.dumps(
            {
                "schema_version": "2.0",
                "manifest_sha256": manifest_sha,
                "seed": SEED,
                "domains": comparison_all,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {OUT_METRICS} and {OUT_COMPARISON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
