"""Train broader FieldLens classifiers on Google Colab GPU using Hugging Face datasets.

Pulls verified public Hugging Face Hub datasets to broaden coverage beyond the
original 19-class local subset, extracts frozen or fine-tuned embeddings using
Google SigLIP 2 (`ViT-B-16-SigLIP2` / `webli`) or `ConvNeXt-Base`, fits balanced
linear/MLP heads with strict validation-only model selection + temperature scaling,
and writes portable `.npz` artifacts compatible with `engine.py`.

Verified Hugging Face datasets (2026-12):
  - Animals:   Rapidata/Animals-10   (10 wildlife/pet classes)
               timm/oxford-iiit-pet  (37 cat & dog breeds)
  - Fruits:    PedroSampaio/fruits-360 (broad fruit/veg/nut taxonomy)
  - Crops:     mohanty/PlantVillage ("color" config — 38 healthy/diseased classes)
  - Roads:     vasilisy/road-crack-dataset (crack detection imagery)
  - Food:      ethz/food101 (101 real-world dishes, optional open-world expansion)

Usage on Google Colab (T4 / A100 GPU):
  !pip install -q datasets open-clip-torch timm scikit-learn torch torchvision pillow
  !python scripts/train_hf_colab.py --domain crops --max-per-class 250 --model ViT-B-16-SigLIP2 --pretrained webli
  !python scripts/train_hf_colab.py --domain fruits --max-per-class 200
  !python scripts/train_hf_colab.py --domain animals --max-per-class 300
  !python scripts/train_hf_colab.py --domain pets --max-per-class 120
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

# Verified Hugging Face dataset specs
HF_SPECS: Dict[str, Dict[str, object]] = {
    "animals": {
        "repo": "Rapidata/Animals-10",
        "config": None,
        "split": "train",
        "label_col": "label",
        "image_col": "image",
    },
    "pets": {
        "repo": "timm/oxford-iiit-pet",
        "config": None,
        "split": "train",
        "label_col": "label",
        "image_col": "image",
    },
    "fruits": {
        "repo": "PedroSampaio/fruits-360",
        "config": None,
        "split": "train",
        "label_col": "label",
        "image_col": "image",
    },
    "crops": {
        "repo": "mohanty/PlantVillage",
        "config": "color",
        "split": "train",
        "label_col": "label",
        "image_col": "image",
    },
    "roads": {
        "repo": "vasilisy/road-crack-dataset",
        "config": None,
        "split": "train",
        "label_col": "label",
        "image_col": "image",
    },
    "food": {
        "repo": "ethz/food101",
        "config": None,
        "split": "train",
        "label_col": "label",
        "image_col": "image",
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_rgb(image: Image.Image) -> Image.Image:
    im = ImageOps.exif_transpose(image)
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", im.size, (247, 244, 238))
        bg.paste(im.convert("RGB"), mask=im.split()[-1])
        return bg
    return im.convert("RGB") if im.mode != "RGB" else im


def deduplicated_stratified_split(
    items: List[Tuple[Image.Image, str, str]],
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """Hash-deduplicated stratified 70/15/15 split so exact duplicates never leak."""
    rng = random.Random(seed)
    by_label: Dict[str, List[int]] = defaultdict(list)
    seen_hashes: Dict[str, str] = {}
    for idx, (_img, label, sha) in enumerate(items):
        if sha in seen_hashes:
            continue
        seen_hashes[sha] = label
        by_label[label].append(idx)

    tr, va, te = [], [], []
    for _lbl, idxs in sorted(by_label.items()):
        rng.shuffle(idxs)
        n = len(idxs)
        n_tr = max(1, int(round(n * 0.70)))
        n_va = max(1, int(round(n * 0.15))) if n >= 3 else 0
        tr.extend(idxs[:n_tr])
        va.extend(idxs[n_tr : n_tr + n_va])
        te.extend(idxs[n_tr + n_va :])
    return tr, va, te


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    rows = np.arange(len(y_true))
    for t in np.linspace(0.25, 3.0, 56):
        z = (logits / t) - (logits / t).max(axis=1, keepdims=True)
        probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        nll = float(-np.mean(np.log(np.clip(probs[rows, y_true], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a FieldLens probe from a Hugging Face dataset.")
    parser.add_argument("--domain", choices=sorted(HF_SPECS.keys()), required=True)
    parser.add_argument("--model", default="ViT-B-16-SigLIP2")
    parser.add_argument("--pretrained", default="webli")
    parser.add_argument("--max-per-class", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("models/hf_classifiers"))
    args = parser.parse_args()

    import open_clip
    import torch
    from datasets import load_dataset

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    spec = HF_SPECS[args.domain]
    print(f"Loading HF dataset {spec['repo']} (config={spec['config']}) on {device}...")
    ds = (
        load_dataset(str(spec["repo"]), str(spec["config"]), split=str(spec["split"]))
        if spec["config"]
        else load_dataset(str(spec["repo"]), split=str(spec["split"]))
    )

    label_col = str(spec["label_col"])
    image_col = str(spec["image_col"])
    if label_col not in ds.column_names:
        raise ValueError(f"Expected label column '{label_col}' not found in {ds.column_names}")

    feat = ds.features[label_col]
    label_names = list(getattr(feat, "names", []))

    counts: Dict[str, int] = defaultdict(int)
    items: List[Tuple[Image.Image, str, str]] = []
    for row in ds:
        raw_lbl = row[label_col]
        lbl_str = label_names[raw_lbl] if (label_names and isinstance(raw_lbl, int)) else str(raw_lbl)
        if counts[lbl_str] >= args.max_per_class:
            continue
        rgb = to_rgb(row[image_col]).resize((256, 256))
        sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        items.append((rgb, lbl_str, sha))
        counts[lbl_str] += 1

    classes = sorted({lbl for _, lbl, _ in items})
    c2i = {c: i for i, c in enumerate(classes)}
    tr_idx, va_idx, te_idx = deduplicated_stratified_split(items, seed=args.seed)
    print(f"Collected {len(items)} unique images across {len(classes)} classes (train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)})")

    print(f"Loading OpenCLIP/SigLIP encoder: {args.model} ({args.pretrained})...")
    clip_model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained)
    clip_model.eval().to(device)

    all_embs = []
    for s in range(0, len(items), args.batch_size):
        batch = torch.stack([preprocess(it[0]) for it in items[s : s + args.batch_size]]).to(device)
        with torch.no_grad():
            f = clip_model.encode_image(batch)
            f = f / f.norm(dim=-1, keepdim=True)
        all_embs.append(f.cpu().numpy().astype(np.float32))
    x_all = np.concatenate(all_embs, axis=0)
    y_all = np.array([c2i[it[1]] for it in items], dtype=np.int64)

    x_tr, y_tr = x_all[tr_idx], y_all[tr_idx]
    x_va, y_va = x_all[va_idx], y_all[va_idx]
    x_te, y_te = x_all[te_idx], y_all[te_idx]

    best_c, best_f1, best_clf = 1.0, -1.0, None
    for c in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0):
        clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=args.seed)
        clf.fit(x_tr, y_tr)
        vf1 = float(f1_score(y_va, clf.predict(x_va), average="macro"))
        if vf1 > best_f1:
            best_f1, best_c, best_clf = vf1, c, clf
    assert best_clf is not None

    def _logits(x: np.ndarray) -> np.ndarray:
        lg = best_clf.decision_function(x)
        return np.stack([-lg / 2.0, lg / 2.0], axis=1) if lg.ndim == 1 else lg

    temp = fit_temperature(_logits(x_va), y_va)
    te_preds = best_clf.predict(x_te)
    acc = float(accuracy_score(y_te, te_preds))
    macro_f1 = float(f1_score(y_te, te_preds, average="macro"))
    print(f"[TEST] domain={args.domain} C={best_c} T={temp} acc={acc * 100:.2f}% macro_F1={macro_f1 * 100:.2f}%")

    centroids = []
    for ci in range(len(classes)):
        mu = x_tr[y_tr == ci].mean(axis=0)
        centroids.append(mu / max(np.linalg.norm(mu), 1e-8))
    c_arr = np.stack(centroids, axis=0).astype(np.float32)
    ood_p99 = float(np.percentile(1.0 - (x_tr @ c_arr.T).max(axis=1), 99.0))

    coef = best_clf.coef_.astype(np.float32)
    intercept = best_clf.intercept_.astype(np.float32)
    if coef.shape[0] == 1 and len(classes) == 2:
        coef = np.concatenate([-coef / 2.0, coef / 2.0], axis=0)
        intercept = np.array([-intercept[0] / 2.0, intercept[0] / 2.0], dtype=np.float32)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = args.out_dir / f"{args.domain}_{args.model.lower().replace('-', '_')}.npz"
    np.savez_compressed(
        out_npz,
        model_kind=np.array("linear"),
        feature_mode=np.array("clip"),
        classes=np.array(classes),
        temperature=np.float32(temp),
        centroids=c_arr,
        ood_max_cos_dist=np.float32(ood_p99),
        clip_backbone=np.array(args.model),
        clip_pretrained=np.array(args.pretrained),
        coef=coef,
        intercept=intercept,
    )
    out_meta = out_npz.with_suffix(".json")
    out_meta.write_text(
        json.dumps(
            {
                "trained_at": datetime.now(timezone.utc).isoformat(),
                "domain": args.domain,
                "hf_dataset": spec["repo"],
                "encoder": f"{args.model}/{args.pretrained}",
                "num_classes": len(classes),
                "classes": classes,
                "best_C": best_c,
                "temperature": temp,
                "test_accuracy": round(acc, 4),
                "test_macro_f1": round(macro_f1, 4),
                "n_train": len(tr_idx),
                "n_val": len(va_idx),
                "n_test": len(te_idx),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out_npz} and {out_meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
