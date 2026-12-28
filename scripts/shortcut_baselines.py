"""Compute REAL shortcut baselines on data/manifest.csv and dataset/raw/.

Measures how accurately trivial non-semantic cues predict each domain's label:
  1. metadata_only   (country prefix for roads, species for crops, OIP/numeric for animals, source for fruits)
  2. image_size_only (width, height, aspect ratio)
  3. mean_rgb_only   (mean & std of R, G, B channels)

Also evaluates roads leave-one-country-out majority-class accuracy.
Outputs web/public/metrics/shortcut_baselines.json with bootstrap 95% CIs.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"
OUT_JSON = PROJECT_ROOT / "web" / "public" / "metrics" / "shortcut_baselines.json"
SEED = 42


def bootstrap_ci(correct: np.ndarray, n_boot: int = 1000, seed: int = SEED) -> List[float]:
    rng = np.random.default_rng(seed)
    n = len(correct)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = float(correct[idx].mean())
    low, high = np.percentile(means, [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def compute_rgb_features(path: Path) -> List[float]:
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((64, 64), Image.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    means = arr.mean(axis=(0, 1))
    stds = arr.std(axis=(0, 1))
    return [float(x) for x in np.concatenate([means, stds])]


def fit_eval_logistic(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray, seed: int = SEED) -> Dict[str, object]:
    scaler = StandardScaler()
    xtr = scaler.fit_transform(x_train)
    xte = scaler.transform(x_test)
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(xtr, y_train)
    preds = clf.predict(xte)
    correct = (preds == y_test).astype(np.float64)
    return {
        "accuracy": round(float(correct.mean()), 4),
        "ci95": bootstrap_ci(correct),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }


def eval_metadata_baseline(rows: List[Dict[str, str]]) -> Dict[str, object]:
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    xtr = enc.fit_transform([[r["species_or_source"]] for r in train])
    xte = enc.transform([[r["species_or_source"]] for r in test])
    classes = sorted({r["label"] for r in rows})
    c2i = {c: i for i, c in enumerate(classes)}
    ytr = np.array([c2i[r["label"]] for r in train])
    yte = np.array([c2i[r["label"]] for r in test])
    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    clf.fit(xtr, ytr)
    correct = (clf.predict(xte) == yte).astype(np.float64)
    return {
        "accuracy": round(float(correct.mean()), 4),
        "ci95": bootstrap_ci(correct),
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
    }


def eval_roads_loco(rows: List[Dict[str, str]]) -> Dict[str, object]:
    countries = sorted({r["loco_fold"] for r in rows})
    per_country = {}
    for held_out in countries:
        train = [r for r in rows if r["loco_fold"] != held_out]
        test = [r for r in rows if r["loco_fold"] == held_out]
        counts: Dict[str, int] = defaultdict(int)
        for r in train:
            counts[r["label"]] += 1
        majority = max(counts, key=counts.get)  # type: ignore[arg-type]
        correct = np.array([1.0 if r["label"] == majority else 0.0 for r in test])
        per_country[held_out] = {
            "majority_pred": majority,
            "accuracy": round(float(correct.mean()), 4),
            "n_test": int(len(test)),
        }
    return per_country


def main() -> int:
    by_domain: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    with MANIFEST_PATH.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            by_domain[row["domain"]].append(row)

    manifest_sha = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
    results: Dict[str, object] = {}

    for domain in sorted(by_domain):
        rows = by_domain[domain]
        classes = sorted({r["label"] for r in rows})
        c2i = {c: i for i, c in enumerate(classes)}
        chance = round(1.0 / len(classes), 4)

        train = [r for r in rows if r["split"] == "train"]
        test = [r for r in rows if r["split"] == "test"]
        y_train = np.array([c2i[r["label"]] for r in train])
        y_test = np.array([c2i[r["label"]] for r in test])

        # Image-size baseline
        sz_train = np.array([[float(r["width"]), float(r["height"]), float(r["width"]) / max(1.0, float(r["height"]))] for r in train])
        sz_test = np.array([[float(r["width"]), float(r["height"]), float(r["width"]) / max(1.0, float(r["height"]))] for r in test])
        size_res = fit_eval_logistic(sz_train, y_train, sz_test, y_test)

        # Mean RGB colour baseline
        rgb_train = np.array([compute_rgb_features(PROJECT_ROOT / r["path"]) for r in train])
        rgb_test = np.array([compute_rgb_features(PROJECT_ROOT / r["path"]) for r in test])
        rgb_res = fit_eval_logistic(rgb_train, y_train, rgb_test, y_test)

        # Metadata-only baseline
        meta_res = eval_metadata_baseline(rows)

        entry: Dict[str, object] = {
            "num_classes": len(classes),
            "chance_accuracy": chance,
            "metadata_only": meta_res,
            "image_size_only": size_res,
            "mean_rgb_only": rgb_res,
        }
        if domain == "roads":
            entry["leave_one_country_out_majority"] = eval_roads_loco(rows)

        results[domain] = entry
        print(
            f"[{domain}] chance={chance:.3f} | meta={meta_res['accuracy']:.3f} | "
            f"size={size_res['accuracy']:.3f} | rgb={rgb_res['accuracy']:.3f}"
        )

    payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest_sha,
        "seed": SEED,
        "source": "scripts/shortcut_baselines.py",
        "domains": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
