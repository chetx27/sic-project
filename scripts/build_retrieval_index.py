"""Build a training-split-only OpenCLIP ViT-B-32 retrieval index for similar-image lookup.

Strictly excludes validation and test splits to guarantee zero evaluation leakage.
Stores float16 L2-normalized embeddings (~7.2 MB) and metadata arrays without pickle.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"
CACHE_DIR = PROJECT_ROOT / ".cache"
OUT_INDEX = PROJECT_ROOT / "models" / "retrieval_index.npz"
OUT_META = PROJECT_ROOT / "models" / "retrieval_meta.json"

CLIP_BACKBONE = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"


def main() -> int:
    with MANIFEST_PATH.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    manifest_sha = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
    cache_path = CACHE_DIR / f"clip_{CLIP_BACKBONE}_{CLIP_PRETRAINED}_{manifest_sha[:16]}.npz"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Cached CLIP embeddings not found at {cache_path}. Run scripts/train_proper.py first."
        )

    all_emb = np.load(cache_path)["embeddings"].astype(np.float32)
    assert len(all_emb) == len(rows), "Embedding count mismatch vs manifest.csv"

    train_idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    train_emb = all_emb[train_idx].astype(np.float16)
    paths = [rows[i]["path"] for i in train_idx]
    domains = [rows[i]["domain"] for i in train_idx]
    labels = [rows[i]["label"] for i in train_idx]
    sources = [rows[i]["species_or_source"] for i in train_idx]

    OUT_INDEX.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_INDEX, embeddings=train_emb)
    OUT_META.write_text(
        json.dumps(
            {
                "backbone": CLIP_BACKBONE,
                "pretrained": CLIP_PRETRAINED,
                "manifest_sha256": manifest_sha,
                "split": "train_only",
                "count": len(train_idx),
                "paths": paths,
                "domains": domains,
                "labels": labels,
                "sources": sources,
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    print(
        f"Wrote {OUT_INDEX} ({OUT_INDEX.stat().st_size/1024/1024:.2f} MB) & "
        f"{OUT_META} ({OUT_META.stat().st_size/1024:.1f} KB) for {len(train_idx)} train images."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
