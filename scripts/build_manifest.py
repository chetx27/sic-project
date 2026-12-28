"""Generate data/manifest.csv with SHA-256 hashes, provenance, group IDs, and group splits.

Read-only over dataset/raw/. Never modifies or deletes raw images.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
OUT_CSV = PROJECT_ROOT / "data" / "manifest.csv"
OUT_SUMMARY = PROJECT_ROOT / "data" / "manifest_summary.json"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42


def _parse_metadata(domain: str, label: str, filename: str, width: int, height: int) -> Dict[str, str]:
    stem = Path(filename).stem

    if domain == "roads":
        m = re.match(r"^(Czech|India|Japan|Norway|United_States|China_Drone|China_MotorBike|China)", stem, re.I)
        country = m.group(1) if m else "unknown"
        # Group by country + coarse capture stream so leave-one-country-out is exact.
        return {
            "species_or_source": country,
            "source_dataset": "RDD2022",
            "source_url": "https://github.com/sekilab/RoadDamageDetector",
            "licence": "CC-BY-SA-4.0 (verified)",
            "group_id": f"roads:{country}:{stem.split('_')[-1][:3]}",
            "loco_fold": country,
        }

    if domain == "crops":
        species = stem.split("___")[0] if "___" in stem else stem.split("_")[0]
        # PlantVillage encodes lab/capture IDs after "___" (e.g., FREC_Scab 2966).
        parts = stem.split("___")
        leaf_token = parts[2].split()[0] if len(parts) >= 3 else stem[:16]
        return {
            "species_or_source": species,
            "source_dataset": "PlantVillage",
            "source_url": "https://github.com/spMohanty/PlantVillage-Dataset",
            "licence": "CC-BY-SA-3.0 (verified)",
            "group_id": f"crops:{species}:{label}:{leaf_token}",
            "loco_fold": species,
        }

    if domain == "fruits":
        is_100 = width == 100 and height == 100
        if is_100:
            # Fruits-360 sequential rotation frames were renamed sequentially; group
            # consecutive blocks of 10 indices as a conservative anti-leakage proxy
            # until original rotation-sequence IDs are restored from upstream.
            m = re.search(r"(\d+)$", stem)
            block = int(m.group(1)) // 10 if m else 0
            return {
                "species_or_source": "fruits360_100x100",
                "source_dataset": "Fruits-360 (100x100)",
                "source_url": "https://github.com/fruits-360",
                "licence": "CC-BY-SA-4.0 (verified for Fruits-360; upstream IDs lost by rename)",
                "group_id": f"fruits:{label}:100x100_blk_{block:03d}",
                "loco_fold": "fruits360_100x100",
            }
        return {
            "species_or_source": "mixed_non_100x100",
            "source_dataset": "Unverified non-100x100 fruit photos",
            "source_url": "",
            "licence": "UNVERIFIED (exclude or replace before redistribution)",
            "group_id": f"fruits:{label}:other:{stem}",
            "loco_fold": "mixed_non_100x100",
        }

    # animals
    origin = "OIP_bing_prefix" if filename.startswith("OIP-") else "numeric_or_other"
    return {
        "species_or_source": origin,
        "source_dataset": "Animals-10",
        "source_url": "https://www.kaggle.com/datasets/alessiocorrado99/animals10",
        "licence": "UNVERIFIED_PER_IMAGE (Kaggle listing: GPL-2.0)",
        "group_id": f"animals:{label}:{stem}",
        "loco_fold": origin,
    }


def assign_group_splits(
    rows: List[Dict[str, object]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = SEED,
) -> None:
    """Assign deterministic 70/15/15 splits at group level per domain.

    Every group_id is placed into exactly one split across all labels in its domain,
    preventing cross-label group leakage while keeping per-label proportions close to
    the target ratios.
    """
    rng = random.Random(seed)
    test_ratio = max(0.0, 1.0 - train_ratio - val_ratio)
    ratios = {"train": train_ratio, "validation": val_ratio, "test": test_ratio}

    groups_by_domain: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for idx, row in enumerate(rows):
        groups_by_domain[str(row["domain"])][str(row["group_id"])].append(idx)

    for _domain, grp_map in sorted(groups_by_domain.items()):
        group_ids = sorted(grp_map.keys())
        rng.shuffle(group_ids)
        group_ids.sort(key=lambda gid: len(grp_map[gid]), reverse=True)

        domain_total = sum(len(grp_map[g]) for g in group_ids)
        split_totals: Dict[str, int] = {"train": 0, "validation": 0, "test": 0}
        label_totals: Dict[str, Counter[str]] = {
            "train": Counter(),
            "validation": Counter(),
            "test": Counter(),
        }
        domain_label_totals: Counter[str] = Counter()
        for gid in group_ids:
            for i in grp_map[gid]:
                domain_label_totals[str(rows[i]["label"])] += 1

        for gid in group_ids:
            indices = grp_map[gid]
            grp_labels = Counter(str(rows[i]["label"]) for i in indices)

            best_split = "train"
            best_score = float("inf")
            for split_name in ("train", "validation", "test"):
                r = ratios[split_name]
                if r <= 0:
                    continue
                domain_target = max(1.0, domain_total * r)
                domain_err = (split_totals[split_name] + len(indices) - domain_target) / domain_target
                label_errs = []
                for lbl, cnt in grp_labels.items():
                    target_lbl = max(1.0, domain_label_totals[lbl] * r)
                    label_errs.append((label_totals[split_name][lbl] + cnt - target_lbl) / target_lbl)
                score = domain_err + (sum(label_errs) / max(1, len(label_errs)))
                if score < best_score:
                    best_score = score
                    best_split = split_name

            split_totals[best_split] += len(indices)
            label_totals[best_split].update(grp_labels)
            for i in indices:
                rows[i]["split"] = best_split


def main() -> int:
    rows: List[Dict[str, object]] = []
    for domain_dir in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
        domain = domain_dir.name
        for cls_dir in sorted(p for p in domain_dir.iterdir() if p.is_dir()):
            label = cls_dir.name
            for img_path in sorted(cls_dir.rglob("*")):
                if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
                    continue
                raw_bytes = img_path.read_bytes()
                sha256 = hashlib.sha256(raw_bytes).hexdigest()
                with Image.open(img_path) as im:
                    width, height = im.size
                meta = _parse_metadata(domain, label, img_path.name, width, height)
                rows.append(
                    {
                        "path": img_path.relative_to(PROJECT_ROOT).as_posix(),
                        "sha256": sha256,
                        "domain": domain,
                        "label": label,
                        "species_or_source": meta["species_or_source"],
                        "width": width,
                        "height": height,
                        "source_dataset": meta["source_dataset"],
                        "source_url": meta["source_url"],
                        "licence": meta["licence"],
                        "group_id": meta["group_id"],
                        "split": "",
                        "loco_fold": meta["loco_fold"],
                    }
                )

    assign_group_splits(rows, seed=SEED)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "path",
        "sha256",
        "domain",
        "label",
        "species_or_source",
        "width",
        "height",
        "source_dataset",
        "source_url",
        "licence",
        "group_id",
        "split",
        "loco_fold",
    ]
    with OUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    manifest_hash = hashlib.sha256(OUT_CSV.read_bytes()).hexdigest()
    split_counts = dict(Counter(str(r["split"]) for r in rows))
    domain_counts = dict(Counter(str(r["domain"]) for r in rows))
    licence_counts = dict(Counter(str(r["licence"]) for r in rows))
    summary = {
        "seed": SEED,
        "total_images": len(rows),
        "manifest_sha256": manifest_hash,
        "split_counts": split_counts,
        "domain_counts": domain_counts,
        "licence_counts": licence_counts,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
