"""Reproducible read-only dataset quality, provenance, and perceptual near-duplicate audit.

Reads data/manifest.csv and dataset/raw/ without modifying or deleting any raw files.
Outputs:
  - data/dataset_quality_report.json
  - samples/dataset_contact_sheet.jpg (visual representative grid across all classes)
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import _NearDuplicateIndex, compute_dhash, compute_rgb_thumbnail  # noqa: E402

MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
SAMPLES_DIR = PROJECT_ROOT / "samples"
OUT_JSON = PROJECT_ROOT / "data" / "dataset_quality_report.json"
OUT_GRID = PROJECT_ROOT / "samples" / "dataset_contact_sheet.jpg"


def _percentiles(values: List[int | float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {"min": 0.0, "p05": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "min": round(float(arr.min()), 2),
        "p05": round(float(np.percentile(arr, 5)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(arr.max()), 2),
        "mean": round(float(arr.mean()), 2),
    }


def build_contact_sheet(rows: List[Dict[str, str]], out_path: Path) -> Path:
    """Create a labeled contact sheet showing one real representative image per class."""
    first_by_key: Dict[Tuple[str, str], Dict[str, str]] = {}
    for r in rows:
        key = (r["domain"], r["label"])
        if key not in first_by_key:
            first_by_key[key] = r

    items = sorted(first_by_key.items())
    cols = 5
    cell_w, cell_h = 220, 210
    rows_n = (len(items) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell_w + 20, rows_n * cell_h + 60), (13, 17, 23))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (20, 18),
        f"Aperture Dataset Contact Sheet - {len(items)} classes / {len(rows):,} images (real dataset samples)",
        fill=(242, 246, 250),
    )

    for idx, ((dom, lbl), row) in enumerate(items):
        r_i, c_i = divmod(idx, cols)
        x0 = 10 + c_i * cell_w + 8
        y0 = 52 + r_i * cell_h + 6
        preview = PROJECT_ROOT / "samples" / "classes" / dom / f"{lbl}.jpg"
        img_path = preview if preview.exists() else (PROJECT_ROOT / row["path"])
        dim_label = f"{row['width']}x{row['height']}"
        split_label = "preview" if preview.exists() else row["split"]
        try:
            with Image.open(img_path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                dim_label = f"{rgb.width}x{rgb.height}"
                rgb.thumbnail((cell_w - 24, cell_h - 58), Image.BICUBIC)
                px = x0 + (cell_w - 24 - rgb.width) // 2
                py = y0 + (cell_h - 58 - rgb.height) // 2
                canvas.paste(rgb, (px, py))
        except Exception:
            draw.rectangle([x0, y0, x0 + cell_w - 24, y0 + cell_h - 58], outline=(245, 158, 11))
        draw.text((x0, y0 + cell_h - 50), f"{dom}/{lbl}", fill=(103, 232, 249))
        draw.text((x0, y0 + cell_h - 33), f"{dim_label} | {split_label}", fill=(148, 163, 184))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92)
    return out_path


def main() -> int:
    with MANIFEST_PATH.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    manifest_sha = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
    row_by_path = {r["path"]: r for r in rows}

    formats: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    extensions: Counter[str] = Counter()
    licences: Counter[str] = Counter()
    corrupted: List[Dict[str, str]] = []
    exact_dups: List[Dict[str, str]] = []
    seen_sha: Dict[str, str] = {}

    dhash_idx = _NearDuplicateIndex(threshold=2, rgb_mad_threshold=2.0)
    near_same_split: List[Dict[str, object]] = []
    near_cross_split: List[Dict[str, object]] = []
    near_cross_class: List[Dict[str, object]] = []

    dims_by_domain: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    kb_by_domain: Dict[str, List[float]] = defaultdict(list)
    counts_by_domain_label: Dict[str, Counter[str]] = defaultdict(Counter)
    split_by_domain_label: Dict[str, Dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    roads_country_class: Dict[str, Counter[str]] = defaultdict(Counter)
    crops_species_class: Dict[str, Counter[str]] = defaultdict(Counter)
    animals_origin_class: Dict[str, Counter[str]] = defaultdict(Counter)
    fruits_size_bucket: Dict[str, Counter[str]] = defaultdict(Counter)

    small_images = 0
    for r in rows:
        path = PROJECT_ROOT / r["path"]
        dom, lbl, sp = r["domain"], r["label"], r["split"]
        w, h = int(r["width"]), int(r["height"])
        extensions[path.suffix.lower()] += 1
        licences[r["licence"]] += 1
        counts_by_domain_label[dom][lbl] += 1
        split_by_domain_label[dom][lbl][sp] += 1
        dims_by_domain[dom].append((w, h))
        if w < 128 or h < 128:
            small_images += 1

        if dom == "roads":
            roads_country_class[r["species_or_source"]][lbl] += 1
        elif dom == "crops":
            crops_species_class[r["species_or_source"]][lbl] += 1
        elif dom == "animals":
            animals_origin_class[lbl][r["species_or_source"]] += 1
        elif dom == "fruits":
            fruits_size_bucket[lbl]["100x100" if (w == 100 and h == 100) else "other"] += 1

        if not path.exists():
            corrupted.append({"path": r["path"], "error": "missing"})
            continue

        kb_by_domain[dom].append(path.stat().st_size / 1024.0)
        try:
            with Image.open(path) as im:
                im.load()
                formats[str(im.format)] += 1
                modes[str(im.mode)] += 1
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                dh = compute_dhash(rgb)
                thumb = compute_rgb_thumbnail(rgb, size=32)
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
            corrupted.append({"path": r["path"], "error": f"{type(exc).__name__}: {exc}"})
            continue

        if r["sha256"] in seen_sha:
            exact_dups.append({"path": r["path"], "duplicate_of": seen_sha[r["sha256"]]})
        else:
            seen_sha[r["sha256"]] = r["path"]

        match = dhash_idx.find_match(dh, thumbnail=thumb)
        if match is not None:
            m_path, _m_cls, dist, mad = match
            mr = row_by_path[m_path]
            rec = {
                "path": r["path"],
                "split": sp,
                "label": f"{dom}/{lbl}",
                "match_path": m_path,
                "match_split": mr["split"],
                "match_label": f"{mr['domain']}/{mr['label']}",
                "hamming": int(dist),
                "rgb_mad": round(float(mad), 3) if mad is not None else None,
            }
            if mr["domain"] != dom or mr["label"] != lbl:
                near_cross_class.append(rec)
            if mr["split"] != sp:
                near_cross_split.append(rec)
            else:
                near_same_split.append(rec)
        else:
            dhash_idx.add(dh, r["path"], f"{dom}/{lbl}", thumbnail=thumb)

    # Check raw directory for any files not listed in manifest (ignoring hidden files like .gitkeep)
    disk_visible = {
        p.relative_to(PROJECT_ROOT).as_posix()
        for p in RAW_DIR.rglob("*")
        if p.is_file() and not p.name.startswith(".")
    }
    untracked_in_manifest = sorted(disk_visible - set(row_by_path.keys()))

    # Sample image provenance check
    sample_provenance = []
    sha_to_rows: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        sha_to_rows[r["sha256"]].append(r)
    for sp_path in sorted(SAMPLES_DIR.glob("*.jpg")):
        digest = hashlib.sha256(sp_path.read_bytes()).hexdigest()
        hits = sha_to_rows.get(digest, [])
        sample_provenance.append(
            {
                "sample_file": sp_path.relative_to(PROJECT_ROOT).as_posix(),
                "sha256": digest,
                "matched_manifest_rows": [
                    {
                        "path": h["path"],
                        "domain": h["domain"],
                        "label": h["label"],
                        "split": h["split"],
                        "species_or_source": h["species_or_source"],
                    }
                    for h in hits
                ],
            }
        )

    imbalance = {}
    domain_stats = {}
    for dom in sorted(counts_by_domain_label):
        cnts = dict(sorted(counts_by_domain_label[dom].items()))
        vals = list(cnts.values())
        imbalance[dom] = round(max(vals) / max(1, min(vals)), 4)
        ws = [x[0] for x in dims_by_domain[dom]]
        hs = [x[1] for x in dims_by_domain[dom]]
        domain_stats[dom] = {
            "total": sum(vals),
            "num_classes": len(cnts),
            "imbalance_ratio": imbalance[dom],
            "class_counts": cnts,
            "class_split_counts": {lbl: dict(split_by_domain_label[dom][lbl]) for lbl in sorted(cnts)},
            "width_stats": _percentiles(ws),
            "height_stats": _percentiles(hs),
            "file_kb_stats": _percentiles(kb_by_domain[dom]),
        }

    contact_sheet = build_contact_sheet(rows, OUT_GRID)

    report = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest_sha,
        "source": "scripts/audit_dataset.py",
        "totals": {
            "manifest_images": len(rows),
            "disk_visible_files": len(disk_visible),
            "untracked_in_manifest": len(untracked_in_manifest),
            "corrupted_or_missing": len(corrupted),
            "small_images_under_128px": small_images,
            "exact_sha256_duplicates": len(exact_dups),
            "near_dup_same_split": len(near_same_split),
            "near_dup_cross_split": len(near_cross_split),
            "near_dup_cross_class": len(near_cross_class),
        },
        "formats": dict(formats),
        "color_modes": dict(modes),
        "extensions": dict(extensions),
        "licences": dict(licences),
        "imbalance_ratios": imbalance,
        "domains": domain_stats,
        "shortcuts_crosstabs": {
            "roads_country_by_class": {k: dict(sorted(v.items())) for k, v in sorted(roads_country_class.items())},
            "crops_species_by_class": {k: dict(sorted(v.items())) for k, v in sorted(crops_species_class.items())},
            "animals_class_by_origin": {k: dict(sorted(v.items())) for k, v in sorted(animals_origin_class.items())},
            "fruits_class_by_size": {k: dict(sorted(v.items())) for k, v in sorted(fruits_size_bucket.items())},
        },
        "corrupted_examples": corrupted[:25],
        "near_dup_cross_split_examples": near_cross_split[:25],
        "near_dup_cross_class_examples": near_cross_class[:25],
        "near_dup_same_split_examples": near_same_split[:25],
        "sample_provenance": sample_provenance,
        "contact_sheet": str(contact_sheet.relative_to(PROJECT_ROOT)),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["totals"], indent=2))
    print(f"Wrote {OUT_JSON} and {contact_sheet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
