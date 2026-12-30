"""Dataset intelligence and verifiable metadata extraction for FieldLens.

Parses data/manifest.csv cleanly without inventing ground-truth labels:
- Extracts verifiable PlantVillage 'species × condition' sub-labels from exact
  'Species___Condition__UUID' filename patterns in crops.
- Exposes roads country/source distribution and fruits 100×100 vs non-100×100 breakdown.
- Supports interactive filtering and real local image gallery lookups.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_CSV = PROJECT_ROOT / "data" / "manifest.csv"
QUALITY_REPORT_JSON = PROJECT_ROOT / "data" / "dataset_quality_report.json"


@dataclass(frozen=True)
class DatasetRecord:
    path: str
    domain: str
    label: str
    species_or_source: str
    width: int
    height: int
    source_dataset: str
    licence: str
    split: str
    loco_fold: str
    sub_label: Optional[str]  # Verified PlantVillage species × condition when available
    resolution_tier: str


def extract_plantvillage_sublabel(rel_path: str) -> Optional[Tuple[str, str, str]]:
    """Return (species, condition, display_label) ONLY for verified PlantVillage '___' filenames."""
    name = Path(rel_path).name
    if "___" not in name:
        return None
    parts = name.split("___")
    if len(parts) < 2:
        return None
    raw_species = parts[0]
    # Remove trailing '__<UUID>' when present (PlantVillage format: Species___Condition__UUID___labid.JPG)
    raw_cond = parts[1].split("__", 1)[0]
    species = raw_species.replace("_", " ").replace(" ,", ",").strip()
    cond = raw_cond.replace("_", " ").strip()
    if not species or not cond:
        return None
    return species, cond, f"{species} · {cond}"


def load_manifest_records(manifest_path: Path = MANIFEST_CSV) -> List[DatasetRecord]:
    if not manifest_path.exists():
        return []
    records: List[DatasetRecord] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            path = str(row.get("path", ""))
            domain = str(row.get("domain", ""))
            w = int(row.get("width") or 0)
            h = int(row.get("height") or 0)
            sub_lbl: Optional[str] = None
            if domain == "crops":
                pv = extract_plantvillage_sublabel(path)
                if pv:
                    sub_lbl = pv[2]
            res_tier = f"{w}x{h}" if (w == 100 and h == 100) else ("<224px" if min(w, h) < 224 else "≥224px")
            records.append(
                DatasetRecord(
                    path=path,
                    domain=domain,
                    label=str(row.get("label", "")),
                    species_or_source=str(row.get("species_or_source", "")),
                    width=w,
                    height=h,
                    source_dataset=str(row.get("source_dataset", "")),
                    licence=str(row.get("licence", "")),
                    split=str(row.get("split", "")),
                    loco_fold=str(row.get("loco_fold", "")),
                    sub_label=sub_lbl,
                    resolution_tier=res_tier,
                )
            )
    return records


def load_quality_report(path: Path = QUALITY_REPORT_JSON) -> Optional[dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_dataset(records: List[DatasetRecord], quality: Optional[dict] = None) -> Dict[str, object]:
    domain_counts = Counter(r.domain for r in records)
    class_counts = Counter((r.domain, r.label) for r in records)
    split_counts = Counter(r.split for r in records)
    licence_counts = Counter(
        "Unverified / review" if "UNVERIFIED" in r.licence.upper() else "Verified CC/open"
        for r in records
    )
    licence_detail = Counter((r.domain, r.licence) for r in records)
    pv_sublabels = Counter(r.sub_label for r in records if r.domain == "crops" and r.sub_label)
    roads_sources = Counter(r.species_or_source for r in records if r.domain == "roads")
    fruits_100 = sum(1 for r in records if r.domain == "fruits" and r.width == 100 and r.height == 100)
    fruits_other = sum(1 for r in records if r.domain == "fruits" and not (r.width == 100 and r.height == 100))

    # Split gap detector (e.g. classes or PlantVillage sub-labels absent from train)
    pv_train = {r.sub_label for r in records if r.domain == "crops" and r.split == "train" and r.sub_label}
    pv_missing_in_train = sorted(set(pv_sublabels.keys()) - pv_train)

    roads_test_sources = {r.species_or_source for r in records if r.domain == "roads" and r.split == "test"}
    roads_missing_in_test = sorted(set(roads_sources.keys()) - roads_test_sources)

    return {
        "total_images": len(records),
        "verified_classes": len(class_counts),
        "domain_counts": dict(domain_counts),
        "class_counts": [
            {"domain": d, "label": lbl, "count": cnt}
            for (d, lbl), cnt in sorted(class_counts.items())
        ],
        "split_counts": dict(split_counts),
        "licence_counts": dict(licence_counts),
        "licence_detail": [
            {"domain": d, "licence": lic, "count": cnt}
            for (d, lic), cnt in sorted(licence_detail.items())
        ],
        "plantvillage_sublabel_count": len(pv_sublabels),
        "plantvillage_sublabels": [
            {"sub_label": k, "count": v, "in_train": k in pv_train}
            for k, v in sorted(pv_sublabels.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
        "plantvillage_missing_from_train": pv_missing_in_train,
        "roads_sources": dict(sorted(roads_sources.items(), key=lambda kv: -kv[1])),
        "roads_missing_from_test": roads_missing_in_test,
        "fruits_100x100": fruits_100,
        "fruits_non_100x100": fruits_other,
        "corrupted_or_missing": (quality or {}).get("totals", {}).get("corrupted_or_missing", 0),
        "exact_duplicates": (quality or {}).get("totals", {}).get("exact_duplicates", 0),
        "near_duplicates": (quality or {}).get("totals", {}).get("near_duplicate_pairs", 0),
    }


def filter_records(
    records: List[DatasetRecord],
    *,
    domain: str = "all",
    label: str = "all",
    split: str = "all",
    licence_mode: str = "all",
    search: str = "",
    limit: int = 120,
) -> List[DatasetRecord]:
    q = search.strip().lower()
    out: List[DatasetRecord] = []
    for r in records:
        if domain != "all" and r.domain != domain:
            continue
        if label != "all" and r.label != label:
            continue
        if split != "all" and r.split != split:
            continue
        if licence_mode == "verified" and "UNVERIFIED" in r.licence.upper():
            continue
        if licence_mode == "unverified" and "UNVERIFIED" not in r.licence.upper():
            continue
        if q:
            hay = f"{r.path} {r.label} {r.species_or_source} {r.sub_label or ''} {r.source_dataset}".lower()
            if q not in hay:
                continue
        out.append(r)
        if len(out) >= limit:
            break
    return out


def get_class_gallery_paths(
    records: List[DatasetRecord],
    domain: str,
    label: str,
    max_items: int = 6,
    project_root: Path = PROJECT_ROOT,
) -> List[Path]:
    """Return real existing local preview image paths for a domain/label."""
    hits: List[Path] = []
    preview = project_root / "samples" / "classes" / domain / f"{label}.jpg"
    if preview.exists():
        hits.append(preview)
    for r in records:
        if r.domain == domain and r.label == label:
            p = project_root / r.path
            if p.exists() and p not in hits:
                hits.append(p)
                if len(hits) >= max_items:
                    break
    return hits


def domain_label_map(records: List[DatasetRecord]) -> Dict[str, List[str]]:
    mp: Dict[str, set] = defaultdict(set)
    for r in records:
        mp[r.domain].add(r.label)
    return {d: sorted(v) for d, v in sorted(mp.items())}
