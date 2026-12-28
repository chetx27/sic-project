"""Verify or document fetching dataset/raw/ from upstream sources using data/manifest.csv.

Does not delete, overwrite, or bypass upstream authentication (e.g. Kaggle API).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"

UPSTREAM_INSTRUCTIONS = """
Upstream sources (see docs/DATA_CARD.md):
  1. Roads (RDD2022, CC-BY-SA-4.0):
     https://github.com/sekilab/RoadDamageDetector
  2. Crops (PlantVillage, CC-BY-SA-3.0):
     https://github.com/spMohanty/PlantVillage-Dataset
  3. Fruits (Fruits-360, CC-BY-SA-4.0):
     https://github.com/fruits-360  (note: 496 local non-100x100 photos are UNVERIFIED)
  4. Animals (Animals-10, Kaggle GPL-2.0 listing; per-image rights UNVERIFIED):
     kaggle datasets download -d alessiocorrado99/animals10
""".strip()


def verify_manifest(manifest_path: Path = MANIFEST_PATH) -> int:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}. Run scripts/build_manifest.py first.")

    missing = 0
    mismatched = 0
    checked = 0
    with manifest_path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            checked += 1
            fp = PROJECT_ROOT / row["path"]
            if not fp.exists():
                missing += 1
                continue
            digest = hashlib.sha256(fp.read_bytes()).hexdigest()
            if digest != row["sha256"]:
                mismatched += 1

    print(f"Checked {checked} files | missing={missing} | sha256_mismatch={mismatched}")
    if missing or mismatched:
        print("\n" + UPSTREAM_INSTRUCTIONS)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify local dataset files against data/manifest.csv.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--sources", action="store_true", help="Print upstream download instructions and exit.")
    args = parser.parse_args()

    if args.sources:
        print(UPSTREAM_INSTRUCTIONS)
        return 0
    return verify_manifest(args.manifest)


if __name__ == "__main__":
    raise SystemExit(main())
