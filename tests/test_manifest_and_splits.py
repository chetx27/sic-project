"""Integrity and leakage tests for data/manifest.csv and group-based splitting."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.csv"


def _load_manifest() -> list[dict[str, str]]:
    assert MANIFEST_PATH.exists(), "data/manifest.csv missing; run scripts/build_manifest.py"
    with MANIFEST_PATH.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_manifest_covers_expected_domains_and_fields() -> None:
    rows = _load_manifest()
    assert len(rows) >= 10000
    required = {
        "path",
        "sha256",
        "domain",
        "label",
        "source_dataset",
        "source_url",
        "licence",
        "group_id",
        "split",
    }
    assert required.issubset(set(rows[0].keys()))
    assert {r["domain"] for r in rows} == {"roads", "crops", "fruits", "animals"}
    assert {r["split"] for r in rows} == {"train", "validation", "test"}


def test_no_group_id_appears_in_two_splits() -> None:
    rows = _load_manifest()
    splits_by_group: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        splits_by_group[r["group_id"]].add(r["split"])
    leaked = {gid: sp for gid, sp in splits_by_group.items() if len(sp) > 1}
    assert not leaked, f"Group leakage across splits: {list(leaked.items())[:5]}"


def test_no_sha256_appears_in_two_splits() -> None:
    rows = _load_manifest()
    splits_by_hash: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        splits_by_hash[r["sha256"]].add(r["split"])
    leaked = {h: sp for h, sp in splits_by_hash.items() if len(sp) > 1}
    assert not leaked, f"SHA-256 leakage across splits: {list(leaked.items())[:5]}"
