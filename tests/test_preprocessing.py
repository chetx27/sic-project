"""
Automated unit and integration tests for Member 3's preprocessing pipeline.

All images created here are tiny TEMPORARY fixtures inside pytest's `tmp_path`
used solely to verify code behavior. They are NOT project datasets.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    PreprocessingConfig,
    compute_dhash,
    compute_sha256,
    discover_dataset,
    hamming_distance,
    main,
    preview_augment_pil_image,
    run_preprocessing_pipeline,
    verify_no_data_leakage,
)


def _make_distinct_image(seed: int, size: tuple[int, int] = (120, 90), mode: str = "RGB") -> Image.Image:
    """Create a visually distinct synthetic test pattern in memory."""
    rng = random.Random(seed)
    base_color = (rng.randint(20, 235), rng.randint(20, 235), rng.randint(20, 235))
    img = Image.new("RGB", size, base_color)
    draw = ImageDraw.Draw(img)

    # Draw distinct geometric patterns so perceptual dHashes differ significantly
    for _ in range(8):
        x0 = rng.randint(0, size[0] - 20)
        y0 = rng.randint(0, size[1] - 20)
        x1 = rng.randint(x0 + 10, size[0])
        y1 = rng.randint(y0 + 10, size[1])
        color = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        if rng.random() < 0.5:
            draw.rectangle([x0, y0, x1, y1], fill=color)
        else:
            draw.ellipse([x0, y0, x1, y1], fill=color)

    if mode == "RGBA":
        rgba = img.convert("RGBA")
        rgba.putpixel((0, 0), (255, 0, 0, 0))
        return rgba
    if mode == "L":
        return img.convert("L")
    return img


def _populate_hierarchical_fixture(raw_dir: Path, counts: dict[str, dict[str, int]]) -> dict[Path, str]:
    """Create temporary hierarchical dataset folders and return original SHA-256 map."""
    seed = 100
    original_hashes: dict[Path, str] = {}
    for category, classes in counts.items():
        for class_name, n in classes.items():
            cls_dir = raw_dir / category / class_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            # Hidden marker file like the real GitHub repository
            (cls_dir / ".gitkeep").write_text("", encoding="utf-8")
            for idx in range(n):
                seed += 1
                mode = "RGBA" if idx == 0 else ("L" if idx == 1 else "RGB")
                ext = ".png" if mode == "RGBA" else ".jpg"
                img_path = cls_dir / f"sample_{idx:03d}{ext}"
                img = _make_distinct_image(seed=seed, size=(100 + (idx % 3) * 20, 80 + (idx % 2) * 30), mode=mode)
                img.save(img_path)
                original_hashes[img_path] = compute_sha256(img_path)
    return original_hashes


def test_missing_raw_dir_raises_clear_error(tmp_path: Path) -> None:
    cfg = PreprocessingConfig(raw_dir=tmp_path / "does_not_exist", output_dir=tmp_path / "out")
    with pytest.raises(FileNotFoundError, match="Raw dataset directory not found"):
        run_preprocessing_pipeline(cfg, dry_run=True)


def test_empty_raw_dir_raises_value_error(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    cfg = PreprocessingConfig(raw_dir=raw, output_dir=tmp_path / "out")
    with pytest.raises(ValueError, match="No category or class subfolders"):
        run_preprocessing_pipeline(cfg, dry_run=True)


def test_output_inside_raw_dir_is_blocked(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    cfg = PreprocessingConfig(raw_dir=raw, output_dir=raw / "processed")
    with pytest.raises(ValueError, match="must NOT be the same as or inside"):
        cfg.validate()


def test_invalid_config_ratios_rejected(tmp_path: Path) -> None:
    cfg = PreprocessingConfig(
        raw_dir=tmp_path / "raw",
        output_dir=tmp_path / "out",
        train_ratio=0.80,
        val_ratio=0.15,
        test_ratio=0.15,
    )
    with pytest.raises(ValueError, match="sum to 1.0"):
        cfg.validate()


def test_auto_detects_hierarchical_and_ignores_gitkeep(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _populate_hierarchical_fixture(
        raw,
        {
            "roads": {"Cracks": 4, "Potholes": 4},
            "fruits": {"Apple": 4, "Mango": 4},
        },
    )
    # Add an unsupported file to verify it is ignored cleanly
    (raw / "roads" / "Cracks" / "notes.txt").write_text("ignore me", encoding="utf-8")

    discovered, layout, warnings, ignored = discover_dataset(raw)
    assert layout == "hierarchical"
    assert len(discovered) == 16
    assert ignored == 1  # notes.txt (.gitkeep is hidden and skipped)
    assert not warnings


def test_auto_detects_flat_single_category_layout(tmp_path: Path) -> None:
    raw = tmp_path / "crops"
    for cls_name in ("Diseased", "Healthy"):
        cls_dir = raw / cls_name
        cls_dir.mkdir(parents=True)
        for idx in range(5):
            _make_distinct_image(seed=1000 + hash(cls_name) % 50 + idx).save(cls_dir / f"img_{idx}.jpg")

    discovered, layout, _, _ = discover_dataset(raw)
    assert layout == "flat"
    assert len(discovered) == 10
    assert {d.category for d in discovered} == {"crops"}
    assert {d.class_name for d in discovered} == {"Diseased", "Healthy"}


def test_corrupted_exact_and_near_duplicates_detected_without_touching_originals(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    out = tmp_path / "processed"
    original_hashes = _populate_hierarchical_fixture(
        raw,
        {
            "roads": {"Cracks": 10, "Normal_Roads": 10},
        },
    )

    # 1. Corrupted image (garbage bytes)
    corrupt_path = raw / "roads" / "Cracks" / "corrupt.jpg"
    corrupt_path.write_bytes(b"not a real jpeg file at all")

    # 2. Empty 0-byte image
    empty_path = raw / "roads" / "Cracks" / "empty.png"
    empty_path.write_bytes(b"")

    # 3. Exact duplicate across classes (copy a Cracks image into Normal_Roads)
    src_img = raw / "roads" / "Cracks" / "sample_002.jpg"
    exact_dup = raw / "roads" / "Normal_Roads" / "copied_exact.jpg"
    exact_dup.write_bytes(src_img.read_bytes())

    # 4. Near-duplicate (re-saved at lower JPEG quality & resized)
    near_src = raw / "roads" / "Cracks" / "sample_003.jpg"
    near_dup = raw / "roads" / "Cracks" / "resaved_near.jpg"
    with Image.open(near_src) as im:
        im.resize((160, 120)).save(near_dup, format="JPEG", quality=60)

    # Verify the synthetic near-duplicate actually has close dHash
    with Image.open(near_src) as im1, Image.open(near_dup) as im2:
        assert hamming_distance(compute_dhash(im1), compute_dhash(im2)) <= 2

    # Record hashes for injected files too so we verify NOTHING was altered
    for p in (corrupt_path, empty_path, exact_dup, near_dup):
        original_hashes[p] = compute_sha256(p)

    cfg = PreprocessingConfig(
        raw_dir=raw,
        output_dir=out,
        seed=42,
        dhash_threshold=2,
        generate_visualizations=False,
    )
    report = run_preprocessing_pipeline(cfg, dry_run=False)

    assert report.total_corrupted_or_invalid == 2
    assert report.total_exact_duplicates == 1
    assert report.total_near_duplicates == 1
    assert report.total_cross_class_duplicates == 1
    assert report.total_kept == 20
    assert report.leakage_check["passed"] is True

    # Confirm 70/15/15 split totals (10 per class -> 7 train, 2 val, 1 test OR 7/1/2)
    assert report.split_counts["train"] == 14
    assert report.split_counts["validation"] + report.split_counts["test"] == 6

    # Confirm every processed file is 224x224 RGB
    processed_imgs = list(out.rglob("*.jpg"))
    assert len(processed_imgs) == 20
    for img_path in processed_imgs:
        with Image.open(img_path) as im:
            assert im.size == (224, 224)
            assert im.mode == "RGB"

    # Confirm reports exist and removed_files.csv logged all 4 bad files
    reports_dir = out / "reports"
    assert (reports_dir / "train_manifest.csv").exists()
    assert (reports_dir / "validation_manifest.csv").exists()
    assert (reports_dir / "test_manifest.csv").exists()
    assert (reports_dir / "class_distribution.csv").exists()
    assert (reports_dir / "preprocessing_report.json").exists()

    with (reports_dir / "removed_files.csv").open(encoding="utf-8") as fh:
        removed_rows = list(csv.DictReader(fh))
    assert len(removed_rows) == 4
    reasons = {row["reason"] for row in removed_rows}
    assert reasons == {"corrupted_or_invalid", "exact_duplicate", "near_duplicate"}

    # Confirm Member 2's raw files are 100% unchanged
    for path, before_hash in original_hashes.items():
        assert path.exists()
        assert compute_sha256(path) == before_hash


def test_reproducible_splits_with_same_seed(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _populate_hierarchical_fixture(raw, {"animals": {"Cat": 20, "Dog": 20}})

    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    cfg1 = PreprocessingConfig(raw_dir=raw, output_dir=out1, seed=123, generate_visualizations=False)
    cfg2 = PreprocessingConfig(raw_dir=raw, output_dir=out2, seed=123, generate_visualizations=False)

    run_preprocessing_pipeline(cfg1, dry_run=False)
    run_preprocessing_pipeline(cfg2, dry_run=False)

    for split_name in ("train", "validation", "test"):
        with (out1 / "reports" / f"{split_name}_manifest.csv").open(encoding="utf-8") as f1:
            rows1 = [(r["relative_path"], r["split"]) for r in csv.DictReader(f1)]
        with (out2 / "reports" / f"{split_name}_manifest.csv").open(encoding="utf-8") as f2:
            rows2 = [(r["relative_path"], r["split"]) for r in csv.DictReader(f2)]
        assert rows1 == rows2


def test_insufficient_class_samples_error_and_skip_option(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _populate_hierarchical_fixture(raw, {"fruits": {"Apple": 10, "RareFruit": 2}})

    cfg_strict = PreprocessingConfig(
        raw_dir=raw,
        output_dir=tmp_path / "out_strict",
        skip_insufficient_classes=False,
        generate_visualizations=False,
    )
    with pytest.raises(ValueError, match="RareFruit"):
        run_preprocessing_pipeline(cfg_strict, dry_run=True)

    cfg_skip = PreprocessingConfig(
        raw_dir=raw,
        output_dir=tmp_path / "out_skip",
        skip_insufficient_classes=True,
        generate_visualizations=False,
    )
    report = run_preprocessing_pipeline(cfg_skip, dry_run=True)
    assert report.total_insufficient_class_skipped == 2
    assert report.classes_by_category == {"fruits": ["Apple"]}


def test_dry_run_does_not_create_output_directory(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    out = tmp_path / "out_never_created"
    _populate_hierarchical_fixture(raw, {"crops": {"Diseased": 10, "Healthy": 10}})

    cfg = PreprocessingConfig(raw_dir=raw, output_dir=out, generate_visualizations=False)
    report = run_preprocessing_pipeline(cfg, dry_run=True)
    assert report.dry_run is True
    assert not out.exists()


def test_pad_resize_mode_and_png_output(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    out = tmp_path / "out_pad"
    _populate_hierarchical_fixture(raw, {"fruits": {"Banana": 5}})

    cfg = PreprocessingConfig(
        raw_dir=raw,
        output_dir=out,
        resize_mode="pad",
        output_format="png",
        generate_visualizations=False,
    )
    run_preprocessing_pipeline(cfg, dry_run=False)
    saved = list(out.rglob("*.png"))
    assert len(saved) == 5
    for p in saved:
        with Image.open(p) as im:
            assert im.size == (224, 224)
            assert im.mode == "RGB"


def test_leakage_checker_catches_overlap() -> None:
    from src.preprocessing import ValidImageRecord

    fake_dup_records = [
        ValidImageRecord("a", "a", "roads", "Cracks", 10, 10, "RGB", 10, "samehash", "0000", split="train"),
        ValidImageRecord("b", "b", "roads", "Cracks", 10, 10, "RGB", 10, "samehash", "0000", split="test"),
    ]
    with pytest.raises(ValueError, match="CRITICAL DATA LEAKAGE"):
        verify_no_data_leakage(fake_dup_records)


def test_pillow_augmentation_preview_preserves_size_and_mode() -> None:
    img = _make_distinct_image(seed=7, size=(224, 224))
    aug = preview_augment_pil_image(img, random.Random(42))
    assert aug.size == (224, 224)
    assert aug.mode == "RGB"


def test_rgb_mad_gate_prevents_different_color_false_positives(tmp_path: Path) -> None:
    """Identical shapes with different colors (like Apple vs Orange) must NOT be dropped."""
    raw = tmp_path / "raw"
    apple_dir = raw / "fruits" / "Apple"
    orange_dir = raw / "fruits" / "Orange"
    apple_dir.mkdir(parents=True)
    orange_dir.mkdir(parents=True)

    for idx in range(3):
        # Same centered circle geometry per index (so Apple_i & Orange_i share dHash),
        # distinct sizes across indices (so each class has 3 genuinely distinct images)
        margin = 10 + idx * 10
        red = Image.new("RGB", (100, 100), (255, 255, 255))
        ImageDraw.Draw(red).ellipse([margin, margin, 100 - margin, 100 - margin], fill=(200, 20, 20))
        red.save(apple_dir / f"apple_{idx}.jpg", quality=95)

        orange = Image.new("RGB", (100, 100), (255, 255, 255))
        ImageDraw.Draw(orange).ellipse([margin, margin, 100 - margin, 100 - margin], fill=(245, 160, 20))
        orange.save(orange_dir / f"orange_{idx}.jpg", quality=95)

    # Confirm their grayscale dHashes actually collide (distance <= 2)
    with Image.open(apple_dir / "apple_0.jpg") as a, Image.open(orange_dir / "orange_0.jpg") as o:
        assert hamming_distance(compute_dhash(a), compute_dhash(o)) <= 2

    # With RGB verification gate enabled (default 2.0), NO false cross-class drops!
    cfg_gated = PreprocessingConfig(
        raw_dir=raw,
        output_dir=tmp_path / "out_gated",
        dhash_threshold=2,
        rgb_mad_threshold=2.0,
        generate_visualizations=False,
    )
    report = run_preprocessing_pipeline(cfg_gated, dry_run=True)
    assert report.total_cross_class_duplicates == 0
    assert report.total_kept == 6

    # Without RGB verification gate, grayscale dHash falsely drops all Orange images
    cfg_ungated = PreprocessingConfig(
        raw_dir=raw,
        output_dir=tmp_path / "out_ungated",
        dhash_threshold=2,
        rgb_mad_threshold=None,
        skip_insufficient_classes=True,
        generate_visualizations=False,
    )
    ungated_report = run_preprocessing_pipeline(cfg_ungated, dry_run=True)
    assert ungated_report.total_cross_class_duplicates == 3
    assert ungated_report.total_kept == 3


def test_cli_dry_run_exits_zero(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _populate_hierarchical_fixture(raw, {"roads": {"Cracks": 6, "Potholes": 6}})
    exit_code = main(["--raw-dir", str(raw), "--output-dir", str(tmp_path / "out"), "--dry-run", "--no-charts"])
    assert exit_code == 0


def test_notebook_is_valid_json_without_fabricated_outputs() -> None:
    nb_path = PROJECT_ROOT / "notebooks" / "preprocessing.ipynb"
    assert nb_path.exists()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 10
    for cell in data["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
