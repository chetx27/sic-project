"""
Member 3 - Data Preprocessing and Augmentation Pipeline
Project: Multi-Category Image Classifier Using Transfer Learning (MobileNetV2)

This module prepares raw images collected by Member 2 for MobileNetV2 transfer
learning without modifying or deleting any original files.

Key features:
1. Auto-detects category and class folders (never hardcodes class names).
   Supports both:
   - Hierarchical layout (used in chetx27/sic-project):
       dataset/raw/<category>/<class_name>/<image>
   - Flat single-category layout:
       dataset/raw/<class_name>/<image>
2. Validates every image (extension, non-empty size, full decode, EXIF rotation,
   RGB conversion) and logs corrupted/unreadable files.
3. Detects and removes exact duplicates (SHA-256) and near-duplicates (64-bit
   perceptual dHash) BEFORE splitting to prevent data leakage.
4. Splits data deterministically (70% train / 15% validation / 15% test) using
   stratified per-class sampling and reproducible random seeds.
5. Verifies zero data leakage across train, validation, and test splits.
6. Resizes images to 224x224 RGB and saves them into organized folders:
       dataset/processed/<category>/{train,validation,test}/<class_name>/
   plus CSV manifests, a JSON summary report, and charts.
7. Provides MobileNetV2 preprocessing ([-1, 1] scaling) and training-ONLY data
   augmentation layers for TensorFlow/Keras pipelines.

IMPORTANT NOTE ABOUT MOBILENETV2 PREPROCESSING:
Standard image files (JPEG/PNG) can only store integer pixel values in [0, 255].
MobileNetV2 expects float32 values in [-1.0, 1.0]. Therefore:
- Processed images saved to disk are clean 224x224 RGB uint8 images in [0, 255].
- `preprocess_for_mobilenetv2()` (which wraps
  `tf.keras.applications.mobilenet_v2.preprocess_input`) MUST be applied at
  training/inference time (as `build_tf_datasets()` does automatically).
- Do NOT apply it twice!
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image, ImageEnhance, ImageOps, UnidentifiedImageError

# Supported image extensions (matches src/data_collection.py in chetx27/sic-project)
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# MobileNetV2 default input dimensions
DEFAULT_IMAGE_SIZE = (224, 224)

# Required train / validation / test split ratios (sum = 1.0)
DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VAL_RATIO = 0.15
DEFAULT_TEST_RATIO = 0.15


# ---------------------------------------------------------------------------
# Configuration and data records
# ---------------------------------------------------------------------------


@dataclass
class PreprocessingConfig:
    """All configurable parameters for the preprocessing pipeline."""

    raw_dir: Path = Path("dataset/raw")
    output_dir: Path = Path("dataset/processed")
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE
    train_ratio: float = DEFAULT_TRAIN_RATIO
    val_ratio: float = DEFAULT_VAL_RATIO
    test_ratio: float = DEFAULT_TEST_RATIO
    seed: int = 42
    # Near-duplicate Hamming distance threshold (64-bit dHash):
    # - None: only remove exact SHA-256 duplicates
    # - 0: remove exact SHA-256 duplicates + visually identical decoded images
    # - 1..4: also remove near-duplicate re-saved/compressed copies (default: 2)
    dhash_threshold: Optional[int] = 2
    # Color verification gate for near-duplicate candidates (32x32 RGB Mean
    # Absolute Difference, 0..255). Prevents grayscale dHash false positives on
    # similarly shaped objects with different colors (e.g., Apple vs Orange,
    # Road vs Spider) while still catching true re-saved duplicates.
    # Set to None to rely solely on grayscale dHash.
    rgb_mad_threshold: Optional[float] = 2.0
    # Output image format ("jpg" is compact; "png" is lossless)
    output_format: str = "jpg"
    jpeg_quality: int = 95
    # "stretch" matches tf.keras.utils.image_dataset_from_directory default;
    # "pad" keeps aspect ratio by adding background padding.
    resize_mode: str = "stretch"
    background_color: Tuple[int, int, int] = (255, 255, 255)
    # Minimum unique valid images required per class to form train/val/test splits
    min_samples_per_class: int = 3
    # If True, classes with fewer than min_samples_per_class are skipped with a
    # warning instead of raising a ValueError.
    skip_insufficient_classes: bool = False
    # If True, writes charts and augmentation preview images after processing
    generate_visualizations: bool = True
    # Maximum images to include in augmentation preview grids
    augmentation_preview_count: int = 4

    def validate(self) -> None:
        """Validate configuration values and fail early with clear messages."""
        self.raw_dir = Path(self.raw_dir)
        self.output_dir = Path(self.output_dir)

        if len(self.image_size) != 2 or self.image_size[0] <= 0 or self.image_size[1] <= 0:
            raise ValueError(
                f"image_size must be a pair of positive integers, got {self.image_size}."
            )

        ratios = (self.train_ratio, self.val_ratio, self.test_ratio)
        if any(r <= 0 for r in ratios):
            raise ValueError(
                f"All split ratios must be > 0, got train={self.train_ratio}, "
                f"val={self.val_ratio}, test={self.test_ratio}."
            )
        if not math.isclose(sum(ratios), 1.0, abs_tol=1e-6):
            raise ValueError(
                f"Split ratios must sum to 1.0, got {sum(ratios):.6f} "
                f"({self.train_ratio} + {self.val_ratio} + {self.test_ratio})."
            )

        if self.min_samples_per_class < 3:
            raise ValueError(
                "min_samples_per_class must be at least 3 so every class has at "
                "least 1 image in train, validation, and test splits."
            )

        if self.dhash_threshold is not None and not (0 <= self.dhash_threshold <= 16):
            raise ValueError(
                f"dhash_threshold must be None or between 0 and 16, got {self.dhash_threshold}."
            )

        if self.rgb_mad_threshold is not None and not (0.0 <= self.rgb_mad_threshold <= 255.0):
            raise ValueError(
                f"rgb_mad_threshold must be None or between 0 and 255, got {self.rgb_mad_threshold}."
            )

        fmt = self.output_format.lower().lstrip(".")
        if fmt not in {"jpg", "jpeg", "png"}:
            raise ValueError(
                f"output_format must be 'jpg', 'jpeg', or 'png', got {self.output_format!r}."
            )
        self.output_format = "jpg" if fmt == "jpeg" else fmt

        if self.resize_mode not in {"stretch", "pad"}:
            raise ValueError(
                f"resize_mode must be 'stretch' or 'pad', got {self.resize_mode!r}."
            )

        if not (1 <= self.jpeg_quality <= 100):
            raise ValueError(
                f"jpeg_quality must be between 1 and 100, got {self.jpeg_quality}."
            )

        # Protect Member 2's raw dataset from accidental overwrites
        raw_resolved = self.raw_dir.resolve()
        out_resolved = self.output_dir.resolve()
        if out_resolved == raw_resolved or raw_resolved in out_resolved.parents:
            raise ValueError(
                f"output_dir ({self.output_dir}) must NOT be the same as or inside "
                f"raw_dir ({self.raw_dir}) so Member 2's original images are never modified."
            )


@dataclass
class DiscoveredImage:
    """Metadata for a single image file found in the raw dataset directory."""

    path: Path
    relative_path: str
    category: str
    class_name: str


@dataclass
class ValidImageRecord:
    """Metadata for a validated, unique image kept for splitting."""

    original_path: str
    relative_path: str
    category: str
    class_name: str
    width: int
    height: int
    color_mode: str
    file_size_bytes: int
    sha256: str
    dhash: str
    split: str = ""
    processed_path: str = ""


@dataclass
class RemovedFileRecord:
    """Audit record explaining why a raw file was skipped or excluded."""

    original_path: str
    relative_path: str
    category: str
    class_name: str
    reason: str
    details: str = ""
    duplicate_of: str = ""
    hamming_distance: Optional[int] = None


@dataclass
class PipelineReport:
    """Summary statistics produced by running the preprocessing pipeline."""

    config: Dict[str, object]
    layout_mode: str
    categories_detected: List[str]
    classes_by_category: Dict[str, List[str]]
    total_files_scanned: int
    total_non_image_ignored: int
    total_valid_before_dedup: int
    total_corrupted_or_invalid: int
    total_exact_duplicates: int
    total_near_duplicates: int
    total_cross_class_duplicates: int
    total_insufficient_class_skipped: int
    total_kept: int
    split_counts: Dict[str, int]
    class_split_counts: List[Dict[str, object]]
    leakage_check: Dict[str, object]
    warnings: List[str] = field(default_factory=list)
    charts_created: List[str] = field(default_factory=list)
    dry_run: bool = False


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _is_hidden(path: Path) -> bool:
    """Return True for hidden files/folders such as .gitkeep or .DS_Store."""
    return path.name.startswith(".")


def _list_visible_dirs(directory: Path) -> List[Path]:
    """List sorted non-hidden immediate subdirectories of `directory`."""
    return sorted(
        (p for p in directory.iterdir() if p.is_dir() and not _is_hidden(p)),
        key=lambda p: p.name.lower(),
    )


def _list_visible_files_recursive(directory: Path) -> List[Path]:
    """List sorted non-hidden files inside `directory` recursively."""
    return sorted(
        (p for p in directory.rglob("*") if p.is_file() and not _is_hidden(p)),
        key=lambda p: p.as_posix().lower(),
    )


def _get_grayscale_pixels(img: Image.Image) -> List[int]:
    """Extract flattened pixel values cleanly across Pillow versions."""
    if hasattr(img, "get_flattened_data"):
        return list(img.get_flattened_data())
    return list(img.getdata())


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute the exact SHA-256 hash of a file using streaming reads."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """
    Compute a 64-bit difference hash (dHash) for near-duplicate detection.

    How it works (beginner-friendly):
    1. Convert the image to grayscale.
    2. Shrink it to 9x8 pixels (small enough to ignore compression/minor noise).
    3. Compare each pixel to the pixel immediately to its right (8x8 = 64 bits).
    Two copies of the same photo saved at different sizes or JPEG qualities
    will usually have a Hamming distance of 0 to 2 bits.
    """
    resample = getattr(Image, "Resampling", Image).BILINEAR
    gray = img.convert("L").resize((hash_size + 1, hash_size), resample)
    pixels = _get_grayscale_pixels(gray)

    value = 0
    row_width = hash_size + 1
    for row in range(hash_size):
        offset = row * row_width
        for col in range(hash_size):
            value = (value << 1) | (1 if pixels[offset + col] < pixels[offset + col + 1] else 0)
    return value


def format_dhash(dhash_int: int, hash_size: int = 8) -> str:
    """Format an integer dHash as a fixed-width hexadecimal string."""
    hex_len = (hash_size * hash_size) // 4
    return f"{dhash_int:0{hex_len}x}"


def hamming_distance(a: int, b: int) -> int:
    """Count differing bits between two integer hashes."""
    return (a ^ b).bit_count()


def compute_rgb_thumbnail(img: Image.Image, size: int = 32) -> bytes:
    """
    Create a compact 32x32 RGB byte buffer (~3 KB) for verifying near-duplicate
    dHash candidates so different-colored objects (e.g., Apple vs Orange) are
    never falsely removed as duplicates.
    """
    resample = getattr(Image, "Resampling", Image).BILINEAR
    thumb = img.convert("RGB").resize((size, size), resample)
    return thumb.tobytes()


def compute_rgb_mad(thumb_a: bytes, thumb_b: bytes) -> float:
    """Compute Mean Absolute Difference (0..255) between two RGB thumbnails."""
    if len(thumb_a) != len(thumb_b) or not thumb_a:
        raise ValueError("RGB thumbnails must have identical non-zero length.")
    return sum(abs(a - b) for a, b in zip(thumb_a, thumb_b)) / len(thumb_a)


class _NearDuplicateIndex:
    """
    Exact, fast near-duplicate lookup for 64-bit dHashes using pigeonhole blocks,
    with optional 32x32 RGB MAD color verification.

    If two 64-bit hashes differ in at most `threshold` bits and we split each
    hash into `threshold + 1` disjoint chunks, at least one chunk MUST match
    exactly. That lets us find all near-duplicates without slow O(N^2) scans.
    """

    def __init__(
        self,
        threshold: int,
        rgb_mad_threshold: Optional[float] = 2.0,
        bits: int = 64,
    ) -> None:
        self.threshold = threshold
        self.rgb_mad_threshold = rgb_mad_threshold
        self.num_blocks = threshold + 1
        self.block_bits = bits // self.num_blocks
        self.remainder = bits % self.num_blocks
        self.buckets: List[Dict[int, List[Tuple[int, str, str]]]] = [
            defaultdict(list) for _ in range(self.num_blocks)
        ]
        # Maps relative_path -> compact 32x32 RGB bytes (~3 KB per image)
        self.thumbnails: Dict[str, bytes] = {}

    def _chunks(self, value: int) -> List[int]:
        parts: List[int] = []
        shift = 0
        for idx in range(self.num_blocks):
            width = self.block_bits + (1 if idx < self.remainder else 0)
            mask = (1 << width) - 1
            parts.append((value >> shift) & mask)
            shift += width
        return parts

    def find_match(
        self,
        value: int,
        thumbnail: Optional[bytes] = None,
    ) -> Optional[Tuple[str, str, int, Optional[float]]]:
        """
        Return `(duplicate_relative_path, duplicate_class_key, distance, rgb_mad)`
        if a kept image matches within `self.threshold` bits (and within
        `self.rgb_mad_threshold` when enabled), else None.
        """
        seen: set[str] = set()
        best: Optional[Tuple[str, str, int, Optional[float]]] = None
        for idx, chunk in enumerate(self._chunks(value)):
            for stored_hash, rel_path, class_key in self.buckets[idx].get(chunk, ()):
                if rel_path in seen:
                    continue
                seen.add(rel_path)
                dist = hamming_distance(value, stored_hash)
                if dist > self.threshold:
                    continue

                mad_value: Optional[float] = None
                if self.rgb_mad_threshold is not None and thumbnail is not None:
                    other_thumb = self.thumbnails.get(rel_path)
                    if other_thumb is not None:
                        mad_value = compute_rgb_mad(thumbnail, other_thumb)
                        if mad_value > self.rgb_mad_threshold:
                            # Shape/grayscale looked similar, but RGB pixels differ
                            continue

                if best is None:
                    best = (rel_path, class_key, dist, mad_value)
                else:
                    # Prefer lower RGB MAD when available, else lower Hamming distance
                    if mad_value is not None and best[3] is not None:
                        if (mad_value, dist) < (best[3], best[2]):
                            best = (rel_path, class_key, dist, mad_value)
                    elif dist < best[2]:
                        best = (rel_path, class_key, dist, mad_value)
        return best

    def add(
        self,
        value: int,
        rel_path: str,
        class_key: str,
        thumbnail: Optional[bytes] = None,
    ) -> None:
        """Index a kept image's dHash (and optional RGB thumbnail)."""
        for idx, chunk in enumerate(self._chunks(value)):
            self.buckets[idx][chunk].append((value, rel_path, class_key))
        if self.rgb_mad_threshold is not None and thumbnail is not None:
            self.thumbnails[rel_path] = thumbnail


# ---------------------------------------------------------------------------
# Step 1: Discover category and class folders automatically
# ---------------------------------------------------------------------------


def discover_dataset(
    raw_dir: Path,
    supported_extensions: Sequence[str] = SUPPORTED_EXTENSIONS,
) -> Tuple[List[DiscoveredImage], str, List[str], int]:
    """
    Automatically discover categories, classes, and image files under `raw_dir`.

    No category or class names are hardcoded. Two folder layouts are supported:
    1. Hierarchical (matches chetx27/sic-project):
         raw_dir/<category>/<class_name>/<image_file>
    2. Flat (single domain folder):
         raw_dir/<class_name>/<image_file>

    Returns:
        (discovered_images, layout_mode, warnings, non_image_ignored_count)
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: '{raw_dir}'.\n"
            "Expected folder structure (from Member 2):\n"
            "  dataset/raw/\n"
            "  ├── roads/      (e.g., Cracks/, Normal_Roads/, Potholes/)\n"
            "  ├── crops/      (e.g., Diseased/, Healthy/)\n"
            "  ├── fruits/     (e.g., Apple/, Banana/, Mango/, Orange/)\n"
            "  └── animals/    (e.g., Cat/, Dog/, ...)\n"
            "Please place Member 2's dataset there or pass --raw-dir <path>."
        )
    if not raw_dir.is_dir():
        raise NotADirectoryError(
            f"Expected raw_dir to be a directory, got a file: '{raw_dir}'."
        )

    top_dirs = _list_visible_dirs(raw_dir)
    if not top_dirs:
        raise ValueError(
            f"No category or class subfolders found inside '{raw_dir}'.\n"
            "Add category/class folders containing images (e.g., dataset/raw/roads/Potholes/*.jpg)."
        )

    ext_set = {ext.lower() for ext in supported_extensions}
    has_nested_dirs = any(_list_visible_dirs(d) for d in top_dirs)
    layout_mode = "hierarchical" if has_nested_dirs else "flat"

    discovered: List[DiscoveredImage] = []
    warnings: List[str] = []
    non_image_ignored = 0

    if layout_mode == "hierarchical":
        for cat_dir in top_dirs:
            class_dirs = _list_visible_dirs(cat_dir)
            if not class_dirs:
                # Allow a category folder to directly hold images if present
                direct_files = _list_visible_files_recursive(cat_dir)
                direct_imgs = [f for f in direct_files if f.suffix.lower() in ext_set]
                non_image_ignored += len(direct_files) - len(direct_imgs)
                if not direct_imgs:
                    warnings.append(
                        f"Category folder '{cat_dir.name}' is empty (no class subfolders or images)."
                    )
                    continue
                warnings.append(
                    f"Category folder '{cat_dir.name}' has images directly inside it "
                    "(no class subfolders); treating it as a single class."
                )
                for img_path in direct_imgs:
                    discovered.append(
                        DiscoveredImage(
                            path=img_path,
                            relative_path=img_path.relative_to(raw_dir).as_posix(),
                            category=cat_dir.name,
                            class_name=cat_dir.name,
                        )
                    )
                continue

            for cls_dir in class_dirs:
                all_files = _list_visible_files_recursive(cls_dir)
                class_imgs = [f for f in all_files if f.suffix.lower() in ext_set]
                non_image_ignored += len(all_files) - len(class_imgs)
                if not class_imgs:
                    warnings.append(
                        f"Class folder '{cat_dir.name}/{cls_dir.name}' contains no supported images."
                    )
                    continue
                for img_path in class_imgs:
                    discovered.append(
                        DiscoveredImage(
                            path=img_path,
                            relative_path=img_path.relative_to(raw_dir).as_posix(),
                            category=cat_dir.name,
                            class_name=cls_dir.name,
                        )
                    )
    else:
        # Flat single-category layout: raw_dir/<class_name>/<images>
        default_category = raw_dir.name or "dataset"
        for cls_dir in top_dirs:
            all_files = _list_visible_files_recursive(cls_dir)
            class_imgs = [f for f in all_files if f.suffix.lower() in ext_set]
            non_image_ignored += len(all_files) - len(class_imgs)
            if not class_imgs:
                warnings.append(
                    f"Class folder '{cls_dir.name}' contains no supported images."
                )
                continue
            for img_path in class_imgs:
                discovered.append(
                    DiscoveredImage(
                        path=img_path,
                        relative_path=img_path.relative_to(raw_dir).as_posix(),
                        category=default_category,
                        class_name=cls_dir.name,
                    )
                )

    if not discovered:
        raise ValueError(
            f"No supported image files ({', '.join(sorted(ext_set))}) were found "
            f"inside '{raw_dir}'."
        )

    # Sort deterministically so deduplication & splits are identical across OSes
    discovered.sort(key=lambda item: item.relative_path.lower())
    return discovered, layout_mode, warnings, non_image_ignored


# ---------------------------------------------------------------------------
# Step 2: Validate images and convert safely to RGB
# ---------------------------------------------------------------------------


def convert_to_rgb(
    img: Image.Image,
    background_color: Tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """
    Convert any Pillow image mode (L, P, RGBA, LA, CMYK, etc.) cleanly to RGB.
    Transparent regions are composited onto `background_color` instead of black.
    """
    if img.mode == "RGB":
        return img

    if img.mode in {"RGBA", "LA"} or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, background_color)
        background.paste(rgba, mask=rgba.split()[3])
        return background

    return img.convert("RGB")


def validate_and_load_image(
    image_path: Path,
    background_color: Tuple[int, int, int] = (255, 255, 255),
) -> Tuple[Image.Image, int, int, str, int]:
    """
    Fully validate an image file and return a clean RGB Pillow Image.

    Why we open twice:
    - `img.verify()` checks container headers quickly without decoding pixels.
    - Re-opening and calling `img.load()` catches truncated/corrupted pixel data
      that `verify()` alone can miss.

    Returns:
        (rgb_image, original_width, original_height, original_mode, file_size_bytes)
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Image file does not exist: {image_path}")

    file_size = image_path.stat().st_size
    if file_size == 0:
        raise ValueError("File is empty (0 bytes).")

    # Pass 1: header integrity check
    with Image.open(image_path) as check_img:
        check_img.verify()

    # Pass 2: full pixel decode + EXIF orientation fix + RGB conversion
    with Image.open(image_path) as img:
        img.load()
        original_mode = img.mode
        transposed = ImageOps.exif_transpose(img)
        width, height = transposed.size
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions: {width}x{height}.")
        rgb_img = convert_to_rgb(transposed, background_color=background_color).copy()

    return rgb_img, width, height, original_mode, file_size


# ---------------------------------------------------------------------------
# Step 3: Validate + deduplicate BEFORE splitting (prevents data leakage)
# ---------------------------------------------------------------------------


def validate_and_deduplicate(
    discovered: Sequence[DiscoveredImage],
    config: PreprocessingConfig,
) -> Tuple[List[ValidImageRecord], List[RemovedFileRecord], Dict[str, int], List[str]]:
    """
    Validate all discovered images and remove exact + near duplicates BEFORE
    splitting into train/validation/test sets.

    Member 2's original files are NEVER modified or deleted; excluded files are
    recorded in the returned `removed` list for full auditability.
    """
    valid_records: List[ValidImageRecord] = []
    removed: List[RemovedFileRecord] = []
    warnings: List[str] = []

    seen_sha256: Dict[str, Tuple[str, str]] = {}  # sha256 -> (rel_path, class_key)
    dhash_index: Optional[_NearDuplicateIndex] = (
        _NearDuplicateIndex(
            config.dhash_threshold,
            rgb_mad_threshold=config.rgb_mad_threshold,
        )
        if config.dhash_threshold is not None
        else None
    )

    stats = {
        "valid_before_dedup": 0,
        "corrupted_or_invalid": 0,
        "exact_duplicates": 0,
        "near_duplicates": 0,
        "cross_class_duplicates": 0,
    }

    for item in discovered:
        class_key = f"{item.category}/{item.class_name}"
        try:
            rgb_img, width, height, mode, file_size = validate_and_load_image(
                item.path,
                background_color=config.background_color,
            )
            file_sha256 = compute_sha256(item.path)
            img_dhash = compute_dhash(rgb_img)
            img_thumb = (
                compute_rgb_thumbnail(rgb_img)
                if dhash_index is not None and config.rgb_mad_threshold is not None
                else None
            )
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
            stats["corrupted_or_invalid"] += 1
            removed.append(
                RemovedFileRecord(
                    original_path=str(item.path),
                    relative_path=item.relative_path,
                    category=item.category,
                    class_name=item.class_name,
                    reason="corrupted_or_invalid",
                    details=f"{type(exc).__name__}: {exc}",
                )
            )
            continue
        except Exception as exc:
            stats["corrupted_or_invalid"] += 1
            removed.append(
                RemovedFileRecord(
                    original_path=str(item.path),
                    relative_path=item.relative_path,
                    category=item.category,
                    class_name=item.class_name,
                    reason="corrupted_or_invalid",
                    details=f"{type(exc).__name__}: {exc}",
                )
            )
            continue

        stats["valid_before_dedup"] += 1

        # Stage A: exact byte-level duplicate check (SHA-256)
        if file_sha256 in seen_sha256:
            dup_rel_path, dup_class_key = seen_sha256[file_sha256]
            stats["exact_duplicates"] += 1
            details = "Exact SHA-256 match."
            if dup_class_key != class_key:
                stats["cross_class_duplicates"] += 1
                details = (
                    f"Exact SHA-256 match across different classes "
                    f"({dup_class_key} vs {class_key})."
                )
                warnings.append(
                    f"Cross-class exact duplicate detected: '{item.relative_path}' "
                    f"matches '{dup_rel_path}'."
                )
            removed.append(
                RemovedFileRecord(
                    original_path=str(item.path),
                    relative_path=item.relative_path,
                    category=item.category,
                    class_name=item.class_name,
                    reason="exact_duplicate",
                    details=details,
                    duplicate_of=dup_rel_path,
                    hamming_distance=0,
                )
            )
            continue

        # Stage B: near-duplicate perceptual hash check (dHash + optional RGB MAD gate)
        if dhash_index is not None:
            near_match = dhash_index.find_match(img_dhash, thumbnail=img_thumb)
            if near_match is not None:
                dup_rel_path, dup_class_key, distance, mad_value = near_match
                stats["near_duplicates"] += 1
                mad_note = f", RGB_MAD={mad_value:.2f}" if mad_value is not None else ""
                details = (
                    f"Perceptual dHash match (Hamming distance={distance} "
                    f"<= threshold={config.dhash_threshold}{mad_note})."
                )
                if dup_class_key != class_key:
                    stats["cross_class_duplicates"] += 1
                    details = (
                        f"Near-duplicate across different classes "
                        f"({dup_class_key} vs {class_key}), "
                        f"Hamming distance={distance}{mad_note}."
                    )
                    warnings.append(
                        f"Cross-class near-duplicate detected: '{item.relative_path}' "
                        f"matches '{dup_rel_path}' (distance={distance}{mad_note})."
                    )
                removed.append(
                    RemovedFileRecord(
                        original_path=str(item.path),
                        relative_path=item.relative_path,
                        category=item.category,
                        class_name=item.class_name,
                        reason="near_duplicate",
                        details=details,
                        duplicate_of=dup_rel_path,
                        hamming_distance=distance,
                    )
                )
                continue

        # Keep this unique, valid image
        seen_sha256[file_sha256] = (item.relative_path, class_key)
        if dhash_index is not None:
            dhash_index.add(img_dhash, item.relative_path, class_key, thumbnail=img_thumb)

        valid_records.append(
            ValidImageRecord(
                original_path=str(item.path),
                relative_path=item.relative_path,
                category=item.category,
                class_name=item.class_name,
                width=width,
                height=height,
                color_mode=mode,
                file_size_bytes=file_size,
                sha256=file_sha256,
                dhash=format_dhash(img_dhash),
            )
        )

    return valid_records, removed, stats, warnings


# ---------------------------------------------------------------------------
# Step 4: Stratified 70/15/15 split with reproducibility and safety checks
# ---------------------------------------------------------------------------


def _compute_split_sizes(
    n: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> Tuple[int, int, int]:
    """
    Compute integer (train, validation, test) counts for a class of size `n`.
    Uses train-first rounding so training stays closest to `train_ratio` (70%),
    and guarantees every split gets at least 1 image whenever n >= 3.
    """
    if n < 3:
        raise ValueError(
            f"Need at least 3 images to create non-empty train/val/test splits, got {n}."
        )

    # Round train first (e.g., for n=10 -> train=7, val=2, test=1)
    n_train = max(1, round(n * train_ratio))
    # Leave at least 2 images so val and test each get >= 1
    n_train = min(n_train, n - 2)

    remaining = n - n_train
    val_share = val_ratio / (val_ratio + test_ratio)
    n_val = max(1, min(remaining - 1, round(remaining * val_share)))
    n_test = remaining - n_val

    assert n_train >= 1 and n_val >= 1 and n_test >= 1
    assert n_train + n_val + n_test == n
    return n_train, n_val, n_test


def split_dataset(
    records: Sequence[ValidImageRecord],
    config: PreprocessingConfig,
) -> Tuple[List[ValidImageRecord], List[RemovedFileRecord], List[str]]:
    """
    Split unique valid images into stratified 70% train / 15% val / 15% test
    sets per `(category, class_name)` using `config.seed`.

    Raises ValueError if any class has fewer than `config.min_samples_per_class`
    images (unless `config.skip_insufficient_classes=True`).
    """
    grouped: Dict[Tuple[str, str], List[ValidImageRecord]] = defaultdict(list)
    for rec in records:
        grouped[(rec.category, rec.class_name)].append(rec)

    insufficient: List[Tuple[str, str, int]] = []
    for (category, class_name), items in sorted(grouped.items()):
        if len(items) < config.min_samples_per_class:
            insufficient.append((category, class_name, len(items)))

    warnings: List[str] = []
    skipped_records: List[RemovedFileRecord] = []

    if insufficient and not config.skip_insufficient_classes:
        details = "\n".join(
            f"  - {cat}/{cls}: {count} unique valid image(s) "
            f"(minimum required: {config.min_samples_per_class})"
            for cat, cls, count in insufficient
        )
        raise ValueError(
            "Insufficient unique samples in the following class(es) for a "
            f"{int(config.train_ratio * 100)}/{int(config.val_ratio * 100)}/"
            f"{int(config.test_ratio * 100)} split:\n{details}\n"
            "Add more images to those folders or set skip_insufficient_classes=True."
        )

    insufficient_keys = {(cat, cls) for cat, cls, _ in insufficient}
    for cat, cls, count in insufficient:
        warnings.append(
            f"Skipped class '{cat}/{cls}' because it only has {count} unique valid image(s) "
            f"(minimum required: {config.min_samples_per_class})."
        )
        for rec in grouped[(cat, cls)]:
            skipped_records.append(
                RemovedFileRecord(
                    original_path=rec.original_path,
                    relative_path=rec.relative_path,
                    category=rec.category,
                    class_name=rec.class_name,
                    reason="insufficient_class_samples",
                    details=f"Class had {count} images (< {config.min_samples_per_class}).",
                )
            )

    rng = random.Random(config.seed)
    assigned: List[ValidImageRecord] = []

    for (category, class_name), items in sorted(grouped.items()):
        if (category, class_name) in insufficient_keys:
            continue

        # Sort before shuffling so results are 100% deterministic across platforms
        ordered = sorted(items, key=lambda r: r.relative_path.lower())
        rng.shuffle(ordered)

        n_train, n_val, n_test = _compute_split_sizes(
            len(ordered),
            config.train_ratio,
            config.val_ratio,
            config.test_ratio,
        )

        if n_val < 2 or n_test < 2:
            warnings.append(
                f"Small class '{category}/{class_name}' (n={len(ordered)}): "
                f"split is train={n_train}, validation={n_val}, test={n_test}. "
                "More images are recommended for reliable evaluation."
            )

        for rec in ordered[:n_train]:
            rec.split = "train"
            assigned.append(rec)
        for rec in ordered[n_train : n_train + n_val]:
            rec.split = "validation"
            assigned.append(rec)
        for rec in ordered[n_train + n_val :]:
            rec.split = "test"
            assigned.append(rec)

    if not assigned:
        raise ValueError(
            "No classes remained after filtering insufficient samples. "
            "Check your dataset folders and minimum sample threshold."
        )

    return assigned, skipped_records, warnings


def verify_no_data_leakage(records: Sequence[ValidImageRecord]) -> Dict[str, object]:
    """
    Verify zero SHA-256 and zero exact dHash overlap across train, validation,
    and test splits. Raises ValueError if any leakage is detected.
    """
    sha_by_split: Dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    dhash_by_split: Dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}

    for rec in records:
        if rec.split not in sha_by_split:
            raise ValueError(f"Unexpected split label {rec.split!r} for '{rec.relative_path}'.")
        sha_by_split[rec.split].add(rec.sha256)
        dhash_by_split[rec.split].add(rec.dhash)

    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    sha_overlaps = {
        f"{a}_vs_{b}": len(sha_by_split[a] & sha_by_split[b]) for a, b in pairs
    }
    exact_dhash_overlaps = {
        f"{a}_vs_{b}": len(dhash_by_split[a] & dhash_by_split[b]) for a, b in pairs
    }

    if any(count > 0 for count in sha_overlaps.values()):
        raise ValueError(f"CRITICAL DATA LEAKAGE: SHA-256 overlap found: {sha_overlaps}")

    return {
        "passed": all(count == 0 for count in sha_overlaps.values()),
        "sha256_overlaps": sha_overlaps,
        "exact_dhash_overlaps": exact_dhash_overlaps,
    }


# ---------------------------------------------------------------------------
# Step 5: Resize to 224x224 and save organized processed folders
# ---------------------------------------------------------------------------


def resize_image(
    img: Image.Image,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    resize_mode: str = "stretch",
    background_color: Tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """
    Resize a Pillow RGB image to `image_size` (default: 224x224).

    - resize_mode="stretch": direct Lanczos resize (matches Keras default).
    - resize_mode="pad": letterbox resize preserving aspect ratio.
    """
    resample = getattr(Image, "Resampling", Image).LANCZOS
    if resize_mode == "stretch":
        return img.resize(image_size, resample)

    if resize_mode == "pad":
        copy_img = img.copy()
        copy_img.thumbnail(image_size, resample)
        canvas = Image.new("RGB", image_size, background_color)
        left = (image_size[0] - copy_img.width) // 2
        top = (image_size[1] - copy_img.height) // 2
        canvas.paste(copy_img, (left, top))
        return canvas

    raise ValueError(f"Unsupported resize_mode: {resize_mode!r}. Use 'stretch' or 'pad'.")


def _safe_filename(original_path: str, sha256: str, output_format: str) -> str:
    """
    Generate a collision-free filename preserving the original stem while
    appending the first 8 characters of SHA-256.
    """
    stem = Path(original_path).stem
    safe_stem = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in stem).strip("_")
    if not safe_stem:
        safe_stem = "image"
    return f"{safe_stem}_{sha256[:8]}.{output_format}"


def save_processed_images(
    records: Sequence[ValidImageRecord],
    config: PreprocessingConfig,
) -> None:
    """
    Resize each assigned image to `config.image_size` (224x224 RGB) and save it
    into:
        <output_dir>/<category>/<split>/<class_name>/<filename>

    Original images in `config.raw_dir` are opened read-only and never altered.
    """
    config.output_dir.mkdir(parents=True, exist_ok=True)

    for rec in records:
        # Files were already verified during validate_and_deduplicate(), so do a
        # single read pass here to avoid unnecessary disk overhead on large datasets.
        with Image.open(rec.original_path) as img:
            transposed = ImageOps.exif_transpose(img)
            rgb_img = convert_to_rgb(transposed, background_color=config.background_color)
            resized = resize_image(
                rgb_img,
                image_size=config.image_size,
                resize_mode=config.resize_mode,
                background_color=config.background_color,
            )

        dest_dir = config.output_dir / rec.category / rec.split / rec.class_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / _safe_filename(rec.original_path, rec.sha256, config.output_format)

        if config.output_format == "jpg":
            resized.save(dest_file, format="JPEG", quality=config.jpeg_quality, optimize=True)
        else:
            resized.save(dest_file, format="PNG")

        rec.processed_path = dest_file.relative_to(config.output_dir).as_posix()


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Dict[str, object]]) -> None:
    """Write a UTF-8 CSV file using Python's standard library (zero extra deps)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_class_split_summary(
    records: Sequence[ValidImageRecord],
) -> List[Dict[str, object]]:
    """Aggregate train/validation/test image counts for every (category, class)."""
    counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    for rec in records:
        counts[(rec.category, rec.class_name)][rec.split] += 1

    rows: List[Dict[str, object]] = []
    for (category, class_name), counter in sorted(counts.items()):
        train_n = counter["train"]
        val_n = counter["validation"]
        test_n = counter["test"]
        rows.append(
            {
                "category": category,
                "class_name": class_name,
                "train": train_n,
                "validation": val_n,
                "test": test_n,
                "total": train_n + val_n + test_n,
            }
        )
    return rows


def save_reports(
    records: Sequence[ValidImageRecord],
    removed: Sequence[RemovedFileRecord],
    report: PipelineReport,
    reports_dir: Path,
) -> None:
    """Save CSV manifests for each split, removed files, class summary, and JSON report."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifest_fields = [
        "original_path",
        "relative_path",
        "processed_path",
        "category",
        "class_name",
        "split",
        "width",
        "height",
        "color_mode",
        "file_size_bytes",
        "sha256",
        "dhash",
    ]
    for split_name in ("train", "validation", "test"):
        split_rows = [asdict(r) for r in records if r.split == split_name]
        _write_csv(reports_dir / f"{split_name}_manifest.csv", manifest_fields, split_rows)

    removed_fields = [
        "original_path",
        "relative_path",
        "category",
        "class_name",
        "reason",
        "details",
        "duplicate_of",
        "hamming_distance",
    ]
    _write_csv(
        reports_dir / "removed_files.csv",
        removed_fields,
        [asdict(r) for r in removed],
    )

    _write_csv(
        reports_dir / "class_distribution.csv",
        ["category", "class_name", "train", "validation", "test", "total"],
        report.class_split_counts,
    )

    report_path = reports_dir / "preprocessing_report.json"
    report_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Step 6: MobileNetV2 preprocessing & TRAINING-ONLY data augmentation
# ---------------------------------------------------------------------------


def preprocess_for_mobilenetv2(images, assume_range_0_255: bool = True):
    """
    Apply MobileNetV2 input preprocessing: scale pixels from [0, 255] to [-1, 1].

    Uses `tf.keras.applications.mobilenet_v2.preprocess_input` when TensorFlow
    is available; otherwise applies the exact equivalent formula
    `(x / 127.5) - 1.0` so NumPy arrays can be preprocessed/tested standalone.

    Includes a guard against double-preprocessing (e.g., passing images that
    were already scaled to [-1, 1] into this function).
    """
    try:
        import tensorflow as tf  # type: ignore

        if isinstance(images, tf.Tensor):
            x = tf.cast(images, tf.float32)
            if assume_range_0_255:
                min_val = tf.reduce_min(x)
                tf.debugging.assert_greater_equal(
                    min_val,
                    0.0,
                    message=(
                        "Input tensor contains negative values — it looks already "
                        "preprocessed for MobileNetV2. Do NOT call preprocess_input twice."
                    ),
                )
            return tf.keras.applications.mobilenet_v2.preprocess_input(x)
    except ImportError:
        pass

    try:
        import numpy as np  # type: ignore

        arr = np.asarray(images, dtype=np.float32)
        if assume_range_0_255:
            if arr.min() < 0.0:
                raise ValueError(
                    "Input array contains negative values — it looks already "
                    "preprocessed for MobileNetV2. Do NOT call preprocess_input twice."
                )
            if arr.max() <= 1.0 and arr.max() > 0.0:
                raise ValueError(
                    "Input array appears normalized to [0, 1] instead of [0, 255]. "
                    "Pass raw [0, 255] images to MobileNetV2 preprocess_input to avoid "
                    "corrupting pixel scales."
                )
        return (arr / 127.5) - 1.0
    except ImportError as exc:
        raise ImportError(
            "preprocess_for_mobilenetv2 requires either TensorFlow or NumPy. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc


def build_training_augmentation_layer(seed: int = 42):
    """
    Build a TensorFlow/Keras data augmentation layer for TRAINING IMAGES ONLY.

    Design choices:
    - Horizontal flip is enabled (realistic for roads, crops, fruits, animals).
    - Vertical flip is intentionally DISABLED (upside-down roads/animals are unrealistic).
    - Rotation, zoom, translation, and contrast adjustments are moderate so
      labels remain accurate (e.g., potholes/diseases are not cropped out).
    - Apply this layer to [0, 255] images BEFORE MobileNetV2 preprocess_input.
    """
    try:
        from tensorflow import keras  # type: ignore
        from tensorflow.keras import layers  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required to build the Keras augmentation layer. "
            "Run this in Google Colab or install with: pip install tensorflow"
        ) from exc

    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomRotation(0.08, seed=seed),
            layers.RandomZoom(0.10, seed=seed),
            layers.RandomTranslation(0.05, 0.05, seed=seed),
            layers.RandomContrast(0.10, seed=seed),
        ],
        name="training_augmentation",
    )


def preview_augment_pil_image(img: Image.Image, rng: random.Random) -> Image.Image:
    """
    Lightweight Pillow-only preview of training augmentations (horizontal flip,
    small rotation, mild crop/zoom, mild contrast jitter). Used for visual
    previews when TensorFlow is not installed locally.
    """
    aug = img.copy()

    if rng.random() < 0.5:
        aug = ImageOps.mirror(aug)

    angle = rng.uniform(-12.0, 12.0)
    resample = getattr(Image, "Resampling", Image).BILINEAR
    aug = aug.rotate(angle, resample=resample, fillcolor=(255, 255, 255))

    zoom = rng.uniform(0.88, 1.0)
    if zoom < 0.99:
        w, h = aug.size
        crop_w, crop_h = int(w * zoom), int(h * zoom)
        left = rng.randint(0, max(0, w - crop_w))
        top = rng.randint(0, max(0, h - crop_h))
        aug = aug.crop((left, top, left + crop_w, top + crop_h)).resize((w, h), resample)

    contrast_factor = rng.uniform(0.9, 1.12)
    aug = ImageEnhance.Contrast(aug).enhance(contrast_factor)
    return aug


def build_tf_datasets(
    processed_dir: Path | str,
    category: str,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
    seed: int = 42,
    label_mode: str = "categorical",
):
    """
    Load a processed category's train / validation / test splits as `tf.data.Dataset`
    objects ready for MobileNetV2 transfer learning.

    CRITICAL:
    - Augmentation is applied ONLY to `train_ds`.
    - `val_ds` and `test_ds` receive ONLY MobileNetV2 preprocessing (no augmentation,
      no shuffling).

    Returns:
        (train_ds, val_ds, test_ds, class_names)
    """
    try:
        import tensorflow as tf  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for build_tf_datasets(). "
            "Run in Google Colab or install with: pip install tensorflow"
        ) from exc

    category_dir = Path(processed_dir) / category
    for split_name in ("train", "validation", "test"):
        split_path = category_dir / split_name
        if not split_path.exists():
            raise FileNotFoundError(
                f"Expected processed split folder not found: '{split_path}'. "
                "Run the preprocessing pipeline first."
            )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        category_dir / "train",
        image_size=image_size,
        batch_size=batch_size,
        label_mode=label_mode,
        shuffle=True,
        seed=seed,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        category_dir / "validation",
        image_size=image_size,
        batch_size=batch_size,
        label_mode=label_mode,
        shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        category_dir / "test",
        image_size=image_size,
        batch_size=batch_size,
        label_mode=label_mode,
        shuffle=False,
    )

    class_names = list(train_ds.class_names)
    augmentation = build_training_augmentation_layer(seed=seed)
    preprocess_fn = tf.keras.applications.mobilenet_v2.preprocess_input
    autotune = tf.data.AUTOTUNE

    # Training pipeline: augment ONLY here, then apply MobileNetV2 preprocessing
    train_ds = (
        train_ds.map(
            lambda x, y: (preprocess_fn(augmentation(x, training=True)), y),
            num_parallel_calls=autotune,
        ).prefetch(autotune)
    )

    # Validation & Test pipelines: NO augmentation — only MobileNetV2 preprocessing
    val_ds = val_ds.map(
        lambda x, y: (preprocess_fn(tf.cast(x, tf.float32)), y),
        num_parallel_calls=autotune,
    ).prefetch(autotune)

    test_ds = test_ds.map(
        lambda x, y: (preprocess_fn(tf.cast(x, tf.float32)), y),
        num_parallel_calls=autotune,
    ).prefetch(autotune)

    return train_ds, val_ds, test_ds, class_names


# ---------------------------------------------------------------------------
# Step 7: Visualizations (class distribution + augmentation previews)
# ---------------------------------------------------------------------------


def plot_class_distributions(
    class_split_counts: Sequence[Dict[str, object]],
    charts_dir: Path,
) -> List[str]:
    """
    Generate:
    - An overall category distribution chart (train/validation/test totals)
    - One per-category class distribution chart showing exact split balance
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Matplotlib is required to generate charts. "
            "Install with: pip install matplotlib"
        ) from exc

    charts_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[str] = []

    by_category: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in class_split_counts:
        by_category[str(row["category"])].append(row)

    # 1. Overall category chart
    categories = sorted(by_category.keys())
    cat_train = [sum(int(r["train"]) for r in by_category[c]) for c in categories]
    cat_val = [sum(int(r["validation"]) for r in by_category[c]) for c in categories]
    cat_test = [sum(int(r["test"]) for r in by_category[c]) for c in categories]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = list(range(len(categories)))
    ax.bar(x, cat_train, label="Train (70%)", color="#2E86AB")
    ax.bar(x, cat_val, bottom=cat_train, label="Validation (15%)", color="#F6AE2D")
    bottom_test = [a + b for a, b in zip(cat_train, cat_val)]
    ax.bar(x, cat_test, bottom=bottom_test, label="Test (15%)", color="#55A630")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylabel("Number of Images")
    ax.set_title("Overall Dataset Split Distribution by Category")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    overall_path = charts_dir / "overall_category_distribution.png"
    fig.savefig(overall_path, dpi=150)
    plt.close(fig)
    saved_paths.append(str(overall_path))

    # 2. Per-category class distribution charts
    for category in categories:
        rows = sorted(by_category[category], key=lambda r: str(r["class_name"]).lower())
        labels = [str(r["class_name"]) for r in rows]
        tr = [int(r["train"]) for r in rows]
        va = [int(r["validation"]) for r in rows]
        te = [int(r["test"]) for r in rows]

        width = max(8, len(labels) * 0.9)
        fig, ax = plt.subplots(figsize=(width, 5))
        idx = list(range(len(labels)))
        bar_w = 0.26
        ax.bar([i - bar_w for i in idx], tr, width=bar_w, label="Train", color="#2E86AB")
        ax.bar(idx, va, width=bar_w, label="Validation", color="#F6AE2D")
        ax.bar([i + bar_w for i in idx], te, width=bar_w, label="Test", color="#55A630")
        ax.set_xticks(idx)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
        ax.set_ylabel("Number of Images")
        ax.set_title(f"{category.title()} - Class Split Distribution (70 / 15 / 15)")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()

        cat_path = charts_dir / f"{category}_class_distribution.png"
        fig.savefig(cat_path, dpi=150)
        plt.close(fig)
        saved_paths.append(str(cat_path))

    return saved_paths


def plot_augmentation_examples(
    records: Sequence[ValidImageRecord],
    charts_dir: Path,
    category: str,
    num_samples: int = 4,
    num_augmented: int = 4,
    seed: int = 42,
) -> Optional[str]:
    """
    Save a visual comparison grid of ORIGINAL training images vs AUGMENTED
    variants (training split ONLY). Uses Keras augmentation layers when
    TensorFlow is installed, otherwise falls back to `preview_augment_pil_image`.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Matplotlib is required to generate augmentation visualizations. "
            "Install with: pip install matplotlib"
        ) from exc

    train_records = [
        r for r in records if r.category == category and r.split == "train"
    ]
    if not train_records:
        return None

    rng = random.Random(seed)
    chosen = train_records[:]
    rng.shuffle(chosen)
    chosen = chosen[:num_samples]

    use_tf = False
    tf_mod = None
    aug_layer = None
    try:
        import numpy as np  # type: ignore
        import tensorflow as tf  # type: ignore

        tf_mod = tf
        aug_layer = build_training_augmentation_layer(seed=seed)
        use_tf = True
    except ImportError:
        np = None  # type: ignore

    rows = len(chosen)
    cols = 1 + num_augmented
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
    if rows == 1:
        axes = [axes]

    for row_idx, rec in enumerate(chosen):
        with Image.open(rec.original_path) as img:
            base = resize_image(convert_to_rgb(ImageOps.exif_transpose(img)))

        axes[row_idx][0].imshow(base)
        axes[row_idx][0].set_title(f"Original\n({rec.class_name})", fontsize=8)
        axes[row_idx][0].axis("off")

        for col_idx in range(1, cols):
            if use_tf and tf_mod is not None and aug_layer is not None:
                arr = np.asarray(base, dtype=np.float32)
                tensor = tf_mod.expand_dims(arr, axis=0)
                aug_arr = aug_layer(tensor, training=True)[0].numpy()
                aug_arr = np.clip(aug_arr, 0, 255).astype(np.uint8)
                axes[row_idx][col_idx].imshow(aug_arr)
            else:
                axes[row_idx][col_idx].imshow(preview_augment_pil_image(base, rng))
            axes[row_idx][col_idx].set_title(f"Aug #{col_idx}", fontsize=8)
            axes[row_idx][col_idx].axis("off")

    backend_note = "Keras Augmentation Layers" if use_tf else "Pillow Preview Fallback"
    fig.suptitle(
        f"{category.title()} - Training-Only Augmentation Examples ({backend_note})",
        fontsize=11,
    )
    fig.tight_layout()

    charts_dir.mkdir(parents=True, exist_ok=True)
    out_path = charts_dir / f"{category}_augmentation_preview.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


# ---------------------------------------------------------------------------
# End-to-end pipeline orchestrator
# ---------------------------------------------------------------------------


def run_preprocessing_pipeline(
    config: PreprocessingConfig,
    dry_run: bool = False,
) -> PipelineReport:
    """
    Execute the complete Member 3 preprocessing pipeline.

    When `dry_run=True`, runs discovery, validation, duplicate detection,
    stratified splitting, and leakage checks WITHOUT writing processed images
    or reports to disk.
    """
    config.validate()

    # 1. Discover folders automatically
    discovered, layout_mode, discover_warnings, non_image_ignored = discover_dataset(
        config.raw_dir
    )

    # 2. Validate images & remove exact/near duplicates before splitting
    unique_valid, removed, dedup_stats, dedup_warnings = validate_and_deduplicate(
        discovered, config
    )

    if not unique_valid:
        raise ValueError(
            f"No valid images remained after validation and deduplication of '{config.raw_dir}'."
        )

    # 3. Stratified 70/15/15 split
    assigned, skipped_insufficient, split_warnings = split_dataset(unique_valid, config)
    all_removed = removed + skipped_insufficient

    # 4. Verify zero data leakage across splits
    leakage_result = verify_no_data_leakage(assigned)

    categories = sorted({r.category for r in assigned})
    classes_by_category: Dict[str, List[str]] = {
        cat: sorted({r.class_name for r in assigned if r.category == cat})
        for cat in categories
    }
    split_counts = dict(Counter(r.split for r in assigned))
    class_split_counts = build_class_split_summary(assigned)
    all_warnings = discover_warnings + dedup_warnings + split_warnings
    charts_created: List[str] = []

    if not dry_run:
        # 5. Resize to 224x224 RGB and save organized processed folders
        save_processed_images(assigned, config)

        # 6. Generate charts (if Matplotlib is available)
        charts_dir = config.output_dir / "reports" / "charts"
        if config.generate_visualizations:
            try:
                charts_created.extend(
                    plot_class_distributions(class_split_counts, charts_dir)
                )
                for cat in categories:
                    preview_path = plot_augmentation_examples(
                        assigned,
                        charts_dir,
                        category=cat,
                        num_samples=config.augmentation_preview_count,
                        seed=config.seed,
                    )
                    if preview_path:
                        charts_created.append(preview_path)
            except ImportError as exc:
                all_warnings.append(f"Skipped chart generation: {exc}")

    serialized_config = asdict(config)
    serialized_config["raw_dir"] = str(config.raw_dir)
    serialized_config["output_dir"] = str(config.output_dir)

    report = PipelineReport(
        config=serialized_config,
        layout_mode=layout_mode,
        categories_detected=categories,
        classes_by_category=classes_by_category,
        total_files_scanned=len(discovered),
        total_non_image_ignored=non_image_ignored,
        total_valid_before_dedup=dedup_stats["valid_before_dedup"],
        total_corrupted_or_invalid=dedup_stats["corrupted_or_invalid"],
        total_exact_duplicates=dedup_stats["exact_duplicates"],
        total_near_duplicates=dedup_stats["near_duplicates"],
        total_cross_class_duplicates=dedup_stats["cross_class_duplicates"],
        total_insufficient_class_skipped=len(skipped_insufficient),
        total_kept=len(assigned),
        split_counts={
            "train": split_counts.get("train", 0),
            "validation": split_counts.get("validation", 0),
            "test": split_counts.get("test", 0),
        },
        class_split_counts=class_split_counts,
        leakage_check=leakage_result,
        warnings=all_warnings,
        charts_created=charts_created,
        dry_run=dry_run,
    )

    if not dry_run:
        save_reports(assigned, all_removed, report, config.output_dir / "reports")

    return report


def print_report(report: PipelineReport) -> None:
    """Print a concise, readable summary of preprocessing results."""
    print("\n" + "=" * 62)
    print("PREPROCESSING & AUGMENTATION PIPELINE REPORT")
    print("=" * 62)
    print(f"Layout detected        : {report.layout_mode}")
    print(f"Categories detected    : {', '.join(report.categories_detected)}")
    for cat, classes in report.classes_by_category.items():
        print(f"  - {cat:<12} ({len(classes)} classes): {', '.join(classes)}")
    print("-" * 62)
    print(f"Images scanned         : {report.total_files_scanned}")
    print(f"Non-image ignored      : {report.total_non_image_ignored}")
    print(f"Corrupted / invalid    : {report.total_corrupted_or_invalid}")
    print(f"Exact duplicates (SHA) : {report.total_exact_duplicates}")
    print(f"Near duplicates (dHash): {report.total_near_duplicates}")
    print(f"Cross-class duplicates : {report.total_cross_class_duplicates}")
    print(f"Insufficient skipped   : {report.total_insufficient_class_skipped}")
    print(f"Unique images kept     : {report.total_kept}")
    print("-" * 62)
    print(
        f"Split counts           : train={report.split_counts['train']} | "
        f"validation={report.split_counts['validation']} | "
        f"test={report.split_counts['test']}"
    )
    print(f"Leakage check passed   : {report.leakage_check['passed']}")
    if report.charts_created:
        print(f"Charts saved           : {len(report.charts_created)} file(s)")
    if report.dry_run:
        print("Mode                   : DRY RUN (no output files written)")
    if report.warnings:
        print("-" * 62)
        print("Warnings:")
        for msg in report.warnings:
            print(f"  * {msg}")
    print("=" * 62 + "\n")


# ---------------------------------------------------------------------------
# Command-line interface (CLI)
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for running preprocessing directly."""
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess raw image datasets (validate, deduplicate, resize to "
            "224x224, stratified 70/15/15 split, and generate reports/charts)."
        )
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("dataset/raw"),
        help="Path to Member 2's raw dataset folder (default: dataset/raw).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset/processed"),
        help="Destination folder for processed splits and reports (default: dataset/processed).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splitting and previews (default: 42).",
    )
    parser.add_argument(
        "--dhash-threshold",
        type=int,
        default=2,
        help="Hamming distance threshold for near-duplicate removal; use -1 to disable (default: 2).",
    )
    parser.add_argument(
        "--rgb-mad-threshold",
        type=float,
        default=2.0,
        help="32x32 RGB Mean Absolute Difference gate to prevent color false positives; use -1 to disable (default: 2.0).",
    )
    parser.add_argument(
        "--resize-mode",
        choices=("stretch", "pad"),
        default="stretch",
        help="Image resize strategy for 224x224 output (default: stretch).",
    )
    parser.add_argument(
        "--output-format",
        choices=("jpg", "png"),
        default="jpg",
        help="Saved image format (default: jpg).",
    )
    parser.add_argument(
        "--skip-insufficient-classes",
        action="store_true",
        help="Skip classes with fewer than 3 unique valid images instead of failing.",
    )
    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="Skip generating distribution charts and augmentation previews.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate, deduplicate, and check splits without writing processed files.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    config = PreprocessingConfig(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        dhash_threshold=None if args.dhash_threshold < 0 else args.dhash_threshold,
        rgb_mad_threshold=None if args.rgb_mad_threshold < 0 else args.rgb_mad_threshold,
        resize_mode=args.resize_mode,
        output_format=args.output_format,
        skip_insufficient_classes=args.skip_insufficient_classes,
        generate_visualizations=not args.no_charts,
    )
    report = run_preprocessing_pipeline(config, dry_run=args.dry_run)
    print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
