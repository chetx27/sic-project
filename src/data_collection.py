
import os
import hashlib
from pathlib import Path
from PIL import Image

# Project dataset location
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "raw"

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def check_datasets():
    total_images = 0
    total_corrupted = 0
    total_duplicates = 0

    seen_hashes = {}

    print("\n========== DATASET QUALITY REPORT ==========\n")

    for category in ["animals", "fruits", "crops", "roads"]:
        category_path = DATASET_DIR / category

        if not category_path.exists():
            print(f"Missing folder: {category}")
            continue

        print(f"\nCATEGORY: {category.upper()}")

        for class_folder in sorted(category_path.iterdir()):
            if not class_folder.is_dir():
                continue

            image_count = 0
            corrupted_count = 0
            duplicate_count = 0

            for image_path in class_folder.rglob("*"):
                if not image_path.is_file():
                    continue

                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                image_count += 1
                total_images += 1

                try:
                    # Verify that the image is valid
                    with Image.open(image_path) as img:
                        img.verify()

                    # Calculate exact file hash
                    file_hash = hashlib.sha256(
                        image_path.read_bytes()
                    ).hexdigest()

                    if file_hash in seen_hashes:
                        duplicate_count += 1
                        total_duplicates += 1
                    else:
                        seen_hashes[file_hash] = str(image_path)

                except Exception:
                    corrupted_count += 1
                    total_corrupted += 1

            print(
                f"{class_folder.name}: "
                f"{image_count} images | "
                f"{corrupted_count} corrupted | "
                f"{duplicate_count} exact duplicates"
            )

    print("\n========== FINAL SUMMARY ==========")
    print(f"Total images checked: {total_images}")
    print(f"Corrupted images: {total_corrupted}")
    print(f"Exact duplicates: {total_duplicates}")
    print("===================================\n")


if __name__ == "__main__":
    check_datasets()
