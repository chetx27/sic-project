# Member 3 — Data Preprocessing & Augmentation

Member 3's deliverables for `https://github.com/chetx27/sic-project` ("Multi-Category Image Classifier Using Transfer Learning"), published on the **`feature/preprocessing`** branch (pending Pull Request review and merge into `main`).

## Files Included

| Path | Purpose |
|---|---|
| `src/preprocessing.py` | Reusable, beginner-friendly preprocessing & augmentation module (CLI + importable API) |
| `notebooks/preprocessing.ipynb` | Colab-ready and local Jupyter notebook calling `src/preprocessing.py` |
| `tests/test_preprocessing.py` | Automated `pytest` suite using temporary synthetic fixtures only |
| `README_MEMBER3.md` | This handoff guide |
| `COLAB_GUIDE.md` | Step-by-step beginner guide for running the notebook in Google Colab |

## Expected Folder Structure (Matches `chetx27/sic-project`)

```text
dataset/raw/
├── animals/   (Butterfly, Cat, Chicken, Cow, Dog, Elephant, Horse, Sheep, Spider, Squirrel)
├── crops/     (Diseased, Healthy)
├── fruits/    (Apple, Banana, Mango, Orange)
└── roads/     (Cracks, Normal_Roads, Potholes)
```

Also supports flat single-category folders (`raw_dir/<class_name>/*.jpg`). Category and class names are **auto-detected** (never hardcoded).

## Output Structure Created by the Pipeline

```text
dataset/processed/
├── <category>/
│   ├── train/<class_name>/
│   ├── validation/<class_name>/
│   └── test/<class_name>/
└── reports/
    ├── train_manifest.csv
    ├── validation_manifest.csv
    ├── test_manifest.csv
    ├── removed_files.csv
    ├── class_distribution.csv
    ├── preprocessing_report.json
    └── charts/
        ├── overall_category_distribution.png
        ├── <category>_class_distribution.png
        └── <category>_augmentation_preview.png
```

## How to Run

### 1. Dry Run (validate & check splits without writing files)
```bash
python src/preprocessing.py --raw-dir dataset/raw --dry-run
```

### 2. Full Run (local or Google Colab)
```bash
python src/preprocessing.py --raw-dir dataset/raw --output-dir dataset/processed --seed 42
```

### 3. Google Colab
Open `notebooks/preprocessing.ipynb`, mount Google Drive or clone `chetx27/sic-project`, verify `RAW_DATASET_DIR`, and run all cells top-to-bottom.

## Important Notes

- **MobileNetV2 scaling:** Saved images remain clean `224×224` RGB `[0, 255]` files because JPEG/PNG cannot store negative floats. `tf.keras.applications.mobilenet_v2.preprocess_input` (`[0, 255] → [-1.0, 1.0]`) is applied at training/inference time via `build_tf_datasets()`.
- **Duplicate prevention (real-data validated):** Exact SHA-256 deduplication plus two-stage near-duplicate removal (`dhash_threshold=2` with `rgb_mad_threshold=2.0` color verification gate). This removes genuine re-saved duplicates while preventing grayscale false positives across different-colored objects (e.g., `Apple` vs `Orange`).
- **Original images:** `dataset/raw/` is strictly read-only — never overwritten or deleted.
- **GitHub hygiene:** `.gitignore` is already configured on `feature/preprocessing` to exclude `dataset/processed/`, `dataset_processed/`, `dataset/train/`, `dataset/validation/`, `dataset/test/`, `*.zip`, Python caches, virtual environments, `.ipynb_checkpoints/`, and `.env*` files.
- **Status:**
  - Real-dataset run completed on `dataset/raw/` (`10,499` images scanned → `10,242` kept, `257` near-duplicates removed with `dhash_threshold=2` and `rgb_mad_threshold=2.0`, `0` corrupted, `0` cross-class duplicates, zero data leakage across `7,169 / 1,533 / 1,540` train/validation/test splits).
  - Automated unit tests passed (`16 / 16` via `pytest`).
  - Google Colab TensorFlow/MobileNetV2/augmentation verification completed by Member 3.
  - Pushed to GitHub on branch `feature/preprocessing` (PR review and merge into `main` pending).
