# Aperture

Visual inspection workbench for images across roads, crops, fruits, and animals.

> **Status (Phase 1 — Truth and Bugs):** No trained or calibrated domain classifiers are committed yet (`models/classifiers/*.keras` are 0-byte placeholders). Current browser inference uses pretrained zero-shot SigLIP-B/16 similarity scores, ImageNet-1K ViT-B/16 softmax scores, and DETR object detection — displayed on their own scales and never compared across models. See [docs/progress.md](docs/progress.md) for current audit findings and phased status.

## Setup

**Web app (`web/`):**
```bash
cd web
npm ci
npm run dev
```

**Python checks:**
```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-dev.lock.txt
.venv/bin/ruff check src tests app.py
.venv/bin/pytest -v tests/
```

## Dataset (measured in Phase 0 audit)

`dataset/raw/` currently contains **10,499 images** (+16 `.gitkeep` files; `fruits/Apple` has 499):

| Domain | Classes | Images | Known shortcut / caveat |
|---|---|---:|---|
| Animals | 10 | 5,000 | `OIP-*` vs numeric filename origin correlates with class |
| Crops | 2 | 2,000 | Species prefix alone gives 72.00% majority accuracy; lab backgrounds |
| Fruits | 4 | 1,999 | 75.2% are `100×100` (`Mango` is 100% `100×100`); group IDs lost |
| Roads | 3 | 1,500 | Country prefix alone gives 63.87% majority accuracy |

Sources and licences for Animals, Fruits, and Roads still require verification (see [src/docs/dataset_sources.md](src/docs/dataset_sources.md)). Moving raw data out of Git and building group-based splits is scheduled for **Phase 2**.

## Repository notes

- Collaborator files from PR #4 (`a9ce59b1`) and PR #5 (`73d154e6`) by **B Avinash** are preserved verbatim under [src/legacy/](src/legacy/) and `notebooks/legacy_category_detection_member4.ipynb`.
- Member 3's preprocessing pipeline and tests live in [src/preprocessing.py](src/preprocessing.py), [tests/test_preprocessing.py](tests/test_preprocessing.py), [README_MEMBER3.md](README_MEMBER3.md), and [COLAB_GUIDE.md](COLAB_GUIDE.md).

## Limitations

- Automated outputs for crops and roads are not professional inspections or diagnoses.
- Zero-shot SigLIP similarity scores are not calibrated probabilities.
- Custom domains are experimental and unevaluated.
