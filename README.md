# Aperture

Visual inspection workbench for images across roads, crops, fruits, and animals. Opens directly onto a neutral grey Light Table (`web/src/features/shell/Workbench.tsx`) with local Web Worker inference, IndexedDB blob storage, real progressive occlusion maps, synchronized model lineup, evaluation/bias lab, and keyboard-first review export.

> **Status (Phases 0–8 — CPU-verifiable scope complete):** No custom-trained domain classifiers are committed yet (`models/classifiers/*.keras` are 0-byte placeholders; `web/public/models/` is empty). Active browser inference uses pretrained zero-shot SigLIP-B/16 similarity scores, ImageNet-1K ViT-B/16 softmax scores, and DETR object detection — kept on their own scales and never compared numerically across models. Training configs, calibration, abstention, CAM, and dual-output ONNX export code are ready for GPU execution. See [docs/progress.md](docs/progress.md) for verification outputs and remaining external gates.

## Setup

**Web app (`web/`):**
```bash
cd web
npm ci
npm run build
npm run typecheck
node --test tests/calibration.test.mjs
npm run dev
```

**Python pipeline & checks:**
```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-dev.lock.txt
.venv/bin/python scripts/build_manifest.py
.venv/bin/python scripts/shortcut_baselines.py
.venv/bin/ruff check src scripts tests
.venv/bin/pytest -v tests/
```

## Dataset & Measured Shortcut Baselines

`data/manifest.csv` (`manifest_sha256`: `931297d6ddfe1f0a81f63ad0e34c96f65f3558d726304b2e9d40578a44a5d8fa`, `seed = 42`) covers **10,499 images** (+16 `.gitkeep`; `fruits/Apple` has 499) split globally by `group_id` per domain (`train = 7,400`, `validation = 1,542`, `test = 1,557`). Zero group or SHA-256 leakage across splits is enforced by `tests/test_manifest_and_splits.py`.

Measured test-split shortcut baselines from [web/public/metrics/shortcut_baselines.json](web/public/metrics/shortcut_baselines.json) (`scripts/shortcut_baselines.py`, bootstrap 95% CIs):

| Domain | Images | Chance | Metadata only | Image size only | Mean RGB only | Licence status |
|---|---:|---:|---:|---:|---:|---|
| Roads | 1,500 | 33.3% | **64.6%** (58.2–70.5%) | 52.3% (45.9–58.6%) | 37.3% (31.4–43.7%) | CC-BY-SA-4.0 (RDD2022) |
| Crops | 2,000 | 50.0% | 21.0% (16.2–25.9%)* | 45.5% (39.7–51.4%) | **71.0%** (65.9–76.2%) | CC-BY-SA-3.0 (PlantVillage) |
| Fruits | 1,999 | 25.0% | 33.7% (28.6–39.1%) | 40.1% (34.7–45.8%) | **75.4%** (70.7–80.1%) | CC-BY-SA-4.0 (`1,503` 100×100); `496` **UNVERIFIED** |
| Animals | 5,000 | 10.0% | 20.0% (17.3–22.8%) | 23.1% (19.9–25.9%) | 21.6% (18.8–24.5%) | **UNVERIFIED per image** (Kaggle: GPL-2.0) |

\*In-sample Crops species-to-condition majority correlation is 72.0% (Phase 0 audit); holding out lab-session groups leaves non-overlapping single-condition species between train and test.

## Documentation & Attribution

- [docs/DATA_CARD.md](docs/DATA_CARD.md) — provenance, verified licences, shortcuts, and `dataset/raw/` git untrack proposal.
- [docs/MODEL_CARD.md](docs/MODEL_CARD.md) — active browser models, missing custom weights, and GPU training path.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Web Worker, Dexie IndexedDB, Zustand/Zod, privacy/CSP, and Python modules.
- [docs/DECISIONS.md](docs/DECISIONS.md) and [docs/progress.md](docs/progress.md) — decisions, exact check outputs, and open gates.
- Collaborator git history (PR #2–#5) remains intact in Git history; obsolete handoff docs, duplicate legacy notebooks/wrappers, 0-byte model placeholders, and superseded multi-page web routes were removed from the working tree.
- `src/preprocessing.py` and `tests/test_preprocessing.py` are retained because `src/prediction.py`, `src/category_detection.py`, `src/model_training.py`, and `src/evaluation.py` import preprocessing helpers directly.

## Limitations

- Automated outputs for crops and roads are not professional inspections or diagnoses.
- Zero-shot SigLIP similarity scores are not calibrated probabilities; custom domains are experimental and unevaluated.
- Trained domain ONNX bundles, held-out field test sets (>=50 photos/domain), Playwright/axe checks, and live Chromium screenshots are still pending.
- `dataset/raw/` (`10,516` files; `.git` is `1.4G`) remains tracked pending explicit approval to run `git rm -r --cached dataset/raw`.
