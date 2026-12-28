# IMPLEMENTATION_ROADMAP.md — Aperture Upgrade Roadmap

> Prioritized execution plan grounded in `PROJECT_AUDIT.md`, `DATASET_AUDIT.md`, `MODEL_AUDIT.md`, and `UI_UX_AUDIT.md`.

---

## Immediate Implementation (Executed in This Cycle — CPU/MPS Verifiable)

| Priority | Workstream | Concrete Deliverable | Verification Gate |
|---|---|---|---|
| **P0** | Complete Repository Audit | `PROJECT_AUDIT.md`, `DATASET_AUDIT.md`, `MODEL_AUDIT.md`, `UI_UX_AUDIT.md`, `IMPLEMENTATION_ROADMAP.md` | Grounded in actual files & executed audit script |
| **P0** | Reproducible Dataset Quality & dHash Pipeline | `scripts/audit_dataset.py` → `data/dataset_quality_report.json` + `samples/dataset_contact_sheet.jpg` | Runs read-only over `10,499` images; reports `122` cross-split near-dups & sample provenance |
| **P0** | Security & Correctness Fixes | `html.escape()` in `app.py`; `x-goog-api-key` header + `primary_source` fix in `agent.py`; `requests` in `requirements.txt`; `agent.py` + `history_store.py` in CI `ruff`; `_load_npz_safe()` in `engine.py`; per-image `last_inline`; Run-button gating for Batch | `ruff` clean; unit tests covering escaping & agent |
| **P1** | 5-CNN Backbone Benchmark (PyTorch/`timm` on MPS) | `scripts/benchmark_cnns.py` → `data/cnn_benchmark.json` (`MobileNetV2`, `MobileNetV3-Large`, `EfficientNetB0`, `ResNet50`, `DenseNet121` w/ Acc, 95% CI, P/R/Macro/Weighted F1, ROC-AUC, ECE, NLL, Brier, params, MB, CPU & MPS latency) | Same `data/manifest.csv` splits, val-only tuning |
| **P1** | Advanced CV Features | `Grad-CAM++` + target-class picker (top-1..5 `timm`) in `engine.py`; training-split-only OpenCLIP retrieval index (`scripts/build_retrieval_index.py` → `models/retrieval_index.npz`, `models/retrieval_meta.json`) | Zero val/test rows in retrieval index; verified on MPS |
| **P1** | Persistent History & Human Feedback | `history_store.py` (SQLite, `data/history.sqlite3` gitignored) supporting log, search/filter, human corrections, retraining candidate queue, CSV export | Unit tests for CRUD & CSV export |
| **P1** | Upgraded 5-Tab Streamlit Studio | `Studio`, `Dataset Explorer`, `Model Intelligence` (CNN benchmark + reliability & risk-coverage SVGs + confusion matrix), `Evidence Assistant`, `History & Batch` | Clean lint, import/SVG smoke tests, live Streamlit daemon |
| **P1** | Automated Test Coverage | `tests/test_engine_and_agent.py` covering `engine.py`, `agent.py`, `history_store.py`, SVG helpers, JSON artifact schemas | `pytest -v tests/` green |
| **P2** | Documentation Sync & Clean Push | Refresh `README.md`, `docs/DATA_CARD.md`, `docs/MODEL_CARD.md`, `docs/ARCHITECTURE.md`, `docs/DECISIONS.md` | Zero stale `web/` / `train_probes.py` paths; pushed to `origin/main` |

---

## Requires Owner Approval, New Data, or GPU/Colab Compute (Explicitly Deferred)

| Workstream | Blocker / Requirement | Exact Next Step |
|---|---|---|
| **Fix 122 cross-split near-duplicate leaks** | Re-splitting `data/manifest.csv` invalidates current `.npz` weights & metrics (destructive to benchmark continuity until retrained) | Update `scripts/build_manifest.py` to union dHash connected components into `group_id`, add leakage test, rerun `shortcut_baselines.py`, `train_proper.py`, and `benchmark_cnns.py` |
| **Untrack `dataset/raw/` (755 MB)** | Requires explicit sign-off (`git rm -r --cached dataset/raw`; optional history rewrite) | Confirm backup first; run `git rm -r --cached dataset/raw` |
| **Replace `samples/*.jpg` from `test` split** | Changing demo samples alters user-facing gallery | Swap to verified `test`-split / CC-BY field photos (especially a clear pothole photo replacing `Norway_000903.jpg`) |
| **Expand datasets & collect `>=50`/domain field test set** | Download size & licence sign-off (`CC-BY-SA-4.0` vs `CC-BY-NC-3.0`) | Fetch `FruitNet` (CC BY 4.0), `PlantDoc` (CC BY 4.0), balanced `RDD2022`, and `Oxford-IIIT Pet` / CC-BY `iNaturalist` |
| **Stage-2 end-to-end fine-tuning (5 CNNs × 4 domains)** | Needs CUDA GPU (Colab/T4/A100); too slow on local Intel macOS x86_64 | Run `src/model_training.py` (TF/Keras) or PyTorch fine-tune notebook on Colab using `configs/*.json`; fix `eval_roads_loco` & `eval_crops_shared_species` to evaluate the winning MLP head |
| **Road Damage Object Detection (YOLOv8 / RT-DETR)** | Needs RDD2022 PASCAL VOC `.xml` bounding boxes & GPU training | Train detector separately from classification; show real box overlays without conflating detection with classification |
| **Re-save `.npz` `classes` without `dtype=object`** | Requires retraining/migrating `models/classifiers/*.npz` | Remove `dtype=object` in `scripts/train_proper.py` on next retrain so `allow_pickle=False` always succeeds |
| **Live Browser / Playwright / axe / Screenshot QA** | Chrome remote debugging unavailable (`DevToolsActivePort` ENOENT) | Launch Chrome with `--remote-debugging-port` or install Playwright in CI to capture `360 / 768 / 1440 / 1920 px` screenshots |
| **Optional Next.js/TypeScript Restoration** | Previously deleted at owner's request (`512e858d`) | Only pursue if owner explicitly chooses to reverse the pure-Python Streamlit pivot |
