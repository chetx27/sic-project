# Architecture

100% Pure Python application with **Streamlit** UI, **PyTorch** inference, **timm** backbones, **OpenCLIP** zero-shot + calibrated linear probes, and **Grad-CAM** explainability.

## Application (`app.py`, `engine.py`, `agent.py`, `history_store.py`, `styles.py`)

- **`app.py`** — 5-tab Streamlit Studio (`Studio`, `Dataset Explorer`, `Model Intelligence`, `Evidence Assistant`, `History & Batch`) deployable directly on Streamlit Community Cloud; models stay idle until upload/webcam/sample click; all HTML interpolations escaped with `html.escape()`.
- **`engine.py`** — Pure-Python inference module handling EXIF orientation, RGBA/CMYK/grayscale → RGB conversion, bicubic center-crop + ImageNet normalization, `timm` forward pass, OpenCLIP multi-template prompt ensembling, calibrated `.npz` linear/MLP head scoring (`_load_npz_safe()`), training-split-only cosine retrieval, and **`Grad-CAM` / `Grad-CAM++`** overlays with selectable target class rank (top-1..5).
- **`agent.py`** — Deterministic local Evidence Assistant grounded in active JSON evidence + optional session-only BYO-key LLM client (`x-goog-api-key` header for Gemini; OpenAI/Groq Bearer auth).
- **`history_store.py`** — Persistent local SQLite prediction history & human-feedback queue (`data/history.sqlite3`, gitignored) with search/filter, corrections, retraining candidate tags, and CSV/JSON export. Corrections are never auto-ingested into training.
- **`styles.py`** — Custom dark obsidian CSS with non-wrapping segmented tab bar, HTML audit tables, SVG chart containers, and `prefers-reduced-motion` support.

## Data, Training & Verification (`data/`, `models/`, `scripts/`, `src/`, `tests/`)

- `scripts/build_manifest.py` → deterministic `data/manifest.csv` (`10,499` images, SHA-256, provenance, licences, leak-free global per-domain group splits).
- `scripts/fetch_data.py` → upstream download instructions and SHA-256 verification.
- `scripts/shortcut_baselines.py` → computes real metadata, image-size, and mean-RGB baselines + bootstrap 95% CIs into `data/shortcut_baselines.json`.
- `scripts/train_proper.py` (supersedes `scripts/train_probes.py`) → extracts L2-normalized `OpenCLIP ViT-B-32` + `ConvNeXt-Base (224px)` embeddings on MPS/CUDA/CPU, benchmarks 5 candidates (`clip_linear`, `clip_mlp`, `convnext_linear`, `fusion_linear`, `fusion_mlp`), selects winners by validation macro-F1, fits validation temperature scaling, evaluates Roads LOCO + Crops shared-species control, and writes `models/classifiers/*.npz` (`~2.0 MB` total), `data/trained_model_metrics.json`, and `data/model_comparison.json`.
- `src/calibration.py`, `src/explanations.py`, `src/onnx_export.py`, `src/preprocessing.py`, `src/prediction.py`, `src/category_detection.py`, `src/model_development.py`, `src/model_training.py`, `src/evaluation.py` → shared ML, calibration, and preprocessing utilities tested by `tests/`.
- `.github/workflows/ci.yml` → runs `ruff check app.py engine.py styles.py src scripts tests` and `pytest -v tests/`.
