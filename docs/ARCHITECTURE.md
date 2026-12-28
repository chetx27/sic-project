# Architecture

100% Pure Python application with **Streamlit** UI, **PyTorch** inference, **timm** backbones, **OpenCLIP** zero-shot + calibrated linear probes, and **Grad-CAM** explainability.

## Application (`app.py`, `engine.py`, `styles.py`)

- **`app.py`** — Streamlit entry point (deployable directly on Streamlit Community Cloud):
  - Sidebar controls for OpenCLIP model (`ViT-B-32` default for trained probes, optional `ViT-B-16` / `ViT-L-14` zero-shot), `timm` Grad-CAM backbone (`ConvNeXt-Base`, `ConvNeXt-Small`, `EfficientNetV2-S`), zero-shot domain set, custom comma-separated prompts, Grad-CAM colormap, and opacity.
  - Multi-file uploader, webcam toggle, and 1-click gallery (`samples/`).
  - Side-by-side Original vs Grad-CAM overlay, real dataset reference preview (`samples/classes/`), three separated score cards (**Trained Domain Probe**, **OpenCLIP Zero-Shot**, **`timm` ImageNet-1K**), latency breakdown, Shannon entropy, `< 60%` uncertainty flag, and downloadable diagnostic JSON report.
  - **Dataset Audit & Hosting** tab reading live `data/trained_model_metrics.json` and `data/shortcut_baselines.json` with zero `pyarrow` dependency (styled HTML tables).
- **`engine.py`** — Pure-Python inference module handling EXIF orientation, RGBA/CMYK/grayscale → RGB conversion, bicubic center-crop + ImageNet normalization, `timm` forward pass, OpenCLIP multi-template prompt ensembling, calibrated `.npz` linear-probe scoring + centroid OOD cosine distance check, and `pytorch-grad-cam` overlays.
- **`styles.py`** — Custom dark obsidian CSS (`#0A0D12`, frosted glass panels, `Plus Jakarta Sans`, clean progress bars and audit tables).

## Data, Training & Verification (`data/`, `models/`, `scripts/`, `src/`, `tests/`)

- `scripts/build_manifest.py` → deterministic `data/manifest.csv` (`10,499` images, SHA-256, provenance, licences, leak-free global per-domain group splits).
- `scripts/fetch_data.py` → upstream download instructions and SHA-256 verification.
- `scripts/shortcut_baselines.py` → computes real metadata, image-size, and mean-RGB baselines + bootstrap 95% CIs into `data/shortcut_baselines.json`.
- `scripts/train_proper.py` (supersedes `scripts/train_probes.py`) → extracts L2-normalized `OpenCLIP ViT-B-32` + `ConvNeXt-Base (224px)` embeddings on MPS/CUDA/CPU, benchmarks 5 candidates (`clip_linear`, `clip_mlp`, `convnext_linear`, `fusion_linear`, `fusion_mlp`), selects winners by validation macro-F1, fits validation temperature scaling, evaluates Roads LOCO + Crops shared-species control, and writes `models/classifiers/*.npz` (`~2.0 MB` total), `data/trained_model_metrics.json`, and `data/model_comparison.json`.
- `src/calibration.py`, `src/explanations.py`, `src/onnx_export.py`, `src/preprocessing.py`, `src/prediction.py`, `src/category_detection.py`, `src/model_development.py`, `src/model_training.py`, `src/evaluation.py` → shared ML, calibration, and preprocessing utilities tested by `tests/`.
- `.github/workflows/ci.yml` → runs `ruff check app.py engine.py styles.py src scripts tests` and `pytest -v tests/`.
