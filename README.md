# Aperture Vision

100% Pure Python image classification workbench built with **Streamlit**, **PyTorch**, **timm** (`ConvNeXt-Base` / `ConvNeXt-Small` / `EfficientNetV2-S`), **OpenCLIP** (`ViT-B-32`, `laion2b_s34b_b79k`), and **Grad-CAM** (`pytorch-grad-cam`).

No TypeScript, JavaScript, React, or Node.js required.

## Quickstart

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Open **http://localhost:8501** in your browser. Weights download once on first run and stay cached via `@st.cache_resource`.

## Free Hosting (Streamlit Community Cloud)

1. Push `chetx27/sic-project` (`main`) to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app** → Repository: `chetx27/sic-project`, Branch: `main`, Main file path: **`app.py`**.
4. Click **Deploy**.

## What it fixes

- **Mango vs Apple bug:** ImageNet-1K and COCO-80 do not contain a plain `"mango"` class, so classifiers limited to those label sets force mangoes into `"apple"` or `"Granny Smith"`. `engine.py` pairs `timm` ConvNeXt-Base with **OpenCLIP zero-shot recognition** covering fruits (including mango, papaya, watermelon, pineapple, pomegranate, guava), roads, crops, animals, outside-domain cues, and custom user-entered labels — keeping the two scales separated honestly.
- **Image preprocessing:** EXIF orientation fix, automatic RGBA/CMYK/grayscale → RGB conversion (zero BGR/RGB channel flip), aspect-ratio-preserving bicubic resize + center crop, and ImageNet normalization.
- **Real explainability:** True spatial **Grad-CAM** via `pytorch-grad-cam` targeting the final convolutional stage with Viridis/Inferno/Jet colormap and opacity slider.
- **Diagnostic telemetry:** Real `preprocess_ms`, `timm_forward_ms`, `clip_forward_ms`, `gradcam_ms`, Shannon entropy, `< 60%` uncertainty flag, real dataset reference preview images (`samples/classes/`), and JSON report download.

## Repository layout

- `app.py` — Streamlit UI with custom dark glassmorphism theme, multi-upload, webcam, 1-click sample gallery, Grad-CAM viewer, dataset audit tab, and JSON export.
- `engine.py` — PyTorch model loaders, RGB/bicubic preprocessing, `timm` + `OpenCLIP` inference, Grad-CAM, entropy, and reference image lookup.
- `styles.py` — Custom dark obsidian CSS (`#0A0D12`, frosted glass cards, cyan/emerald/indigo progress bars).
- `samples/` — 5 sample test images plus 19 real reference previews (`samples/classes/`).
- `data/` — `manifest.csv` (`10,499` images, leak-free global per-domain group splits), `manifest_summary.json`, and `shortcut_baselines.json`.
- `src/`, `scripts/`, `configs/`, `tests/` — Manifest builder, shortcut baseline evaluator, calibration/abstention helpers, preprocessing utilities, ONNX export, and pytest suite.

## Limitations

- Outputs for roads and crops are automated estimates, not professional engineering or agronomic inspections.
- Measured shortcut baselines in `data/shortcut_baselines.json` show high non-semantic signal on the raw splits (`roads` metadata `64.6%`, `crops` mean RGB `71.0%`, `fruits` mean RGB `75.4%`). See [docs/DATA_CARD.md](docs/DATA_CARD.md) for licences and known biases.
- The previous Next.js/TypeScript web app (`web/`) was removed at user request; it remains accessible in Git history (`512e858d`).
