<div align="center">

# Aperture

**Multi-domain image classification and visual inspection — local browser app + Colab training pipeline.**

</div>

---

## What's Inside

### 1. High-End Zero-Backend Web App (`web/` — Next.js + TypeScript + Tailwind)

Runs directly in your browser using **Hugging Face Transformers.js (`@huggingface/transformers`)** with automatic **WebGPU → WASM** fallback and **TensorFlow.js (`@tensorflow/tfjs`)** for custom Colab models:

- **Overview (`/`)** — Live browser compute probe, HF/TF.js/Agent status strip, and 4 real project sample launchers (`animals`, `crops`, `fruits`, `roads`).
- **AI Vision Studio (`/studio`)** — Drag & drop, multi-image **batch mode**, **live camera capture**, URL input, custom **zero-shot domain registry** (add new domains without retraining), interactive **Original ↔ Saliency Heatmap** slider, **DETR bounding boxes**, CLIP routing & OOD guardrail chart, Top-K probabilities, human-in-the-loop feedback, and **AI Specialist Agent Copilot** (live tool execution trace, structured diagnostics, Markdown/PDF export, follow-up Q&A).
- **Model Arena (`/arena`)** — Pit Hugging Face **CLIP**, **ViT-base (ImageNet-1K)**, **DETR-resnet-50**, and your custom **Colab MobileNetV2 (TF.js)** head-to-head on latency and confidence.
- **Analytics (`/analytics`)** — Displays real dataset statistics from `src/docs/dataset_summary.md` & `README_MEMBER3.md` plus a drag-and-drop importer for Colab's `web_metrics_bundle.json` (confusion matrix, training curves, per-class F1, ECE calibration).
- **History & Feedback (`/history`)** — Local scan archive, domain/search filters, and CSV export of human-corrected labels for Colab retraining.
- **Settings & Colab Bridge (`/settings`)** — Routing thresholds, WebGPU toggle, optional live LLM API keys (**Hugging Face Router**, **Gemini**, **OpenAI**, **Groq** via built-in Next.js `/api/agent` route handler — or offline local specialist agents by default), and direct TF.js model upload (`model.json` + `.bin` + `labels.json`).

Run locally:
```bash
cd web
npm run dev
```
Open `http://localhost:3000`.

### 2. Complete Python ML Pipeline (`src/`)

- [src/preprocessing.py](src/preprocessing.py) — Validation, SHA-256 + dHash/RGB-MAD deduplication, 70/15/15 stratified splits, leakage checks, and MobileNetV2 `tf.data` pipeline.
- [src/model_development.py](src/model_development.py) — Two-stage transfer learning factory (MobileNetV2 default + MobileNetV3Large, EfficientNetB0, DenseNet121, ResNet50), balanced class weights, and Grad-CAM target-layer discovery.
- [src/model_training.py](src/model_training.py) — Stage-1 frozen warm-up + Stage-2 fine-tuning orchestrator, merged training histories, plus **TensorFlow.js**, **ONNX**, and **Hugging Face Hub** export helpers.
- [src/evaluation.py](src/evaluation.py) — Held-out test metrics, confusion matrix, ECE calibration, temperature scaling, plots, and `web_metrics_bundle.json` exporter.
- [src/category_detection.py](src/category_detection.py) — Hugging Face zero-shot router (**SigLIP** / **CLIP**) with OOD distractor prompts, confidence/margin gates, and dynamic domain registration.
- [src/prediction.py](src/prediction.py) — Unified inference pipeline + real TensorFlow GradientTape **Grad-CAM** overlays.
- [app.py](app.py) — Optional lightweight Streamlit fallback demo wrapping `src/prediction.py`.

### 3. Google Colab Training & Evaluation Notebooks (`notebooks/`)

- `notebooks/model_training.ipynb` — End-to-end T4 GPU training for all 4 domains + held-out evaluation + **float16 TF.js export zip** ready for `web/public/models/` (or upload in `/settings`).
- `notebooks/model_evaluation.ipynb` — Confusion matrices, calibration curves, training plots, and Grad-CAM checks.
- `notebooks/category_detection.ipynb` — Zero-shot SigLIP/CLIP routing tests & unified pipeline demo.

## Connecting Your Colab-Trained Models to the Website

1. Run `notebooks/model_training.ipynb` in Google Colab (`Runtime → T4 GPU`).
2. Download `/content/sic_web_export.zip` and extract:
   - `models/*` → `web/public/models/` (or upload per-category files directly on `/settings`)
   - `metrics/web_metrics_bundle.json` → `web/public/metrics/` (or import on `/analytics`)
3. Refresh `http://localhost:3000` — the Studio automatically switches from zero-shot CLIP to your custom Colab MobileNetV2 weights!

## Dataset Summary (Raw)

| Domain | Classes | Raw Images |
|---|---|---:|
| **Animals** | Butterfly, Cat, Chicken, Cow, Dog, Elephant, Horse, Sheep, Spider, Squirrel | 5,000 |
| **Fruits** | Apple, Banana, Mango, Orange | 2,000 |
| **Crops** | Healthy (960), Diseased (1,040) | 2,000 |
| **Roads** | Cracks, Normal_Roads, Potholes | 1,500 |
| **Total** | **19 classes** | **10,500** |
