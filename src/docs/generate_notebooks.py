"""Generate valid, zero-fabricated-output Jupyter notebooks for Google Colab."""

from __future__ import annotations

import json
from pathlib import Path

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent.parent / "notebooks"


def md(source: str) -> dict:
    lines = [line + "\n" for line in source.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code(source: str) -> dict:
    lines = [line + "\n" for line in source.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def write_nb(filename: str, cells: list[dict]) -> None:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    target = NOTEBOOKS_DIR / filename
    target.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Wrote {target} ({len(cells)} cells)")


def build_training_notebook() -> None:
    cells = [
        md(
            """
# Multi-Category Image Classifier — Google Colab Training & Export

Trains all 4 specialized MobileNetV2 classifiers (`animals`, `crops`, `fruits`, `roads`) directly on a **Google Colab T4 GPU**, evaluates them on the held-out test set, generates real metrics (`web_metrics_bundle.json`), and exports **TensorFlow.js (`model.json` + shards)** so you can plug them directly into the browser-only **Next.js Vision Studio** (`web/`) with **no backend server required**!

**Recommended Colab runtime:** `Runtime → Change runtime type → T4 GPU`
"""
        ),
        code(
            """
# 1. Verify GPU and install export / Hugging Face helpers
import tensorflow as tf
print("TensorFlow version:", tf.__version__)
print("GPUs available:", tf.config.list_physical_devices("GPU"))

!pip install -q tensorflowjs huggingface_hub seaborn scikit-learn
"""
        ),
        md(
            """
## 2. Mount Google Drive (or Clone Repo) & Point to Dataset

Upload your `sic-project` folder (with `dataset/raw/` and `src/`) to Google Drive, **or** clone from GitHub and upload `dataset/raw/`.
"""
        ),
        code(
            """
from pathlib import Path
import sys

try:
    from google.colab import drive
    drive.mount("/content/drive")
    PROJECT_ROOT = Path("/content/drive/MyDrive/sic-project-main")
except ImportError:
    PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

assert PROJECT_ROOT.exists(), f"Update PROJECT_ROOT! Not found: {PROJECT_ROOT}"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
print("PROJECT_ROOT:", PROJECT_ROOT)
"""
        ),
        md("## 3. Run Preprocessing Pipeline (if `dataset/processed/` does not exist yet)"),
        code(
            """
from src.preprocessing import PreprocessingConfig, run_preprocessing_pipeline, print_report

RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"

if not (PROCESSED_DIR / "reports" / "preprocessing_report.json").exists():
    report = run_preprocessing_pipeline(
        PreprocessingConfig(raw_dir=RAW_DIR, output_dir=PROCESSED_DIR, seed=42),
        dry_run=False,
    )
    print_report(report)
else:
    print("Processed dataset already exists at:", PROCESSED_DIR)
"""
        ),
        md(
            """
## 4. Configure & Train All 4 Specialized Models (Two-Stage Transfer Learning)

- **Stage 1:** Frozen ImageNet MobileNetV2 backbone → trains custom classification head.
- **Stage 2:** Unfreezes top 35 backbone layers (keeping BatchNorm frozen) → fine-tunes at low LR (`1e-5`).
- Automatically computes balanced class weights (`crops/Diseased` vs `crops/Healthy`).
- Saves `<category>.keras`, `<category>_labels.json`, `training_history.json`, and **float16 TensorFlow.js weights** under `models/tfjs/<category>/`.
"""
        ),
        code(
            """
from src.model_training import TrainingConfig, train_all_categories

MODELS_DIR = PROJECT_ROOT / "models" / "classifiers"
REPORTS_DIR = PROJECT_ROOT / "models" / "reports"

CATEGORIES = ["animals", "crops", "fruits", "roads"]  # Edit to train a subset

config = TrainingConfig(
    backbone="mobilenet_v2",
    batch_size=32,
    stage1_epochs=12,
    stage2_epochs=15,
    stage1_lr=1e-3,
    stage2_lr=1e-5,
    fine_tune_last_n=35,
    use_class_weights=True,
    export_tfjs=True,     # Plug-and-play browser weights for web/public/models/
    export_onnx=False,
    seed=42,
)

training_summaries = train_all_categories(
    categories=CATEGORIES,
    processed_dir=PROCESSED_DIR,
    models_dir=MODELS_DIR,
    reports_dir=REPORTS_DIR,
    config=config,
)
print(f"Finished training {len(training_summaries)} domain models!")
"""
        ),
        md("## 5. Evaluate on Held-Out Test Splits & Build Web Analytics Bundle"),
        code(
            """
from src.evaluation import evaluate_category_model, aggregate_evaluation_summary

for cat in CATEGORIES:
    metrics = evaluate_category_model(
        category=cat,
        model_path=MODELS_DIR / f"{cat}.keras",
        processed_dir=PROCESSED_DIR,
        reports_dir=REPORTS_DIR,
        save_plots=True,
    )
    print(f"[{cat:>8}] Accuracy={metrics['accuracy']:.4f} | Macro-F1={metrics['macro_f1']:.4f} | ECE={metrics['ece']:.4f}")

bundle_path = REPORTS_DIR / "web_metrics_bundle.json"
aggregate_evaluation_summary(REPORTS_DIR, bundle_path)
print("Saved dashboard bundle ->", bundle_path)
"""
        ),
        md(
            """
## 6. (Optional) Export Zip for `web/public/` OR Push to Hugging Face Hub

Download the zip below and copy:
- `models/tfjs/*` → `web/public/models/` (enables **in-browser custom MobileNetV2 inference**!)
- `models/reports/web_metrics_bundle.json` → `web/public/metrics/web_metrics_bundle.json` (or drag-and-drop it into the Analytics page!)
"""
        ),
        code(
            """
import shutil

# Create downloadable bundle zip
export_root = Path("/content/sic_web_export")
if export_root.exists():
    shutil.rmtree(export_root)
(export_root / "models").mkdir(parents=True)
(export_root / "metrics").mkdir(parents=True)

tfjs_root = PROJECT_ROOT / "models" / "tfjs"
if tfjs_root.exists():
    shutil.copytree(tfjs_root, export_root / "models", dirs_exist_ok=True)
if bundle_path.exists():
    shutil.copy2(bundle_path, export_root / "metrics" / "web_metrics_bundle.json")

zip_path = shutil.make_archive("/content/sic_web_export", "zip", export_root)
print("Downloadable bundle ready:", zip_path)

# Optional: uncomment to push to Hugging Face Model Hub
# from src.model_training import push_artifacts_to_hf_hub
# HF_REPO_ID = "your-username/sic-multi-category-classifiers"
# push_artifacts_to_hf_hub(HF_REPO_ID, PROJECT_ROOT / "models")
"""
        ),
    ]
    write_nb("model_training.ipynb", cells)


def build_evaluation_notebook() -> None:
    cells = [
        md(
            """
# Model Evaluation, Calibration & Grad-CAM Inspection

Evaluates trained `.keras` models on the held-out `test` splits, visualizes confusion matrices, reliability diagrams, training curves, and Grad-CAM attention overlays, and refreshes `web_metrics_bundle.json` for the Next.js Analytics Dashboard.
"""
        ),
        code(
            """
from pathlib import Path
import json
import sys

try:
    from google.colab import drive
    drive.mount("/content/drive")
    PROJECT_ROOT = Path("/content/drive/MyDrive/sic-project-main")
except ImportError:
    PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
print("PROJECT_ROOT:", PROJECT_ROOT)
"""
        ),
        code(
            """
from src.evaluation import evaluate_category_model, aggregate_evaluation_summary

PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
MODELS_DIR = PROJECT_ROOT / "models" / "classifiers"
REPORTS_DIR = PROJECT_ROOT / "models" / "reports"
CATEGORIES = ["animals", "crops", "fruits", "roads"]

all_metrics = {}
for cat in CATEGORIES:
    all_metrics[cat] = evaluate_category_model(
        category=cat,
        model_path=MODELS_DIR / f"{cat}.keras",
        processed_dir=PROCESSED_DIR,
        reports_dir=REPORTS_DIR,
        save_plots=True,
    )

bundle = aggregate_evaluation_summary(REPORTS_DIR, REPORTS_DIR / "web_metrics_bundle.json")
print("Evaluated categories:", list(bundle["categories"].keys()))
"""
        ),
        code(
            """
# Display saved evaluation charts inline
from IPython.display import Image as DisplayImage, display

for cat in CATEGORIES:
    print(f"=== {cat.upper()} ===")
    for name in ("training_curves.png", "confusion_matrix.png", "calibration_curve.png"):
        p = REPORTS_DIR / cat / name
        if p.exists():
            display(DisplayImage(filename=str(p)))
"""
        ),
        code(
            """
# Inspect Grad-CAM on sample test images
from src.prediction import UnifiedImageClassifier

clf = UnifiedImageClassifier(models_dir=MODELS_DIR)
for cat in CATEGORIES:
    sample_imgs = sorted((PROCESSED_DIR / cat / "test").rglob("*.jpg"))[:1]
    if not sample_imgs:
        continue
    res = clf.predict(sample_imgs[0], category_override=cat, include_gradcam=True)
    print(f"[{cat}] {sample_imgs[0].parent.name} -> pred={res.predicted_class} ({res.confidence:.1%}) | {res.latency_ms} ms")
"""
        ),
    ]
    write_nb("model_evaluation.ipynb", cells)


def build_category_detection_notebook() -> None:
    cells = [
        md(
            """
# Zero-Shot Domain Routing (Hugging Face SigLIP / CLIP)

Tests `src/category_detection.py` using pretrained vision-language models from Hugging Face Hub:
- Default: `google/siglip-base-patch16-224`
- Alternative: `openai/clip-vit-base-patch32`

Includes OOD rejection (distractor prompts + confidence & margin gates) and dynamic domain registration with **zero retraining**.
"""
        ),
        code("!pip install -q transformers torch pillow"),
        code(
            """
from pathlib import Path
import sys

try:
    from google.colab import drive
    drive.mount("/content/drive")
    PROJECT_ROOT = Path("/content/drive/MyDrive/sic-project-main")
except ImportError:
    PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
print("PROJECT_ROOT:", PROJECT_ROOT)
"""
        ),
        code(
            """
from src.category_detection import CategoryDetector

detector = CategoryDetector(backend="siglip", min_confidence=0.35, min_margin=0.08)

raw_dir = PROJECT_ROOT / "dataset" / "raw"
for cat in ["animals", "crops", "fruits", "roads"]:
    samples = sorted((raw_dir / cat).rglob("*.jpg"))[:2]
    for path in samples:
        res = detector.detect(path)
        print(f"true={cat:<8} pred={res.category:<12} ok={str(res.is_supported):<5} conf={res.confidence:.3f} {res.latency_ms:.0f}ms")
"""
        ),
        code(
            """
# Compare CLIP vs SigLIP and test dynamic domain addition
clip_detector = CategoryDetector(backend="clip", min_confidence=0.35, min_margin=0.08)
clip_detector.register_domain("medical", ["an X-ray scan of human lungs", "a medical MRI image"])
print("Registered domains:", list(clip_detector.domain_prompts.keys()))
"""
        ),
        md("## Test Unified End-to-End Pipeline (Router → Specialized Model → Grad-CAM)"),
        code(
            """
from src.prediction import UnifiedImageClassifier

classifier = UnifiedImageClassifier(
    models_dir=PROJECT_ROOT / "models" / "classifiers",
    detector=detector,
)
sample = next((PROJECT_ROOT / "dataset" / "raw" / "roads").rglob("*.jpg"))
pred = classifier.predict(sample, include_gradcam=True)
print(pred.to_dict())
"""
        ),
    ]
    write_nb("category_detection.ipynb", cells)


if __name__ == "__main__":
    build_training_notebook()
    build_evaluation_notebook()
    build_category_detection_notebook()
