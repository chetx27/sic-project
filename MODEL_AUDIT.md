# MODEL_AUDIT.md — Aperture ML Pipeline & Evaluation Audit

> Every number in this document traces to committed JSON outputs (`data/trained_model_metrics.json`, `data/model_comparison.json`, `data/shortcut_baselines.json`, and the upcoming `data/cnn_benchmark.json`). No placeholder metrics exist.

---

## 1. Model Inventory (Trained vs Pretrained)

### Genuinely Trained Domain Artifacts (`models/classifiers/*.npz`, `~2.0 MB` total)

Produced by `scripts/train_proper.py` on Apple Silicon MPS (`seed = 42`, `data/manifest.csv` `manifest_sha256`: `931297d6ddfe1f0a81f63ad0e34c96f65f3558d726304b2e9d40578a44a5d8fa`).

| Artifact | Size | Feature Space | Head Architecture | Temp `T` | OOD 99th %ile Dist | Test Acc (95% CI) | Macro F1 | ECE (Raw → Cal) | Brier |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `router.npz` | `17.9 KB` | OpenCLIP `ViT-B-32` (`512-d`) | L2 Logistic (`clip_linear`) | — | — | **100.0%** | 100.0% | `0.1054 → 0.0009` | `0.0005` |
| `animals.npz` | `114.4 KB` | Fusion (`1536-d`) | L2 Logistic (`fusion_linear`) | `0.40` | `0.585` | **98.8%** (98.0–99.6%) | 98.8% | `0.0962 → 0.0067` | `0.0187` |
| `fruits.npz` | `17.9 KB` | OpenCLIP (`512-d`) | L2 Logistic (`clip_linear`) | `0.30` | `0.287` | **100.0%** (100.0–100.0%) | 100.0% | `0.0269 → 0.0016` | `0.0008` |
| `crops.npz` | `486.9 KB` | OpenCLIP (`512-d`) | Residual MLP (`clip_mlp`) | `1.15` | `0.321` | **72.1%** (67.2–77.2%) | 68.9% | `0.1609 → 0.1420` | `0.4056` |
| `roads.npz` | `1,447.8 KB` | Fusion (`1536-d`) | Residual MLP (`fusion_mlp`) | `1.20` | `0.530` | **68.2%** (61.8–74.6%) | 68.0% | `0.0476 → 0.0352` | `0.4485` |

*Note on `animals` & `fruits`:* See `DATASET_AUDIT.md` — **`122` perceptual near-duplicate pairs leak across splits**, predominantly in `animals`, so test accuracy on `animals` is slightly optimistic until dHash-grouped splits are rebuilt and models retrained.

### Pretrained External Backbones (Loaded via `timm` / `open_clip` — Not Fine-Tuned Locally)

- `OpenCLIP ViT-B-32` (`laion2b_s34b_b79k`), `ViT-B-16` (`laion2b_s34b_b88k`), `ViT-L-14` (`datacomp_xl_s13b_b90k`)
- `convnext_base.fb_in22k_ft_in1k_384`, `convnext_small.fb_in22k_ft_in1k_384`, `tf_efficientnetv2_s.in21k_ft_in1k`

### Legacy TensorFlow/Keras Pipeline (`src/model_development.py`, `src/model_training.py`)

- Implements `mobilenet_v2`, `mobilenet_v3_large`, `efficientnet_b0`, `densenet121`, `resnet50` two-stage transfer learning definitions.
- **No trained `.keras` or `.onnx` weights exist in the repo** (0-byte placeholders were removed in `06f274bb`).
- **Local runtime blocker:** TensorFlow is **not installed** in `.venv/` (macOS x86_64 Python 3.11 + `torch==2.2.2` requires `numpy<2.0`). Classic 5-CNN benchmarking is therefore implemented in **PyTorch + `timm`** via `scripts/benchmark_cnns.py` (`data/cnn_benchmark.json`).

---

## 2. Specific Technical Flaws Found in Model & Evaluation Code

1. **`eval_roads_loco()` & `eval_crops_shared_species()` mismatch (`scripts/train_proper.py:421–446`):** Both functions always fit `LogisticRegression(C=1.0)` even when the winning model is `mlp` (`roads.npz` = `fusion_mlp`, `crops.npz` = `clip_mlp`). Thus the LOCO and shared-species metrics measure a linear head in the winning feature space rather than the actual saved MLP head. **Severity: High priority.**
2. **`dtype=object` serialization (`scripts/train_proper.py` → `models/classifiers/*.npz`):** Storing `classes` as `dtype=object` forces `allow_pickle=True` during `np.load`. **Severity: High priority.** (Mitigated in `engine.py` via `_load_npz_safe()` preferring `allow_pickle=False`; next retrain should save pure Unicode `<U*` arrays.)
3. **Missing classic CNN benchmark & ROC-AUC / latency / size metrics:** `data/model_comparison.json` compared only `CLIP` & `ConvNeXt-Base` heads without `MobileNetV2`, `MobileNetV3-Large`, `EfficientNetB0`, `ResNet50`, `DenseNet121`, ROC-AUC, weighted F1, or CPU/MPS latency. **Severity: High priority — addressed by `scripts/benchmark_cnns.py`.**
4. **Hardcoded `SHORTCUT_WARNINGS` (`engine.py`):** Previously embedded static numbers (`68.2%`, `64.6%`, etc.) inside Python strings rather than reading `data/trained_model_metrics.json`. **Severity: Low/Medium — fixed.**
5. **`fusion` model deactivation under alternate backbones:** Choosing `ConvNeXt-Small` or `EfficientNetV2-S` disables `animals.npz` and `roads.npz` (`fusion` requires `ConvNeXt-Base` 1024-d space) and falls back to OpenCLIP with an inline warning. Documented clearly, acceptable if prominent in the UI.
6. **Grad-CAM scope limitation:** `run_gradcam()` runs against the **`timm` ImageNet-1K head**, NOT the calibrated `.npz` domain head directly — because ImageNet-1K omits `mango` and crop diseases, Grad-CAM visualizes the backbone's nearest ImageNet class (`orange`, `pomegranate`, `Granny Smith`, etc.). **Upgrades added:** `Grad-CAM++` method toggle + selectable target class rank (top-1..top-5) + explicit disclosure that activation maps explain `timm` logits, not proof of understanding.
7. **Missing Road-Damage Object Detection / Segmentation:** Whole-image classification fails on wide road scenes like `Norway_000903.jpg` where the defect occupies <1% of pixels. **Recommended next ML milestone:** Train YOLOv8/RT-DETR on RDD2022 PASCAL VOC `.xml` bounding boxes and display true box overlays separately from classification outputs.

---

### 2.1 Classic 5-CNN Transfer Benchmark (`data/cnn_benchmark.json`, `scripts/benchmark_cnns.py`)

Measured on **Apple Silicon MPS** (`seed = 42`, `224×224`, identical `data/manifest.csv` splits, frozen ImageNet features + class-balanced L2 logistic regression tuned on validation macro-F1 + validation temperature scaling):

| Backbone | Params / FP32 Size | MPS / CPU Latency | Animals Acc (AUC) | Crops Acc (AUC) | Fruits Acc (AUC) | Roads Acc (AUC) |
|---|---:|---:|---:|---:|---:|---:|
| **MobileNetV2** | `2.22M` / `8.5 MB` | `36.7 / 27.0 ms` | `96.8%` (`0.9987`) | `58.6%` (`0.7119`) | `100.0%` (`1.0000`) | `63.2%` (`0.8128`) |
| **MobileNetV3-Large** | `4.20M` / `16.0 MB` | `41.7 / 28.7 ms` | `97.5%` (`0.9992`) | `65.5%` (`0.7575`) | `100.0%` (`1.0000`) | `65.0%` (`0.8055`) |
| **EfficientNetB0** | `4.01M` / `15.3 MB` | `52.1 / 38.0 ms` | `97.7%` (`0.9993`) | `58.6%` (`0.6805`) | `99.7%` (`1.0000`) | `63.6%` (`0.8236`) |
| **ResNet50** | `23.51M` / `89.7 MB` | `39.7 / 67.7 ms` | `97.7%` (`0.9991`) | `56.6%` (`0.6583`) | `100.0%` (`1.0000`) | **`69.1%`** (`0.8173`) |
| **DenseNet121** | `6.95M` / `26.5 MB` | `108.6 / 243.4 ms` | `95.7%` (`0.9983`) | `54.1%` (`0.5790`) | `100.0%` (`1.0000`) | `65.5%` (`0.8135`) |
| *CLIP+ConvNeXt winners* | *heads `~2.0 MB`* | *—* | **`98.8%`** | **`72.1%`** | **`100.0%`** | `68.2%` (`val F1 64.6%` vs `56.1%`) |

Key takeaway: On `crops`, **all 5 frozen ImageNet CNNs fall below the `71.0%` mean-RGB shortcut baseline** (`54.1%–65.5%`). On `roads`, `ResNet50` reaches `69.1%` test (`val F1 56.1%`, `ECE 0.0798`), overlapping within bootstrap 95% CI with `fusion_mlp` (`68.2%`, `val F1 64.6%`, `ECE 0.0352`) and barely above country metadata alone (`64.6%`).

---

## 3. Shortcut Baselines vs Winning Models

| Domain | Chance | Best Shortcut (Test) | Winning Trained Model (Test) | Margin Over Shortcut | Assessment |
|---|---:|---:|---:|---:|---|
| `animals` | 10.0% | `23.1%` (image size) | `98.8%` (`fusion_linear`) | **`+75.7 pts`** | Strong semantic signal (re-verify after removing 122 dHash leaks) |
| `fruits` | 25.0% | `75.4%` (mean RGB) | `100.0%` (`clip_linear`) | `+24.6 pts` | Split dominated by `100×100` cut-outs; phone-photo test missing |
| `crops` | 50.0% | `71.0%` (mean RGB) | `72.1%` (`clip_mlp`; `68.3%` shared-sp) | **`+1.1 pts`** | **Weak** — barely beats mean RGB colour; lab background only |
| `roads` | 33.3% | `64.6%` (country meta) | `68.2%` (`fusion_mlp`; `16.8–62.2%` LOCO) | **`+3.6 pts`** | **Weak** — barely beats country prefix; collapses cross-country |

---

## 4. Reproducibility Status

- **Seed:** `42` fixed across `build_manifest.py`, `shortcut_baselines.py`, `train_proper.py`, and `benchmark_cnns.py`.
- **Stage-2 End-to-End Fine-Tuning:** Not executed locally for 5 CNNs × 4 domains due to absence of discrete CUDA GPU on Intel macOS x86_64 (running full multi-epoch Stage-2 fine-tuning on CPU/MPS takes hours per matrix). Exact Colab/CUDA workflow stays in `src/model_training.py` and `configs/*.json`.
