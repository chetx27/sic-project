# Model Card

## Winning Domain Classifiers (`models/classifiers/*.npz`)

Trained locally via `scripts/train_proper.py` on **Apple Silicon MPS** (`seed = 42`, `data/manifest.csv` `manifest_sha256`: `931297d6ddfe1f0a81f63ad0e34c96f65f3558d726304b2e9d40578a44a5d8fa`).

Five architectures were compared per domain on the same leak-free group splits using two frozen encoders (`OpenCLIP ViT-B-32` `laion2b_s34b_b79k` 512-d + `ConvNeXt-Base` `convnext_base.fb_in22k_ft_in1k_384` run at `224×224` 1024-d, plus L2-normalized 1536-d fusion): `clip_linear`, `clip_mlp`, `convnext_linear`, `fusion_linear`, and `fusion_mlp`. Winners were selected strictly by **validation macro-F1** and post-hoc **temperature scaled** on validation logits only. Full benchmark: [data/model_comparison.json](../data/model_comparison.json) and [data/trained_model_metrics.json](../data/trained_model_metrics.json).

| Model | Selected Winner (val F1) | Test Accuracy (95% CI) | Macro F1 | ECE (Raw → Calibrated) | Brier | Best Shortcut |
|---|---|---:|---:|---:|---:|---:|
| `router.npz` (4 domains) | `clip_linear` | **100.0%** | 100.0% | 0.1054 → 0.0009 | 0.0005 | — |
| `animals.npz` (10 classes) | `fusion_linear` | **98.8%** (98.0–99.6%) | 98.8% | 0.0962 → 0.0067 | 0.0187 | 23.1% (size) |
| `fruits.npz` (4 classes) | `clip_linear` | **100.0%** (100.0–100.0%) | 100.0% | 0.0269 → 0.0016 | 0.0008 | 75.4% (RGB) |
| `crops.npz` (2 classes) | `clip_mlp` | **72.1%** (67.2–77.2%) | 68.9% | 0.1609 → 0.1420 | 0.4056 | **71.0% (RGB)** |
| `roads.npz` (3 classes) | `fusion_mlp` | **68.2%** (61.8–74.6%) | 68.0% | 0.0476 → 0.0352 | 0.4485 | **64.6% (metadata)** |

### Crops Shared-Species Control & Roads Leave-One-Country-Out

- **Crops shared-species only** (9 PlantVillage species containing both `Healthy` and `Diseased`, `n_train=1,217`, `n_test=290`): **68.3%** accuracy (`65.4%` macro F1), exposing how species-condition confounding inflates naive crops evaluation.
- **Roads leave-one-country-out (`fusion_mlp` feature space):**

| Held-out source | Accuracy | `n` | Classes present |
|---|---:|---:|---|
| `China_Drone` | 62.2% | 74 | Cracks, Potholes |
| `China_MotorBike` | 46.8% | 77 | Cracks, Potholes |
| `Japan` | 33.7% | 267 | Cracks, Normal_Roads, Potholes |
| `Czech` | 28.1% | 121 | Cracks, Normal_Roads, Potholes |
| `United_States` | 27.9% | 140 | Cracks, Potholes |
| `Norway` | 20.8% | 346 | Cracks, Normal_Roads, Potholes |
| `India` | 16.8% | 475 | Cracks, Normal_Roads, Potholes |

## Classic 5-CNN Transfer Benchmark (`data/cnn_benchmark.json`)

Benchmarked on identical `data/manifest.csv` splits via `scripts/benchmark_cnns.py` (PyTorch/`timm` frozen `224×224` features + validation-tuned class-balanced L2 logistic regression + validation temperature scaling on Apple Silicon MPS):

| Backbone | Size (fp32) | MPS / CPU (ms) | Animals (AUC) | Crops (AUC) | Fruits (AUC) | Roads (AUC) |
|---|---:|---:|---:|---:|---:|---:|
| MobileNetV2 | 8.5 MB | 36.7 / 27.0 | 96.8% (0.9987) | 58.6% (0.7119) | 100.0% (1.0000) | 63.2% (0.8128) |
| MobileNetV3-Large | 16.0 MB | 41.7 / 28.7 | 97.5% (0.9992) | 65.5% (0.7575) | 100.0% (1.0000) | 65.0% (0.8055) |
| EfficientNetB0 | 15.3 MB | 52.1 / 38.0 | 97.7% (0.9993) | 58.6% (0.6805) | 99.7% (1.0000) | 63.6% (0.8236) |
| ResNet50 | 89.7 MB | 39.7 / 67.7 | 97.7% (0.9991) | 56.6% (0.6583) | 100.0% (1.0000) | 69.1% (0.8173) |
| DenseNet121 | 26.5 MB | 108.6 / 243.4 | 95.7% (0.9983) | 54.1% (0.5790) | 100.0% (1.0000) | 65.5% (0.8135) |

## Honest Limitations

- **Roads (`68.2%`) and Crops (`72.1%`; `68.3%` shared-species)** remain close to trivial shortcut accuracy (`64.6%` metadata, `71.0%` mean RGB) and drop sharply across unseen countries (`16.8%`–`33.7%` LOCO). Not safe for real-world inspection or diagnosis.
- **Fruits (`100.0%`)** reflects the committed split where `75.2%` of images are `100×100` cut-outs; held-out field phone photos (≥50/domain) are still needed.
- **Animals-10** per-image licences remain unverified.
