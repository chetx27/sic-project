# Model Card

## Trained & Calibrated Domain Classifiers (`models/classifiers/*.npz`)

Trained locally via `scripts/train_probes.py` on **Apple Silicon MPS** (`seed = 42`, `data/manifest.csv` `manifest_sha256`: `931297d6ddfe1f0a81f63ad0e34c96f65f3558d726304b2e9d40578a44a5d8fa`).
Method: L2-regularized multinomial logistic regression on frozen **OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`)** `512`-dim image embeddings; `C` and post-hoc temperature scaling fitted strictly on **validation** data; evaluated once on held-out **test** data. Full JSON report: [data/trained_model_metrics.json](../data/trained_model_metrics.json).

| Model | `C` | Temp `T` | Test Accuracy (95% CI) | Macro F1 | ECE (Raw → Calibrated) | Best Shortcut |
|---|---:|---:|---:|---:|---:|---:|
| `router.npz` (4 domains) | 0.1 | 0.300 | **100.0%** (100.0–100.0%) | 100.0% | 0.0591 → 0.0001 | — |
| `animals.npz` (10 classes) | 0.1 | 0.300 | **98.4%** (97.3–99.2%) | 98.4% | 0.3509 → 0.0095 | 23.1% (size) |
| `fruits.npz` (4 classes) | 10.0 | 0.300 | **100.0%** (100.0–100.0%) | 100.0% | 0.0265 → 0.0016 | 75.4% (RGB) |
| `crops.npz` (2 classes) | 10.0 | 1.100 | **73.8%** (68.6–78.6%) | 71.5% | 0.0940 → 0.0767 | **71.0% (RGB)** |
| `roads.npz` (3 classes) | 5.0 | 1.050 | **65.5%** (59.1–72.3%) | 65.3% | 0.0490 → 0.0417 | **64.6% (metadata)** |

### Roads Leave-One-Country-Out (Real Probe Evaluation)

| Held-out source | Accuracy | `n` | Classes present |
|---|---:|---:|---|
| `China_Drone` | 70.3% | 74 | Cracks, Potholes |
| `China_MotorBike` | 59.7% | 77 | Cracks, Potholes |
| `Czech` | 28.1% | 121 | Cracks, Normal_Roads, Potholes |
| `India` | 24.4% | 475 | Cracks, Normal_Roads, Potholes |
| `Japan` | 35.2% | 267 | Cracks, Normal_Roads, Potholes |
| `Norway` | **11.3%** | 346 | Cracks, Normal_Roads, Potholes |
| `United_States` | **18.6%** | 140 | Cracks, Potholes |

## Pretrained Backbones Used in `app.py`

| Model | Task | Scale |
|---|---|---|
| `OpenCLIP ViT-B-32` (`laion2b_s34b_b79k`) | Default embedding backbone for trained probes + zero-shot | Softmax over candidate labels |
| `OpenCLIP ViT-B-16` / `ViT-L-14` | Optional zero-shot-only comparison in sidebar | Softmax over candidate labels |
| `timm` `convnext_base.fb_in22k_ft_in1k_384` (also `convnext_small`, `tf_efficientnetv2_s`) | ImageNet-1K classification + real Grad-CAM attribution | ImageNet-1K softmax (separate scale; omits mango) |

## Honest Limitations

- **Roads (`65.5%`) and Crops (`73.8%`) barely beat trivial shortcuts (`64.6%` metadata, `71.0%` mean RGB)** and fail to generalize across held-out countries (`11.3%` on Norway). Do not use for real-world inspection or diagnosis.
- **Fruits (`100.0%`)** reflects the committed dataset where `75.2%` are `100×100` cut-outs; held-out field phone photos (≥50/domain) are still needed.
- **Animals-10** per-image rights remain unverified.
