# FieldLens

**Pure-Python visual identifier & inspection studio** (Warm Editorial Light UI) combining **Google SigLIP 2 / SigLIP**, **OpenCLIP (`ViT-B-32` / `ViT-L-14`)**, **timm (`ConvNeXt-Base` / `ConvNeXt-Small` / `EfficientNetV2-S`)**, **calibrated 19-class dataset classifiers**, **108 open-world everyday labels**, **true Grad-CAM++ attribution**, an interactive **Spot the Class** quiz, and a Colab script for expanding with **Hugging Face Hub datasets** — served via **Streamlit**.

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-45%20passing-22C55E)
![Lint](https://img.shields.io/badge/ruff-clean-0EA5E9)

---

## Highlights

- **Lazy loading (idle until upload):** Opening the app never downloads or runs PyTorch weights on its own. Models load once on demand via `@st.cache_resource` only after you upload an image, capture from webcam, or explicitly click a sample.
- **Fixes the Mango vs Apple failure mode & expands open-world coverage:** ImageNet-1K and COCO-80 omit plain `"mango"` and crop-disease classes. FieldLens pairs **calibrated 19-class dataset heads** (`animals` / `fruits` / `crops` / `roads`) with **108-label multi-template SigLIP 2 / SigLIP / OpenCLIP zero-shot recognition**, routing unlisted objects cleanly to open-world mode instead of forcing them into 19 classes.
- **Broader Hugging Face training script (`scripts/train_hf_colab.py`):** Pulls verified Hugging Face Hub datasets (`Rapidata/Animals-10`, `timm/oxford-iiit-pet`, `PedroSampaio/fruits-360`, `mohanty/PlantVillage`, `vasilisy/road-crack-dataset`, `ethz/food101`) to train SigLIP 2 probes on a free Colab GPU.
- **Interactive Warm Editorial Light Studio:** Features an on-demand Upload Guide, **Interactive Domain Explorer** (model vs. shortcut baseline + 19 real class thumbnails with F1), **Confidence Threshold Simulator**, and **Spot the Class** mystery photo quiz — all with zero model load until you upload or click inspect.
- **5-model CLIP/ConvNeXt/Fusion + 5-CNN transfer benchmark:** Compares `clip_linear`, `clip_mlp`, `convnext_linear`, `fusion_linear`, and `fusion_mlp` (`scripts/train_proper.py`) **plus** `MobileNetV2`, `MobileNetV3-Large`, `EfficientNetB0`, `ResNet50`, and `DenseNet121` (`scripts/benchmark_cnns.py`, reporting ROC-AUC, weighted F1, ECE, params, MB, MPS & CPU latency) on identical leak-free splits.
- **True Grad-CAM & Grad-CAM++ explainability:** Gradient-weighted Class Activation Maps (`pytorch-grad-cam`) with method toggle (`Grad-CAM` / `Grad-CAM++`), target-class picker (top-1..5 `timm`), peak quadrant, center/border energy ratio, colormaps, and opacity control.
- **Similar-image retrieval (train split only):** Precomputed OpenCLIP `ViT-B-32` retrieval index (`models/retrieval_index.npz`, `7,400` train images — zero val/test leakage) displays the top-5 closest training neighbors with cosine similarity.
- **5-tab Studio + Dataset Explorer + History & Feedback:** `Studio`, `Dataset Explorer` (imbalance SVG, dimensions, perceptual near-duplicates, sample provenance, licence table, contact sheet, 19-class gallery), `Model Intelligence` (reliability & risk-coverage SVGs, confusion matrices, CNN benchmark, LOCO), `Evidence Assistant`, and `History & Batch` (SQLite log, human corrections, retraining queue, CSV/JSON export, explicit Run-triggered batching).
---

## Architecture

```mermaid
flowchart LR
  U["Image Upload / Webcam / Sample"] --> P["EXIF Fix + Safe RGB + Bicubic 384px"]
  P --> C["OpenCLIP ViT-B-32 (512-d)"]
  P --> N["ConvNeXt-Base (1024-d)"]
  C --> F["L2-Normalized Fusion (1536-d)"]
  N --> F
  C --> R["Calibrated Router (clip_linear)"]
  R --> D["Winning Domain Model (models/classifiers/*.npz)"]
  F --> D
  N --> G["Grad-CAM (pytorch-grad-cam)"]
  C --> Z["OpenCLIP Zero-Shot (Prompt Ensemble)"]
  D --> UI["Streamlit Studio + Evidence Assistant + Audit Tab"]
  G --> UI
  Z --> UI
```

---

## Verified Benchmark Results (`data/manifest.csv`, `seed = 42`)

Splits are assigned **globally per domain by `group_id`** (`train = 7,400`, `validation = 1,542`, `test = 1,557`; zero group or SHA-256 leakage verified by `tests/test_manifest_and_splits.py`). `manifest_sha256`: `931297d6ddfe1f0a81f63ad0e34c96f65f3558d726304b2e9d40578a44a5d8fa`.

### Winning Models vs Mandatory Shortcut Baselines

| Domain | Classes | Selected Winner (val F1) | Test Accuracy (95% CI) | Macro F1 | ECE (Raw → Cal) | Brier | Best Shortcut |
|---|---:|---|---:|---:|---:|---:|---:|
| **Router** | 4 domains | `clip_linear` | **100.0%** | 100.0% | 0.1054 → 0.0009 | 0.0005 | — |
| **Animals** | 10 | `fusion_linear` | **98.8%** (98.0–99.6%) | 98.8% | 0.0962 → 0.0067 | 0.0187 | 23.1% (size) |
| **Fruits** | 4 | `clip_linear` | **100.0%** (100.0–100.0%) | 100.0% | 0.0269 → 0.0016 | 0.0008 | 75.4% (RGB) |
| **Crops** | 2 | `clip_mlp` | **72.1%** (67.2–77.2%) | 68.9% | 0.1609 → 0.1420 | 0.4056 | **71.0% (RGB)** |
| **Roads** | 3 | `fusion_mlp` | **68.2%** (61.8–74.6%) | 68.0% | 0.0476 → 0.0352 | 0.4485 | **64.6% (metadata)** |

### Full 5-Model Architecture Comparison (`data/model_comparison.json`)

| Domain | Candidate | Val Macro F1 | Test Accuracy | Test Macro F1 | ECE (Cal) | Brier |
|---|---|---:|---:|---:|---:|---:|
| Animals | `clip_linear` | 99.1% | 98.4% | 98.4% | 0.0256 | 0.0306 |
| Animals | `clip_mlp` | 99.1% | 98.5% | 98.5% | 0.0074 | 0.0236 |
| Animals | `convnext_linear` | 99.3% | 98.7% | 98.7% | 0.0057 | 0.0197 |
| Animals | **`fusion_linear` ★** | **99.5%** | **98.8%** | **98.8%** | **0.0067** | **0.0187** |
| Animals | `fusion_mlp` | 99.5% | 99.3% | 99.3% | 0.0043 | 0.0139 |
| Crops | `clip_linear` | 84.7% | 73.8% | 71.5% | 0.0851 | 0.3489 |
| Crops | **`clip_mlp` ★** | **89.0%** | **72.1%** | **68.9%** | **0.1420** | **0.4056** |
| Crops | `convnext_linear` | 87.2% | 67.9% | 64.9% | 0.1670 | 0.4376 |
| Crops | `fusion_linear` | 89.0% | 70.0% | 67.0% | 0.1420 | 0.4109 |
| Crops | `fusion_mlp` | 88.5% | 59.3% | 50.2% | 0.2736 | 0.5844 |
| Fruits | **`clip_linear` ★** | **100.0%** | **100.0%** | **100.0%** | **0.0016** | **0.0008** |
| Fruits | `clip_mlp` | 100.0% | 99.7% | 99.7% | 0.0025 | 0.0048 |
| Fruits | `convnext_linear` | 100.0% | 99.7% | 99.7% | 0.0287 | 0.0125 |
| Fruits | `fusion_linear` | 100.0% | 100.0% | 100.0% | 0.0089 | 0.0030 |
| Fruits | `fusion_mlp` | 100.0% | 100.0% | 100.0% | 0.0000 | 0.0000 |
| Roads | `clip_linear` | 60.4% | 66.4% | 66.1% | 0.0432 | 0.4498 |
| Roads | `clip_mlp` | 63.7% | 68.2% | 67.9% | 0.0469 | 0.4360 |
| Roads | `convnext_linear` | 60.2% | 63.6% | 62.8% | 0.0836 | 0.4587 |
| Roads | `fusion_linear` | 63.1% | 66.4% | 65.9% | 0.0847 | 0.4414 |
| Roads | **`fusion_mlp` ★** | **64.6%** | **68.2%** | **68.0%** | **0.0352** | **0.4485** |

*★ Selected strictly by validation macro-F1 (ties broken by first evaluated candidate) without peeking at test.*

### Classic 5-CNN Transfer Benchmark (`data/cnn_benchmark.json`)

Measured via `scripts/benchmark_cnns.py` on **Apple Silicon MPS** (`224×224`, identical `data/manifest.csv` splits, frozen ImageNet features + validation-tuned class-balanced L2 logistic regression + validation temperature scaling):

| Backbone | Params / FP32 Size | MPS / CPU Latency | Animals Acc (AUC) | Crops Acc (AUC) | Fruits Acc (AUC) | Roads Acc (AUC) |
|---|---:|---:|---:|---:|---:|---:|
| **MobileNetV2** | `2.22M` / `8.5 MB` | `36.7 / 27.0 ms` | `96.8%` (`0.9987`) | `58.6%` (`0.7119`) | `100.0%` (`1.0000`) | `63.2%` (`0.8128`) |
| **MobileNetV3-Large** | `4.20M` / `16.0 MB` | `41.7 / 28.7 ms` | `97.5%` (`0.9992`) | `65.5%` (`0.7575`) | `100.0%` (`1.0000`) | `65.0%` (`0.8055`) |
| **EfficientNetB0** | `4.01M` / `15.3 MB` | `52.1 / 38.0 ms` | `97.7%` (`0.9993`) | `58.6%` (`0.6805`) | `99.7%` (`1.0000`) | `63.6%` (`0.8236`) |
| **ResNet50** | `23.51M` / `89.7 MB` | `39.7 / 67.7 ms` | `97.7%` (`0.9991`) | `56.6%` (`0.6583`) | `100.0%` (`1.0000`) | **`69.1%`** (`0.8173`) |
| **DenseNet121** | `6.95M` / `26.5 MB` | `108.6 / 243.4 ms` | `95.7%` (`0.9983`) | `54.1%` (`0.5790`) | `100.0%` (`1.0000`) | `65.5%` (`0.8135`) |

*Note: On `crops`, every frozen ImageNet CNN scores below the `71.0%` mean-RGB shortcut baseline (`54.1%–65.5%`). Full Stage-2 end-to-end fine-tuning requires GPU/Colab (`src/model_training.py`).*

### Generalization Checks

- **Crops shared-species control** (9 species having both `Healthy` and `Diseased`, `n_train = 1,217`, `n_test = 290`): **68.3%** accuracy (`65.4%` macro F1).
- **Roads leave-one-country-out (`fusion_mlp` space):**

| Held-out Source | Accuracy | `n` | Classes Present |
|---|---:|---:|---|
| `China_Drone` | 62.2% | 74 | Cracks, Potholes |
| `China_MotorBike` | 46.8% | 77 | Cracks, Potholes |
| `Japan` | 33.7% | 267 | Cracks, Normal_Roads, Potholes |
| `Czech` | 28.1% | 121 | Cracks, Normal_Roads, Potholes |
| `United_States` | 27.9% | 140 | Cracks, Potholes |
| `Norway` | 20.8% | 346 | Cracks, Normal_Roads, Potholes |
| `India` | 16.8% | 475 | Cracks, Normal_Roads, Potholes |

### Live Sample Verification (`engine.py` on Apple Silicon MPS)

```text
[mango.jpg        ] PRIMARY=Mango (100.0%) via Trained fruits model (clip linear)     | ood_dist=0.082 | CLIP=mango (61.8%)
[apple.jpg        ] PRIMARY=Apple (100.0%) via Trained fruits model (clip linear)     | ood_dist=0.203 | CLIP=apple (98.0%)
[dog.jpg          ] PRIMARY=Dog (99.9%)   via Trained animals model (fusion linear)   | ood_dist=0.411 | CLIP=dog (99.9%)
[diseased_crop.jpg] PRIMARY=Diseased (97.5%) via Trained crops model (clip mlp)       | ood_dist=0.089 | CLIP=diseased plant leaf with spots or blight (97.9%)
[pothole.jpg      ] PRIMARY=Normal_Roads (51.7%) via Trained roads model (fusion mlp) | ood_dist=0.199 | CLIP=normal clean paved road (95.8%)
```

---

## Quickstart

```bash
git clone https://github.com/chetx27/sic-project.git
cd sic-project
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Open **http://localhost:8501**. No models load until you upload an image or click a sample card.

### Reproduce Data Audit, Training & Checks

```bash
# Dev tools (pytest + ruff)
.venv/bin/pip install -r requirements-dev.lock.txt

# 1. Rebuild leak-free manifest (read-only over dataset/raw/)
.venv/bin/python scripts/build_manifest.py

# 2. Recompute mandatory shortcut baselines (metadata / size / mean RGB)
.venv/bin/python scripts/shortcut_baselines.py

# 3. Train & benchmark all 5 architectures per domain (saves models/classifiers/*.npz)
.venv/bin/python scripts/train_proper.py

# 4. Run perceptual duplicate / quality audit + contact sheet
.venv/bin/python scripts/audit_dataset.py

# 5. Benchmark 5 classic CNN backbones + build train-only retrieval index
.venv/bin/python scripts/benchmark_cnns.py
.venv/bin/python scripts/build_retrieval_index.py

# 6. Lint & unit tests
.venv/bin/ruff check app.py agent.py engine.py history_store.py styles.py scripts src tests
.venv/bin/pytest -v tests/
```

---

## Free Hosting (Streamlit Community Cloud)

1. Push `chetx27/sic-project` (branch `main`) to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app** → Repository: `chetx27/sic-project`, Branch: `main`, Main file path: **`app.py`**.
4. Click **Deploy** — Streamlit installs `requirements.txt` automatically.
5. On CPU-only cloud instances, pick `ConvNeXt-Small` or `EfficientNetV2-S` in the sidebar for faster Grad-CAM runs (note: the `fusion` models for `animals` and `roads` activate specifically when `ConvNeXt-Base` is selected).

---

## Repository Structure

```text
sic-project/
├── app.py                        # Streamlit Studio (lazy loading, 4 tabs, batch exports)
├── engine.py                     # PyTorch timm + OpenCLIP + trained .npz heads + Grad-CAM
├── agent.py                      # Local Evidence Assistant + optional BYO-key LLM client
├── styles.py                     # Obsidian studio CSS (non-wrapping segmented tabs, cards, SVG bars)
├── requirements.txt              # Runtime pins (handles Intel macOS torch==2.2.2 + numpy<2)
├── requirements-dev.lock.txt     # Pinned pytest/ruff dev environment
├── pyproject.toml                # ruff & pytest config
├── .gitattributes                # LF normalization & Python Linguist detection
├── .github/workflows/ci.yml      # GitHub Actions: ruff + pytest on Python 3.11
├── models/classifiers/           # Winning calibrated portable weights (~2.0 MB total)
│   ├── animals.npz               # fusion_linear (114 KB)
│   ├── crops.npz                 # clip_mlp (487 KB)
│   ├── fruits.npz                # clip_linear (18 KB)
│   ├── roads.npz                 # fusion_mlp (1.4 MB)
│   └── router.npz                # clip_linear (18 KB)
├── samples/                      # 5 sample images + 19 real class reference previews (samples/classes/)
├── data/
│   ├── manifest.csv              # 10,499 images with SHA-256, provenance, group IDs & splits
│   ├── manifest_summary.json     # Aggregate counts & manifest SHA-256
│   ├── shortcut_baselines.json   # Chance, metadata, size & mean-RGB baselines + 95% CIs
│   ├── trained_model_metrics.json# Winning models, confusion matrices, per-class & LOCO metrics
│   └── model_comparison.json     # All 5 benchmarked architectures per domain
├── scripts/
│   ├── build_manifest.py         # Deterministic leak-free global per-domain group splitter
│   ├── fetch_data.py             # Upstream dataset sources & SHA-256 verifier
│   ├── shortcut_baselines.py     # Shortcut baseline evaluator
│   └── train_proper.py           # 5-model trainer, validator, temperature scaler & exporter
├── src/                          # Shared calibration, preprocessing, explanation & ONNX helpers
├── tests/                        # 39 pytest checks (leakage, calibration, preprocessing, pipeline)
└── notebooks/                    # Exploratory & legacy training notebooks
```

---

## Dataset Provenance & Licences

| Subset | Images | Upstream Source | Licence Status |
|---|---:|---|---|
| Roads | 1,500 | RDD2022 (`sekilab/RoadDamageDetector`) | **CC-BY-SA-4.0** (verified) |
| Crops | 2,000 | PlantVillage (`spMohanty/PlantVillage-Dataset`) | **CC-BY-SA-3.0** (verified) |
| Fruits (`100×100`) | 1,503 | Fruits-360 (`github.com/fruits-360`) | **CC-BY-SA-4.0** (verified; rename lost IDs) |
| Fruits (non-`100×100`) | 496 | Mixed / unverified | **UNVERIFIED — exclude/replace before redistribution** |
| Animals | 5,000 | Animals-10 (`alessiocorrado99/animals10`) | **UNVERIFIED per image** (Kaggle listing: GPL-2.0) |

---

## Honest Limitations

- **122 perceptual near-duplicate pairs leak across splits:** 64-bit dHash (`<=2`, RGB MAD `<=2.0`) detected `135` same-split and `122` cross-split pairs (0 cross-class, 0 exact SHA-256) in `animals`. The affected splits should be rebuilt with perceptual-duplicate groups before treating the animal test score as definitive.
- **Quick-sample provenance:** All 5 `samples/*.jpg` previews originate from `train` split (and `samples/pothole.jpg` is a wide Norwegian highway frame); upload your own photo for true out-of-sample inspection.
- **Roads (`68.2%` fusion_mlp; `69.1%` ResNet50) and Crops (`72.1%`; `68.3%` shared-species)** remain close to trivial shortcut accuracy (`64.6%` metadata, `71.0%` mean RGB) and generalize poorly across unseen countries (`16.8%`–`33.7%` LOCO). Outputs are **not** professional road engineering inspections or agronomic diagnoses.
- **Fruits (`100.0%`)** reflects the committed split where `75.2%` of images are `100×100` cut-outs; held-out real-world field phone photos (≥50 per domain) are still needed.
- **Animals-10** per-image rights remain unverified.
- **Raw images tracked historically:** `dataset/raw/` has been untracked from `main`, though historical commits still retain it unless history is explicitly rewritten.
- **Previous web prototype:** The earlier Next.js/TypeScript app (`web/`) was removed at user request and remains preserved in Git history at `512e858d`.
