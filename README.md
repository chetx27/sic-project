# FieldLens

**Look closer. See beyond.** — An open-world visual intelligence experience in Python & Streamlit (**Mineral Obsidian** `#080909` / `#111312` / `#191B19` / `#F4F2EC` / `#D7F36A`), featuring a **custom zero-dependency WebGL/GLSL 3D visual specimen sculpture** (`Feather → Leaf → Wing → Fragments`), a **liquid-glass navigation pill**, an interactive **GPU Studio image canvas**, **calibrated specialist models (19 classes across 4 domains)**, **hierarchical zero-shot recognition (267 taxonomy concepts across 6 domains)**, **5 honest outcome states**, and **Grad-CAM++ attribution**.

---

## Before vs. After Feature Inventory

| Capability | Before | After (FieldLens) |
|---|---|---|
| Product identity & UI theme | Mixed naming, high-contrast/dark contrast bugs | Standardized **FieldLens** · Mineral Obsidian cinematic 3D (`.streamlit/config.toml` `base = "dark"`) with custom WebGL/GLSL components |
| Recognition vocabulary | 19 trained classes + flat 108-label fallback | **267 hierarchical YAML nodes** across 6 domains (`animals`, `plants`, `fruits`, `crops`, `roads`, `general_objects`) — only the 19 actual classes marked `TRAINED` |
| Open-world uncertainty | 3-state badge | **5 honest outcomes:** `confident`, `likely` (`"Possible identification: …"`), `alternatives`, `general_only`, `unsupported` |
| Score transparency | Mixed percentages | Separate `classifier_probability`, `zero_shot_relative_score`, `siglip_sigmoid`, `cosine_similarity`, and `ood_distance` + disagreement alerts |
| Domain task separation | Single label for crops & roads | **Crops:** species guess / health / experimental symptom / caution. **Roads:** surface / defect / localization / severity (`NOT_YET_SUPPORTED`) |
| Multi-object detection | Absent | Honest optional adapter (`fieldlens/detection.py`) — never fabricates bounding boxes when local weights are absent |
| Dataset intelligence | Static summary JSON | Interactive manifest explorer extracting **38 verifiable PlantVillage `species × condition` sub-labels**, split-gap alerts, licence status, and real sample gallery |
| Active learning | Manual history table | Consent-gated saving, uncertain/OOD review queue, approved-only export (`auto_train_allowed: false`) |
| Navigation & disclosure | Crowded landing page | Full-viewport 3D hero + scroll storytelling (`home`) and liquid-glass pill across `Studio`, `Explore`, `How It Works`, `Models`, and `About` (Tracker / Batch / Assistant) |

---

## FieldLens 2.0 Intelligence Suite

| Capability | Module | What It Actually Does |
|---|---|---|
| **Image Comparison Lab** | `fieldlens/image_comparison.py` | Side-by-side comparison of two photos (or a photo vs. crop/resize/brightness copy) computing **OpenCLIP / SigLIP cosine similarity**, a **256×256 lime pixel-difference heatmap**, brightness/aspect delta, and dual classification — with one-click built-in demos. |
| **Model Debate** | `fieldlens/model_debate.py` | Independent readout across Specialist, OpenCLIP/SigLIP, optional second-opinion VLM, and ImageNet-1K with ranking differences and honest conflict summaries. |
| **Visual Evidence Explorer** | `fieldlens/evidence_explorer.py` | Interactive percentage-region cropper comparing full-frame vs. cropped predictions plus alternative-candidate evidence lookup. |
| **Uncertainty Intelligence** | `fieldlens/uncertainty.py` | Pixel sharpness/exposure/contrast checks, margin & OOD diagnostics, entropy, validation calibration reference, and strictly separate score scales. |
| **Prediction Consistency Test** | `fieldlens/consistency.py` | 7 non-destructive perturbations (brightness ±25%, contrast +30%, crop 80%, resize 50%, JPEG Q=35) measuring real prediction stability. |
| **Smart Reference Matching** | `fieldlens/reference_matching.py` | Domain-filtered train-split retrieval over `models/retrieval_index.npz` plus read-only approved Tracker cross-checks. |
| **Model Blind-Spot Insights** | `fieldlens/blind_spots.py` | Real top confused pairs from held-out confusion matrices, smallest classes, and live SQLite disagreement/correction tracking. |

---

## Architecture

```text
fieldlens/
├── components/
│   ├── __init__.py     # Bidirectional Streamlit component declarations
│   ├── hero_experience/# Full-viewport WebGL 3D specimen, liquid-glass nav & scroll story
│   ├── nav_pill/       # Persistent liquid-glass navigation pill
│   └── studio_canvas/  # Interactive zoom, pan, fit, fullscreen & heatmap/overlay blend canvas
├── taxonomy.py         # YAML loader, lineage graph, search & support-status filtering
├── open_world.py       # 2-stage hierarchical VLM router (CLIP/SigLIP), cached text embeddings, 5 outcomes, task breakdowns
├── detection.py        # Honest optional local detector hook (ultralytics YOLO / torchvision cache check)
├── datasets.py         # Manifest loader, 38 verifiable PlantVillage sub-labels, filters & real gallery
├── active_learning.py  # Consent-gated saving, uncertain queue & approved-only export
└── orchestrator.py     # Safe image validation, disagreement detection, score explanations, summary builder

configs/taxonomy/       # animals.yaml, plants.yaml, fruits.yaml, crops.yaml, roads.yaml, general_objects.yaml
engine.py               # Backward-compatible facade wiring timm, OpenCLIP/SigLIP, .npz probes, retrieval & Grad-CAM++
agent.py                # Deterministic grounded Evidence Assistant + optional BYO-key LLM
history_store.py        # Local SQLite prediction log (data/history.sqlite3, gitignored)
app.py                  # 6-tab FieldLens Streamlit application
styles.py               # Mineral Obsidian stylesheet (#080909 / #111312 / #191B19 / #F4F2EC / #D7F36A)
```

---

## Model Roles & Honest Support Levels

| Status | Count | Meaning |
|---|---:|---|
| `TRAINED` | **19** | Supervised calibrated heads committed in `models/classifiers/*.npz` (`animals`: 10, `fruits`: 4, `crops`: 2, `roads`: 3) |
| `ZERO-SHOT` | **227** | Matched via cached OpenCLIP / SigLIP / SigLIP 2 text prototypes (not fine-tuned on our dataset) |
| `EXPERIMENTAL` | **18** | Specific crop disease patterns & extended road defect subtypes — preliminary visual match only |
| `NOT_YET_SUPPORTED` | **3** | Documented gaps (`Unknown Leaf Condition`, `Surface Deformation`, `Damage Severity Grading`) excluded from winning guesses |

### Verified Benchmark Summary (`data/manifest.csv`, `10,499` images)

| Domain | Classes | Winner | Test Acc (95% CI) | Macro F1 | ECE (Raw → Cal) | Best Shortcut |
|---|---:|---|---:|---:|---:|---:|
| **Router** | 4 domains | `clip_linear` | **100.0%** | 100.0% | 0.1054 → 0.0009 | — |
| **Animals** | 10 | `fusion_linear` | **98.8%** (98.0–99.6%) | 98.8% | 0.0962 → 0.0067 | 23.1% (size) |
| **Fruits** | 4 | `clip_linear` | **100.0%** (100.0–100.0%) | 100.0% | 0.0269 → 0.0016 | 75.4% (RGB) |
| **Crops** | 2 | `clip_mlp` | **72.1%** (67.2–77.2%) | 68.9% | 0.1609 → 0.1420 | **71.0% (RGB)** |
| **Roads** | 3 | `fusion_mlp` | **68.2%** (61.8–74.6%) | 68.0% | 0.0476 → 0.0352 | **64.6% (metadata)** |

---

## Quickstart

```bash
git clone https://github.com/chetx27/sic-project.git
cd sic-project
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Open **http://localhost:8501**. Models load lazily only after you upload an image, capture via webcam, or click a sample photo.

### Optional Hugging Face Training Expansion (Google Colab)

Use [scripts/train_hf_colab.py](scripts/train_hf_colab.py) on a Colab GPU to expand specialist probes with verified Hugging Face Hub datasets (`Rapidata/Animals-10`, `timm/oxford-iiit-pet`, `PedroSampaio/fruits-360`, `mohanty/PlantVillage`, `vasilisy/road-crack-dataset`, `ethz/food101`).

---

## Streamlit Community Cloud Deployment

1. Merge the PR branch containing `.streamlit/config.toml`, `configs/taxonomy/`, `fieldlens/`, and updated app files into `main`.
2. Open [share.streamlit.io](https://share.streamlit.io) → repository `chetx27/sic-project`, branch `main`, main file **`app.py`**.
3. If already deployed, click **Reboot app** after merging `main`.
4. Note: `requirements.txt` scopes `numpy<2.0.0`, `pandas<3.0.0`, and `pyarrow<20.0.0` to Intel macOS (`Darwin x86_64`) so Linux Python 3.14 Cloud instances use prebuilt wheels cleanly.

---

## Dataset Provenance & Licences

| Subset | Images | Source | Licence Status |
|---|---:|---|---|
| Roads | 1,500 | RDD2022 (`sekilab/RoadDamageDetector`) | **CC-BY-SA-4.0** (verified) |
| Crops | 2,000 | PlantVillage (`spMohanty/PlantVillage-Dataset`) | **CC-BY-SA-3.0** (verified) |
| Fruits (`100×100`) | 1,503 | Fruits-360 | **CC-BY-SA-4.0** (verified; rename lost IDs) |
| Fruits (non-`100×100`) | 496 | Mixed / unverified | **UNVERIFIED — review before redistribution** |
| Animals | 5,000 | Animals-10 | **UNVERIFIED per image** (Kaggle listing: GPL-2.0) |

---

## Honest Limitations

- **Split-group bugs in existing `data/manifest.csv`:**
  - `scripts/build_manifest.py` grouped PlantVillage leaves by lab prefix, leaving **0 Healthy Grapes**, **0 Healthy Tomatoes**, and **0 Diseased Cherries** in `train`. That drives the `72.1%` `crops.npz` score and frequent Healthy → Diseased false positives.
  - `roads` grouped images into 47 country+prefix chunks, leaving **0 test images** for `Norway`, `China_Drone`, and `China_MotorBike` (LOCO drops to `16.8%` on `India`).
  - `122` perceptual near-duplicate pairs (dHash ≤ 2) cross splits in `animals`.
- **Legacy Colab `.keras` models (`models/final_models/*.keras`, 89 MB):** Saved with Keras 3.15 and require TensorFlow/Keras 3.15 to execute; live FieldLens uses portable `.npz` probes + PyTorch/OpenCLIP/SigLIP.
- **No fabricated multi-object bounding boxes:** Multi-object detection requires locally installed `ultralytics` + `.pt` weights under `models/detectors/`. In offline or default Cloud setups, FieldLens runs whole-image recognition and clearly displays that status.
- **Grad-CAM is not causal proof:** Heatmaps visualize where the `timm` ImageNet-1K backbone concentrates activation for its chosen target class — not proof of domain reasoning.
- **Historical `dataset/raw/` in Git:** Untracked from `main`, though older commits still store it unless history is explicitly rewritten.
- **No clinical, structural, or agronomic guarantees:** Crop disease and road damage predictions are preliminary visual estimates only.
