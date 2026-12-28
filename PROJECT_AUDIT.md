# PROJECT_AUDIT.md — Aperture (Complete Repository Audit)

> **Audit Basis:** Inspected actual working tree on branch `main` at commit `e9ebb529` (`chetx27/sic-project`), including source code, configs, artifacts, manifests, tests, `.github/workflows/ci.yml`, and raw images under `dataset/raw/`. Zero findings are taken from README claims alone.

---

## 0. Critical Stack Discrepancy Notice

The Master Project Audit specification references the repository's **previous** state (`web/`, Next.js/TypeScript/Tailwind, API routes, TensorFlow.js/Transformers.js, `README_MEMBER3.md`, and 0-byte `models/classifiers/*.keras`).

**Actual state on `main` (`e9ebb529`):**
- At the repository owner's earlier explicit direction, `web/`, `README_MEMBER3.md`, `COLAB_GUIDE.md`, `src/legacy/`, 0-byte `.keras` files, and the old Next.js routes were removed in commits `06f274bb` and `3a466da5`.
- The codebase currently contains **zero `.ts`/`.tsx`/`.js`/`.css` files** on `main` and runs as a **100% Pure Python + Streamlit + PyTorch (`timm` / `open-clip-torch` / `pytorch-grad-cam`)** workbench.
- The last Next.js/TypeScript snapshot remains preserved in Git history at **`512e858d`** (and Phase 1–7 Light Table earlier on `main` at `69c3284f`).
- **Recommendation:** Audit and upgrade the **active pure-Python Streamlit + PyTorch stack** without silently resurrecting `web/` or rewriting history. Restoring `web/` alongside a FastAPI/ONNX backend remains optional and requires explicit owner confirmation.

---

## 1. Existing Project Architecture

```text
app.py (744 lines)          Streamlit UI: Studio, Evidence Assistant, Model Audit, Batch
engine.py (652 lines)       PyTorch inference: timm, OpenCLIP, trained .npz heads, Grad-CAM
agent.py (245 lines)        Deterministic local Evidence Assistant + optional BYO-key LLM
styles.py (485 lines)       Custom dark obsidian CSS (non-wrapping segmented tabs, HTML tables)
models/classifiers/*.npz    5 calibrated portable weights (~2.0 MB total, frozen-encoder heads)
data/                       manifest.csv (10,499 rows), summary, shortcuts, model metrics & benchmark
scripts/                    build_manifest.py, fetch_data.py, shortcut_baselines.py, train_proper.py
src/                        Shared calibration, explanations, preprocessing, ONNX & legacy TF helpers
configs/                    4 domain JSON configs (animals, crops, fruits, roads)
notebooks/                  5 Jupyter notebooks (ALL have 0 executed outputs)
samples/                    5 quick-sample JPEGs + 19 real class reference previews
tests/                      4 pytest files (39 passing checks)
dataset/raw/                10,499 committed raw images (755 MB; .git = 1.4 GB)
```

---

## 2. 20-Point Audit Matrix

| # | Area | Verified State | Severity |
|---|---|---|---|
| 1 | Existing project architecture | Cohesive pure-Python runtime (`app.py`, `engine.py`, `agent.py`, `styles.py`); legacy TF/Keras pipeline in `src/` is disconnected from the live Streamlit app. | Medium priority |
| 2 | Frontend framework & components | Single monolithic `app.py` (744 lines) + `styles.py` (485 lines). No Next.js/React on `main`. Lacks dedicated Dataset Explorer, History/Feedback persistence, and Model Arena/CNN comparison views. | High priority |
| 3 | ML models currently implemented | 5 pretrained backbones selectable/installed (`ConvNeXt-Base/Small`, `EfficientNetV2-S`, `OpenCLIP ViT-B-32/B-16/L-14`) + 5 trained `.npz` linear/MLP heads (`models/classifiers/`). No fine-tuned end-to-end CNN weights. | High priority |
| 4 | Genuinely trained vs pretrained | **Genuinely trained (frozen-encoder heads):** `router.npz`, `animals.npz`, `fruits.npz`, `crops.npz`, `roads.npz` via `scripts/train_proper.py`. **Pretrained external:** `OpenCLIP`, `ConvNeXt`, `EfficientNetV2`. | Medium priority |
| 5 | Actual model weight availability | All 5 `.npz` files present (`17.9 KB` to `1.4 MB`, `~2.0 MB` total). Base encoders download from Hugging Face Hub on first inference (`~/.cache/huggingface/hub/`). | Low priority |
| 6 | Dataset structure & counts | `10,499` visible images (`fruits/Apple` = `499`, all other classes = `500` except `crops`: `Diseased=1,040`, `Healthy=960`). `dataset/raw/` still tracked in Git (`10,516` files incl. `.gitkeep`, `.git = 1.4 GB`). | Critical |
| 7 | Number of classes per domain | 4 domains, 19 classes total (`animals=10`, `fruits=4`, `crops=2`, `roads=3`). Crops collapses 14 species & multiple diseases into binary `Healthy`/`Diseased`. | High priority |
| 8 | Class imbalance | Animals `1.00×`, Fruits `1.002×`, Roads `1.00×`, Crops `1.08×` overall — **but severe subgroup imbalance** within species (`Tomato` `360 Diseased / 80 Healthy`, `Orange`/`Squash` diseased-only, `Blueberry`/`Raspberry`/`Soybean` healthy-only) and countries (`United_States` has 0 `Normal_Roads`). | High priority |
| 9 | Image quality & label quality | 0 corrupted files, 0 missing files; 2 `RGBA` PNGs; `animals` images down to `60×57` px; `fruits` `75.2%` `100×100` cut-outs. **`samples/pothole.jpg` (`Norway_000903.jpg`)** shows a wide highway with a tiny spot/manhole, demonstrating RDD2022 scale/label noise under whole-image classification. | High priority |
| 10 | Duplicate & near-duplicate images | 0 exact SHA-256 duplicates, **BUT 64-bit dHash (`<=2`, `RGB_MAD<=2.0`) detects `135` same-split and `122` CROSS-SPLIT near-duplicate pairs** (0 cross-class) — primarily Bing `OIP-*` thumbnails in `animals`! | **Critical** |
| 11 | Data leakage risks | (a) `122` perceptual near-duplicate pairs leak across `train`/`validation`/`test`. (b) **All 5 `samples/*.jpg` quick-test photos come from `train` split!** (c) Fruits-360 rotation IDs were lost on rename (10-index block proxy). | **Critical** |
| 12 | Training & validation procedures | `scripts/train_proper.py` properly uses validation-only model selection (`val macro-F1`) & temperature scaling, class weighting, AdamW + Cosine LR + label smoothing + early stop. **Gap:** `eval_roads_loco()` and `eval_crops_shared_species()` hardcode `LogisticRegression` (`C=1.0`) even when the winning model is `mlp` (`roads`, `crops`). | High priority |
| 13 | Evaluation methodology | Strong: bootstrap 95% CIs, macro F1, confusion matrices, ECE/NLL/Brier, risk-coverage, shortcut baselines, LOCO, shared-species control. **Missing:** ROC-AUC, weighted P/R/F1, classic CNN benchmark (`MobileNetV2/V3/EfficientNetB0/ResNet50/DenseNet121`), and held-out field test set (≥50/domain). | High priority |
| 14 | Inference pipeline | Robust EXIF/RGBA/CMYK→RGB, bicubic center-crop, separate score scales, centroid OOD cosine check. **Gap:** `SHORTCUT_WARNINGS` hardcoded test numbers instead of reading metrics JSON; `fusion` models silently degrade to OpenCLIP if user picks `ConvNeXt-Small`/`EfficientNetV2-S` (shows warning inside card). | Medium priority |
| 15 | Explainability implementation | Real `GradCAM` on `timm` final spatial stage with peak quadrant & center/border stats. **Gaps:** Targets only top-1 ImageNet-1K class (omits `mango` & crop diseases); lacks `Grad-CAM++` toggle, target-class picker, and similar-image retrieval. | High priority |
| 16 | Frontend/backend integration | Direct in-process Python calls inside Streamlit (`@st.cache_resource`). Clean, zero CORS/serialization failures, lazy loading on upload only. **Bug:** `Batch` tab re-runs immediately on every sidebar change; `last_inline` assistant answer is global rather than keyed by active image. | Medium priority |
| 17 | Broken or incomplete features | (a) `agent.py` fallback message hardcoded `"via OpenCLIP"` even when the calibrated trained model won. (b) `requests` imported directly by `agent.py` is **missing from `requirements.txt`**. (c) `.github/workflows/ci.yml` omits `agent.py` from `ruff check`. (d) `History & Feedback` persistence absent. (e) `notebooks/dataset_analysis.ipynb` has `0` code cells; all 5 notebooks have `0` outputs. | High priority |
| 18 | Performance & security problems | (a) **XSS risk:** `app.py` interpolates user-uploaded `file`, `p.label`, and `str(exc)` into raw HTML via `unsafe_allow_html=True` without `html.escape()`. (b) `agent.py` passes Gemini API key in URL query string (`?key=...`). (c) `engine.py` uses `np.load(..., allow_pickle=True)` because `classes` uses `dtype=object`. (d) `styles.py` imports Google Fonts externally (degrades offline). | **Critical** (XSS) / High |
| 19 | Technical debt | (a) `requirements-dev.lock.txt` pins `numpy==2.4.6` while runtime `requirements.txt` requires `numpy<2.0.0`. (b) Stale docstrings/paths in `docs/DATA_CARD.md` (`web/public/metrics/...`), `docs/DECISIONS.md` (old `train_probes.py`), `scripts/shortcut_baselines.py` (`web/public/...`), and `src/evaluation.py` (`Next.js`). (c) `app.py` hardcodes `"10,499"` KPI tile. | Medium priority |
| 20 | Missing documentation | Missing `PROJECT_AUDIT.md`, `DATASET_AUDIT.md`, `MODEL_AUDIT.md`, `UI_UX_AUDIT.md`, `IMPLEMENTATION_ROADMAP.md` (created in this audit); missing field-test protocol, road detection vs classification caveat in UI, and Colab TF/Keras vs local PyTorch reconciliation guide. | Medium priority |

---

## 3. Summary of Prioritized Findings

### Critical
1. **122 perceptual near-duplicate pairs leak across train/validation/test splits** (verified via 64-bit dHash `<=2` + RGB MAD `<=2.0`).
2. **All 5 Studio demo samples (`samples/*.jpg`) are taken from `train` split**, inflating visual impressions of model accuracy.
3. **Unescaped HTML injection (XSS)** in `app.py` when rendering uploaded filenames, custom labels, or exception text inside `unsafe_allow_html=True`.
4. **1.4 GB `.git` repository size** caused by `10,516` historically tracked files under `dataset/raw/` despite `.gitignore`.

### High priority
5. `requests` missing from `requirements.txt`; `agent.py` missing from CI `ruff check`.
6. No classic 5-CNN benchmark (`MobileNetV2`, `MobileNetV3-Large`, `EfficientNetB0`, `ResNet50`, `DenseNet121`), no ROC-AUC / weighted F1 / latency-size table.
7. `eval_roads_loco()` and `eval_crops_shared_species()` evaluate `LogisticRegression` even when `mlp` won.
8. Missing `Grad-CAM++`, target-class picker, and training-split-only similar-image retrieval.
9. Missing `Dataset Explorer`, `History & Feedback` (persistent SQLite + CSV export + retraining candidate queue), and calibration/risk-coverage SVGs.
10. Zero automated unit tests covering `engine.py`, `agent.py`, `app.py`, or `history_store.py`.
11. `models/classifiers/*.npz` `classes` array stored as `dtype=object`, requiring `allow_pickle=True`.
12. `animals` per-image licences and `496` non-`100×100` `fruits` images remain UNVERIFIED; `samples/pothole.jpg` illustrates RDD2022 bounding-box vs whole-image label noise.

### Medium priority
13. `agent.py` fallback misattributes trained-model verdicts to `"via OpenCLIP"`; Gemini API key passed via query string instead of `x-goog-api-key` header.
14. `Batch` tab lacks explicit Run trigger/caching; `last_inline` assistant answer not scoped per image.
15. `requirements-dev.lock.txt` (`numpy==2.4.6`) diverges from runtime `requirements.txt` (`numpy<2.0`).
16. Stale docs/docstrings referencing deleted `web/` and `scripts/train_probes.py`; `notebooks/dataset_analysis.ipynb` has zero code cells.

### Low priority
17. External Google Fonts import in `styles.py` falls back silently offline.
18. `app.py` hardcodes `"10,499"` KPI tile and `engine.py` `SHORTCUT_WARNINGS` hardcodes numbers instead of reading JSON artifacts.
19. `src/` TensorFlow/Keras pipeline remains untested end-to-end in local `.venv` (TF not installed on Intel macOS Python 3.11).
