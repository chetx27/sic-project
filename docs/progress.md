# Progress Log

## Phase 0 — Audit (Complete)

Verified all findings in Section 1 of the specification directly against commit `7e81173f` (`main`).

- Confirmed hardcoded showcase outputs (`94`, `91`, `86`, `97`) and scripted Q&A in `InteractiveShowcase.tsx`.
- Confirmed `saliency.ts` computed Sobel edges + RGB chroma distance + centre bias + DETR Gaussian blobs, not model attention.
- Confirmed `agentEngine.ts` was a template rule engine issuing P1/P2/P4 repair and treatment recommendations from a single label.
- Confirmed `models/classifiers/*.keras` are all 0 bytes and `web/public/models/` / `web/public/metrics/` are empty.
- Confirmed `transformers.web.js:30225–30235` uses `hypothesis_template = "This is a photo of {}"` and `sigmoid` for `siglip` vs `softmax` for `clip`.
- Confirmed `src/prediction.py:193` passed `size=` / `mode=` instead of `image_size=` / `resize_mode=` to `resize_image`.
- Measured `dataset/raw/` directly: **10,499 images** (+16 `.gitkeep`; `fruits/Apple` has **499**, not 500; 0 exact SHA-256 duplicates):
  - **Roads (1,500):** country prefix alone scores `958/1500 = 63.87%` (chance `33.3%`).
  - **Crops (2,000):** species prefix alone scores `1440/2000 = 72.00%` (chance `~50%`).
  - **Fruits (1,999):** `1,503/1,999 (75.2%)` are `100×100`; `Mango` is `500/500` `100×100`; renamed filenames lost group IDs.
  - **Animals (5,000):** filename naming mixes `OIP-*` and numeric IDs (`Cat` is `0/500` `OIP`, six classes are `500/500` `OIP`).
- Extra findings discovered:
  - Commit `7e81173f` overwrote B Avinash's merged PR #4 (`a9ce59b1`) and PR #5 (`73d154e6`) files; history remained intact.
  - Silent fallback in `visionEngine.ts:103` switched from SigLIP (sigmoid) to CLIP (softmax) on error.
  - Dead first `GradientTape` block in `src/prediction.py:143–155`.
  - Unrevoked `URL.createObjectURL` calls and 7 silent `.catch()` handlers across `web/src/`.
  - `.git` is `1.4G` (`10,516` tracked files under `dataset/raw/` despite `.gitignore`).

---

## Phase 1 — Truth and Bugs (Complete, waiting for approval)

Branch: `rebuild/phase-1-truth` (branched from `main` `7e81173f`).

### Changes made
1. **Preserved collaborator work:** restored B Avinash's PR #4/#5 files verbatim from `73d154e6` into `src/legacy/` and `notebooks/legacy_category_detection_member4.ipynb` with attribution in `src/legacy/README.md`.
2. **Removed fabricated/banned modules:** deleted `web/src/components/InteractiveShowcase.tsx`, `web/src/lib/saliency.ts`, `web/src/lib/agentEngine.ts`, `web/src/components/AgentCopilotDrawer.tsx`, and `web/src/app/api/agent/route.ts`.
3. **Fixed Python bugs & linting:**
   - `src/prediction.py`: fixed `resize_image(rgb, image_size=image_size, resize_mode=resize_mode)` and removed the dead first `GradientTape` pass in `compute_gradcam_heatmap`.
   - `src/model_training.py`: removed unused `build_tf_datasets` import inside `export_model_to_onnx`; sorted lazy imports.
   - `src/evaluation.py`, `src/data_collection.py`: sorted imports and removed unused `os` import.
   - `tests/test_ml_pipeline.py`: added `stretch` and `pad` assertions for `prepare_image_array`; moved module imports cleanly using `pyproject.toml` `pythonpath = ["."]`.
   - Added `pyproject.toml` (`ruff` + `pytest`), `requirements-dev.lock.txt` (pinned Python 3.11 dev tools), and `.github/workflows/ci.yml`.
4. **Fixed web truthfulness & inference correctness:**
   - `web/src/lib/types.ts`: added explicit `PredictionState` (`accepted`, `unsure`, `outside_domain`, `failed`) and `ScoreKind` (`similarity`, `probability`, `detector_score`).
   - `web/src/lib/constants.ts`: corrected raw count to `10,499` (`fruits/Apple = 499`), aligned default domain classes to the 19 classes present in `dataset/raw/`, recorded measured shortcut baselines, removed LLM provider config.
   - `web/src/lib/visionEngine.ts`: removed silent SigLIP→CLIP fallback; removed cross-scale `arbitratePrimaryPrediction`; passed explicit `hypothesis_template` (`"{}"` for full routing prompts, `"This is a photo of {}"` for short class noun phrases); enforced `minMargin`, `minSimilarity`, and `outside_domain` rejection with explicit `rejectionReason`.
   - `web/src/lib/imageUtils.ts`: kept only `createThumbnail` and `getImageDimensions` (no fake heatmap).
   - `web/src/lib/domainFacts.ts`: short cited static facts shown only on `accepted` predictions, plus non-professional inspection disclaimers for roads and crops.
   - `web/src/lib/tfjsBridge.ts`: updated return type to `score` + `scoreKind: "probability"`, marked experimental/unverified pending Phase 3 ONNX migration.
   - `web/src/lib/storage.ts`: removed silent quota fallback catch and LLM settings; surfaces errors explicitly.
   - Updated `page.tsx`, `studio/page.tsx`, `arena/page.tsx`, `analytics/page.tsx`, `history/page.tsx`, `settings/page.tsx`, `ImageInspector.tsx`, `AppShell.tsx`, `globals.css`, `layout.tsx`, `app.py`, and `README.md`.
   - Fixed batch mode in `studio/page.tsx` (now uses each run's returned `PipelineOutcome`, never `localStorage[0]`).
   - Revoked created `ObjectURL`s on cleanup in `studio/page.tsx` and `arena/page.tsx`.

### Verification output
- `.venv/bin/ruff check src tests app.py` → `All checks passed!`
- `.venv/bin/pytest -v tests/` → `30 passed in 2.90s`
- `cd web && rm -rf .next && npm run build && npm run typecheck` → compiled `8/8` static routes cleanly; `tsc --noEmit` exit `0`
- Fake-pattern grep (`InteractiveShowcase|AGENT_DEMOS|api/agent|arbitratePrimaryPrediction|Sobel|Attention heatmap|high-end|High-precision|Zero-Backend|localStorage.getItem("aperture_history_v1") ||`) → `CLEAN`
- Silent catch grep in `web/src/` → `CLEAN`

### Deferred to later phases (intentionally out of Phase 1 scope)
- Moving `dataset/raw/` out of git, verifying licences, creating `data/manifest.csv`, `scripts/fetch_data.py`, `docs/DATA_CARD.md`, and group-based splits → **Phase 2**.
- Training, shortcut baselines, temperature scaling, abstention thresholds, ONNX export, parity tests, true CAM/occlusion → **Phase 3**.
- Web Worker, Dexie IndexedDB migration, Zustand, Zod validation, offline self-hosted fonts (`Archivo`), file splitting (<300 lines) → **Phase 4**.
- Full Light Table design system, palette audit, and visual screenshots → **Phase 5**.
- Note: `eslint`, `prettier`, and `playwright` are not yet added to CI (`web/package.json` uses `typescript ^7.0.2`, check plugin compatibility in Phase 4/8).

---

## Phases 2–8 — Data Governance, Baselines, Architecture, and Light Table Workbench (Complete for CPU-verifiable scope)

Branch: `rebuild/phase-1-truth` (continues from `b22b3760`; user directed completing all remaining phases without stopping).

### Phase 2 — Data Governance
- Generated `data/manifest.csv` (`10,499` images, `manifest_sha256`: `931297d6ddfe1f0a81f63ad0e34c96f65f3558d726304b2e9d40578a44a5d8fa`, `seed = 42`) and `data/manifest_summary.json` read-only via `scripts/build_manifest.py`.
- Fixed cross-label `group_id` split leakage discovered by `tests/test_manifest_and_splits.py`: `assign_group_splits()` now assigns every `group_id` globally per domain using seeded largest-first balanced allocation (`train = 7,400`, `validation = 1,542`, `test = 1,557`).
- Added `scripts/fetch_data.py` (SHA-256 verification and upstream instructions) and `docs/DATA_CARD.md` with verified licences (RDD2022 CC-BY-SA-4.0, PlantVillage CC-BY-SA-3.0, Fruits-360 CC-BY-SA-4.0 for `1,503` `100×100` cut-outs; `496` non-`100×100` fruit photos and Animals-10 per-image rights flagged UNVERIFIED).
- Proposal to remove tracked `dataset/raw/` without rewriting git history is documented in `docs/DATA_CARD.md` (awaiting explicit user approval).

### Phase 3 — Shortcut Baselines, Calibration, Explanations, ONNX Pipeline
- Ran `scripts/shortcut_baselines.py` on the leak-free manifest and committed `web/public/metrics/shortcut_baselines.json` with bootstrap 95% CIs and roads leave-one-country-out majority accuracy.
  - Animals (`n_test=750`, chance `10.0%`): meta `20.0%`, size `23.1%`, RGB `21.6%`.
  - Crops (`n_test=290`, chance `50.0%`): meta `21.0%` (in-sample species correlation `72.0%`), size `45.5%`, RGB `71.0%`.
  - Fruits (`n_test=297`, chance `25.0%`): meta `33.7%`, size `40.1%`, RGB `75.4%`.
  - Roads (`n_test=220`, chance `33.3%`): meta `64.6%`, size `52.3%`, RGB `37.3%`; LOCO majority is `0.0%` on `China_Drone`, `China_MotorBike`, and `United_States`.
- Added `src/calibration.py`, `src/explanations.py`, `src/onnx_export.py`, `configs/{roads,crops,fruits,animals}.json`, and `tests/test_calibration_and_explanations.py` (`6/6` passed).
- No GPU/TensorFlow runtime is available locally, so trained domain classifier weights and ONNX bundles are **not** fabricated (`models/classifiers/*.keras` remain 0-byte placeholders; `web/public/models/` is empty).

### Phases 4–7 — Light Table Architecture & Features
- Installed exact packages in `web/`: `dexie`, `zustand`, `zod`, `@fontsource-variable/archivo`; self-hosted `web/src/fonts/archivo-latin-wdth-normal.woff2` via `next/font/local`.
- Built typed domain/storage/inference/store layers: `web/src/domain/{types,schemas,calibration}.ts`, `web/src/storage/db.ts` (Dexie IndexedDB Blob storage + legacy `localStorage` migration), `web/src/inference/{registry,protocol,worker,client}.ts` (Web Worker owning Transformers.js caches, cancellation, WebGPU→WASM fallback, cold/warm timings, progressive 4×4 `OffscreenCanvas` occlusion sensitivity), `web/src/store/useWorkbenchStore.ts`.
- Fixed `pipe` call signature typing in `web/src/inference/worker.ts` (lines 47 & 80) so `tsc --noEmit` passes with explicit `hypothesis_template`.
- Fixed `sampleUrl` fallback for the 4 initial sample prints in `Workbench.tsx`, `LightTable.tsx`, `LineupPanel.tsx`, and `ReviewQueue.tsx`.
- Built Light Table UI (`web/src/ui/Primitives.tsx`, `web/src/features/{table/LightTable,loupe/LoupeView,lineup/LineupPanel,eval/EvaluationLab,review/ReviewQueue,shell/Workbench,shell/CommandMenu}.tsx`).
- Dynamically imported `LoupeView`, `LineupPanel`, `EvaluationLab`, and `ReviewQueue` in `Workbench.tsx`, dropping initial `/` JS from `418.4 KB` to `286.2 KB` gzipped (`247.7 KB` gz excluding Next's `polyfills` chunk).
- Updated `web/next.config.ts` with CSP, `X-Content-Type-Options: nosniff`, and `Referrer-Policy: no-referrer`.
- Updated `.github/workflows/ci.yml` to run `ruff check src scripts tests app.py`, `pytest -v tests/`, and `node --test tests/*.test.mjs`.
- Added `docs/{DATA_CARD,MODEL_CARD,ARCHITECTURE,DECISIONS}.md`.

### Verification output (exact runs)
- `.venv/bin/ruff check src scripts tests app.py` → `All checks passed!`
- `.venv/bin/pytest -v tests/` → `39 passed in 3.96s`
- `cd web && node --test tests/calibration.test.mjs` → `2 pass, 0 fail`
- `cd web && rm -rf .next && npm run build && npm run typecheck` → `8/8` static routes compiled; `tsc --noEmit` exit `0`; initial `/` JS `286.2 KB gz` (`8 scripts`)
- Light Table colour audit (named hues + hex/rgb) → zero green/emerald/teal/cyan/blue/indigo/violet UI colours (only prompt text `"healthy green foliage"` in `registry.ts:60` and comment in `globals.css:7`)
- Silent catch audit in `web/src/` → `NO_SILENT_CATCHES`
- Banned-copy grep across `web/src src scripts docs README.md app.py` → clean outside historical audit notes in `docs/`

### Remaining external / approval gates (honest status)
- **GPU model training & parity tests:** train MobileNetV3-Large / EfficientNetV2-B0 / SigLIP linear probe using `configs/*.json`, export dual-output ONNX bundles, verify `<= 0.01` Python-vs-browser parity, and commit evaluated `web_metrics_bundle.json`.
- **Field test sets:** collect >=50 licensed or self-taken photos per domain (never trained or tuned on).
- **`dataset/raw/` git untracking:** awaiting explicit user approval before running `git rm -r --cached dataset/raw` (and optional history rewrite).
- **Live browser QA / visual review:** Chrome remote debugging was unavailable (`ENOENT: DevToolsActivePort`), so Playwright end-to-end tests, axe checks, 60 fps measurement with 1,000 prints, and Section 9 screenshots at `360 / 768 / 1440 / 1920 px` remain to be run in an environment with Chromium.
- **Files > 300 lines (tracked transparently):** `Workbench.tsx` (515), `worker.ts` (440), `LoupeView.tsx` (428).
- **Tooling note:** `eslint` and `prettier` are not yet configured in CI (`typescript ^7.0.2` compatibility needs verification).
- **Initial JS budget:** `286.2 KB gz` on `/` (exceeds strict `250 KB gz` target by `36.2 KB`, primarily Next.js `polyfills` + `framer-motion`).

---

## Repository Cleanup (User-requested)
- Removed obsolete handoff docs, duplicate legacy wrappers, 0-byte placeholders, Streamlit demo, and superseded multi-page web routes: `README_MEMBER3.md`, `COLAB_GUIDE.md`, `setup_project.py`, `app.py`, `src/legacy/`, `notebooks/legacy_category_detection_member4.ipynb`, `src/docs/`, `models/classifiers/*.keras`, `web/src/app/{analytics,arena,history,settings,studio}/`, `web/src/components/`, and `web/src/lib/` (moved `domainFacts.ts` to `web/src/domain/domainFacts.ts` and updated its citations to `docs/DATA_CARD.md` and `64.6%` test-split baseline).
- Retained `src/preprocessing.py` and `tests/test_preprocessing.py` because `src/prediction.py`, `src/category_detection.py`, `src/model_training.py`, and `src/evaluation.py` import preprocessing helpers directly.
- Added `.ruff_cache/` to `.gitignore`; updated `pyproject.toml`, `.github/workflows/ci.yml`, `README.md`, and `docs/ARCHITECTURE.md`.
- Verified after cleanup: `NO_STRAY_REFS`, `.venv/bin/ruff check src scripts tests` → `All checks passed!`, `.venv/bin/pytest -v tests/` → `39 passed in 4.05s`, `node --test tests/calibration.test.mjs` → `2 pass, 0 fail`, `next build --webpack` → `3/3` static routes (`/` and `/_not-found`), `tsc --noEmit` exit `0`.

---

## Pure Python + Streamlit Pivot (User-requested)
- Removed `web/` (Next.js/TypeScript app; preserved in Git history at `512e858d`) after moving `shortcut_baselines.json` to `data/shortcut_baselines.json` and the 19 real class reference previews to `samples/classes/`.
- Added `engine.py` (`timm` ConvNeXt-Base/Small/EfficientNetV2-S + `open_clip` `ViT-B-32` `laion2b_s34b_b79k` + `pytorch_grad_cam` + EXIF/RGBA/CMYK→RGB + bicubic center-crop + ImageNet normalization + entropy/uncertainty + per-stage latency), `styles.py` (custom dark obsidian glassmorphism CSS), `app.py` (Streamlit UI with multi-upload, webcam, 1-click sample gallery, Grad-CAM visualizer, dataset audit tab, and JSON report download), and 5 real sample photos under `samples/`.
- Updated `requirements.txt`, `pyproject.toml`, `.github/workflows/ci.yml`, `scripts/shortcut_baselines.py`, and `README.md` for Streamlit Community Cloud deployment.
- Real MPS smoke test (`engine.py` on `Device: mps`, `convnext_base.fb_in22k_ft_in1k_384` + `ViT-B-32/laion2b_s34b_b79k`):
  - `mango.jpg` → OpenCLIP `mango (68.1%)`, timm `pomegranate (39.7%)`, Grad-CAM `(384, 384, 3)`, `cam_err=None`, `71859ms` (cold MPS compile)
  - `apple.jpg` → OpenCLIP `apple (98.0%)`, timm `Granny Smith (83.3%)`, `cam_err=None`, `1990ms`
  - `pothole.jpg` → OpenCLIP `normal clean paved road (97.3%)`, timm `mountain bike (11.4%)`, `cam_err=None`, `2877ms`
  - `diseased_crop.jpg` → OpenCLIP `diseased plant leaf with spots or blight (97.1%)`, timm `buckeye (12.7%)`, `cam_err=None`, `2820ms`
  - `dog.jpg` → OpenCLIP `dog (99.7%)`, timm `American Staffordshire terrier (51.0%)`, `cam_err=None`, `2813ms`
- `.venv/bin/ruff check app.py engine.py styles.py src scripts tests` → `All checks passed!`
- `.venv/bin/pytest -v tests/` → `39 passed in 73.44s`

---

## Real Trained & Calibrated Domain Probes (User-requested)
- Added `scripts/train_probes.py`: extracts L2-normalized `OpenCLIP ViT-B-32` (`laion2b_s34b_b79k`) embeddings on **Apple Silicon MPS** for all `10,499` images (`204.8s`), tunes L2 `C` and temperature scaling strictly on validation data, evaluates once on test data (+ Roads LOCO), saves `models/classifiers/{animals,crops,fruits,roads,router}.npz` (`94.8 KB` total) and `data/trained_model_metrics.json`.
- Exact held-out test results:
  - `router`: `100.0%` (100.0–100.0%), ECE `0.0591 → 0.0001`
  - `animals`: `98.4%` (97.3–99.2%), macro F1 `98.4%`, ECE `0.3509 → 0.0095`
  - `fruits`: `100.0%` (100.0–100.0%), macro F1 `100.0%`, ECE `0.0265 → 0.0016`
  - `crops`: `73.8%` (68.6–78.6%), macro F1 `71.5%`, ECE `0.0940 → 0.0767` (vs `71.0%` RGB shortcut)
  - `roads`: `65.5%` (59.1–72.3%), macro F1 `65.3%`, ECE `0.0490 → 0.0417` (vs `64.6%` metadata shortcut); LOCO ranges from `11.3%` (`Norway`) to `70.3%` (`China_Drone`)
- Wired live trained probes + OOD cosine distance check + honest shortcut warnings into `engine.py` and `app.py` (including full results & LOCO tables in the Audit tab). Updated `docs/MODEL_CARD.md` and `README.md`.

---

## 5-Model Comparative Training & Balanced Studio UI
- Added `scripts/train_proper.py`: extracted `ConvNeXt-Base` (`224×224`, 1024-d, `515.0s` on MPS) alongside cached `OpenCLIP ViT-B-32` (`512-d`), built L2-normalized `1536-d` fusion embeddings, trained & compared 5 candidates per domain (`clip_linear`, `clip_mlp`, `convnext_linear`, `fusion_linear`, `fusion_mlp` with class-balanced weighting, AdamW + CosineAnnealingLR + label smoothing 0.05 + early stopping), selected winners strictly by validation macro-F1, and temperature-scaled on validation logits (`data/trained_model_metrics.json`, `data/model_comparison.json`).
  - `animals`: winner `fusion_linear` — test `98.8%` (98.0–99.6%), ECE `0.0962 → 0.0067`
  - `fruits`: winner `clip_linear` — test `100.0%`, ECE `0.0269 → 0.0016`
  - `crops`: winner `clip_mlp` — test `72.1%` (67.2–77.2%), ECE `0.1609 → 0.1420`; shared-species-only control `68.3%`
  - `roads`: winner `fusion_mlp` — test `68.2%` (61.8–74.6%), ECE `0.0476 → 0.0352`; LOCO ranges `16.8%` (`India`) to `62.2%` (`China_Drone`)
  - `router`: `clip_linear` — test `100.0%`, ECE `0.1054 → 0.0009`
- Verified all 5 saved artifacts (`animals.npz` 114K, `crops.npz` 487K, `fruits.npz` 18K, `roads.npz` 1.4M, `router.npz` 18K) live through `engine.py` on all 5 `samples/*.jpg`.
- Balanced studio UI in `styles.py` & `app.py`: frosted dark obsidian gallery cards, calm spacing, visible Verdict card + matched reference photo + latency grid + inline Evidence Assistant + 5-model benchmark table in Model Audit.

---

## Master Project Audit & Upgrade (Complete for CPU/MPS-Verifiable Scope)

- Created all 5 required root audit deliverables grounded in direct inspection: `PROJECT_AUDIT.md`, `DATASET_AUDIT.md`, `MODEL_AUDIT.md`, `UI_UX_AUDIT.md`, and `IMPLEMENTATION_ROADMAP.md` (explicitly documenting the Pure-Python/Streamlit vs earlier Next.js/TF discrepancy).
- Added `scripts/audit_dataset.py` → `data/dataset_quality_report.json` + `samples/dataset_contact_sheet.jpg` (`10,499` images, `0` corrupt, `1,520` under 128px, `2` RGBA, `0` exact SHA-256 duplicates, **`135` same-split & `122` cross-split perceptual dHash near-duplicate pairs**; visual inspection uncovered watermarked Butterfly/Horse previews and near-identical Norwegian highway previews for all 3 Roads classes; all 5 `samples/*.jpg` trace to `train` split).
- Added `scripts/benchmark_cnns.py` → `data/cnn_benchmark.json` (5 classic CNN backbones on MPS: `MobileNetV2`, `MobileNetV3-Large`, `EfficientNetB0`, `ResNet50`, `DenseNet121` w/ accuracy, 95% CI, macro/weighted P/R/F1, ROC-AUC, ECE, Brier, params, FP32 MB, MPS & CPU latency; `ResNet50` hit `69.1%` on roads vs `fusion_mlp` `68.2%`, while all 5 frozen CNNs scored below `71.0%` mean-RGB shortcut on crops).
- Added `scripts/build_retrieval_index.py` → `models/retrieval_index.npz` (`6.70 MB`) + `models/retrieval_meta.json` (`763.6 KB`, **7,400 train-split-only** OpenCLIP embeddings, zero val/test leakage).
- Upgraded `engine.py` (`Grad-CAM++`, selectable top-1..5 target class rank, retrieval neighbors, `_load_npz_safe()` fixing lazy `NpzFile` pickle error, dynamic caveats), `agent.py` (`primary_source` fallback fix, `x-goog-api-key` header for Gemini), `history_store.py` (persistent SQLite prediction history & human-feedback queue, CSV/JSON export, gitignored `data/history.sqlite3`), `styles.py` (`prefers-reduced-motion`, chart/neighbor styles), and `app.py` (5-tab Studio: `Studio`, `Dataset Explorer`, `Model Intelligence`, `Evidence Assistant`, `History & Batch`; `html.escape()` XSS fix; per-image inline Q&A; Run-gated batch scoring; reliability & risk-coverage SVGs).
- Updated `requirements.txt` (`requests>=2.31.0`), `.github/workflows/ci.yml` (`ruff` includes `agent.py` & `history_store.py`), `.gitignore` (`data/history.sqlite3`), `scripts/train_proper.py` (no `dtype=object`), and docs (`README.md`, `docs/DATA_CARD.md`, `docs/MODEL_CARD.md`, `docs/ARCHITECTURE.md`, `docs/DECISIONS.md`).
- Added `tests/test_engine_and_agent.py` (6 new tests incl. real `.npz` load regression check & retrieval zero-leakage check). Verified `ruff` clean and `45 passed in 5.91s`.
