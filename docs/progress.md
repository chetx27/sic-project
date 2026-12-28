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
