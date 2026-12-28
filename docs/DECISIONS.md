# Architecture & Product Decisions

1. **Remove fake showcase, Sobel "attention", template "agents", and `/api/agent` relay (Phase 1):** eliminated invented percentages, unverified treatment/repair advice, and server-side API key forwarding.
2. **Separate score scales strictly (Phase 1 & 4):** SigLIP outputs independent sigmoid similarities (`scoreKind: "similarity"`); ViT-1K outputs uncalibrated softmax (`"probability"`); DETR outputs detector scores (`"detector_score"`). Never compared numerically across models.
3. **Preserve PR #4/#5 collaborator files verbatim (Phase 1):** restored B Avinash's code into `src/legacy/` and `notebooks/legacy_category_detection_member4.ipynb` with attribution rather than losing it in git history.
4. **Group-based splits + mandatory shortcut baselines (Phase 2 & 3):** global per-domain group assignment prevents cross-label group leakage (`manifest_sha256`: `931297d6ddfe1f0a81f63ad0e34c96f65f3558d726304b2e9d40578a44a5d8fa`). Measured shortcuts on the test splits show roads metadata alone reaches `64.6%` (`size=52.3%`), crops mean-RGB reaches `71.0%`, and fruits mean-RGB reaches `75.4%`.
5. **ONNX target runtime over TF.js (Phase 3):** Keras 3 → TF.js loading remains unproven; `src/onnx_export.py` targets dual-output ONNX with parity tests (`<= 0.01`).
6. **Web Worker + Dexie IndexedDB + Zustand + Zod + self-hosted Archivo (Phase 4):** keeps main thread responsive, stores images as Blobs instead of `localStorage` data URLs, validates all JSON imports, and builds offline.
7. **Light Table palette (Phase 5):** `#303030` surround, `#262626` panel, `#171717` well, `#F2F2F2` paper, `#A8A8A8` graphite, `#F0483C` pencil (human marks), `#F5A623` safelight (doubt). No green, emerald, teal, cyan, blue, indigo, or violet outside photographs.
8. **No `dataset/raw/` history rewrite without explicit approval:** history stays intact (`1.4G`); untrack proposal is documented in `docs/DATA_CARD.md`.
