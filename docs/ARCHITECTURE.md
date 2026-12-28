# Architecture

## Browser Workbench (`web/src/`)

- **`app/page.tsx`** — opens directly onto the Light Table (`Workbench`), no landing page.
- **`domain/`** — pure TypeScript types (`types.ts`), Zod schemas (`schemas.ts`), calibration & abstention logic (`calibration.ts`).
- **`storage/`** — Dexie IndexedDB (`aperture_workbench` v1) storing image `Blob`s, print records, annotations, corrections, settings, and evaluation bundles, with explicit one-time migration from legacy `localStorage` keys.
- **`inference/`** — model registry (`registry.ts`), typed Web Worker protocol (`protocol.ts`), worker lifecycle controller (`client.ts`), and dedicated `worker.ts` owning Transformers.js model caches, cancellation, WebGPU→WASM backend reporting, and real progressive occlusion sensitivity.
- **`store/`** — Zustand store (`useWorkbenchStore.ts`) managing selection, grouping, filters, threshold scrubber, undo/redo stack, and object URL lifecycle without storing large blobs in React state.
- **`ui/`** — neutral Light Table primitives (`Button`, `Panel`, `StateMark`, `KeyHint`).
- **`features/`** — modular views (`table/LightTable.tsx`, `loupe/LoupeView.tsx`, `lineup/LineupPanel.tsx`, `eval/EvaluationLab.tsx`, `review/ReviewQueue.tsx`, `shell/Workbench.tsx`, `shell/CommandMenu.tsx`).

## Privacy & Security

- Zero backend API routes remain (`/api/agent` was removed in Phase 1).
- Images never leave the browser; only model weights download on demand from Hugging Face CDN.
- `next.config.ts` sets a strict `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, and `Referrer-Policy: no-referrer`.
- Fonts (`Archivo` variable WOFF2) are self-hosted via `next/font/local`; builds work offline.

## Python Pipeline (`src/`, `scripts/`, `configs/`)

- `scripts/build_manifest.py` → deterministic `data/manifest.csv` (SHA-256 + provenance + group IDs + 70/15/15 group splits + LOCO folds).
- `scripts/fetch_data.py` → upstream download instructions and SHA-256 verification.
- `scripts/shortcut_baselines.py` → computes real metadata, image-size, and mean-RGB baselines + bootstrap 95% CIs into `web/public/metrics/shortcut_baselines.json`.
- `src/calibration.py`, `src/explanations.py`, `src/onnx_export.py` → calibration, abstention, true CAM, occlusion, dual-output ONNX export, parity check.
- `src/legacy/` → verbatim collaborator files preserved from PR #4 (`a9ce59b1`) and PR #5 (`73d154e6`) by B Avinash.
