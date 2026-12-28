# UI_UX_AUDIT.md — Aperture Interface & Experience Audit

> Audited `app.py` (744 lines), `styles.py` (485 lines), and `agent.py` (245 lines) on commit `e9ebb529`. Note on browser verification: headless/live Chrome remote debugging is unavailable in this environment (`ENOENT: DevToolsActivePort`), so findings come from direct code/CSS review and smoke testing.

---

## 1. Strengths Worth Preserving

- **Lazy model loading:** Opening `/` does not download or execute PyTorch weights until the user uploads an image, toggles webcam, or explicitly clicks a sample.
- **Calm, high-contrast obsidian aesthetic:** Clear hierarchy (`#07090D` background, `#0F131B` cards, `Space Grotesk` + `Inter`, hairline borders, tabular numerals) without fake animated demos.
- **Honest separated score scales:** Trained domain probe, OpenCLIP zero-shot, and `timm` ImageNet-1K are never averaged together.
- **Zero `pyarrow` rendering dependency:** Audit tables render as clean HTML/CSS (`ap-table`), avoiding NumPy 2.x/`pyarrow` runtime crashes.
- **Non-wrapping horizontal tab strip:** `inline-flex; flex-wrap: nowrap; white-space: nowrap` fixes the earlier clustered tab bar.

---

## 2. Weaknesses & Bugs Found

| Issue | Location | Severity | Fix Plan |
|---|---|---|---|
| **Unescaped HTML injection (XSS)** in filenames, labels, warnings, exception strings inside `unsafe_allow_html=True` | `app.py` (`render_bars`, `render_studio_result`, `batch` table) | **Critical** | Escape every dynamic string with `html.escape()` |
| **Missing `Dataset Explorer` view** (class counts, imbalance, resolution stats, near-duplicates, contact sheet, licence filter, 19-class reference gallery) | `app.py` | High priority | Add dedicated **Dataset Explorer** tab reading `data/dataset_quality_report.json` + `samples/classes/` |
| **Missing persistent `History & Feedback` workflow** (search/filter, human-corrected labels, retraining candidate queue, CSV export) | `app.py` | High priority | Add `history_store.py` (SQLite) + **History & Feedback** tab (never auto-ingested into training) |
| **Missing `Model Intelligence` calibration & CNN comparison visuals** (5-CNN table, ROC-AUC, latency/size, reliability diagram SVG, risk-coverage curve SVG) | `app.py` (`render_audit_tab`) | High priority | Upgrade Audit tab into **Model Intelligence** with real SVG reliability & risk-coverage plots + CNN benchmark table |
| **Missing `Grad-CAM++`, target-class picker, and nearest training examples** | `app.py` / `engine.py` | High priority | Add `Grad-CAM` vs `Grad-CAM++` toggle, target rank selector (top-1..5), and top-5 training-split retrieval cards |
| **Batch tab re-runs eagerly on every sidebar widget change** | `app.py:678–738` | High priority | Gate batch execution behind explicit **Run batch scoring** button + session cache |
| **Stale `last_inline` Evidence Assistant answer leaks across images** | `app.py:269–272` | Medium priority | Key inline answer by `active_name` / image SHA-256 |
| **`agent.py` fallback mislabels trained-model verdict as `"via OpenCLIP"`** | `agent.py:125` | Medium priority | Interpolate `result.primary_source` |
| **Gemini API key passed in URL query string** (`?key=...`) | `agent.py:142` | Medium priority | Pass via `x-goog-api-key` HTTP header |
| **Hardcoded `"10,499"` KPI tile** | `app.py:293` | Low priority | Read from `data/manifest_summary.json` |
| **External Google Fonts import** (`fonts.googleapis.com`) | `styles.py:5` | Low priority | Graceful system-font fallback already present; note offline behavior |
| **No visual confirmation at 360 / 768 / 1440 / 1920 px** | Environment | Medium priority | Document browser DevTools blocker transparently; inspect CSS media queries manually |

---

## 3. Navigation Consolidation (Proposed 6-Tab Studio Architecture)

To cover the Master Prompt's 9 capabilities without cluttering the horizontal tab bar or reverting to sparse marketing pages:

1. **Studio** (Overview + AI Vision Studio + Explainable AI controls: lazy landing, upload/webcam/samples, Grad-CAM / Grad-CAM++, target-class picker, luminance histogram, separate score cards, **Nearest Training Examples**, **Save to History**, inline Evidence Assistant, JSON report)
2. **Dataset Explorer** (counts, imbalance SVG, resolution/mode stats, near-duplicate leakage summary, sample provenance, source/licence filter, contact sheet + 19-class reference gallery)
3. **Model Intelligence** (unified CNN + CLIP/ConvNeXt/Fusion arena & benchmark table, ROC-AUC, ECE, Brier, latency/size, reliability diagram SVG, risk-coverage curve SVG, confusion matrix, per-class P/R/F1, Roads LOCO, Crops shared-species control, deployment status)
4. **Evidence Assistant** (grounded deterministic Q&A + optional session-only BYO LLM)
5. **History & Batch** (explicit Run-triggered batch scoring with KPIs/CSV/JSON export + persistent SQLite prediction log, search/filter, human label corrections, retraining candidate queue)
6. **Settings** remains calmly docked in the persistent left **Sidebar** (model choices, label scope, custom prompts, Grad-CAM/++ method, colormap, opacity, assistant provider & session-only API key).

---

## 4. Accessibility & Responsiveness Notes

- `prefers-reduced-motion` safety: add media query disabling hover transforms when reduced motion is requested.
- Responsive breakpoints: existing `@media (max-width: 820px)` collapses 4/5-column KPI grids to 2 columns; `@media (max-width: 768px)` tightens padding; tab strip uses `overflow-x: auto` so labels never collide at 360 px.
- Keyboard/screen-reader labels: SVGs include `role="img"` and `aria-label`; tables use `<thead>`, `<th>`, and `<th scope="row">`.
