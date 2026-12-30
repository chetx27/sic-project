"""Crisp Daylight workspace CSS for FieldLens.

High-contrast light palette (#F8FAFC canvas, #FFFFFF cards, #0F172A slate ink,
#2563EB cobalt accent, #059669 emerald success). Paired with .streamlit/config.toml
(base = "light") and explicit widget styling so every uploader, button, dropdown,
input, and tab stays crisp and legible on all browsers and OS themes.
"""

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
  --bg: #F8FAFC;
  --panel: #FFFFFF;
  --panel-2: #F1F5F9;
  --panel-3: #E2E8F0;
  --line: #E2E8F0;
  --line-hi: #CBD5E1;
  --ink: #0F172A;
  --ink-2: #334155;
  --muted: #64748B;
  --accent: #2563EB;
  --accent-hi: #1D4ED8;
  --accent-soft: #EFF6FF;
  --ok: #059669;
  --ok-soft: #ECFDF5;
  --warn: #B45309;
  --warn-soft: #FFFBEB;
  --bad: #DC2626;
  --bad-soft: #FEF2F2;
  --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
  --shadow-md: 0 1px 3px rgba(15, 23, 42, 0.06), 0 8px 24px rgba(15, 23, 42, 0.05);
  --r-sm: 10px;
  --r-md: 14px;
  --r-lg: 18px;
}

html, body, .stApp {
  font-family: 'Inter', ui-sans-serif, system-ui, -apple-system, sans-serif;
  color: var(--ink);
  color-scheme: light;
}
.stApp {
  background:
    radial-gradient(960px 420px at 8% -5%, rgba(37, 99, 235, 0.06), transparent 60%),
    radial-gradient(840px 380px at 94% 0%, rgba(5, 150, 105, 0.05), transparent 58%),
    var(--bg);
}

.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  color: var(--ink);
  letter-spacing: -0.025em;
}
.stApp code {
  background: var(--panel-2);
  color: var(--ink-2);
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 0.08rem 0.36rem;
  font-size: 0.82em;
}
div[data-testid="stCaptionContainer"] p {
  color: var(--muted) !important;
}

header[data-testid="stHeader"] {
  background: rgba(248, 250, 252, 0.82);
  height: 2rem;
}
#MainMenu, footer, div[data-testid="stDecoration"] {
  display: none !important;
}

.block-container {
  max-width: 1320px;
  padding: 1.4rem 2rem 3.5rem 2rem;
}
@media (max-width: 768px) {
  .block-container { padding: 0.9rem 1rem 3rem 1rem; }
}

/* Sidebar — pure white, dark slate text */
section[data-testid="stSidebar"] {
  background: #FFFFFF;
  border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] .stMarkdown h3 {
  font-family: 'Inter', sans-serif;
  font-size: 0.71rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--muted);
  margin: 1.2rem 0 0.45rem 0;
}
section[data-testid="stSidebar"] label p {
  color: var(--ink-2) !important;
  font-weight: 500;
}

/* Explicit light styling for native Streamlit controls (prevents dark-mode bleed) */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"] {
  background-color: #FFFFFF !important;
  border-color: var(--line-hi) !important;
  color: var(--ink) !important;
}
div[data-baseweb="select"] span,
div[data-baseweb="select"] input,
div[data-baseweb="input"] input,
textarea {
  color: var(--ink) !important;
  -webkit-text-fill-color: var(--ink) !important;
}
ul[role="listbox"], div[data-baseweb="popover"] > div {
  background-color: #FFFFFF !important;
  color: var(--ink) !important;
  border: 1px solid var(--line-hi) !important;
}
li[role="option"] {
  color: var(--ink) !important;
}
li[role="option"]:hover, li[aria-selected="true"] {
  background-color: var(--accent-soft) !important;
  color: var(--accent-hi) !important;
}

/* File Uploader — crisp white dropzone with unmistakable dark text & cobalt Browse button */
div[data-testid="stFileUploader"] {
  background: transparent;
}
div[data-testid="stFileUploader"] section,
div[data-testid="stFileUploaderDropzone"] {
  background: #FFFFFF !important;
  border: 1.5px dashed #93C5FD !important;
  border-radius: var(--r-md) !important;
  padding: 1.15rem 1.35rem !important;
  box-shadow: var(--shadow-sm) !important;
  color: var(--ink) !important;
}
div[data-testid="stFileUploaderDropzone"] svg {
  color: var(--accent) !important;
  fill: var(--accent) !important;
}
div[data-testid="stFileUploaderDropzoneInstructions"] span,
div[data-testid="stFileUploaderDropzoneInstructions"] div,
div[data-testid="stFileUploader"] section > div > div > span {
  color: var(--ink) !important;
}
div[data-testid="stFileUploaderDropzoneInstructions"] small,
div[data-testid="stFileUploader"] small {
  color: var(--muted) !important;
}
div[data-testid="stFileUploader"] button {
  background: var(--accent) !important;
  color: #FFFFFF !important;
  border: 1px solid var(--accent) !important;
  border-radius: var(--r-sm) !important;
  font-weight: 600 !important;
  padding: 0.42rem 0.95rem !important;
}
div[data-testid="stFileUploader"] button:hover {
  background: var(--accent-hi) !important;
  border-color: var(--accent-hi) !important;
  color: #FFFFFF !important;
}
div[data-testid="stFileUploaderFile"],
div[data-testid="stFileUploaderFile"] span,
div[data-testid="stFileUploaderFile"] small {
  color: var(--ink) !important;
}

/* Expanders & Chat input */
div[data-testid="stExpander"] details {
  background: #FFFFFF;
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  box-shadow: var(--shadow-sm);
}
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary p {
  color: var(--ink) !important;
  font-weight: 600;
}
div[data-testid="stChatInput"] > div {
  background: #FFFFFF !important;
  border: 1px solid var(--line-hi) !important;
  border-radius: var(--r-md) !important;
}
div[data-testid="stChatInput"] textarea {
  color: var(--ink) !important;
}

/* Header bar */
.app-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding: 1.15rem 1.5rem;
  border-radius: var(--r-lg);
  background: var(--panel);
  border: 1px solid var(--line);
  box-shadow: var(--shadow-sm);
  margin-bottom: 0.85rem;
}
.brand-group {
  display: flex;
  align-items: center;
  gap: 0.9rem;
}
.brand-mark {
  inline-size: 44px;
  block-size: 44px;
  border-radius: 12px;
  background: linear-gradient(135deg, #2563EB, #1D4ED8);
  display: grid;
  place-items: center;
  box-shadow: 0 4px 12px rgba(37, 99, 235, 0.28);
  flex-shrink: 0;
}
.app-title {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: clamp(1.45rem, 2.2vw, 1.85rem);
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.08;
  color: var(--ink);
  margin: 0;
}
.app-sub {
  margin: 0.2rem 0 0 0;
  font-size: 0.86rem;
  color: var(--muted);
}
.chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  align-items: center;
}
.chip {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.32rem 0.72rem;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 600;
  background: var(--panel-2);
  border: 1px solid var(--line);
  color: var(--ink-2);
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.chip-live {
  color: var(--ok);
  border-color: #A7F3D0;
  background: var(--ok-soft);
}

/* Generously spaced navigation tabs */
div[data-testid="stTabs"] { width: 100% !important; }
div[data-testid="stTabs"] > div:first-child {
  overflow-x: auto !important;
  overflow-y: hidden !important;
  margin-bottom: 1.35rem !important;
}
div[data-testid="stTabs"] [role="tablist"] {
  display: inline-flex !important;
  flex-wrap: nowrap !important;
  align-items: center !important;
  gap: 0.9rem !important;
  background: var(--panel) !important;
  border: 1px solid var(--line) !important;
  box-shadow: var(--shadow-sm) !important;
  padding: 0.44rem 0.62rem !important;
  border-radius: var(--r-md) !important;
  min-width: max-content !important;
}
div[data-testid="stTabs"] button[role="tab"] {
  flex: 0 0 auto !important;
  white-space: nowrap !important;
  min-height: 2.3rem !important;
  border-radius: 9px !important;
  padding: 0.48rem 1.24rem !important;
  font-size: 0.87rem !important;
  font-weight: 600 !important;
  color: var(--muted) !important;
  border: 1px solid transparent !important;
  background: transparent !important;
  margin: 0 !important;
  transition: color 0.15s ease, background 0.15s ease, border-color 0.15s ease !important;
}
div[data-testid="stTabs"] button[role="tab"] p {
  margin: 0 !important;
  white-space: nowrap !important;
  font-size: 0.87rem !important;
  font-weight: 600 !important;
  color: inherit !important;
}
div[data-testid="stTabs"] button[role="tab"]:hover {
  color: var(--ink) !important;
  background: var(--panel-2) !important;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  background: var(--ink) !important;
  color: #FFFFFF !important;
  border-color: var(--ink) !important;
}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
div[data-testid="stTabs"] [data-baseweb="tab-border"] {
  display: none !important;
}

/* Section headers */
.section-hd {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.5rem;
  margin: 1.5rem 0 0.72rem 0;
}
.section-hd h4 {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: 1.12rem;
  font-weight: 700;
  color: var(--ink);
  margin: 0;
}
.section-hd span {
  font-size: 0.81rem;
  color: var(--muted);
}

/* Subtle single-line upload guide / scope strip */
.scope-strip {
  background: var(--panel);
  border: 1px solid var(--line);
  border-left: 3px solid var(--accent);
  border-radius: var(--r-sm);
  padding: 0.62rem 1rem;
  margin-bottom: 1.15rem;
  font-size: 0.82rem;
  color: var(--ink-2);
  line-height: 1.45;
  box-shadow: var(--shadow-sm);
}
.scope-strip details { width: 100%; }
.scope-strip summary {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.58rem;
  cursor: pointer;
  list-style: none;
  color: var(--ink-2);
}
.scope-strip summary::-webkit-details-marker { display: none; }
.scope-tag {
  font-size: 0.66rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  padding: 0.16rem 0.52rem;
  border-radius: 999px;
  background: var(--accent-soft);
  border: 1px solid #BFDBFE;
  color: var(--accent);
  white-space: nowrap;
}
.scope-toggle {
  margin-left: auto;
  font-size: 0.77rem;
  color: var(--accent);
  font-weight: 600;
  white-space: nowrap;
}
.scope-strip summary:hover .scope-toggle { text-decoration: underline; }
.scope-body {
  margin-top: 0.68rem;
  padding-top: 0.68rem;
  border-top: 1px solid var(--line);
  display: grid;
  grid-template-columns: 1.25fr 0.95fr;
  gap: 1rem;
  font-size: 0.79rem;
  color: var(--ink-2);
}
.scope-body strong { color: var(--ink); font-weight: 600; }
@media (max-width: 780px) {
  .scope-body { grid-template-columns: 1fr; }
  .scope-toggle { margin-left: 0; }
}

/* Equal-height CSS Grids */
.grid-5 {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.85rem;
  margin-bottom: 0.65rem;
}
.grid-4 {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.95rem;
  margin-bottom: 1.15rem;
}
.grid-3 {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.95rem;
  margin-bottom: 1rem;
}
.grid-2 {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.95rem;
  margin-bottom: 1rem;
}
@media (max-width: 1024px) {
  .grid-5 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 680px) {
  .grid-5, .grid-4, .grid-3, .grid-2 { grid-template-columns: repeat(1, minmax(0, 1fr)); }
}

/* Media cards */
.media-card {
  display: grid;
  grid-template-rows: auto auto 1fr auto;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  overflow: hidden;
  height: 100%;
  box-shadow: var(--shadow-sm);
  transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
}
.media-card:hover {
  transform: translateY(-2px);
  box-shadow: var(--shadow-md);
  border-color: var(--line-hi);
}
.media-card > img {
  display: block;
  inline-size: 100%;
  aspect-ratio: 4 / 3;
  object-fit: cover;
  background: var(--panel-2);
  border-bottom: 1px solid var(--line);
}
.media-body {
  padding: 0.85rem 0.98rem 0.95rem 0.98rem;
  display: flex;
  flex-direction: column;
  gap: 0.24rem;
  height: 100%;
}
.media-title {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: 1rem;
  font-weight: 700;
  color: var(--ink);
  line-height: 1.22;
}
.media-metric {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: 1.52rem;
  font-weight: 800;
  color: var(--accent);
  line-height: 1.1;
  font-variant-numeric: tabular-nums;
}
.media-meta {
  font-size: 0.78rem;
  color: var(--muted);
  line-height: 1.4;
}
.media-foot {
  margin-top: auto;
  padding-top: 0.55rem;
}

/* Info cards */
.info-card {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  padding: 1.1rem 1.22rem;
  height: 100%;
  display: flex;
  flex-direction: column;
  gap: 0.3rem;
  box-shadow: var(--shadow-sm);
}
.info-num {
  font-size: 0.69rem;
  font-weight: 700;
  color: var(--accent);
  letter-spacing: 0.08em;
}
.info-title {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: 0.98rem;
  font-weight: 700;
  color: var(--ink);
}
.info-desc {
  font-size: 0.82rem;
  color: var(--muted);
  line-height: 1.48;
  margin: 0;
}

/* Upload guide cards */
.guide-card {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  padding: 0.88rem 1.08rem;
  box-shadow: var(--shadow-sm);
  height: 100%;
}
.guide-k {
  font-size: 0.69rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  margin-bottom: 0.32rem;
}
.guide-k-ok { color: var(--ok); }
.guide-k-open { color: var(--accent); }
.guide-text {
  font-size: 0.82rem;
  color: var(--ink-2);
  line-height: 1.45;
  margin: 0;
}

/* Elevated & flat cards */
.card {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  padding: 1.15rem 1.3rem;
  margin-bottom: 1rem;
  box-shadow: var(--shadow-sm);
}
.card-hero {
  background: var(--panel);
  border: 1px solid var(--line-hi);
  border-top: 3px solid var(--accent);
  border-radius: var(--r-lg);
  padding: 1.35rem 1.5rem;
  margin-bottom: 1rem;
  box-shadow: var(--shadow-md);
}
.card-hero-trained { border-top-color: var(--ok); }
.card-hero-uncertain { border-top-color: var(--warn); }

.eyebrow {
  font-size: 0.69rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.3rem;
}
.verdict {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: clamp(1.95rem, 3.1vw, 2.55rem);
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.06;
  color: var(--ink);
  margin: 0;
}
.meta-line {
  margin-top: 0.35rem;
  font-size: 0.86rem;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}

/* Status pills */
.pill-ok, .pill-warn, .pill-info, .pill-bad {
  display: inline-flex;
  align-items: center;
  padding: 0.24rem 0.66rem;
  border-radius: 999px;
  font-size: 0.73rem;
  font-weight: 600;
  white-space: nowrap;
  margin-right: 0.35rem;
  margin-top: 0.5rem;
}
.pill-ok   { background: var(--ok-soft); border: 1px solid #A7F3D0; color: var(--ok); }
.pill-warn { background: var(--warn-soft); border: 1px solid #FDE68A; color: var(--warn); }
.pill-info { background: var(--accent-soft); border: 1px solid #BFDBFE; color: var(--accent); }
.pill-bad  { background: var(--bad-soft); border: 1px solid #FECACA; color: var(--bad); }

/* Unified score bars */
.s-row { margin-bottom: 0.8rem; }
.s-row:last-child { margin-bottom: 0; }
.s-head {
  display: flex;
  justify-content: space-between;
  font-size: 0.88rem;
  font-weight: 600;
  color: var(--ink);
  margin-bottom: 0.28rem;
  gap: 0.5rem;
}
.s-pct { color: var(--muted); font-variant-numeric: tabular-nums; flex-shrink: 0; }
.s-track {
  height: 8px;
  border-radius: 999px;
  background: var(--panel-2);
  overflow: hidden;
}
.s-fill-probe { height: 100%; border-radius: 999px; background: var(--ok); }
.s-fill-clip  { height: 100%; border-radius: 999px; background: var(--accent); }
.s-fill-timm  { height: 100%; border-radius: 999px; background: #64748B; }

/* Equal KPI cards */
.kpi {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  padding: 0.9rem 1.05rem;
  height: 100%;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  box-shadow: var(--shadow-sm);
}
.kpi-k {
  font-size: 0.68rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
}
.kpi-v {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: 1.42rem;
  font-weight: 800;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
  margin-top: 0.22rem;
  line-height: 1.1;
}
.kpi-sub {
  font-size: 0.74rem;
  color: var(--muted);
  margin-top: 0.2rem;
}

/* Charts */
.chart-box {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  padding: 1rem 1.15rem;
  margin-bottom: 1rem;
  height: 100%;
  box-shadow: var(--shadow-sm);
}
.chart-title {
  display: flex;
  justify-content: space-between;
  font-size: 0.70rem;
  font-weight: 700;
  color: var(--muted);
  margin-bottom: 0.48rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-variant-numeric: tabular-nums;
}

/* Interactive landing gallery thumbnails */
.mini-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(112px, 1fr));
  gap: 0.65rem;
  margin-top: 0.5rem;
}
.mini-card {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-sm);
  overflow: hidden;
  display: flex;
  flex-direction: column;
  box-shadow: var(--shadow-sm);
}
.mini-card img {
  display: block;
  inline-size: 100%;
  aspect-ratio: 4 / 3;
  object-fit: cover;
  border-bottom: 1px solid var(--line);
}
.mini-meta {
  padding: 0.42rem 0.5rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.25rem;
  font-size: 0.72rem;
  color: var(--ink);
  font-weight: 600;
}
.mini-f1 {
  color: var(--ok);
  font-variant-numeric: tabular-nums;
  font-weight: 700;
}
.vs-row {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  margin: 0.42rem 0;
  font-size: 0.8rem;
  color: var(--ink-2);
}
.vs-label { width: 96px; flex-shrink: 0; color: var(--muted); font-size: 0.75rem; font-weight: 600; }
.vs-track {
  flex: 1;
  height: 9px;
  border-radius: 999px;
  background: var(--panel-2);
  overflow: hidden;
}
.vs-fill-model { height: 100%; border-radius: 999px; background: var(--ok); }
.vs-fill-short { height: 100%; border-radius: 999px; background: #94A3B8; }
.vs-pct { width: 46px; text-align: right; font-variant-numeric: tabular-nums; font-weight: 700; color: var(--ink); }

/* Mystery quiz card */
.quiz-box {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  padding: 1rem 1.2rem;
  box-shadow: var(--shadow-sm);
}
.quiz-score {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.22rem 0.66rem;
  border-radius: 999px;
  background: var(--accent-soft);
  border: 1px solid #BFDBFE;
  font-size: 0.75rem;
  font-weight: 700;
  color: var(--accent);
  font-variant-numeric: tabular-nums;
}

/* Reference row */
.ref-strip {
  display: flex;
  align-items: center;
  gap: 0.85rem;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  padding: 0.65rem 0.85rem;
  margin-bottom: 1rem;
  box-shadow: var(--shadow-sm);
}
.ref-strip img {
  display: block;
  inline-size: 64px;
  aspect-ratio: 4 / 3;
  object-fit: cover;
  border-radius: 8px;
  border: 1px solid var(--line);
  flex-shrink: 0;
}

/* Buttons — crisp white surface, cobalt hover, guaranteed dark ink */
.stButton > button,
.stDownloadButton > button {
  border-radius: var(--r-sm);
  border: 1px solid var(--line-hi);
  background: #FFFFFF !important;
  color: var(--ink) !important;
  font-weight: 600;
  font-size: 0.84rem;
  padding: 0.46rem 0.85rem;
  min-height: 2.35rem;
  box-shadow: var(--shadow-sm);
  transition: background 0.14s ease, border-color 0.14s ease, transform 0.12s ease;
}
.stButton > button p,
.stDownloadButton > button p {
  color: inherit !important;
  margin: 0;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
  border-color: var(--accent) !important;
  background: var(--accent-soft) !important;
  color: var(--accent-hi) !important;
}
.stButton > button:active { transform: translateY(1px); }
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
  background: var(--accent) !important;
  border-color: var(--accent) !important;
  color: #FFFFFF !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
  background: var(--accent-hi) !important;
  border-color: var(--accent-hi) !important;
  color: #FFFFFF !important;
}

/* Radio pills */
div[data-testid="stRadio"] > div[role="radiogroup"] {
  gap: 0.5rem;
}
div[data-testid="stRadio"] label {
  background: #FFFFFF;
  border: 1px solid var(--line);
  border-radius: 999px;
  padding: 0.3rem 0.8rem;
  transition: border-color 0.14s ease, background 0.14s ease;
}
div[data-testid="stRadio"] label p {
  color: var(--ink-2) !important;
  font-weight: 600;
}
div[data-testid="stRadio"] label:hover {
  border-color: var(--accent);
  background: var(--accent-soft);
}

/* Toggle & slider labels */
div[data-testid="stToggle"] label p,
div[data-testid="stSlider"] label p {
  color: var(--ink-2) !important;
  font-weight: 500;
}

/* Matched image display */
div[data-testid="stImage"] img {
  border-radius: 12px;
  border: 1px solid var(--line);
  display: block;
}

/* Accessible scrollable responsive table wrapper */
.table-wrap {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  overflow-x: auto;
  margin-bottom: 1rem;
  box-shadow: var(--shadow-sm);
  container-type: inline-size;
}
.table-wrap .tbl-title {
  padding: 0.9rem 1rem 0.2rem 1rem;
  font-size: 0.70rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
}
.ap-table {
  width: 100%;
  border-collapse: separate;
  border-spacing: 0;
  font-size: 0.85rem;
  color: var(--ink-2);
}
.ap-table th, .ap-table td {
  padding: 0.68rem 0.95rem;
  text-align: left;
  border-bottom: 1px solid var(--line);
  vertical-align: middle;
}
.ap-table th {
  font-size: 0.69rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
  font-weight: 700;
  background: var(--panel-2);
  position: sticky;
  inset-block-start: 0;
}
.ap-table .num {
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.ap-table tbody tr:last-child td,
.ap-table tbody tr:last-child th { border-bottom: none; }
.ap-table .winner-row td { background: var(--ok-soft); }
.cm-cell {
  text-align: center !important;
  font-variant-numeric: tabular-nums;
  font-weight: 600;
  color: var(--ink);
  border: 1px solid var(--line);
}

.inline-bar-bg {
  height: 7px;
  width: 96px;
  border-radius: 999px;
  background: var(--panel-2);
  display: inline-block;
  vertical-align: middle;
  margin-right: 0.5rem;
  overflow: hidden;
}
.inline-bar-fg {
  height: 100%;
  border-radius: 999px;
  background: var(--accent);
}

.note-banner {
  background: var(--warn-soft);
  border: 1px solid #FDE68A;
  border-radius: var(--r-md);
  padding: 0.78rem 1rem;
  color: #92400E;
  font-size: 0.84rem;
  margin-bottom: 1rem;
}

.activity-list {
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
}
.activity-row {
  display: grid;
  grid-template-columns: 1fr auto auto;
  gap: 0.75rem;
  align-items: center;
  padding: 0.62rem 0.82rem;
  border-radius: var(--r-sm);
  background: var(--panel-2);
  border: 1px solid var(--line);
  font-size: 0.84rem;
  color: var(--ink);
}

/* FieldLens open-world lineage, disagreement, tasks, and taxonomy browser */
.lineage-bar {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.35rem;
  margin: 0.55rem 0 0.25rem 0;
  padding: 0.28rem 0.65rem;
  border-radius: 999px;
  background: var(--panel-2);
  border: 1px solid var(--line);
  font-size: 0.76rem;
  font-weight: 600;
  color: var(--ink-2);
}
.plain-explain {
  margin: 0.5rem 0 0.15rem 0;
  font-size: 0.88rem;
  line-height: 1.5;
  color: var(--ink-2);
}
.disagree-banner {
  background: var(--warn-soft);
  border: 1px solid #FCD34D;
  border-left: 4px solid #D97706;
  border-radius: var(--r-sm);
  padding: 0.72rem 0.92rem;
  color: #78350F;
  font-size: 0.83rem;
  line-height: 1.45;
  margin-bottom: 0.9rem;
}
.info-banner {
  background: var(--accent-soft);
  border: 1px solid #BFDBFE;
  border-left: 4px solid var(--accent);
  border-radius: var(--r-sm);
  padding: 0.68rem 0.9rem;
  color: #1E3A8A;
  font-size: 0.82rem;
  line-height: 1.45;
  margin-bottom: 0.85rem;
}
.task-list {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.65rem;
  margin-bottom: 1rem;
}
@media (max-width: 760px) {
  .task-list { grid-template-columns: 1fr; }
}
.task-item {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-sm);
  padding: 0.75rem 0.9rem;
  box-shadow: var(--shadow-sm);
}
.task-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.45rem;
  margin-bottom: 0.25rem;
}
.task-name {
  font-size: 0.7rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
}
.task-val {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: 0.98rem;
  font-weight: 700;
  color: var(--ink);
}
.task-note {
  font-size: 0.77rem;
  color: var(--muted);
  margin-top: 0.2rem;
  line-height: 1.38;
}
.taxon-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.85rem;
  margin-bottom: 1rem;
}
@media (max-width: 980px) {
  .taxon-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 620px) {
  .taxon-grid { grid-template-columns: 1fr; }
}
.taxon-card {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  padding: 0.92rem 1.02rem;
  box-shadow: var(--shadow-sm);
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
}
.taxon-card img {
  display: block;
  width: 100%;
  aspect-ratio: 16 / 10;
  object-fit: cover;
  border-radius: 8px;
  border: 1px solid var(--line);
  margin-bottom: 0.25rem;
}
.taxon-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 0.45rem;
}
.taxon-title {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: 0.98rem;
  font-weight: 700;
  color: var(--ink);
}
.taxon-sci {
  font-style: italic;
  font-size: 0.77rem;
  color: var(--muted);
}
.taxon-desc {
  font-size: 0.81rem;
  color: var(--ink-2);
  line-height: 1.42;
  margin: 0;
}
.taxon-meta {
  font-size: 0.74rem;
  color: var(--muted);
  margin-top: auto;
  padding-top: 0.35rem;
  border-top: 1px solid var(--line);
}
.badge-xs {
  display: inline-flex;
  align-items: center;
  padding: 0.14rem 0.5rem;
  border-radius: 999px;
  font-size: 0.65rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  white-space: nowrap;
}
.badge-TRAINED { background: var(--ok-soft); border: 1px solid #A7F3D0; color: var(--ok); }
.badge-ZERO-SHOT { background: var(--accent-soft); border: 1px solid #BFDBFE; color: var(--accent); }
.badge-EXPERIMENTAL { background: var(--warn-soft); border: 1px solid #FDE68A; color: var(--warn); }
.badge-NOT_YET_SUPPORTED { background: var(--panel-2); border: 1px solid var(--line-hi); color: var(--muted); }
.role-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.85rem;
  margin-bottom: 1.15rem;
}
@media (max-width: 980px) {
  .role-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 580px) {
  .role-grid { grid-template-columns: 1fr; }
}
.role-card {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  padding: 0.95rem 1.05rem;
  box-shadow: var(--shadow-sm);
}
.minimal-hero {
  text-align: center;
  padding: 1.1rem 1rem 0.75rem 1rem;
}
.minimal-hero h2 {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: clamp(1.35rem, 2.2vw, 1.75rem);
  font-weight: 800;
  letter-spacing: -0.03em;
  margin: 0 0 0.25rem 0;
  color: var(--ink);
}
.minimal-hero p {
  margin: 0 auto;
  max-width: 620px;
  font-size: 0.91rem;
  color: var(--muted);
}

div[data-testid="stChatMessage"] {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  padding: 0.9rem 1.1rem;
  margin-bottom: 0.7rem;
  box-shadow: var(--shadow-sm);
  color: var(--ink);
}

@media (prefers-reduced-motion: reduce) {
  * { transition-duration: 0.01ms !important; }
}
</style>
"""
