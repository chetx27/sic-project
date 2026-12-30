"""Warm Editorial Light workspace CSS for FieldLens.

Off-white paper canvas, crisp espresso charcoal ink, rich terracotta & botanical
sage accents, subtle warm stone borders, generous tab spacing, and equal-height
CSS Grids with Fraunces + Plus Jakarta Sans typography.
"""

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  --bg: #F7F4EE;
  --panel: #FFFFFF;
  --panel-2: #F1ECE3;
  --panel-3: #E9E2D4;
  --line: #E4DDD1;
  --line-hi: #CFC5B4;
  --ink: #1C1B18;
  --ink-2: #3A3630;
  --muted: #645E55;
  --accent: #C25E3A;
  --accent-soft: rgba(194, 94, 58, 0.10);
  --ok: #2E6B56;
  --ok-soft: rgba(46, 107, 86, 0.10);
  --warn: #A86412;
  --warn-soft: rgba(168, 100, 18, 0.10);
  --bad: #A63A3A;
  --bad-soft: rgba(166, 58, 58, 0.10);
  --shadow-sm: 0 1px 2px rgba(28, 27, 24, 0.04);
  --shadow-md: 0 1px 3px rgba(28, 27, 24, 0.05), 0 8px 24px rgba(28, 27, 24, 0.04);
  --r-sm: 10px;
  --r-md: 14px;
  --r-lg: 20px;
}

html, body, [class*="css"], .stApp {
  font-family: 'Plus Jakarta Sans', ui-sans-serif, system-ui, -apple-system, sans-serif;
  color: var(--ink);
}
.stApp {
  background:
    radial-gradient(960px 460px at 8% -4%, rgba(194, 94, 58, 0.065), transparent 62%),
    radial-gradient(840px 420px at 94% 4%, rgba(46, 107, 86, 0.055), transparent 60%),
    var(--bg);
}

/* Readable typography across Streamlit native widgets on light paper */
.stApp p, .stApp li, .stApp label, .stApp span, .stApp div[data-testid="stMarkdownContainer"] {
  color: var(--ink);
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
  font-family: 'Fraunces', Georgia, serif;
  color: var(--ink);
  letter-spacing: -0.02em;
}
.stApp code {
  background: var(--panel-2);
  color: var(--ink-2);
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 0.08rem 0.35rem;
  font-size: 0.82em;
}
div[data-testid="stCaptionContainer"] p {
  color: var(--muted) !important;
}

header[data-testid="stHeader"] {
  background: transparent;
  height: 1.75rem;
}
#MainMenu, footer, div[data-testid="stDecoration"] {
  display: none !important;
}

.block-container {
  max-width: 1320px;
  padding: 1.25rem 2rem 3.5rem 2rem;
}
@media (max-width: 768px) {
  .block-container { padding: 0.9rem 1rem 3rem 1rem; }
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background: #EFEADF;
  border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] .stMarkdown h3 {
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--muted);
  margin: 1.2rem 0 0.45rem 0;
}
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background: var(--panel) !important;
  border-color: var(--line-hi) !important;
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
  border-radius: 13px;
  background: var(--accent);
  display: grid;
  place-items: center;
  box-shadow: 0 4px 12px rgba(194, 94, 58, 0.28);
  flex-shrink: 0;
}
.app-title {
  font-family: 'Fraunces', Georgia, serif;
  font-size: clamp(1.5rem, 2.3vw, 1.95rem);
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.08;
  color: var(--ink);
  margin: 0;
}
.app-sub {
  margin: 0.18rem 0 0 0;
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
  border-color: rgba(46, 107, 86, 0.30);
  background: var(--ok-soft);
}

/* Generously spaced editorial navigation tabs */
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
  border-radius: 10px !important;
  padding: 0.48rem 1.24rem !important;
  font-size: 0.87rem !important;
  font-weight: 600 !important;
  color: var(--muted) !important;
  border: 1px solid transparent !important;
  background: transparent !important;
  margin: 0 !important;
  transition: color 0.16s ease, background 0.16s ease, border-color 0.16s ease !important;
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
  font-family: 'Fraunces', Georgia, serif;
  font-size: 1.18rem;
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
  border: 1px solid rgba(194, 94, 58, 0.28);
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
  color: var(--muted);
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

/* Polaroid / field-guide media cards */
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
  font-family: 'Fraunces', Georgia, serif;
  font-size: 1.03rem;
  font-weight: 700;
  color: var(--ink);
  line-height: 1.22;
}
.media-metric {
  font-family: 'Fraunces', Georgia, serif;
  font-size: 1.55rem;
  font-weight: 700;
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
  font-family: 'Fraunces', Georgia, serif;
  font-size: 1.02rem;
  font-weight: 700;
  color: var(--ink);
}
.info-desc {
  font-size: 0.82rem;
  color: var(--muted);
  line-height: 1.48;
  margin: 0;
}

/* Upload guide chips */
.guide-card {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  padding: 0.85rem 1.05rem;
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
  font-size: 0.81rem;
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
  font-family: 'Fraunces', Georgia, serif;
  font-size: clamp(2rem, 3.2vw, 2.65rem);
  font-weight: 700;
  letter-spacing: -0.025em;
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
.pill-ok   { background: var(--ok-soft); border: 1px solid rgba(46,107,86,0.30); color: var(--ok); }
.pill-warn { background: var(--warn-soft); border: 1px solid rgba(168,100,18,0.32); color: var(--warn); }
.pill-info { background: var(--accent-soft); border: 1px solid rgba(194,94,58,0.30); color: var(--accent); }
.pill-bad  { background: var(--bad-soft); border: 1px solid rgba(166,58,58,0.32); color: var(--bad); }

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
.s-fill-timm  { height: 100%; border-radius: 999px; background: #8B8376; }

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
  font-family: 'Fraunces', Georgia, serif;
  font-size: 1.42rem;
  font-weight: 700;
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
.vs-fill-short { height: 100%; border-radius: 999px; background: #B8AE9D; }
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
  background: var(--panel-2);
  border: 1px solid var(--line);
  font-size: 0.75rem;
  font-weight: 700;
  color: var(--ink-2);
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

/* Uploader */
div[data-testid="stFileUploader"] section {
  background: var(--panel);
  border: 1.5px dashed rgba(194, 94, 58, 0.42);
  border-radius: var(--r-md);
  padding: 1.1rem 1.35rem;
  box-shadow: var(--shadow-sm);
}
div[data-testid="stFileUploader"] section small,
div[data-testid="stFileUploader"] section span {
  color: var(--ink-2);
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
  border-radius: var(--r-sm);
  border: 1px solid var(--line-hi);
  background: var(--panel);
  color: var(--ink);
  font-weight: 600;
  font-size: 0.84rem;
  padding: 0.46rem 0.85rem;
  min-height: 2.35rem;
  box-shadow: var(--shadow-sm);
  transition: background 0.15s ease, border-color 0.15s ease, transform 0.12s ease;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
  border-color: var(--accent);
  background: var(--accent-soft);
  color: var(--ink);
}
.stButton > button:active { transform: translateY(1px); }

/* Radio pills */
div[data-testid="stRadio"] > div[role="radiogroup"] {
  gap: 0.45rem;
}
div[data-testid="stRadio"] label {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 999px;
  padding: 0.28rem 0.78rem;
  transition: border-color 0.14s ease, background 0.14s ease;
}
div[data-testid="stRadio"] label:hover {
  border-color: var(--line-hi);
  background: var(--panel-2);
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
  border: 1px solid rgba(168, 100, 18, 0.30);
  border-radius: var(--r-md);
  padding: 0.78rem 1rem;
  color: #7C470A;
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
}

div[data-testid="stChatMessage"] {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  padding: 0.9rem 1.1rem;
  margin-bottom: 0.7rem;
  box-shadow: var(--shadow-sm);
}

@media (prefers-reduced-motion: reduce) {
  * { transition-duration: 0.01ms !important; }
}
</style>
"""
