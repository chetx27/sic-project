"""Mineral Obsidian design system for FieldLens.

Art direction: #080909 obsidian canvas, #111312 secondary, #191B19 elevated
surface, #F4F2EC warm alabaster ink, #9A9D96 muted slate, #D7F36A mineral-lime
accent, #6EA8FE spectral blue (model visualizations only), fine silver borders,
Instrument Serif editorial display + Inter Tight UI + JetBrains Mono technical data.
"""

LANDING_OVERRIDE_CSS = """
<style>
header[data-testid="stHeader"],
section[data-testid="stSidebar"],
div[data-testid="collapsedControl"],
#MainMenu, footer, div[data-testid="stDecoration"] {
  display: none !important;
}
html, body, .stApp {
  background: #080909 !important;
  overflow: hidden !important;
}
.block-container {
  max-width: 100% !important;
  padding: 0 !important;
  margin: 0 !important;
}
div[data-testid="stAppViewContainer"],
div[data-testid="stMain"] {
  padding: 0 !important;
  background: #080909 !important;
}
iframe[title="fieldlens.components.fieldlens_hero_experience"],
iframe {
  display: block;
  width: 100vw !important;
  height: 100svh !important;
  border: none !important;
}
</style>
"""

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter+Tight:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --bg: #080909;
  --bg-2: #111312;
  --surface: #191B19;
  --surface-hi: #222522;
  --ink: #F4F2EC;
  --ink-2: #C9CBC3;
  --muted: #9A9D96;
  --lime: #D7F36A;
  --lime-hi: #E4F88D;
  --lime-soft: rgba(215, 243, 106, 0.10);
  --blue: #6EA8FE;
  --blue-soft: rgba(110, 168, 254, 0.10);
  --warn: #F0B45B;
  --warn-soft: rgba(240, 180, 91, 0.10);
  --bad: #F27979;
  --bad-soft: rgba(242, 121, 121, 0.10);
  --line: rgba(244, 242, 236, 0.11);
  --line-hi: rgba(244, 242, 236, 0.24);
  --font-display: 'Instrument Serif', Georgia, 'Times New Roman', serif;
  --font-sans: 'Inter Tight', 'Manrope', -apple-system, BlinkMacSystemFont, sans-serif;
  --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
}

html, body, .stApp {
  font-family: var(--font-sans);
  color: var(--ink);
  background: #080909 !important;
  color-scheme: dark;
  -webkit-font-smoothing: antialiased;
}
.stApp {
  background:
    radial-gradient(76vw 42vh at 82% 18%, rgba(215, 243, 106, 0.032), transparent 62%),
    #080909 !important;
}

div[data-testid="stAppViewContainer"],
div[data-testid="stMain"],
section[data-testid="stMain"],
div[data-testid="stCustomComponentV1"],
iframe {
  background: #080909 !important;
  background-color: #080909 !important;
}

.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
  font-family: var(--font-sans);
  color: var(--ink);
  letter-spacing: -0.028em;
}
.stApp p, .stApp li {
  color: var(--ink-2);
}
.stApp code {
  font-family: var(--font-mono);
  background: var(--surface);
  color: var(--lime);
  border: 1px solid var(--line);
  padding: 0.08rem 0.34rem;
  font-size: 0.80em;
}
div[data-testid="stCaptionContainer"] p {
  color: var(--muted) !important;
  font-size: 0.82rem;
}

header[data-testid="stHeader"],
.stAppHeader,
div[data-testid="stToolbar"],
div[data-testid="stToolbarActions"] {
  background: #080909 !important;
  background-color: #080909 !important;
  border-bottom: none !important;
  box-shadow: none !important;
}
header[data-testid="stHeader"] {
  height: 2.2rem;
}
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] a,
div[data-testid="stToolbar"] button {
  color: #9A9D96 !important;
  background: transparent !important;
}
header[data-testid="stHeader"] button:hover {
  color: #F4F2EC !important;
}
#MainMenu, footer, div[data-testid="stDecoration"] {
  display: none !important;
}

.block-container {
  position: relative;
  max-width: 1380px;
  padding: 2.25rem 2rem 4rem 2rem !important;
}
@media (max-width: 768px) {
  .block-container { padding: 2.15rem 0.95rem 3rem 0.95rem !important; }
}

/* Sidebar — dark mineral slab */
section[data-testid="stSidebar"] {
  background: #0D0F0E;
  border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] .stMarkdown h3 {
  font-family: var(--font-mono);
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--lime);
  margin: 1rem 0 0.4rem 0;
}
section[data-testid="stSidebar"] label p {
  color: var(--ink-2) !important;
  font-weight: 500;
  font-size: 0.84rem;
}

/* Native Streamlit controls — explicit obsidian styling */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"] {
  background-color: var(--surface) !important;
  border-color: var(--line-hi) !important;
  color: var(--ink) !important;
  border-radius: 2px !important;
}
div[data-baseweb="select"] span,
div[data-baseweb="select"] input,
div[data-baseweb="input"] input,
textarea {
  color: var(--ink) !important;
  -webkit-text-fill-color: var(--ink) !important;
}
ul[role="listbox"], div[data-baseweb="popover"] > div {
  background-color: #141615 !important;
  color: var(--ink) !important;
  border: 1px solid var(--line-hi) !important;
}
li[role="option"] {
  color: var(--ink-2) !important;
}
li[role="option"]:hover, li[aria-selected="true"] {
  background-color: var(--lime-soft) !important;
  color: var(--lime) !important;
}

/* File Uploader — calm monochrome dark glass, fine silver border (zero loud green) */
div[data-testid="stFileUploader"] section,
div[data-testid="stFileUploaderDropzone"] {
  background: #101211 !important;
  border: 1px solid rgba(244, 242, 236, 0.16) !important;
  border-radius: 4px !important;
  padding: 1.55rem 1.75rem !important;
  color: var(--ink) !important;
  box-shadow: inset 0 1px 0 rgba(244, 242, 236, 0.06) !important;
  transition: border-color 0.2s ease, background 0.2s ease;
}
div[data-testid="stFileUploaderDropzone"]:hover {
  border-color: rgba(244, 242, 236, 0.36) !important;
  background: #151816 !important;
}
div[data-testid="stFileUploaderDropzone"] svg {
  color: #C9CBC3 !important;
  fill: #C9CBC3 !important;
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
  background: #1E211F !important;
  color: #F4F2EC !important;
  border: 1px solid rgba(244, 242, 236, 0.26) !important;
  border-radius: 2px !important;
  font-weight: 600 !important;
  font-size: 0.76rem !important;
  letter-spacing: 0.07em !important;
  text-transform: uppercase !important;
  padding: 0.45rem 0.95rem !important;
}
div[data-testid="stFileUploader"] button:hover {
  background: #F4F2EC !important;
  color: #080909 !important;
  border-color: #F4F2EC !important;
}
div[data-testid="stFileUploaderFile"],
div[data-testid="stFileUploaderFile"] span,
div[data-testid="stFileUploaderFile"] small {
  color: var(--ink) !important;
}

/* Buttons — architectural hairline & lime primary */
.stButton > button,
.stDownloadButton > button {
  border-radius: 2px;
  border: 1px solid var(--line-hi);
  background: var(--surface) !important;
  color: var(--ink) !important;
  font-family: var(--font-sans);
  font-weight: 600;
  font-size: 0.79rem;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  padding: 0.56rem 0.95rem;
  min-height: 2.45rem;
  transition: border-color 0.18s ease, background 0.18s ease, color 0.18s ease;
}
.stButton > button p,
.stDownloadButton > button p {
  color: inherit !important;
  margin: 0;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
  border-color: var(--lime) !important;
  background: var(--lime-soft) !important;
  color: var(--lime) !important;
}
.stButton > button:focus-visible,
.stDownloadButton > button:focus-visible {
  outline: 2px solid var(--lime) !important;
  outline-offset: 2px !important;
}
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
  background: var(--lime) !important;
  border-color: var(--lime) !important;
  color: #080909 !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
  background: var(--lime-hi) !important;
  color: #080909 !important;
}

/* Expanders & Chat */
div[data-testid="stExpander"] details {
  background: var(--bg-2);
  border: 1px solid var(--line);
  border-radius: 2px;
}
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary p {
  color: var(--ink) !important;
  font-weight: 600;
  font-size: 0.85rem;
}
div[data-testid="stChatInput"] > div {
  background: var(--surface) !important;
  border: 1px solid var(--line-hi) !important;
  border-radius: 2px !important;
}
div[data-testid="stChatInput"] textarea {
  color: var(--ink) !important;
}
div[data-testid="stChatMessage"] {
  background: var(--bg-2);
  border: 1px solid var(--line);
  padding: 0.9rem 1.1rem;
  margin-bottom: 0.65rem;
}

/* Radio pills */
div[data-testid="stRadio"] > div[role="radiogroup"] {
  gap: 0.4rem;
}
div[data-testid="stRadio"] label {
  background: var(--bg-2);
  border: 1px solid var(--line);
  border-radius: 999px;
  padding: 0.30rem 0.82rem;
}
div[data-testid="stRadio"] label p {
  color: var(--ink-2) !important;
  font-size: 0.78rem;
  font-weight: 600;
}
div[data-testid="stRadio"] label:hover {
  border-color: var(--lime);
}

/* Toggle & slider labels */
div[data-testid="stToggle"] label p,
div[data-testid="stSlider"] label p {
  color: var(--ink-2) !important;
  font-size: 0.82rem;
}

/* Editorial page headers */
.page-head {
  padding: 1.5rem 0 1.4rem 0;
  border-bottom: 1px solid var(--line);
  margin-bottom: 1.5rem;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1rem;
}
.page-eyebrow {
  font-family: var(--font-mono);
  font-size: 0.68rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--lime);
  margin-bottom: 0.45rem;
}
.page-title {
  margin: 0;
  font-size: clamp(2.0rem, 3.8vw, 3.1rem);
  font-weight: 600;
  letter-spacing: -0.036em;
  line-height: 0.98;
  color: var(--ink);
}
.page-title em {
  font-family: var(--font-display);
  font-style: italic;
  font-weight: 400;
  color: var(--ink-2);
}
.page-sub {
  margin: 0.4rem 0 0 0;
  font-size: 0.92rem;
  color: var(--muted);
  max-width: 560px;
}

/* Studio default minimal canvas */
.studio-empty {
  text-align: center;
  padding: 2.2rem 1rem 1.4rem 1rem;
}
.studio-empty h1 {
  margin: 0 0 0.45rem 0;
  font-size: clamp(2.4rem, 5vw, 4.1rem);
  line-height: 0.98;
  letter-spacing: -0.04em;
  color: var(--ink);
}
.studio-empty h1 em {
  font-family: var(--font-display);
  font-style: italic;
  font-weight: 400;
  color: var(--lime);
}
.studio-empty p {
  margin: 0 auto 1.2rem auto;
  font-size: 1.0rem;
  color: var(--muted);
  max-width: 480px;
}

/* Sample specimen strip */
.sample-strip {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.75rem;
  margin: 0.75rem 0 0.5rem 0;
}
@media (max-width: 900px) { .sample-strip { grid-template-columns: repeat(3, 1fr); } }
@media (max-width: 560px) { .sample-strip { grid-template-columns: repeat(2, 1fr); } }
.sample-tile {
  position: relative;
  border: 1px solid var(--line);
  background: var(--bg-2);
  overflow: hidden;
}
.sample-tile img {
  display: block;
  width: 100%;
  aspect-ratio: 4 / 3;
  object-fit: cover;
  filter: saturate(0.82) brightness(0.85);
  transition: filter 0.25s ease, transform 0.35s ease;
}
.sample-tile:hover img { filter: saturate(1.0) brightness(0.95); transform: scale(1.03); }
.sample-cap {
  padding: 0.48rem 0.62rem;
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--ink);
  display: flex;
  justify-content: space-between;
  align-items: center;
  border-top: 1px solid var(--line);
}
.sample-cap span {
  font-family: var(--font-mono);
  font-size: 0.62rem;
  color: var(--muted);
  text-transform: uppercase;
}

/* Verdict panel & Unknown Object experience */
.verdict-slab {
  background: var(--surface);
  border: 1px solid var(--line-hi);
  border-top: 2px solid var(--lime);
  padding: 1.5rem 1.65rem;
  margin-bottom: 1rem;
}
.verdict-slab.is-uncertain { border-top-color: var(--warn); }
.verdict-slab.is-open { border-top-color: var(--blue); }
.v-eyebrow {
  font-family: var(--font-mono);
  font-size: 0.65rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.45rem;
}
.v-kicker {
  font-family: var(--font-mono);
  font-size: 0.70rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--warn);
  margin-bottom: 0.25rem;
}
.v-title {
  font-size: clamp(1.75rem, 3.0vw, 2.55rem);
  font-weight: 600;
  letter-spacing: -0.032em;
  line-height: 1.05;
  color: var(--ink);
  margin: 0;
}
.v-title em {
  font-family: var(--font-display);
  font-style: italic;
  font-weight: 400;
  color: var(--lime);
}
.v-lineage {
  display: inline-block;
  margin-top: 0.65rem;
  padding: 0.26rem 0.65rem;
  background: rgba(244, 242, 236, 0.05);
  border: 1px solid var(--line);
  font-family: var(--font-mono);
  font-size: 0.70rem;
  color: var(--ink-2);
}
.v-score {
  margin-top: 0.65rem;
  font-family: var(--font-mono);
  font-size: 0.80rem;
  color: var(--muted);
}
.v-score strong { color: var(--lime); font-weight: 600; }
.v-desc {
  margin: 0.65rem 0 0 0;
  font-size: 0.90rem;
  line-height: 1.55;
  color: var(--ink-2);
}

/* Status pills */
.tag {
  display: inline-flex;
  align-items: center;
  padding: 0.18rem 0.54rem;
  font-family: var(--font-mono);
  font-size: 0.64rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  border: 1px solid var(--line-hi);
  color: var(--ink-2);
  margin-top: 0.65rem;
  margin-right: 0.35rem;
}
.tag-lime { color: var(--lime); border-color: rgba(215, 243, 106, 0.45); background: var(--lime-soft); }
.tag-blue { color: var(--blue); border-color: rgba(110, 168, 254, 0.45); background: var(--blue-soft); }
.tag-warn { color: var(--warn); border-color: rgba(240, 180, 91, 0.45); background: var(--warn-soft); }
.tag-muted { color: var(--muted); border-color: var(--line); background: rgba(244, 242, 236, 0.03); }

/* Unknown object breakdown box */
.unknown-box {
  background: #141513;
  border: 1px solid rgba(240, 180, 91, 0.32);
  padding: 1.1rem 1.25rem;
  margin-bottom: 1rem;
}
.unknown-row {
  padding: 0.55rem 0;
  border-bottom: 1px solid var(--line);
  font-size: 0.84rem;
  color: var(--ink-2);
}
.unknown-row:last-child { border-bottom: none; padding-bottom: 0; }
.unknown-row strong {
  display: block;
  font-family: var(--font-mono);
  font-size: 0.64rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--warn);
  margin-bottom: 0.18rem;
}

/* Alert & conflict banners */
.alert-slab {
  background: var(--warn-soft);
  border: 1px solid rgba(240, 180, 91, 0.36);
  border-left: 3px solid var(--warn);
  padding: 0.72rem 0.95rem;
  font-size: 0.83rem;
  color: #F6DCAC;
  margin-bottom: 0.9rem;
  line-height: 1.48;
}
.info-slab {
  background: rgba(244, 242, 236, 0.03);
  border: 1px solid var(--line);
  border-left: 3px solid var(--blue);
  padding: 0.68rem 0.9rem;
  font-size: 0.80rem;
  color: var(--ink-2);
  margin-top: 0.65rem;
  line-height: 1.45;
}

/* Score bars */
.slab {
  background: var(--bg-2);
  border: 1px solid var(--line);
  padding: 1.05rem 1.2rem;
  margin-bottom: 0.9rem;
}
.slab-k {
  font-family: var(--font-mono);
  font-size: 0.64rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.75rem;
}
.s-row { margin-bottom: 0.7rem; }
.s-row:last-child { margin-bottom: 0; }
.s-head {
  display: flex;
  justify-content: space-between;
  font-size: 0.84rem;
  color: var(--ink);
  margin-bottom: 0.28rem;
  gap: 0.5rem;
}
.s-pct {
  font-family: var(--font-mono);
  font-size: 0.78rem;
  color: var(--muted);
}
.s-track {
  height: 4px;
  background: rgba(244, 242, 236, 0.08);
  overflow: hidden;
}
.s-fill-lime { height: 100%; background: var(--lime); }
.s-fill-blue { height: 100%; background: var(--blue); }
.s-fill-muted { height: 100%; background: var(--muted); }

/* Metrics row */
.stat-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  margin: 0.9rem 0;
}
.stat-strip.cols-5 { grid-template-columns: repeat(5, minmax(0, 1fr)); }
.stat-strip.cols-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
@media (max-width: 780px) {
  .stat-strip, .stat-strip.cols-5 { grid-template-columns: repeat(2, 1fr); }
}
.stat-cell {
  padding: 0.85rem 0.75rem;
  border-right: 1px solid var(--line);
}
.stat-cell:last-child { border-right: none; }
.stat-k {
  font-family: var(--font-mono);
  font-size: 0.62rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--muted);
}
.stat-v {
  font-family: var(--font-mono);
  font-size: 1.28rem;
  font-weight: 600;
  color: var(--ink);
  margin-top: 0.2rem;
}
.stat-v.lime { color: var(--lime); }
.stat-sub { font-size: 0.72rem; color: var(--muted); margin-top: 0.12rem; }

/* Task list (Crops & Roads) */
.task-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.65rem;
  margin-bottom: 0.9rem;
}
@media (max-width: 680px) { .task-grid { grid-template-columns: 1fr; } }
.task-cell {
  background: var(--bg-2);
  border: 1px solid var(--line);
  padding: 0.75rem 0.85rem;
}
.task-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.35rem;
  font-family: var(--font-mono);
  font-size: 0.61rem;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  color: var(--muted);
}
.task-main {
  font-size: 0.95rem;
  font-weight: 600;
  color: var(--ink);
  margin-top: 0.26rem;
}
.task-note { font-size: 0.75rem; color: var(--muted); margin-top: 0.18rem; line-height: 1.38; }

/* Interactive Atlas */
.atlas-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.85rem;
  margin-top: 0.8rem;
}
@media (max-width: 980px) { .atlas-grid { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 600px) { .atlas-grid { grid-template-columns: 1fr; } }
.atlas-card {
  background: var(--bg-2);
  border: 1px solid var(--line);
  padding: 1rem 1.08rem;
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
  transition: border-color 0.2s ease;
}
.atlas-card:hover { border-color: var(--line-hi); }
.atlas-card img {
  display: block;
  width: 100%;
  aspect-ratio: 16 / 10;
  object-fit: cover;
  margin-bottom: 0.35rem;
  filter: saturate(0.88);
  border: 1px solid var(--line);
}
.atlas-card-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 0.4rem;
}
.atlas-card-title { font-size: 1.02rem; font-weight: 600; color: var(--ink); }
.atlas-sci { font-family: var(--font-display); font-style: italic; font-size: 0.9rem; color: var(--muted); }
.atlas-lineage { font-family: var(--font-mono); font-size: 0.63rem; color: var(--muted); }
.atlas-desc { font-size: 0.81rem; color: var(--ink-2); line-height: 1.45; margin: 0; }
.atlas-foot {
  margin-top: auto;
  padding-top: 0.45rem;
  border-top: 1px solid var(--line);
  font-family: var(--font-mono);
  font-size: 0.65rem;
  color: var(--muted);
}

/* Tables */
.tbl-wrap {
  background: var(--bg-2);
  border: 1px solid var(--line);
  overflow-x: auto;
  margin-bottom: 1rem;
}
.tbl-title {
  padding: 0.85rem 1rem 0.4rem 1rem;
  font-family: var(--font-mono);
  font-size: 0.65rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--muted);
}
.fl-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.83rem;
  color: var(--ink-2);
}
.fl-table th, .fl-table td {
  padding: 0.66rem 0.95rem;
  text-align: left;
  border-bottom: 1px solid var(--line);
}
.fl-table th {
  font-family: var(--font-mono);
  font-size: 0.63rem;
  letter-spacing: 0.10em;
  text-transform: uppercase;
  color: var(--muted);
  background: #141615;
}
.fl-table .num {
  text-align: right;
  font-family: var(--font-mono);
  white-space: nowrap;
}
.fl-table tr.win td { background: rgba(215, 243, 106, 0.06); color: var(--ink); }
.fl-table tr:last-child td { border-bottom: none; }
.cm-cell { text-align: center !important; font-family: var(--font-mono); color: var(--ink); border: 1px solid var(--line); }

/* Nearest neighbor strip */
.nn-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.7rem;
  margin-bottom: 1rem;
}
@media (max-width: 820px) { .nn-grid { grid-template-columns: repeat(2, 1fr); } }
.nn-card {
  border: 1px solid var(--line);
  background: var(--bg-2);
  overflow: hidden;
}
.nn-card img {
  display: block;
  width: 100%;
  aspect-ratio: 4 / 3;
  object-fit: cover;
}
.nn-body { padding: 0.52rem 0.62rem; }
.nn-sim { font-family: var(--font-mono); font-size: 0.84rem; color: var(--lime); }
.nn-lbl { font-size: 0.80rem; color: var(--ink); font-weight: 600; }
.nn-src { font-size: 0.68rem; color: var(--muted); }

/* Chart box */
.chart-box {
  background: var(--bg-2);
  border: 1px solid var(--line);
  padding: 0.9rem 1rem;
  margin-bottom: 0.9rem;
}
.chart-title {
  display: flex;
  justify-content: space-between;
  font-family: var(--font-mono);
  font-size: 0.64rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.55rem;
}

.section-bar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: baseline;
  gap: 0.4rem 1rem;
  margin: 2.35rem 0 1.05rem 0;
  padding-bottom: 0.55rem;
  border-bottom: 1px solid var(--line);
}
.section-bar h4 {
  margin: 0;
  font-size: 1.08rem;
  font-weight: 600;
  color: var(--ink);
}
.section-bar span {
  font-family: var(--font-mono);
  font-size: 0.66rem;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.08em;
}
.v-gap { height: 1.15rem; }

.role-ledger {
  border-top: 1px solid var(--line-hi);
  margin-bottom: 1.4rem;
}
.role-row {
  display: grid;
  grid-template-columns: 1.2fr 1.8fr auto;
  gap: 1.25rem;
  align-items: center;
  padding: 1.15rem 0;
  border-bottom: 1px solid var(--line);
}
@media (max-width: 760px) { .role-row { grid-template-columns: 1fr; gap: 0.4rem; } }
.role-row h4 { margin: 0; font-size: 1.15rem; color: var(--ink); }
.role-row p { margin: 0; font-size: 0.86rem; color: var(--muted); line-height: 1.48; }

.ref-strip {
  display: flex;
  align-items: center;
  gap: 0.85rem;
  background: var(--bg-2);
  border: 1px solid var(--line);
  padding: 0.58rem 0.75rem;
  margin-bottom: 0.9rem;
}
.ref-strip img {
  inline-size: 64px;
  aspect-ratio: 4 / 3;
  object-fit: cover;
  border: 1px solid var(--line);
}

.pipeline-row {
  display: grid;
  grid-template-columns: 3.4rem 1.2fr 2fr;
  gap: 1rem;
  padding: 1.2rem 0;
  border-bottom: 1px solid var(--line);
  align-items: start;
}
@media (max-width: 760px) { .pipeline-row { grid-template-columns: 1fr; gap: 0.35rem; } }
.pipeline-num {
  font-family: var(--font-mono);
  font-size: 0.76rem;
  color: var(--lime);
}
.pipeline-row h4 { margin: 0; font-size: 1.15rem; color: var(--ink); }
.pipeline-row p { margin: 0.25rem 0 0 0; font-size: 0.86rem; color: var(--ink-2); line-height: 1.55; }

div[data-testid="stImage"] img {
  border: 1px solid var(--line);
}

/* Studio workbench status chips & quick-guide panels */
.studio-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  align-items: center;
}
.st-chip {
  font-family: var(--font-mono);
  font-size: 0.65rem;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  padding: 0.34rem 0.68rem;
  background: var(--bg-2);
  border: 1px solid var(--line-hi);
  color: var(--ink-2);
  white-space: nowrap;
}
.st-chip.live {
  border-color: rgba(215, 243, 106, 0.38);
  color: var(--lime);
}
.studio-guide-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  margin: 1.6rem 0 0.4rem 0;
}
@media (max-width: 780px) {
  .studio-guide-grid { grid-template-columns: 1fr; }
  .sg-cell { border-right: none; border-bottom: 1px solid var(--line); padding: 1rem 0.25rem; }
  .sg-cell:last-child { border-bottom: none; }
}
.sg-cell {
  padding: 1.2rem 1.25rem;
  border-right: 1px solid var(--line);
}
.sg-cell:last-child { border-right: none; }
.sg-num {
  font-family: var(--font-mono);
  font-size: 0.62rem;
  color: var(--muted);
  letter-spacing: 0.14em;
}
.sg-title {
  font-size: 0.96rem;
  font-weight: 600;
  color: var(--ink);
  margin: 0.3rem 0 0.2rem 0;
}
.sg-desc {
  font-size: 0.80rem;
  color: var(--muted);
  line-height: 1.5;
  margin: 0;
}

/* Mobile-first breathing room across all Streamlit workspace layouts */
@media (max-width: 768px) {
  .page-head {
    padding: 1.15rem 0 1.35rem 0;
    margin-bottom: 1.5rem;
    gap: 0.85rem;
  }
  .page-title {
    font-size: clamp(1.85rem, 8.5vw, 2.5rem);
    line-height: 1.02;
  }
  .page-sub { font-size: 0.88rem; }
  .studio-chips { gap: 0.38rem; }
  .st-chip { font-size: 0.60rem; padding: 0.28rem 0.56rem; }
  .verdict-slab { padding: 1.25rem 1.15rem; margin-top: 0.65rem; margin-bottom: 1.1rem; }
  .v-title { font-size: clamp(1.55rem, 7vw, 2.05rem); }
  .slab { padding: 1.05rem 1rem; margin-bottom: 1.05rem; }
  .sample-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.85rem; }
  .nn-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.8rem; }
  .stat-strip, .stat-strip.cols-5, .stat-strip.cols-3 {
    grid-template-columns: repeat(2, minmax(0, 1fr));
    margin: 1.15rem 0;
  }
  .stat-cell {
    padding: 0.85rem 0.7rem;
    border-bottom: 1px solid var(--line);
  }
  .stat-cell:nth-child(even) { border-right: none; }
  div[data-testid="stRadio"] > div[role="radiogroup"] {
    flex-wrap: wrap !important;
    gap: 0.48rem !important;
  }
  div[data-testid="stRadio"] label { padding: 0.36rem 0.78rem !important; }
  .stButton > button, .stDownloadButton > button {
    min-height: 2.75rem !important;
    font-size: 0.76rem !important;
  }
  div[data-testid="stHorizontalBlock"] {
    gap: 0.85rem !important;
  }
}
@media (max-width: 440px) {
  .sample-strip { grid-template-columns: 1fr; }
  .nn-grid { grid-template-columns: 1fr; }
}

/* How It Works — interactive scenario & outcome cards */
.flow-box {
  background: var(--bg-2);
  border: 1px solid var(--line);
  padding: 1.1rem 1.2rem;
  margin-bottom: 1.4rem;
  overflow-x: auto;
}
.scenario-slab {
  background: var(--surface);
  border: 1px solid var(--line-hi);
  padding: 1.35rem 1.5rem;
  margin-top: 0.6rem;
}
.scenario-step {
  display: grid;
  grid-template-columns: 5.5rem 1fr;
  gap: 0.85rem;
  padding: 0.6rem 0;
  border-bottom: 1px solid var(--line);
  font-size: 0.86rem;
  color: var(--ink-2);
}
.scenario-step:last-child { border-bottom: none; padding-bottom: 0; }
.scenario-tag {
  font-family: var(--font-mono);
  font-size: 0.64rem;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: var(--blue);
  padding-top: 0.15rem;
}
.outcome-grid-5 {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.65rem;
  margin-top: 0.7rem;
}
@media (max-width: 1020px) { .outcome-grid-5 { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 560px) { .outcome-grid-5 { grid-template-columns: 1fr; } }
.oc-card {
  background: var(--bg-2);
  border: 1px solid var(--line);
  padding: 0.9rem 0.95rem;
  border-top: 2px solid var(--line-hi);
}
.oc-card.c-lime { border-top-color: var(--lime); }
.oc-card.c-blue { border-top-color: var(--blue); }
.oc-card.c-warn { border-top-color: var(--warn); }
.oc-card h5 {
  margin: 0.35rem 0 0.25rem 0;
  font-size: 0.92rem;
  color: var(--ink);
}
.oc-card p {
  margin: 0;
  font-size: 0.78rem;
  color: var(--muted);
  line-height: 1.44;
}

/* Models — spec sheet */
.spec-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  border: 1px solid var(--line);
  background: var(--bg-2);
  margin: 0.65rem 0 1rem 0;
}
@media (max-width: 780px) { .spec-grid { grid-template-columns: repeat(2, 1fr); } }
.spec-cell {
  padding: 0.9rem 1rem;
  border-right: 1px solid var(--line);
}
.spec-cell:last-child { border-right: none; }

/* Studio camouflaged SVG outline watermark (Aceternity Text Hover Effect) */
#fl-studio-watermark {
  position: absolute;
  top: clamp(118px, 12vw, 152px);
  left: 50%;
  transform: translateX(-50%);
  width: min(760px, 86vw);
  max-height: 280px;
  overflow: hidden;
  z-index: 0;
  pointer-events: none;
  user-select: none;
}
@media (max-width: 780px) {
  #fl-studio-watermark {
    top: 158px;
    width: min(440px, 90vw);
    max-height: 180px;
  }
}
#fl-studio-watermark svg {
  display: block;
  width: 100%;
  height: auto;
  overflow: visible;
}
.fl-wm-text {
  font-family: Helvetica, 'Inter Tight', Arial, sans-serif;
  font-weight: 700;
  font-size: 46px;
  letter-spacing: 0.14em;
  fill: transparent;
}
.fl-wm-base {
  stroke: rgba(244, 242, 236, 0.055);
  stroke-width: 0.35;
}
.fl-wm-ghost {
  stroke: rgba(244, 242, 236, 0.085);
  stroke-width: 0.35;
  opacity: 0;
  transition: opacity 0.28s ease;
}
.fl-wm-grad {
  stroke-width: 0.38;
  opacity: 0;
  transition: opacity 0.24s ease;
}
svg[data-theme="light"] .fl-wm-base { stroke: rgba(23, 23, 23, 0.12); }
svg[data-theme="light"] .fl-wm-ghost { stroke: rgba(23, 23, 23, 0.22); }
.fl-wm-draw {
  stroke-dasharray: 1000;
  stroke-dashoffset: 0;
}
@media (prefers-reduced-motion: no-preference) {
  .fl-wm-draw {
    animation: flStrokeDraw 4s ease-in-out both;
  }
}
@keyframes flStrokeDraw {
  from { stroke-dashoffset: 1000; }
  to { stroke-dashoffset: 0; }
}

@media (prefers-reduced-motion: reduce) {
  * { transition-duration: 0.01ms !important; }
}
</style>
"""
