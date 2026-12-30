"""Cohesive dark workspace CSS for Aperture Vision (equal-height CSS Grid + subgrid)."""

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

:root {
  --bg: #080A0F;
  --panel: #10141D;
  --panel-2: #151B27;
  --panel-3: #1C2434;
  --line: rgba(255, 255, 255, 0.08);
  --line-hi: rgba(255, 255, 255, 0.16);
  --ink: #F3F5F8;
  --muted: #98A2B3;
  --accent: #38BDF8;
  --ok: #34D399;
  --warn: #F59E0B;
  --bad: #F87171;
  --r-sm: 10px;
  --r-md: 14px;
  --r-lg: 18px;
}

html, body, [class*="css"], .stApp {
  font-family: 'Inter', ui-sans-serif, system-ui, -apple-system, sans-serif;
  color: var(--ink);
}
.stApp {
  background:
    radial-gradient(900px 420px at 12% -6%, rgba(56, 189, 248, 0.09), transparent 60%),
    var(--bg);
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
  padding: 1.2rem 2rem 3.5rem 2rem;
}
@media (max-width: 768px) {
  .block-container { padding: 0.9rem 1rem 3rem 1rem; }
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background: #0C0F16;
  border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] .stMarkdown h3 {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 0.72rem;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--muted);
  margin: 1.15rem 0 0.45rem 0;
}

/* Header bar */
.app-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding: 1.15rem 1.45rem;
  border-radius: var(--r-lg);
  background: var(--panel);
  border: 1px solid var(--line);
  margin-bottom: 1.25rem;
}
.brand-group {
  display: flex;
  align-items: center;
  gap: 0.85rem;
}
.brand-mark {
  inline-size: 40px;
  block-size: 40px;
  border-radius: 11px;
  background: rgba(56, 189, 248, 0.14);
  border: 1px solid rgba(56, 189, 248, 0.42);
  display: grid;
  place-items: center;
  font-family: 'Space Grotesk', sans-serif;
  font-weight: 700;
  font-size: 1.12rem;
  color: #E0F2FE;
  flex-shrink: 0;
}
.app-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: clamp(1.35rem, 2.2vw, 1.8rem);
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.1;
  color: #FFFFFF;
  margin: 0;
}
.app-sub {
  margin: 0.22rem 0 0 0;
  font-size: 0.84rem;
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
  padding: 0.34rem 0.72rem;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 600;
  background: var(--panel-2);
  border: 1px solid var(--line);
  color: #E2E8F0;
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.chip-live {
  color: #7DD3FC;
  border-color: rgba(56, 189, 248, 0.38);
  background: rgba(56, 189, 248, 0.1);
}

/* Crisp segmented navigation tabs */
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
  gap: 0.35rem !important;
  background: var(--panel) !important;
  border: 1px solid var(--line) !important;
  padding: 0.34rem !important;
  border-radius: var(--r-md) !important;
  min-width: max-content !important;
}
div[data-testid="stTabs"] button[role="tab"] {
  flex: 0 0 auto !important;
  white-space: nowrap !important;
  min-height: 2.25rem !important;
  border-radius: 9px !important;
  padding: 0.42rem 1.05rem !important;
  font-size: 0.87rem !important;
  font-weight: 600 !important;
  color: var(--muted) !important;
  border: 1px solid transparent !important;
  background: transparent !important;
  margin: 0 !important;
}
div[data-testid="stTabs"] button[role="tab"] p {
  margin: 0 !important;
  white-space: nowrap !important;
  font-size: 0.87rem !important;
  font-weight: 600 !important;
}
div[data-testid="stTabs"] button[role="tab"]:hover {
  color: #F8FAFC !important;
  background: rgba(255, 255, 255, 0.04) !important;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  background: var(--panel-3) !important;
  color: #FFFFFF !important;
  border-color: rgba(56, 189, 248, 0.42) !important;
}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
div[data-testid="stTabs"] [data-baseweb="tab-border"] {
  display: none !important;
}

/* Section label */
.section-hd {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.5rem;
  margin: 1.4rem 0 0.7rem 0;
}
.section-hd h4 {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1rem;
  font-weight: 700;
  color: #FFFFFF;
  margin: 0;
}
.section-hd span {
  font-size: 0.8rem;
  color: var(--muted);
}

/* Equal-height CSS Grids (subgrid aligns media, header, meta, footer across siblings) */
.grid-5 {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.85rem;
  margin-bottom: 0.65rem;
}
.grid-4 {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.9rem;
  margin-bottom: 1.1rem;
}
.grid-3 {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.9rem;
  margin-bottom: 1rem;
}
.grid-2 {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.9rem;
  margin-bottom: 1rem;
}
@media (max-width: 1024px) {
  .grid-5 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 680px) {
  .grid-5, .grid-4, .grid-3, .grid-2 { grid-template-columns: repeat(1, minmax(0, 1fr)); }
}

/* Sample & Reference media cards: locked aspect ratio eliminates ragged heights */
.media-card {
  display: grid;
  grid-template-rows: auto auto 1fr auto;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  overflow: hidden;
  height: 100%;
}
.media-card > img {
  display: block;
  inline-size: 100%;
  aspect-ratio: 4 / 3;
  object-fit: cover;
  background: #07090D;
  border-bottom: 1px solid var(--line);
}
.media-body {
  padding: 0.85rem 0.95rem 0.95rem 0.95rem;
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
  height: 100%;
}
.media-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 0.98rem;
  font-weight: 700;
  color: #FFFFFF;
  line-height: 1.2;
}
.media-metric {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.45rem;
  font-weight: 700;
  color: var(--accent);
  line-height: 1.1;
  font-variant-numeric: tabular-nums;
}
.media-meta {
  font-size: 0.78rem;
  color: var(--muted);
  line-height: 1.38;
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
  padding: 1.05rem 1.2rem;
  height: 100%;
  display: flex;
  flex-direction: column;
  gap: 0.3rem;
}
.info-num {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 0.72rem;
  font-weight: 700;
  color: var(--accent);
  letter-spacing: 0.08em;
}
.info-title {
  font-size: 0.96rem;
  font-weight: 700;
  color: #FFFFFF;
}
.info-desc {
  font-size: 0.82rem;
  color: var(--muted);
  line-height: 1.45;
  margin: 0;
}

/* Generic elevated & flat cards */
.card {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  padding: 1.15rem 1.3rem;
  margin-bottom: 1rem;
}
.card-hero {
  background: linear-gradient(155deg, rgba(255,255,255,0.04), var(--panel));
  border: 1px solid var(--line-hi);
  border-radius: var(--r-lg);
  padding: 1.3rem 1.45rem;
  margin-bottom: 1rem;
}
.eyebrow {
  font-size: 0.71rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.3rem;
}
.verdict {
  font-family: 'Space Grotesk', sans-serif;
  font-size: clamp(1.9rem, 3vw, 2.5rem);
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.05;
  color: #FFFFFF;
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
  padding: 0.24rem 0.62rem;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 600;
  white-space: nowrap;
  margin-right: 0.35rem;
  margin-top: 0.5rem;
}
.pill-ok   { background: rgba(52,211,153,0.12); border: 1px solid rgba(52,211,153,0.36); color: #6EE7B7; }
.pill-warn { background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.36); color: #FCD34D; }
.pill-info { background: rgba(56,189,248,0.11); border: 1px solid rgba(56,189,248,0.36); color: #7DD3FC; }
.pill-bad  { background: rgba(248,113,113,0.12); border: 1px solid rgba(248,113,113,0.38); color: #FCA5A5; }

/* Unified score bars (calm coherent palette) */
.s-row { margin-bottom: 0.8rem; }
.s-row:last-child { margin-bottom: 0; }
.s-head {
  display: flex;
  justify-content: space-between;
  font-size: 0.88rem;
  font-weight: 600;
  color: #E6ECF5;
  margin-bottom: 0.28rem;
  gap: 0.5rem;
}
.s-pct { color: #CBD5E1; font-variant-numeric: tabular-nums; flex-shrink: 0; }
.s-track {
  height: 7px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.08);
  overflow: hidden;
}
.s-fill-probe { height: 100%; border-radius: 999px; background: var(--accent); }
.s-fill-clip  { height: 100%; border-radius: 999px; background: var(--ok); }
.s-fill-timm  { height: 100%; border-radius: 999px; background: #94A3B8; }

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
}
.kpi-k {
  font-size: 0.69rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
}
.kpi-v {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.38rem;
  font-weight: 700;
  color: #FFFFFF;
  font-variant-numeric: tabular-nums;
  margin-top: 0.25rem;
  line-height: 1.1;
}
.kpi-sub {
  font-size: 0.74rem;
  color: var(--muted);
  margin-top: 0.22rem;
}

/* Charts */
.chart-box {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  padding: 1rem 1.15rem;
  margin-bottom: 1rem;
  height: 100%;
}
.chart-title {
  display: flex;
  justify-content: space-between;
  font-size: 0.71rem;
  font-weight: 600;
  color: var(--muted);
  margin-bottom: 0.45rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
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
  border: 1.5px dashed rgba(56, 189, 248, 0.34);
  border-radius: var(--r-md);
  padding: 1.1rem 1.3rem;
}

/* Buttons */
.stButton > button {
  border-radius: var(--r-sm);
  border: 1px solid var(--line-hi);
  background: var(--panel-2);
  color: #F3F5F8;
  font-weight: 600;
  font-size: 0.84rem;
  padding: 0.45rem 0.8rem;
  min-height: 2.3rem;
}
.stButton > button:hover {
  border-color: rgba(56, 189, 248, 0.56);
  background: rgba(56, 189, 248, 0.12);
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
  container-type: inline-size;
}
.table-wrap .tbl-title {
  padding: 0.9rem 1rem 0.2rem 1rem;
  font-size: 0.71rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
}
.ap-table {
  width: 100%;
  border-collapse: separate;
  border-spacing: 0;
  font-size: 0.86rem;
  color: #E2E8F0;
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
  background: var(--panel);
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
.ap-table .winner-row td { background: rgba(56, 189, 248, 0.08); }
.cm-cell {
  text-align: center !important;
  font-variant-numeric: tabular-nums;
  font-weight: 600;
  border: 1px solid rgba(255, 255, 255, 0.05);
}

.inline-bar-bg {
  height: 6px;
  width: 96px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.08);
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
  background: rgba(245, 158, 11, 0.08);
  border: 1px solid rgba(245, 158, 11, 0.30);
  border-radius: var(--r-md);
  padding: 0.78rem 1rem;
  color: #FDE68A;
  font-size: 0.84rem;
  margin-bottom: 1rem;
}

/* Top scope disclaimer: clearly separates trained dataset classes from unsupported objects */
.scope-banner {
  background: linear-gradient(180deg, rgba(245, 158, 11, 0.11), rgba(16, 20, 29, 0.96));
  border: 1px solid rgba(245, 158, 11, 0.42);
  border-left: 4px solid var(--warn);
  border-radius: var(--r-md);
  padding: 0.95rem 1.2rem;
  margin-bottom: 1.2rem;
}
.scope-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.7rem;
}
.scope-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 0.95rem;
  font-weight: 700;
  color: #FEF3C7;
  margin: 0;
  line-height: 1.25;
}
.scope-badge {
  display: inline-flex;
  align-items: center;
  padding: 0.2rem 0.6rem;
  border-radius: 999px;
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  background: rgba(245, 158, 11, 0.16);
  border: 1px solid rgba(245, 158, 11, 0.48);
  color: #FCD34D;
  white-space: nowrap;
}
.scope-grid {
  display: grid;
  grid-template-columns: 1.35fr 0.85fr;
  gap: 0.85rem;
}
@media (max-width: 820px) {
  .scope-grid { grid-template-columns: 1fr; }
}
.scope-col {
  background: rgba(8, 10, 15, 0.55);
  border: 1px solid var(--line);
  border-radius: var(--r-sm);
  padding: 0.7rem 0.9rem;
}
.scope-col-in {
  border-color: rgba(52, 211, 153, 0.30);
}
.scope-col-out {
  border-color: rgba(248, 113, 113, 0.30);
}
.scope-col-label {
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  margin-bottom: 0.45rem;
}
.scope-col-in .scope-col-label { color: #6EE7B7; }
.scope-col-out .scope-col-label { color: #FCA5A5; }
.scope-list {
  display: flex;
  flex-direction: column;
  gap: 0.28rem;
  font-size: 0.8rem;
  color: #E2E8F0;
  line-height: 1.38;
}
.scope-dom {
  color: #FFFFFF;
  font-weight: 600;
}
.scope-note {
  margin: 0.65rem 0 0 0;
  font-size: 0.77rem;
  color: #FDE68A;
  line-height: 1.4;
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
  padding: 0.6rem 0.75rem;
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
}

@media (prefers-reduced-motion: reduce) {
  * { transition-duration: 0.01ms !important; }
}
</style>
"""
