"""High-contrast obsidian studio CSS for Aperture Vision (Streamlit)."""

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

:root {
  --bg: #07090D;
  --surface: #0F131B;
  --surface-2: #151B26;
  --surface-3: #1B2331;
  --border: rgba(255, 255, 255, 0.085);
  --border-hi: rgba(255, 255, 255, 0.18);
  --ink: #F4F6FA;
  --muted: #94A3B8;
  --cyan: #22D3EE;
  --emerald: #34D399;
  --amber: #F59E0B;
}

html, body, [class*="css"], .stApp {
  font-family: 'Inter', ui-sans-serif, system-ui, -apple-system, sans-serif;
  color: var(--ink);
}

.stApp {
  background:
    radial-gradient(980px 460px at 8% -4%, rgba(34, 211, 238, 0.12), transparent 62%),
    radial-gradient(820px 380px at 94% 2%, rgba(52, 211, 153, 0.08), transparent 56%),
    var(--bg);
}

header[data-testid="stHeader"] {
  background: transparent;
  height: 2rem;
}
#MainMenu, footer, div[data-testid="stDecoration"] {
  display: none !important;
}

.block-container {
  max-width: 1360px;
  padding: 1.4rem 2.2rem 4rem 2.2rem;
}
@media (max-width: 768px) {
  .block-container {
    padding: 0.9rem 1rem 3rem 1rem;
  }
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background: #0B0E14;
  border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .stMarkdown h3 {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 0.76rem;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--muted);
  margin-top: 1.2rem;
}

/* Masthead */
.studio-hero {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 1.1rem;
  padding: 1.25rem 1.6rem;
  border-radius: 18px;
  background: linear-gradient(135deg, rgba(255,255,255,0.05), rgba(255,255,255,0.015));
  border: 1px solid var(--border);
  backdrop-filter: blur(12px);
  margin-bottom: 1.5rem;
}
.brand-row {
  display: flex;
  align-items: center;
  gap: 0.95rem;
}
.brand-mark {
  width: 44px;
  height: 44px;
  border-radius: 12px;
  background: linear-gradient(135deg, rgba(34,211,238,0.24), rgba(52,211,153,0.18));
  border: 1px solid rgba(34,211,238,0.48);
  display: grid;
  place-items: center;
  font-family: 'Space Grotesk', sans-serif;
  font-weight: 700;
  font-size: 1.2rem;
  color: #ECFEFF;
  flex-shrink: 0;
}
.studio-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: clamp(1.55rem, 2.5vw, 2.15rem);
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.08;
  color: #FFFFFF;
  margin: 0;
}
.studio-sub {
  margin: 0.25rem 0 0 0;
  font-size: 0.9rem;
  color: var(--muted);
}
.chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
}
.chip {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.38rem 0.8rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  background: rgba(255,255,255,0.045);
  border: 1px solid var(--border);
  color: #E2E8F0;
  white-space: nowrap;
}
.chip-live {
  color: #67E8F9;
  border-color: rgba(34,211,238,0.42);
  background: rgba(34,211,238,0.1);
}

/* Fix clustered Streamlit tabs -> crisp non-wrapping horizontal segmented bar */
div[data-testid="stTabs"] {
  width: 100% !important;
}
div[data-testid="stTabs"] > div:first-child {
  overflow-x: auto !important;
  overflow-y: hidden !important;
  margin-bottom: 1.65rem !important;
  padding-bottom: 2px;
}
div[data-testid="stTabs"] [role="tablist"] {
  display: inline-flex !important;
  flex-direction: row !important;
  flex-wrap: nowrap !important;
  align-items: center !important;
  gap: 0.5rem !important;
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  padding: 0.4rem !important;
  border-radius: 14px !important;
  width: auto !important;
  min-width: max-content !important;
}
div[data-testid="stTabs"] button[role="tab"] {
  flex: 0 0 auto !important;
  white-space: nowrap !important;
  word-break: keep-all !important;
  height: auto !important;
  min-height: 2.35rem !important;
  border-radius: 10px !important;
  padding: 0.5rem 1.25rem !important;
  font-size: 0.9rem !important;
  font-weight: 600 !important;
  color: var(--muted) !important;
  border: 1px solid transparent !important;
  background: transparent !important;
  margin: 0 !important;
  transition: color 0.15s ease, background 0.15s ease, border-color 0.15s ease;
}
div[data-testid="stTabs"] button[role="tab"] p {
  margin: 0 !important;
  white-space: nowrap !important;
  font-size: 0.9rem !important;
  font-weight: 600 !important;
}
div[data-testid="stTabs"] button[role="tab"]:hover {
  color: #F8FAFC !important;
  background: rgba(255,255,255,0.04) !important;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  background: var(--surface-3) !important;
  color: #FFFFFF !important;
  border-color: rgba(34,211,238,0.4) !important;
  box-shadow: 0 4px 14px rgba(0, 0, 0, 0.28);
}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
div[data-testid="stTabs"] [data-baseweb="tab-border"] {
  display: none !important;
}

/* Radio pill polish */
div[data-testid="stRadio"] > div {
  gap: 0.45rem;
}

/* Cards */
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 1.35rem 1.5rem;
  margin-bottom: 1.15rem;
}
.card-elevated {
  background: linear-gradient(155deg, rgba(255,255,255,0.06), rgba(15,19,27,0.97));
  border: 1px solid var(--border-hi);
  border-radius: 18px;
  padding: 1.5rem 1.65rem;
  margin-bottom: 1.15rem;
  box-shadow: 0 14px 36px rgba(0, 0, 0, 0.34);
}
.domain-card {
  background: linear-gradient(160deg, rgba(255,255,255,0.045), rgba(15,19,27,0.95));
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 1.15rem 1.25rem;
  height: 100%;
  transition: border-color 0.18s ease, transform 0.18s ease;
}
.domain-card:hover {
  border-color: var(--border-hi);
  transform: translateY(-2px);
}
.domain-name {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.15rem;
  font-weight: 700;
  color: #FFFFFF;
  margin: 0.25rem 0 0.2rem 0;
}
.domain-acc {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.55rem;
  font-weight: 700;
  color: #67E8F9;
  font-variant-numeric: tabular-nums;
  line-height: 1.1;
}
.domain-meta {
  font-size: 0.8rem;
  color: var(--muted);
  margin-top: 0.35rem;
  line-height: 1.4;
}

.step-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1.1rem 1.2rem;
  height: 100%;
}
.step-num {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 0.78rem;
  font-weight: 700;
  color: var(--cyan);
  letter-spacing: 0.08em;
}
.step-title {
  font-size: 0.98rem;
  font-weight: 700;
  color: #FFFFFF;
  margin: 0.3rem 0 0.25rem 0;
}
.step-desc {
  font-size: 0.83rem;
  color: var(--muted);
  line-height: 1.45;
  margin: 0;
}

.eyebrow {
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.085em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.35rem;
}
.verdict {
  font-family: 'Space Grotesk', sans-serif;
  font-size: clamp(2rem, 3.2vw, 2.7rem);
  font-weight: 700;
  letter-spacing: -0.035em;
  line-height: 1.05;
  color: #FFFFFF;
  margin: 0;
}
.meta-line {
  margin-top: 0.45rem;
  font-size: 0.9rem;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}

.pill-ok, .pill-warn, .pill-info {
  display: inline-block;
  margin-top: 0.75rem;
  margin-right: 0.4rem;
  padding: 0.38rem 0.78rem;
  border-radius: 999px;
  font-size: 0.79rem;
  font-weight: 600;
}
.pill-ok {
  background: rgba(52,211,153,0.11);
  border: 1px solid rgba(52,211,153,0.34);
  color: #6EE7B7;
}
.pill-warn {
  background: rgba(245,158,11,0.11);
  border: 1px solid rgba(245,158,11,0.38);
  color: #FCD34D;
}
.pill-info {
  background: rgba(34,211,238,0.1);
  border: 1px solid rgba(34,211,238,0.35);
  color: #67E8F9;
}

/* Score bars */
.s-row { margin-bottom: 0.9rem; }
.s-row:last-child { margin-bottom: 0; }
.s-head {
  display: flex;
  justify-content: space-between;
  font-size: 0.91rem;
  font-weight: 600;
  color: #E6ECF5;
  margin-bottom: 0.32rem;
}
.s-pct {
  color: #CBD5E1;
  font-variant-numeric: tabular-nums;
}
.s-track {
  height: 8px;
  border-radius: 999px;
  background: rgba(255,255,255,0.07);
  overflow: hidden;
}
.s-fill-probe { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #F59E0B, #FB923C); }
.s-fill-clip  { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #22D3EE, #34D399); }
.s-fill-timm  { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #60A5FA, #A78BFA); }

/* KPI grids */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.75rem;
  margin-top: 0.95rem;
}
.kpi-grid-5 {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.85rem;
  margin-bottom: 1.5rem;
}
@media (max-width: 820px) {
  .kpi-grid, .kpi-grid-5 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.kpi {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 13px;
  padding: 0.85rem 1rem;
}
.kpi-k {
  font-size: 0.7rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
}
.kpi-v {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.3rem;
  font-weight: 700;
  color: #FFFFFF;
  font-variant-numeric: tabular-nums;
  margin-top: 0.16rem;
}

/* Uploader */
div[data-testid="stFileUploader"] section {
  background: linear-gradient(145deg, rgba(34,211,238,0.045), rgba(15,19,27,0.96));
  border: 1.5px dashed rgba(34,211,238,0.35);
  border-radius: 16px;
  padding: 1.25rem 1.4rem;
}

/* Buttons */
.stButton > button {
  border-radius: 10px;
  border: 1px solid var(--border-hi);
  background: var(--surface-2);
  color: #F4F6FA;
  font-weight: 600;
  font-size: 0.85rem;
  padding: 0.48rem 0.88rem;
  transition: border-color 0.15s ease, background 0.15s ease, transform 0.12s ease;
}
.stButton > button:hover {
  border-color: rgba(34,211,238,0.58);
  background: rgba(34,211,238,0.12);
  transform: translateY(-1px);
}

div[data-testid="stImage"] img {
  border-radius: 12px;
  border: 1px solid var(--border);
}

/* Tables & confusion matrix */
.ap-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.9rem;
  color: #E2E8F0;
}
.ap-table th, .ap-table td {
  padding: 0.78rem 0.95rem;
  text-align: left;
  border-bottom: 1px solid var(--border);
}
.ap-table th {
  font-size: 0.71rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
  font-weight: 700;
}
.ap-table .num {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.ap-table tr:last-child td { border-bottom: none; }
.ap-table .winner-row td { background: rgba(34, 211, 238, 0.075); }

.cm-cell {
  text-align: center !important;
  font-variant-numeric: tabular-nums;
  font-weight: 600;
  border: 1px solid rgba(255,255,255,0.06);
}

.inline-bar-bg {
  height: 7px;
  width: 120px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.07);
  display: inline-block;
  vertical-align: middle;
  margin-right: 0.6rem;
  overflow: hidden;
}
.inline-bar-fg {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #22D3EE, #34D399);
}

/* Histogram box */
.hist-box {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 0.85rem 1rem;
  margin-top: 0.85rem;
}

.chart-box {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1rem 1.15rem;
  margin-bottom: 1rem;
}
.chart-title {
  display: flex;
  justify-content: space-between;
  font-size: 0.74rem;
  color: var(--muted);
  margin-bottom: 0.45rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-variant-numeric: tabular-nums;
}
.neighbor-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 0.55rem 0.7rem;
  margin-top: 0.35rem;
  font-size: 0.78rem;
  line-height: 1.35;
}
.neighbor-sim {
  color: #67E8F9;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}
.note-banner {
  background: rgba(245, 158, 11, 0.09);
  border: 1px solid rgba(245, 158, 11, 0.32);
  border-radius: 12px;
  padding: 0.78rem 1rem;
  color: #FDE68A;
  font-size: 0.85rem;
  margin-bottom: 1rem;
}

div[data-testid="stChatMessage"] {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 0.95rem 1.15rem;
  margin-bottom: 0.75rem;
}

@media (prefers-reduced-motion: reduce) {
  .domain-card:hover, .stButton > button:hover {
    transform: none !important;
  }
  * {
    transition-duration: 0.01ms !important;
  }
}
</style>
"""
