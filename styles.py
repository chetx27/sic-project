"""Studio-grade dark UI CSS for Aperture Vision (Streamlit)."""

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

:root {
  --bg: #080A0E;
  --surface: #10141B;
  --surface-2: #151A23;
  --border: rgba(255, 255, 255, 0.08);
  --border-hi: rgba(255, 255, 255, 0.16);
  --ink: #F4F6FA;
  --muted: #94A0B2;
  --cyan: #22D3EE;
  --emerald: #34D399;
  --amber: #F59E0B;
  --rose: #FB7185;
}

html, body, [class*="css"], .stApp {
  font-family: 'Inter', ui-sans-serif, system-ui, -apple-system, sans-serif;
  color: var(--ink);
}

.stApp {
  background:
    radial-gradient(900px 420px at 8% -4%, rgba(34, 211, 238, 0.11), transparent 60%),
    radial-gradient(760px 380px at 96% 2%, rgba(52, 211, 153, 0.07), transparent 55%),
    var(--bg);
}

/* Remove clunky default Streamlit header padding and toolbar noise */
header[data-testid="stHeader"] {
  background: transparent;
  height: 2.2rem;
}
#MainMenu, footer, div[data-testid="stDecoration"] {
  display: none !important;
}

.block-container {
  max-width: 1400px;
  padding: 1.2rem 2rem 3rem 2rem;
}

@media (max-width: 768px) {
  .block-container {
    padding: 0.9rem 1rem 2.5rem 1rem;
  }
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background: #0C0F15;
  border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .stMarkdown h3 {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 0.86rem;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--muted);
  margin-top: 1.1rem;
}

/* Top studio masthead */
.studio-hero {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding: 1.2rem 1.5rem;
  border-radius: 18px;
  background: linear-gradient(135deg, rgba(255,255,255,0.045), rgba(255,255,255,0.015));
  border: 1px solid var(--border);
  margin-bottom: 1.15rem;
}
.brand-row {
  display: flex;
  align-items: center;
  gap: 0.85rem;
}
.brand-mark {
  width: 40px;
  height: 40px;
  border-radius: 11px;
  background: linear-gradient(135deg, rgba(34,211,238,0.22), rgba(52,211,153,0.16));
  border: 1px solid rgba(34,211,238,0.45);
  display: grid;
  place-items: center;
  font-family: 'Space Grotesk', sans-serif;
  font-weight: 700;
  font-size: 1.1rem;
  color: #ECFEFF;
}
.studio-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: clamp(1.5rem, 2.5vw, 2.05rem);
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.08;
  color: #FFFFFF;
  margin: 0;
}
.studio-sub {
  margin: 0.2rem 0 0 0;
  font-size: 0.9rem;
  color: var(--muted);
}
.chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
}
.chip {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.36rem 0.72rem;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 600;
  background: rgba(255,255,255,0.04);
  border: 1px solid var(--border);
  color: #E2E8F0;
}
.chip-live {
  color: #67E8F9;
  border-color: rgba(34,211,238,0.4);
  background: rgba(34,211,238,0.09);
}

/* Pill-styled top tabs */
div[data-testid="stTabs"] [role="tablist"] {
  gap: 0.4rem;
  background: var(--surface);
  border: 1px solid var(--border);
  padding: 0.32rem;
  border-radius: 13px;
  width: fit-content;
  margin-bottom: 1.25rem;
}
div[data-testid="stTabs"] button[role="tab"] {
  border-radius: 9px;
  padding: 0.45rem 1.05rem;
  font-size: 0.88rem;
  font-weight: 600;
  color: var(--muted);
  border: 1px solid transparent;
  background: transparent;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  background: #1C2330;
  color: #FFFFFF;
  border-color: var(--border-hi);
}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
div[data-testid="stTabs"] [data-baseweb="tab-border"] {
  display: none;
}

/* Cards */
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 1.2rem 1.35rem;
  margin-bottom: 0.9rem;
}
.card-elevated {
  background: linear-gradient(160deg, rgba(255,255,255,0.05), rgba(16,20,27,0.96));
  border: 1px solid var(--border-hi);
  border-radius: 18px;
  padding: 1.35rem 1.5rem;
  margin-bottom: 0.95rem;
}
.eyebrow {
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.3rem;
}
.verdict {
  font-family: 'Space Grotesk', sans-serif;
  font-size: clamp(1.9rem, 3vw, 2.65rem);
  font-weight: 700;
  letter-spacing: -0.035em;
  line-height: 1.05;
  color: #FFFFFF;
  margin: 0;
}
.meta-line {
  margin-top: 0.45rem;
  font-size: 0.88rem;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}

/* Status banners */
.pill-ok, .pill-warn {
  display: inline-block;
  margin-top: 0.7rem;
  padding: 0.45rem 0.78rem;
  border-radius: 10px;
  font-size: 0.83rem;
  font-weight: 500;
}
.pill-ok {
  background: rgba(52,211,153,0.1);
  border: 1px solid rgba(52,211,153,0.34);
  color: #6EE7B7;
}
.pill-warn {
  background: rgba(245,158,11,0.1);
  border: 1px solid rgba(245,158,11,0.38);
  color: #FCD34D;
}

/* Score bars */
.s-row { margin-bottom: 0.8rem; }
.s-row:last-child { margin-bottom: 0; }
.s-head {
  display: flex;
  justify-content: space-between;
  font-size: 0.89rem;
  font-weight: 600;
  color: #E6ECF5;
  margin-bottom: 0.28rem;
}
.s-pct {
  color: #CBD5E1;
  font-variant-numeric: tabular-nums;
}
.s-track {
  height: 8px;
  border-radius: 999px;
  background: rgba(255,255,255,0.06);
  overflow: hidden;
}
.s-fill-probe { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #F59E0B, #FB923C); }
.s-fill-clip  { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #22D3EE, #34D399); }
.s-fill-timm  { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #60A5FA, #A78BFA); }

/* KPI strips */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.65rem;
  margin-top: 0.7rem;
}
.kpi-grid-5 {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.7rem;
  margin-bottom: 1.1rem;
}
@media (max-width: 820px) {
  .kpi-grid, .kpi-grid-5 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.kpi {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 0.75rem 0.9rem;
}
.kpi-k {
  font-size: 0.7rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
}
.kpi-v {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.25rem;
  font-weight: 700;
  color: #FFFFFF;
  font-variant-numeric: tabular-nums;
  margin-top: 0.15rem;
}

/* Uploader polish */
div[data-testid="stFileUploader"] section {
  background: var(--surface);
  border: 1px dashed var(--border-hi);
  border-radius: 14px;
  padding: 0.85rem 1rem;
}

/* Buttons */
.stButton > button {
  border-radius: 10px;
  border: 1px solid var(--border-hi);
  background: var(--surface-2);
  color: #F4F6FA;
  font-weight: 600;
  font-size: 0.86rem;
  padding: 0.42rem 0.8rem;
  transition: border-color 0.15s ease, background 0.15s ease, transform 0.12s ease;
}
.stButton > button:hover {
  border-color: rgba(34,211,238,0.55);
  background: rgba(34,211,238,0.12);
  transform: translateY(-1px);
}

/* Clean rounded image corners */
div[data-testid="stImage"] img {
  border-radius: 12px;
  border: 1px solid var(--border);
}

/* Native audit tables */
.ap-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.9rem;
  color: #E2E8F0;
}
.ap-table th, .ap-table td {
  padding: 0.72rem 0.85rem;
  text-align: left;
  border-bottom: 1px solid var(--border);
}
.ap-table th {
  font-size: 0.72rem;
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
.inline-bar-bg {
  height: 7px;
  width: 120px;
  border-radius: 999px;
  background: rgba(255,255,255,0.06);
  display: inline-block;
  vertical-align: middle;
  margin-right: 0.55rem;
  overflow: hidden;
}
.inline-bar-fg {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #22D3EE, #34D399);
}

/* Chat bubbles polish */
div[data-testid="stChatMessage"] {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 0.85rem 1.05rem;
  margin-bottom: 0.65rem;
}
</style>
"""
