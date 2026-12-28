"""Custom dark glassmorphism CSS for the Pure-Python Aperture Vision Streamlit UI."""

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
  font-family: 'Plus Jakarta Sans', ui-sans-serif, system-ui, -apple-system, sans-serif;
}

.stApp {
  background: radial-gradient(circle at 12% 0%, rgba(14, 165, 233, 0.08), transparent 36%),
              radial-gradient(circle at 88% 12%, rgba(16, 185, 129, 0.06), transparent 34%),
              #0A0D12;
  color: #E2E8F0;
}

/* Keep main workspace crisp and spacious */
.block-container {
  max-width: 1320px;
  padding-top: 2rem;
  padding-bottom: 3rem;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
  background-color: #0E1218;
  border-right: 1px solid rgba(255, 255, 255, 0.08);
}

/* Header bar */
.ap-header {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  justify-content: space-between;
  gap: 1rem;
  padding-bottom: 1.5rem;
  margin-bottom: 1.5rem;
  border-bottom: 1px solid rgba(255, 255, 255, 0.09);
}

.ap-title {
  font-size: clamp(2rem, 4vw, 3rem);
  font-weight: 800;
  letter-spacing: -0.035em;
  line-height: 1.05;
  color: #F8FAFC;
  margin: 0;
}

.ap-subtitle {
  margin: 0.45rem 0 0 0;
  font-size: 0.98rem;
  color: #94A3B8;
  max-width: 60ch;
}

.ap-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
}

.ap-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.4rem 0.75rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  color: #E2E8F0;
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid rgba(255, 255, 255, 0.11);
  backdrop-filter: blur(12px);
}

.ap-badge-accent {
  color: #67E8F9;
  border-color: rgba(34, 211, 238, 0.35);
  background: rgba(34, 211, 238, 0.08);
}

/* Frosted glass panels */
.glass-card {
  background: rgba(255, 255, 255, 0.03);
  border: 1px solid rgba(255, 255, 255, 0.09);
  border-radius: 16px;
  padding: 1.25rem 1.4rem;
  backdrop-filter: blur(12px);
  box-shadow: 0 8px 32px rgba(0, 0, 0, 0.32);
  margin-bottom: 1rem;
}

.verdict-label {
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #94A3B8;
  font-weight: 600;
  margin-bottom: 0.35rem;
}

.verdict-title {
  font-size: clamp(1.85rem, 3vw, 2.5rem);
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.1;
  color: #F8FAFC;
  margin: 0;
}

.verdict-meta {
  margin-top: 0.45rem;
  font-size: 0.9rem;
  color: #94A3B8;
  font-variant-numeric: tabular-nums;
}

.warn-banner {
  margin-top: 0.75rem;
  padding: 0.65rem 0.9rem;
  border-radius: 10px;
  border: 1px solid rgba(245, 158, 11, 0.4);
  background: rgba(245, 158, 11, 0.1);
  color: #FCD34D;
  font-size: 0.86rem;
  font-weight: 500;
}

.ok-banner {
  margin-top: 0.75rem;
  padding: 0.65rem 0.9rem;
  border-radius: 10px;
  border: 1px solid rgba(16, 185, 129, 0.35);
  background: rgba(16, 185, 129, 0.09);
  color: #6EE7B7;
  font-size: 0.86rem;
  font-weight: 500;
}

/* Score bars */
.score-row {
  margin-bottom: 0.85rem;
}

.score-row:last-child {
  margin-bottom: 0;
}

.score-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 0.9rem;
  font-weight: 600;
  color: #E2E8F0;
  margin-bottom: 0.3rem;
}

.score-pct {
  color: #CBD5E1;
  font-variant-numeric: tabular-nums;
  font-weight: 600;
}

.progress-track {
  width: 100%;
  height: 9px;
  background: rgba(255, 255, 255, 0.06);
  border-radius: 999px;
  overflow: hidden;
}

.progress-fill-clip {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #06B6D4 0%, #34D399 100%);
  transition: width 0.45s ease;
}

.progress-fill-timm {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #38BDF8 0%, #818CF8 100%);
  transition: width 0.45s ease;
}

.progress-fill-trained {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #F59E0B 0%, #F97316 100%);
  transition: width 0.45s ease;
}

/* Latency metric grid */
.metric-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.7rem;
  margin-top: 0.75rem;
}

@media (max-width: 720px) {
  .metric-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

.metric-box {
  background: rgba(255, 255, 255, 0.03);
  border: 1px solid rgba(255, 255, 255, 0.08);
  border-radius: 12px;
  padding: 0.75rem 0.9rem;
}

.metric-k {
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #94A3B8;
}

.metric-v {
  font-size: 1.15rem;
  font-weight: 700;
  color: #F8FAFC;
  font-variant-numeric: tabular-nums;
  margin-top: 0.15rem;
}

/* Keep buttons sharp */
.stButton > button {
  border-radius: 10px;
  border: 1px solid rgba(255, 255, 255, 0.14);
  background: rgba(255, 255, 255, 0.05);
  color: #F8FAFC;
  font-weight: 600;
  transition: all 0.18s ease;
}

.stButton > button:hover {
  border-color: rgba(34, 211, 238, 0.55);
  background: rgba(34, 211, 238, 0.12);
}

/* Clean audit table (zero pyarrow dependency) */
.ap-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.92rem;
  color: #E2E8F0;
}
.ap-table th, .ap-table td {
  padding: 0.7rem 0.9rem;
  text-align: left;
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}
.ap-table th {
  font-size: 0.76rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #94A3B8;
  font-weight: 600;
}
.ap-table .num {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.ap-table tr:last-child td {
  border-bottom: none;
}

/* Hide default Streamlit footer noise */
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
</style>
"""
