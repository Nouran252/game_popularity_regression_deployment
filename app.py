import streamlit as st

st.set_page_config(
    page_title="Steam Game Recommender · ML Pipeline",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');
:root {
    --bg: #0d0f14; --surface: #13161e; --surface2: #1a1e2b;
    --border: #252a38; --accent: #5b8df6; --accent2: #f65b8d;
    --accent3: #5bf6c8; --text: #e8eaf2; --muted: #6b7280;
    --mono: 'Space Mono', monospace; --sans: 'DM Sans', sans-serif;
}
html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important; color: var(--text) !important;
    font-family: var(--sans) !important;
}
[data-testid="stSidebar"] { background: var(--surface) !important; border-right: 1px solid var(--border) !important; }
[data-testid="stSidebar"] * { color: var(--text) !important; }
header[data-testid="stHeader"] { background: transparent !important; }
#MainMenu, footer { visibility: hidden; }

.hero {
    background: linear-gradient(135deg, #0d0f14 0%, #131a2e 50%, #0d1420 100%);
    border: 1px solid var(--border); border-radius: 16px; padding: 48px 52px; margin-bottom: 32px;
}
.hero-eyebrow { font-family: var(--mono); font-size: 11px; letter-spacing: 3px; color: var(--accent); text-transform: uppercase; margin-bottom: 14px; }
.hero-title { font-size: 42px; font-weight: 600; line-height: 1.15; color: var(--text); margin-bottom: 16px; }
.hero-title span { color: var(--accent); }
.hero-sub { font-size: 15px; color: var(--muted); max-width: 560px; line-height: 1.7; font-weight: 300; }
.hero-badge { display: inline-block; background: rgba(91,141,246,0.12); border: 1px solid rgba(91,141,246,0.3);
    color: var(--accent); font-family: var(--mono); font-size: 11px; padding: 4px 12px; border-radius: 20px; margin-top: 20px; margin-right: 8px; }
.hero-badge.green { background: rgba(91,246,200,0.08); border-color: rgba(91,246,200,0.25); color: var(--accent3); }
.hero-badge.pink  { background: rgba(246,91,141,0.08); border-color: rgba(246,91,141,0.25); color: var(--accent2); }

.section-header { display: flex; align-items: center; gap: 12px; margin-bottom: 20px; padding-bottom: 12px; border-bottom: 1px solid var(--border); }
.section-title { font-family: var(--mono); font-size: 12px; letter-spacing: 2px; text-transform: uppercase; color: var(--text); }
.section-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--accent); flex-shrink: 0; }
.section-dot.green { background: var(--accent3); }
.section-dot.pink  { background: var(--accent2); }
.section-dot.yellow { background: #f6c85b; }

.info-card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 24px; height: 100%; }
.info-card h4 { font-family: var(--mono); font-size: 11px; letter-spacing: 2px; text-transform: uppercase; color: var(--accent); margin-bottom: 16px; }
.info-card p { font-size: 13px; color: var(--muted); line-height: 1.7; margin: 0; }
.pill-grid { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.pill { background: var(--surface2); border: 1px solid var(--border); border-radius: 6px; padding: 5px 12px; font-family: var(--mono); font-size: 10px; color: var(--muted); }
.pill.active { border-color: var(--accent);  color: var(--accent);  background: rgba(91,141,246,0.08); }
.pill.green  { border-color: var(--accent3); color: var(--accent3); background: rgba(91,246,200,0.06); }
.pill.pink   { border-color: var(--accent2); color: var(--accent2); background: rgba(246,91,141,0.06); }

.nav-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 24px 28px; transition: border-color 0.2s;
}
.nav-card h3 { font-family: var(--mono); font-size: 13px; color: var(--text); margin: 0 0 8px; }
.nav-card p  { font-size: 12px; color: var(--muted); line-height: 1.6; margin: 0; }
.nav-card .tag { font-family: var(--mono); font-size: 10px; color: var(--accent3); margin-top: 12px; display: block; }

.step-row { display: flex; gap: 0; margin-bottom: 28px; }
.step-item { flex: 1; position: relative; }
.step-item:not(:last-child)::after {
    content: '→'; position: absolute; right: -12px; top: 18px;
    color: var(--border); font-size: 18px; z-index: 1;
}
.step-box { background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 18px 16px; margin-right: 24px; }
.step-num { font-family: var(--mono); font-size: 10px; color: var(--muted); letter-spacing: 1px; margin-bottom: 6px; }
.step-name { font-family: var(--mono); font-size: 12px; color: var(--text); font-weight: 700; margin-bottom: 4px; }
.step-desc { font-size: 11px; color: var(--muted); line-height: 1.5; }

.stButton > button {
    background: var(--accent) !important; color: #fff !important; border: none !important;
    border-radius: 8px !important; font-family: var(--mono) !important; font-size: 12px !important;
    letter-spacing: 1px !important; padding: 10px 24px !important;
}
.sidebar-label { font-family: var(--mono); font-size: 10px; letter-spacing: 2px; text-transform: uppercase; color: var(--muted); padding: 6px 0; }
hr { border-color: var(--border) !important; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 8px 0 24px 0;'>
        <div style='font-family:monospace; font-size:18px; font-weight:700; color:#5b8df6;'>🎮 SteamML</div>
        <div style='font-size:11px; color:#6b7280; margin-top:4px; font-family:monospace;'>Recommendation Engine</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-label">Navigation</div>', unsafe_allow_html=True)
    st.page_link("app.py",                label="⬡  Dashboard")
    st.page_link("pages/model_page.py",   label="⬡  Models")

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">// Steam Game Analytics · ML Pipeline</div>
    <div class="hero-title">Predict Game<br><span>Recommendations</span></div>
    <div class="hero-sub">
        End-to-end machine learning pipeline for predicting Steam game recommendation counts.
        Head to <b style="color:#e8eaf2">Models</b> to predict and compare results.
    </div>
    <div>
        <span class="hero-badge">v1.0.0</span>
        <span class="hero-badge green">sklearn</span>
        <span class="hero-badge pink">~40k games</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Pipeline Steps ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="section-header">
    <div class="section-dot"></div>
    <div class="section-title">Pipeline Overview</div>
</div>

<div class="step-row">
    <div class="step-item">
        <div class="step-box">
            <div class="step-num">STEP 01</div>
            <div class="step-name">Raw Data</div>
            <div class="step-desc">Load train_data.csv with ~40k Steam games and all raw columns.</div>
        </div>
    </div>
    <div class="step-item">
        <div class="step-box">
            <div class="step-num">STEP 02</div>
            <div class="step-name">Preprocessing</div>
            <div class="step-desc">IQR capping, log transforms, date engineering, binary flags, scaling.</div>
        </div>
    </div>
    <div class="step-item">
        <div class="step-box">
            <div class="step-num">STEP 03</div>
            <div class="step-name">NLP / LSA</div>
            <div class="step-desc">TF-IDF on text fields + SVD (LSA) to extract latent semantic features.</div>
        </div>
    </div>
    <div class="step-item">
        <div class="step-box">
            <div class="step-num">STEP 04</div>
            <div class="step-name">Feature Selection</div>
            <div class="step-desc">Dominant-value filter → VarianceThreshold → RF importance ≥ 0.001.</div>
        </div>
    </div>
    <div class="step-item">
        <div class="step-box" style="margin-right:0">
            <div class="step-num">STEP 05</div>
            <div class="step-name">Predict</div>
            <div class="step-desc">DecisionTree · RandomForest · Bagging — predict raw RecommendationCount.</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Feature Map ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="section-header">
    <div class="section-dot green"></div>
    <div class="section-title">Feature Engineering Map</div>
</div>
""", unsafe_allow_html=True)

fc1, fc2, fc3 = st.columns(3, gap="large")
with fc1:
    st.markdown("""
    <div class="info-card">
        <h4>🔵  Continuous · Scaled</h4>
        <p>IQR-capped then StandardScaler applied.</p>
        <div class="pill-grid">
            <span class="pill active">SteamSpyOwners_log</span>
            <span class="pill active">AchievementCount</span>
            <span class="pill active">PriceInitial</span>
            <span class="pill active">DLCCount</span>
            <span class="pill active">game_age_days</span>
            <span class="pill active">about_length</span>
            <span class="pill active">release_year</span>
            <span class="pill active">num_languages</span>
            <span class="pill active">metacritic_x_age</span>
            <span class="pill active">owners_per_achievement</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with fc2:
    st.markdown("""
    <div class="info-card">
        <h4>🟢  Binary Flags</h4>
        <p>0/1 indicators derived from raw fields.</p>
        <div class="pill-grid">
            <span class="pill green">is_effectively_free</span>
            <span class="pill green">has_metacritic</span>
            <span class="pill green">has_website</span>
            <span class="pill green">has_drm</span>
            <span class="pill green">GenreIsIndie</span>
            <span class="pill green">GenreIsAction</span>
            <span class="pill green">CategoryCoop</span>
            <span class="pill green">PlatformLinux</span>
            <span class="pill green">CategoryMultiplayer</span>
            <span class="pill green">GenreIsStrategy</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with fc3:
    st.markdown("""
    <div class="info-card">
        <h4>🔴  NLP / LSA Features</h4>
        <p>Text fields vectorised via TF-IDF then reduced with SVD.</p>
        <div class="pill-grid">
            <span class="pill pink">lsa_about_*</span>
            <span class="pill pink">lsa_short_*</span>
            <span class="pill pink">lsa_detail_*</span>
            <span class="pill pink">lsa_reviews_*</span>
            <span class="pill pink">lsa_name_*</span>
            <span class="pill pink">lsa_PCMinReqsText_*</span>
        </div>
        <p style="margin-top:12px">Raw text (AboutText, Reviews, etc.) is dropped after LSA extraction.</p>
    </div>
    """, unsafe_allow_html=True)

# ── Quick Nav card ────────────────────────────────────────────────────────────
st.markdown("<div style='margin-top:32px'>", unsafe_allow_html=True)
st.markdown("""
<div class="section-header">
    <div class="section-dot pink"></div>
    <div class="section-title">Quick Navigation</div>
</div>
""", unsafe_allow_html=True)

_, n1, _ = st.columns([1, 2, 1])
with n1:
    st.markdown("""
    <div class="nav-card">
        <h3>⬡  Models · Predict &amp; Compare</h3>
        <p>Predict RecommendationCount for new games using saved models.
           Run feature selection and compare DecisionTree, RandomForest, and Bagging performance.</p>
        <span class="tag">→ pages/model_page.py</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-top:48px; padding:20px 0; border-top:1px solid #252a38;
     display:flex; justify-content:space-between; align-items:center;'>
    <span style='font-family:monospace; font-size:11px; color:#6b7280;'>SteamML Pipeline · built with Streamlit</span>
    <span style='font-family:monospace; font-size:11px; color:#5b8df6;'>navigate → Models ↗</span>
</div>
""", unsafe_allow_html=True)