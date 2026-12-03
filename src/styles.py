"""Custom CSS for the Streamlit app (works with the dark theme in .streamlit/config.toml)."""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stMarkdown, .stTextArea textarea, button {
    font-family: 'Inter', sans-serif !important;
}

/* Soft glow behind the page */
.stApp {
    background:
        radial-gradient(1200px 500px at 10% -10%, rgba(99,102,241,0.18), transparent 60%),
        radial-gradient(900px 400px at 100% 0%, rgba(236,72,153,0.12), transparent 60%),
        #0b1020;
}
.block-container { padding-top: 2.2rem; max-width: 820px; }
header[data-testid="stHeader"] { background: transparent; }

/* Hero header */
.hero { text-align: center; margin-bottom: 1.6rem; }
.hero-badge {
    display: inline-block; padding: 0.25rem 0.8rem; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600; letter-spacing: 0.04em;
    color: #c7d2fe; background: rgba(99,102,241,0.15); border: 1px solid rgba(129,140,248,0.35);
}
.hero h1 {
    font-size: 2.6rem; font-weight: 800; margin: 0.6rem 0 0.3rem; padding: 0;
    background: linear-gradient(90deg, #a5b4fc 0%, #f0abfc 50%, #fda4af 100%);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero p { color: #94a3b8; font-size: 1.02rem; margin: 0; }

/* Cards (st.container(border=True)) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(21,27,46,0.72);
    border: 1px solid rgba(148,163,184,0.14) !important;
    border-radius: 18px !important;
    box-shadow: 0 10px 30px rgba(0,0,0,0.25);
    backdrop-filter: blur(6px);
}

/* Text area */
.stTextArea textarea {
    border-radius: 12px !important; font-size: 1rem; line-height: 1.5;
}

/* Primary button */
.stButton > button[kind="primary"] {
    border: none; border-radius: 12px; padding: 0.65rem 1rem; font-weight: 700; font-size: 1rem;
    background: linear-gradient(90deg, #6366f1, #a855f7, #ec4899);
    box-shadow: 0 6px 20px rgba(168,85,247,0.35);
    transition: transform 0.12s ease, box-shadow 0.12s ease;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px); box-shadow: 0 10px 26px rgba(168,85,247,0.5); color: white;
}

/* Busy state: Predict button is disabled while the model runs */
.stButton > button[kind="primary"]:disabled {
    color: white !important; opacity: 1; cursor: progress;
    background: linear-gradient(90deg, #6366f1, #a855f7, #ec4899, #a855f7, #6366f1);
    background-size: 300% 100%;
    animation: shimmer 2s linear infinite;
}
.stButton > button[kind="primary"]:disabled::before {
    content: ""; display: inline-block; flex-shrink: 0;
    width: 1.05rem; height: 1.05rem; margin-right: 0.6rem;
    border: 2.5px solid rgba(255,255,255,0.35); border-top-color: #fff; border-radius: 50%;
    animation: spin 0.7s linear infinite;
}
.stButton > button[kind="primary"]:disabled > * { flex: 0 0 auto; width: auto !important; }  /* keep spinner beside the label */
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes shimmer { from { background-position: 0% 0; } to { background-position: 150% 0; } }

/* Sample tweet chips */
.stButton > button[kind="secondary"] {
    border-radius: 999px; font-size: 0.85rem; padding: 0.3rem 0.9rem;
    background: rgba(148,163,184,0.08); border: 1px solid rgba(148,163,184,0.25);
}
.stButton > button[kind="secondary"]:hover { border-color: #818cf8; color: #c7d2fe; }

/* Result pieces */
.section-label {
    font-size: 0.78rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
    color: #94a3b8; margin-bottom: 0.5rem;
}
.sentiment-badge {
    display: inline-flex; align-items: center; gap: 0.5rem;
    padding: 0.6rem 1.2rem; border-radius: 999px; font-size: 1.45rem; font-weight: 800;
}
.confidence-value { font-size: 2.3rem; font-weight: 800; line-height: 1.1; }
.bar-track {
    height: 10px; border-radius: 999px; background: rgba(148,163,184,0.15);
    overflow: hidden; margin-top: 0.6rem;
}
.bar-fill { height: 100%; border-radius: 999px; }
.muted { color: #94a3b8; font-size: 0.85rem; margin-top: 0.4rem; }

/* Sidebar */
section[data-testid="stSidebar"] { background: #0e1426; border-right: 1px solid rgba(148,163,184,0.12); }
.model-card {
    padding: 0.8rem 0.9rem; border-radius: 12px; margin-bottom: 0.6rem;
    background: rgba(148,163,184,0.06); border: 1px solid rgba(148,163,184,0.14);
}
.model-card.active { border-color: #818cf8; background: rgba(99,102,241,0.12); }
.model-card .name { font-weight: 700; }
.model-card .acc { float: right; font-weight: 700; color: #a5b4fc; }
.model-card .desc { color: #94a3b8; font-size: 0.82rem; margin-top: 0.25rem; }

.footer { text-align: center; color: #64748b; font-size: 0.8rem; margin-top: 2rem; }
</style>
"""
