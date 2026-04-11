"""Custom CSS injection and theme constants for NeuroEEG Explorer."""

# ── Color Palette ──────────────────────────────────────────────────────────────
BG_PRIMARY = "#0E1117"
BG_SECONDARY = "#1A1D29"
BG_CARD = "#1E2235"
ACCENT_BLUE = "#00D4FF"
ACCENT_GREEN = "#00FF88"
ACCENT_MAGENTA = "#FF00E5"
ACCENT_ORANGE = "#FF8C00"
ACCENT_RED = "#FF4444"
TEXT_PRIMARY = "#FAFAFA"
TEXT_SECONDARY = "#A0A0B0"
GRID_COLOR = "#2A2D3E"

# Frequency band colors (consistent across all modules)
BAND_COLORS = {
    "Delta": "#FF6B6B",
    "Theta": "#4ECDC4",
    "Alpha": "#45B7D1",
    "Beta": "#96CEB4",
    "Gamma Low": "#FFEAA7",
    "Gamma High": "#DDA0DD",
}

# Drug colors
DRUG_COLORS = {
    "Vehicle": "#888888",
    "Diazepam": "#4D96FF",
    "Fluoxetine": "#6BCB77",
    "Amphetamine": "#FF8C00",
    "Haloperidol": "#FF6B6B",
    "Ketamine": "#FF00E5",
    "WIN 55,212-2": "#9B59B6",
    "Donepezil": "#00D4FF",
    "Zolpidem": "#5DADE2",
    "Olanzapine": "#E74C3C",
    "Modafinil": "#F39C12",
    "Memantine": "#1ABC9C",
    "Gabapentin": "#8E44AD",
    "Carbamazepine": "#D35400",
    "Psilocybin": "#E91E63",
}

# Plotly dark template overrides
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    template="plotly_dark",
    font=dict(color=TEXT_PRIMARY, family="monospace"),
    margin=dict(l=50, r=20, t=40, b=40),
)

# Footer HTML
FOOTER_HTML = (
    '<div style="text-align:center; padding:1.5rem 0 0.5rem; margin-top:2rem; '
    f'border-top:1px solid {GRID_COLOR}; color:{TEXT_SECONDARY}; font-size:0.78rem;">'
    "Built for educational purposes | Simulated data — not for clinical use | "
    "Powered by Streamlit"
    "</div>"
)


def inject_css():
    """Return custom CSS string for dark cyberpunk theme."""
    return f"""
    <style>
    /* ── Global ───────────────────────────────────────────── */
    .stApp {{
        background-color: {BG_PRIMARY};
    }}

    /* ── Sidebar ──────────────────────────────────────────── */
    section[data-testid="stSidebar"] {{
        background-color: {BG_SECONDARY};
        border-right: 1px solid {GRID_COLOR};
    }}
    section[data-testid="stSidebar"] .stMarkdown h1 {{
        color: {ACCENT_BLUE};
        text-shadow: 0 0 10px {ACCENT_BLUE}40;
    }}

    /* ── Cards / Containers ───────────────────────────────── */
    .neuro-card {{
        background: {BG_CARD};
        border: 1px solid {GRID_COLOR};
        border-radius: 10px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 0 15px rgba(0,212,255,0.05);
    }}
    .neuro-card h3 {{
        color: {ACCENT_BLUE};
        margin-top: 0;
    }}

    /* ── Accent Info Box ──────────────────────────────────── */
    .info-box {{
        background: linear-gradient(135deg, {BG_CARD}, {BG_SECONDARY});
        border-left: 4px solid {ACCENT_GREEN};
        border-radius: 6px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0;
        color: {TEXT_PRIMARY};
    }}
    .info-box.warn {{
        border-left-color: {ACCENT_ORANGE};
    }}
    .info-box.magenta {{
        border-left-color: {ACCENT_MAGENTA};
    }}

    /* ── Metric Cards ─────────────────────────────────────── */
    div[data-testid="stMetric"] {{
        background: {BG_CARD};
        border: 1px solid {GRID_COLOR};
        border-radius: 8px;
        padding: 12px 16px;
    }}
    div[data-testid="stMetric"] label {{
        color: {TEXT_SECONDARY} !important;
    }}
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{
        color: {ACCENT_BLUE} !important;
    }}

    /* ── Tabs ─────────────────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
    }}
    .stTabs [data-baseweb="tab"] {{
        background-color: {BG_CARD};
        border-radius: 6px 6px 0 0;
        border: 1px solid {GRID_COLOR};
        color: {TEXT_SECONDARY};
        padding: 8px 16px;
    }}
    .stTabs [aria-selected="true"] {{
        background-color: {BG_SECONDARY};
        color: {ACCENT_BLUE} !important;
        border-bottom: 2px solid {ACCENT_BLUE};
    }}

    /* ── Buttons ───────────────────────────────────────────── */
    .stButton > button {{
        background: linear-gradient(135deg, {ACCENT_BLUE}20, {ACCENT_MAGENTA}20);
        border: 1px solid {ACCENT_BLUE}60;
        color: {TEXT_PRIMARY};
        border-radius: 8px;
        transition: all 0.3s;
    }}
    .stButton > button:hover {{
        border-color: {ACCENT_BLUE};
        box-shadow: 0 0 15px {ACCENT_BLUE}30;
    }}

    /* ── Slider ────────────────────────────────────────────── */
    .stSlider > div > div > div {{
        color: {TEXT_PRIMARY};
    }}

    /* ── Expander ──────────────────────────────────────────── */
    .streamlit-expanderHeader {{
        background-color: {BG_CARD};
        border-radius: 6px;
        color: {TEXT_PRIMARY} !important;
    }}

    /* ── Header glow ──────────────────────────────────────── */
    .glow-header {{
        color: {ACCENT_BLUE};
        text-shadow: 0 0 20px {ACCENT_BLUE}60, 0 0 40px {ACCENT_BLUE}30;
        font-family: monospace;
        letter-spacing: 2px;
    }}

    /* ── Score badge ───────────────────────────────────────── */
    .score-badge {{
        display: inline-block;
        background: linear-gradient(135deg, {ACCENT_GREEN}30, {ACCENT_BLUE}30);
        border: 1px solid {ACCENT_GREEN};
        border-radius: 20px;
        padding: 4px 16px;
        color: {ACCENT_GREEN};
        font-weight: bold;
        font-size: 1.1rem;
    }}

    /* ── Progress bar override ─────────────────────────────── */
    .stProgress > div > div > div {{
        background-color: {ACCENT_BLUE};
    }}
    </style>
    """
