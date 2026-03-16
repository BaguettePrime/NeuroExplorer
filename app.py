"""NeuroEEG Explorer — Preclinical EEG Educational App."""

import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NeuroEEG Explorer | Preclinical PharmacoEEG Learning Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": (
            "**NeuroEEG Explorer** — An interactive platform for learning "
            "preclinical neuroscience EEG analysis, pharmacoEEG, and "
            "machine-learning classification of brain states.\n\n"
            "Built for educational purposes. Simulated data — not for clinical use."
        ),
    },
)

# ── Navigation with custom page labels ────────────────────────────────────────
home = st.Page("home.py", title="NeuroEEG Home", icon="🧠", default=True)

pages = {
    "": [home],
    "Modules": [
        st.Page("pages/1_🧠_Signal_Simulator.py", title="Signal Simulator", icon="🧠"),
        st.Page("pages/2_🐀_Rodent_EEG_Basics.py", title="Rodent EEG Basics", icon="🐀"),
        st.Page("pages/3_💊_PharmacoEEG.py", title="PharmacoEEG", icon="💊"),
        st.Page("pages/4_🤖_ML_Classifier.py", title="AI Sleep Scoring & Drug Classification", icon="🤖"),
        st.Page("pages/5_📊_Study_Designer.py", title="Study Designer", icon="📊"),
        st.Page("pages/6_🔬_Translational_Dashboard.py", title="Translational Dashboard", icon="🔬"),
        st.Page("pages/7_🧪_Real_Case_Scenarios.py", title="Real Case Scenarios", icon="🧪"),
        st.Page("pages/8_🎮_Quiz_Challenge.py", title="Quiz Challenge", icon="🎮"),
        st.Page("pages/9_📖_Glossary.py", title="Glossary", icon="📖"),
    ],
}

pg = st.navigation(pages)
pg.run()
