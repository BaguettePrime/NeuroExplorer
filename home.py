"""NeuroEEG Explorer — Home / Landing Page."""

import streamlit as st
from utils.style import inject_css, ACCENT_BLUE, TEXT_SECONDARY, FOOTER_HTML

# ── Inject custom CSS ─────────────────────────────────────────────────────────
st.markdown(inject_css(), unsafe_allow_html=True)

# ── Main landing page ─────────────────────────────────────────────────────────
st.markdown(
    '<h1 class="glow-header">NeuroEEG Explorer</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    f'<p style="color:{TEXT_SECONDARY}; font-size:1.1rem;">'
    "Interactive Preclinical Neuroscience & PharmacoEEG Platform</p>",
    unsafe_allow_html=True,
)
st.markdown(
    f'<p style="color:{TEXT_SECONDARY}; font-size:0.9rem;">'
    "For neuroscience students, preclinical researchers, and pharma scientists</p>",
    unsafe_allow_html=True,
)

st.divider()

cols = st.columns(3)

modules = [
    ("🧠", "Signal Simulator", "Build and explore synthetic rodent EEG signals with configurable bands, EMG channel, recording setups, and vigilance state cycling."),
    ("🐀", "Rodent EEG Basics", "Learn fundamentals of preclinical EEG — electrode montages, vigilance states, species comparison, and why pharmacoEEG matters."),
    ("💊", "PharmacoEEG", "Explore how 14 drug compounds alter EEG spectral profiles. Time-course, dose-response, fingerprint gallery, and novel compound profiler."),
    ("🤖", "AI Sleep Scoring & Drug Classification", "Train ML models for automated vigilance state scoring and drug class prediction. Cross-validation and model comparison."),
    ("📊", "Study Designer", "Design a preclinical pharmacoEEG study step by step. Configure species, montage, dosing, and analysis parameters."),
    ("🔬", "Translational Dashboard", "Explore how preclinical EEG biomarkers translate to clinical neuroscience and drug development."),
    ("🧪", "Real Case Scenarios", "Explore the Bonn University EEG dataset — real recordings from healthy volunteers and epilepsy patients for seizure detection research."),
    ("🎮", "Quiz Challenge", "Test your knowledge with three difficulty tracks — Student, Researcher, and Industry Expert."),
]

for i, (icon, title, desc) in enumerate(modules):
    with cols[i % 3]:
        st.markdown(
            f"""<div class="neuro-card">
            <h3>{icon} {title}</h3>
            <p style="color:{TEXT_SECONDARY}; font-size:0.9rem;">{desc}</p>
            </div>""",
            unsafe_allow_html=True,
        )

with st.expander("Quick Start Guide", expanded=True):
    st.markdown(
        f"""
**Welcome to NeuroEEG Explorer!** Use the sidebar to navigate between modules.

- **New to EEG?** Start with **Rodent EEG Basics** to learn the fundamentals.
- **Pharma scientist?** Jump to **PharmacoEEG** or **Study Designer**.
- **Data scientist?** Try **AI Sleep Scoring & Drug Classification**.
- **Just exploring?** Play with the **Signal Simulator**.

**Recommended learning path:**
1. **Signal Simulator** — Build synthetic rodent EEG signals and learn how each frequency band contributes.
2. **Rodent EEG Basics** — Study electrode montages, vigilance states, and species differences.
3. **PharmacoEEG** — Explore how 14 drugs alter spectral profiles across therapeutic areas.
4. **AI Classifier** — Train ML models for sleep scoring and drug class prediction.
5. **Study Designer** — Design a complete preclinical pharmacoEEG study protocol.
6. **Translational Dashboard** — See how findings translate from rodent to human.
7. **Real Case Scenarios** — Analyse real EEG recordings from the Bonn epilepsy dataset.
8. **Quiz Challenge** — Test your knowledge at three difficulty levels.

> *All data is synthetically generated for educational purposes and is not suitable for clinical use.*
        """
    )

st.markdown(FOOTER_HTML, unsafe_allow_html=True)
