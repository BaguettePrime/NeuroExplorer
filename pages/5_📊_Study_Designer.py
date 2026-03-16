"""Module 6 — Study Designer.

Interactive tool for designing a preclinical pharmacoEEG study.
Step-by-step wizard for species, setup, study design, and analysis parameters.
"""

import streamlit as st
import textwrap
from utils.style import (
    inject_css, ACCENT_BLUE, ACCENT_GREEN, ACCENT_MAGENTA,
    TEXT_SECONDARY, BG_CARD, GRID_COLOR, FOOTER_HTML,
)

# ── Page config & CSS ─────────────────────────────────────────────────────────
st.markdown(inject_css(), unsafe_allow_html=True)

st.markdown('<h1 class="glow-header">📊 Preclinical Study Designer</h1>', unsafe_allow_html=True)
st.caption("Design a pharmacoEEG study step-by-step. Configure species, recording setup, study design, and analysis parameters.")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Species & Setup
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("Step 1 — Species & Recording Setup")

col1, col2 = st.columns(2)
with col1:
    species = st.radio("Species", ["Mouse", "Rat"], horizontal=True)
    recording_type = st.radio("Recording Type", ["Telemetry", "Tethered"], horizontal=True)

    if recording_type == "Telemetry":
        st.markdown(
            '<div class="info-box">'
            "<b>Telemetry</b> (e.g., DSI HD-X02): Wireless, free-moving, reduced stress. "
            "Limited channel count (typically 2 EEG + 1 EMG). Battery life 1-3 months. "
            "Higher per-animal cost but better data quality for chronic studies."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="info-box">'
            "<b>Tethered</b> (e.g., Pinnacle 8200): Wired headstage with commutator. "
            "Higher channel count (up to 6 EEG + 2 EMG). Continuous power, no battery limits. "
            "Lower per-animal cost. May restrict movement and increase cable artifacts."
            "</div>",
            unsafe_allow_html=True,
        )

with col2:
    montage = st.multiselect(
        "Electrode Montage",
        ["Frontal-Parietal EEG", "Frontal-Occipital EEG",
         "Hippocampal Depth Electrode", "Nuchal EMG", "Tibialis EMG"],
        default=["Frontal-Parietal EEG", "Nuchal EMG"],
        help="Select electrode positions. Frontal-Parietal + EMG is standard for sleep/pharma studies.",
    )

    n_channels = len(montage)
    st.metric("Total Channels", n_channels)

    # Simple montage schematic
    montage_labels = []
    if "Frontal-Parietal EEG" in montage:
        montage_labels.append("F-P: Frontal screw → Parietal screw (cortical EEG)")
    if "Frontal-Occipital EEG" in montage:
        montage_labels.append("F-O: Frontal screw → Occipital screw (long bipolar)")
    if "Hippocampal Depth Electrode" in montage:
        montage_labels.append("HPC: Depth wire in CA1 (local field potential)")
    if "Nuchal EMG" in montage:
        montage_labels.append("EMG: Nuchal muscle (vigilance state scoring)")
    if "Tibialis EMG" in montage:
        montage_labels.append("EMG-T: Tibialis muscle (locomotor activity)")

    if montage_labels:
        st.markdown("**Selected channels:**")
        for label in montage_labels:
            st.markdown(f"- {label}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Study Design
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.subheader("Step 2 — Study Design")

col3, col4 = st.columns(2)
with col3:
    design_type = st.selectbox(
        "Design Type",
        ["Acute single dose", "Chronic repeated dose", "Crossover"],
        help="Acute: single administration. Chronic: repeated dosing. Crossover: each animal receives all treatments.",
    )

    if design_type == "Chronic repeated dose":
        n_days = st.slider("Dosing days", 3, 28, 7)
    elif design_type == "Crossover":
        washout_days = st.slider("Washout period (days)", 3, 14, 7,
                                 help="Days between treatments to allow drug clearance.")

    n_per_group = st.slider("Animals per group", 6, 20, 10,
                            help="8-10 per group is standard for pharmacoEEG. Larger N for subtle effects.")

with col4:
    n_dose_groups = st.slider("Dose groups (excluding vehicle)", 1, 3, 2)
    total_groups = n_dose_groups + 1  # +1 for vehicle

    dose_labels = ["Vehicle"] + [f"Dose {i+1}" for i in range(n_dose_groups)]
    st.markdown(f"**Groups ({total_groups}):** {', '.join(dose_labels)}")

    baseline_dur = st.selectbox("Baseline recording", ["24 hours", "48 hours"], index=0)
    postdose_dur = st.selectbox("Post-dose recording", ["4 hours", "8 hours", "24 hours"], index=1)

    total_animals = n_per_group * total_groups
    st.metric("Total Animals", total_animals)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Analysis Parameters
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.subheader("Step 3 — Analysis Parameters")

col5, col6 = st.columns(2)
with col5:
    epoch_length = st.selectbox(
        "Epoch length",
        ["4 seconds", "10 seconds", "30 seconds"],
        index=1,
        help="Shorter epochs = better temporal resolution but lower frequency resolution. "
             "4s is common for rodent sleep scoring. 10s balances resolution. 30s matches clinical standards.",
    )
    epoch_sec = int(epoch_length.split()[0])
    freq_res = 1.0 / epoch_sec
    st.markdown(f"**Frequency resolution:** {freq_res:.2f} Hz (= 1/{epoch_sec}s)")

    spectral_method = st.selectbox("Spectral method", ["Welch PSD", "Multitaper"],
                                   help="Welch: standard, widely used. Multitaper: better bias/variance tradeoff, "
                                        "preferred for pharmacoEEG.")

    sampling_rate = st.selectbox("Sampling rate (Hz)", [256, 512, 1024], index=1)

with col6:
    bands_to_extract = st.multiselect(
        "Frequency bands to extract",
        ["Delta (0.5-4 Hz)", "Theta (4-8 Hz)", "Alpha (8-13 Hz)",
         "Beta (13-30 Hz)", "Gamma Low (30-60 Hz)", "Gamma High (60-120 Hz)"],
        default=["Delta (0.5-4 Hz)", "Theta (4-8 Hz)", "Alpha (8-13 Hz)",
                 "Beta (13-30 Hz)", "Gamma Low (30-60 Hz)", "Gamma High (60-120 Hz)"],
    )

    include_sleep = st.checkbox("Include sleep/wake scoring", value=True,
                                help="Add vigilance state analysis to the study endpoints.")

    if include_sleep:
        scoring_method = st.selectbox(
            "Scoring method",
            ["Automated ML (AccuSleep/SPINDLE)", "Manual expert scoring", "Hybrid (auto + manual review)"],
            help="Automated scoring saves time. Hybrid provides gold-standard accuracy.",
        )

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Study Summary Card
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.subheader("Step 4 — Study Summary")

# Calculate data volume
baseline_hours = int(baseline_dur.split()[0])
postdose_hours = int(postdose_dur.split()[0])
total_rec_hours = (baseline_hours + postdose_hours) * total_animals
data_points_per_hour = sampling_rate * 3600 * n_channels
total_gb = (total_rec_hours * data_points_per_hour * 2) / (1024**3)  # 2 bytes per sample (int16)

if design_type == "Chronic repeated dose":
    total_rec_hours *= n_days

# Power analysis estimate
effect_size = 0.8
power_note = (
    f"With N={n_per_group}/group and expected effect size d={effect_size}, "
    f"a two-sample t-test provides ~80% power at alpha=0.05."
)

# Summary card
st.markdown(
    f'<div class="neuro-card">'
    f'<h3>Study Protocol Summary</h3>'
    f'<table style="width:100%; color:#E8E8E8; font-family:monospace; font-size:0.9rem;">'
    f'<tr><td><b>Species:</b></td><td>{species}</td>'
    f'<td><b>Recording:</b></td><td>{recording_type}</td></tr>'
    f'<tr><td><b>Montage:</b></td><td>{", ".join(montage)}</td>'
    f'<td><b>Channels:</b></td><td>{n_channels}</td></tr>'
    f'<tr><td><b>Design:</b></td><td>{design_type}</td>'
    f'<td><b>Groups:</b></td><td>{total_groups} ({", ".join(dose_labels)})</td></tr>'
    f'<tr><td><b>Animals/group:</b></td><td>{n_per_group}</td>'
    f'<td><b>Total animals:</b></td><td>{total_animals}</td></tr>'
    f'<tr><td><b>Baseline:</b></td><td>{baseline_dur}</td>'
    f'<td><b>Post-dose:</b></td><td>{postdose_dur}</td></tr>'
    f'<tr><td><b>Epoch length:</b></td><td>{epoch_length}</td>'
    f'<td><b>Spectral method:</b></td><td>{spectral_method}</td></tr>'
    f'<tr><td><b>Sampling rate:</b></td><td>{sampling_rate} Hz</td>'
    f'<td><b>Freq resolution:</b></td><td>{freq_res:.2f} Hz</td></tr>'
    f'<tr><td><b>Est. recording:</b></td><td>{total_rec_hours} hours total</td>'
    f'<td><b>Est. data volume:</b></td><td>{total_gb:.1f} GB</td></tr>'
    f'</table>'
    f'</div>',
    unsafe_allow_html=True,
)

# Endpoints
st.markdown(
    '<div class="info-box">'
    "<b>Primary endpoint:</b> Change in spectral band power vs vehicle "
    "(repeated-measures ANOVA or mixed-effects model).<br>"
    "<b>Secondary endpoints:</b> Change in vigilance state distribution "
    "(% time in Wake/NREM/REM), sleep latency, spectral fingerprint classification.<br><br>"
    f"<b>Power analysis:</b> {power_note}"
    "</div>",
    unsafe_allow_html=True,
)

# Recommended analysis pipeline
with st.expander("Recommended Analysis Pipeline", expanded=True):
    st.markdown(f"""
1. **Pre-processing:** Band-pass filter (0.5-{min(sampling_rate//2 - 1, 120)} Hz), artifact rejection
2. **Epoch segmentation:** {epoch_length} non-overlapping windows
3. **Spectral analysis:** {spectral_method} → Extract {len(bands_to_extract)} frequency bands
{"4. **Sleep scoring:** " + scoring_method if include_sleep else ""}
5. **Statistics:** Baseline-normalized band power changes (% or dB)
   - Within-group: Paired t-test (baseline vs post-dose)
   - Between-group: ANOVA with Dunnett's post-hoc (each dose vs vehicle)
6. **Visualization:** PSD overlays, band power time courses, spectral fingerprint radar charts
    """)

# Download protocol
protocol_text = textwrap.dedent(f"""\
PRECLINICAL PHARMACOEEG STUDY PROTOCOL
=======================================
Generated by NeuroEEG Explorer Study Designer

SPECIES & SETUP
  Species: {species}
  Recording type: {recording_type}
  Electrode montage: {', '.join(montage)}
  Channels: {n_channels}

STUDY DESIGN
  Design: {design_type}
  Groups: {total_groups} ({', '.join(dose_labels)})
  Animals per group: {n_per_group}
  Total animals: {total_animals}
  Baseline recording: {baseline_dur}
  Post-dose recording: {postdose_dur}

ANALYSIS PARAMETERS
  Epoch length: {epoch_length} (frequency resolution: {freq_res:.2f} Hz)
  Spectral method: {spectral_method}
  Sampling rate: {sampling_rate} Hz
  Frequency bands: {', '.join(bands_to_extract)}
  Sleep scoring: {'Yes - ' + scoring_method if include_sleep else 'No'}

ESTIMATED DATA
  Total recording: {total_rec_hours} hours
  Estimated data volume: {total_gb:.1f} GB

ENDPOINTS
  Primary: Change in spectral band power vs vehicle
  Secondary: Vigilance state distribution changes, spectral fingerprint
  Power analysis: {power_note}

---
Note: This protocol was generated for educational/planning purposes.
Simulated data — not for clinical use.
""")

st.download_button(
    "Download Study Protocol",
    data=protocol_text,
    file_name="pharmacoeeg_study_protocol.txt",
    mime="text/plain",
    use_container_width=True,
)

# 3Rs callout
st.markdown(
    '<div class="info-box" style="margin-top:1rem;">'
    "<b>3Rs in EEG Research:</b> Telemetry recording enables longitudinal studies "
    "(Reduction — fewer animals needed via within-subject designs). "
    "Automated ML-based sleep scoring eliminates inter-rater variability "
    "(Refinement — standardized, objective endpoints). "
    "In silico signal simulation (like this platform) supports experimental "
    "planning before animal use (Replacement — reduced pilot studies)."
    "</div>",
    unsafe_allow_html=True,
)

st.markdown(FOOTER_HTML, unsafe_allow_html=True)
