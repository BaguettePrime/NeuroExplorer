"""Module 3 — PharmacoEEG: Drug-induced spectral changes in rodent EEG."""

import streamlit as st
import numpy as np
from utils.style import (
    inject_css, DRUG_COLORS, ACCENT_MAGENTA, ACCENT_BLUE, ACCENT_GREEN,
    TEXT_SECONDARY, BAND_COLORS, FOOTER_HTML,
)
from utils.signal_gen import (
    BANDS,
    DRUG_PROFILES,
    DRUG_DESCRIPTIONS,
    DRUG_REFERENCES,
    DRUG_THERAPEUTIC_AREAS,
    DRUG_TIME_PROFILES,
    DOSE_MULTIPLIERS,
    PRESETS,
    generate_eeg,
    apply_drug_effect,
    compute_drug_similarity,
)
from utils.spectral import compute_psd, extract_band_powers, extract_relative_band_powers
from utils.plotting import (
    fig_psd_overlay, fig_band_change_bars, fig_radar, fig_band_power_bars,
    fig_time_course, fig_dose_response, fig_drug_gallery, fig_similarity_bar,
)

# ── Page config & CSS ─────────────────────────────────────────────────────────
st.markdown(inject_css(), unsafe_allow_html=True)
st.markdown('<h1 class="glow-header">💊 PharmacoEEG</h1>', unsafe_allow_html=True)
st.caption("Simulate drug-induced spectral EEG changes in preclinical rodent models.")

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Drug Parameters")

    # Build drug list grouped by therapeutic area
    drug_list = [d for d in DRUG_PROFILES.keys() if d != "Vehicle"]

    drug_name = st.selectbox(
        "Drug compound",
        options=drug_list,
        index=0,  # default Diazepam
        help="Select a pharmacological compound to apply.",
    )

    dose = st.select_slider(
        "Dose level",
        options=["Low", "Medium", "High"],
        value="Medium",
        help="Scales the drug effect relative to the standard profile.",
    )

    st.markdown("---")
    st.markdown("## Baseline State")

    preset_options = [p for p in PRESETS.keys() if p != "Custom"]
    baseline_state = st.selectbox(
        "Brain state",
        options=preset_options,
        index=preset_options.index("Quiet Wake"),
        help="Baseline brain state before drug administration.",
    )

    st.markdown("---")
    st.markdown("## Signal Settings")
    duration = st.slider("Duration (s)", min_value=2, max_value=20, value=10, step=1)
    fs = 512
    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)

    # Show therapeutic area for selected drug
    for area, drugs in DRUG_THERAPEUTIC_AREAS.items():
        if drug_name in drugs:
            st.markdown(
                f'<div class="info-box" style="margin-top:0.5rem;">'
                f"<b>Therapeutic area:</b> {area}</div>",
                unsafe_allow_html=True,
            )
            break


# ── Signal generation (cached) ────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def generate_signals(baseline_state, drug_name, dose, duration, fs, seed):
    """Generate baseline and post-drug EEG signals and compute spectral features."""
    baseline_amps = PRESETS[baseline_state]
    drug_amps = apply_drug_effect(baseline_amps, drug_name, dose)

    _, sig_baseline = generate_eeg(baseline_amps, duration=duration, fs=fs, seed=seed)
    _, sig_drug = generate_eeg(drug_amps, duration=duration, fs=fs, seed=seed + 1)

    freqs_b, psd_b = compute_psd(sig_baseline, fs)
    freqs_d, psd_d = compute_psd(sig_drug, fs)

    bp_baseline = extract_band_powers(freqs_b, psd_b)
    bp_drug = extract_band_powers(freqs_d, psd_d)

    rel_baseline = extract_relative_band_powers(freqs_b, psd_b)
    rel_drug = extract_relative_band_powers(freqs_d, psd_d)

    return (
        freqs_b, psd_b, psd_d,
        bp_baseline, bp_drug,
        rel_baseline, rel_drug,
    )


@st.cache_data(show_spinner=False)
def compute_time_course_data(baseline_state, drug_name, dose, duration, fs, seed):
    """Compute band power % changes at multiple post-dose timepoints."""
    baseline_amps = PRESETS[baseline_state]
    _, sig_b = generate_eeg(baseline_amps, duration=duration, fs=fs, seed=seed)
    freqs_b, psd_b = compute_psd(sig_b, fs)
    bp_baseline = extract_band_powers(freqs_b, psd_b)

    timepoints_min = [0, 15, 30, 60, 120, 240]
    timepoint_labels = ["T+0", "T+15m", "T+30m", "T+1h", "T+2h", "T+4h"]

    band_changes = {band: [] for band in BANDS.keys()}
    for t_min in timepoints_min:
        drug_amps = apply_drug_effect(baseline_amps, drug_name, dose, time_minutes=t_min)
        _, sig_d = generate_eeg(drug_amps, duration=duration, fs=fs, seed=seed + int(t_min) + 1)
        freqs_d, psd_d = compute_psd(sig_d, fs)
        bp_drug = extract_band_powers(freqs_d, psd_d)
        for band in BANDS.keys():
            base_val = bp_baseline.get(band, 1e-10)
            drug_val = bp_drug.get(band, 0)
            pct = ((drug_val - base_val) / max(base_val, 1e-10)) * 100
            band_changes[band].append(pct)

    return timepoint_labels, band_changes


@st.cache_data(show_spinner=False)
def compute_dose_response_data(baseline_state, drug_name, duration, fs, seed):
    """Compute band power % changes across dose levels."""
    baseline_amps = PRESETS[baseline_state]
    _, sig_b = generate_eeg(baseline_amps, duration=duration, fs=fs, seed=seed)
    freqs_b, psd_b = compute_psd(sig_b, fs)
    bp_baseline = extract_band_powers(freqs_b, psd_b)

    dose_levels = ["Low", "Medium", "High"]
    band_changes = {band: [] for band in BANDS.keys()}
    for d in dose_levels:
        drug_amps = apply_drug_effect(baseline_amps, drug_name, d)
        _, sig_d = generate_eeg(drug_amps, duration=duration, fs=fs, seed=seed + hash(d) % 1000)
        freqs_d, psd_d = compute_psd(sig_d, fs)
        bp_drug = extract_band_powers(freqs_d, psd_d)
        for band in BANDS.keys():
            base_val = bp_baseline.get(band, 1e-10)
            drug_val = bp_drug.get(band, 0)
            pct = ((drug_val - base_val) / max(base_val, 1e-10)) * 100
            band_changes[band].append(pct)

    return dose_levels, band_changes


@st.cache_data(show_spinner=False)
def compute_gallery_data(baseline_state, duration, fs, seed):
    """Compute relative band powers for all drugs (for gallery view)."""
    baseline_amps = PRESETS[baseline_state]
    all_rel = {}
    for drug in DRUG_PROFILES.keys():
        if drug == "Vehicle":
            continue
        drug_amps = apply_drug_effect(baseline_amps, drug, "Medium")
        _, sig = generate_eeg(drug_amps, duration=duration, fs=fs, seed=seed + hash(drug) % 1000)
        freqs, psd = compute_psd(sig, fs)
        all_rel[drug] = extract_relative_band_powers(freqs, psd)
    return all_rel


with st.spinner("Generating EEG signals..."):
    (
        freqs, psd_baseline, psd_drug,
        bp_baseline, bp_drug,
        rel_baseline, rel_drug,
    ) = generate_signals(baseline_state, drug_name, dose, duration, fs, seed)


# ── Drug info header ──────────────────────────────────────────────────────────
drug_color = DRUG_COLORS.get(drug_name, "#888888")
dose_mult = DOSE_MULTIPLIERS[dose]

col_info1, col_info2, col_info3 = st.columns(3)
with col_info1:
    st.metric("Compound", drug_name)
with col_info2:
    st.metric("Dose", f"{dose} ({dose_mult:.1f}x)")
with col_info3:
    st.metric("Baseline", baseline_state)

# ── Drug mechanism description ────────────────────────────────────────────────
description = DRUG_DESCRIPTIONS.get(drug_name, "")
refs = DRUG_REFERENCES.get(drug_name, [])
ref_html = ""
if refs:
    ref_lines = []
    for author, year, journal, title, pmid in refs:
        ref_lines.append(
            f'<small>{author} ({year}). <i>{journal}</i>. "{title}". '
            f'<a href="https://pubmed.ncbi.nlm.nih.gov/{pmid}/" '
            f'target="_blank" style="color:#00D4FF;">PMID:{pmid}</a></small>'
        )
    ref_html = "<br><br><b>References:</b><br>" + "<br>".join(ref_lines)
st.markdown(
    f'<div class="info-box magenta">{description}{ref_html}</div>',
    unsafe_allow_html=True,
)

# ── Main area: tabbed layout ──────────────────────────────────────────────────
tab_overlay, tab_change, tab_fingerprint, tab_time, tab_dose, tab_gallery, tab_profiler = st.tabs([
    "Spectral Overlay",
    "Band Power Change",
    "Fingerprint",
    "Time Course",
    "Dose-Response",
    "Drug Gallery",
    "Compound Profiler",
])

# ── Tab 1: PSD Overlay ───────────────────────────────────────────────────────
with tab_overlay:
    fig_overlay = fig_psd_overlay(
        freqs, psd_baseline, psd_drug,
        drug_name=f"{drug_name} ({dose})",
    )
    st.plotly_chart(fig_overlay, use_container_width=True)

    st.markdown(
        '<div class="info-box">'
        "Dashed line = baseline PSD. Solid line = post-drug PSD. "
        "Shaded regions indicate standard rodent EEG frequency bands."
        "</div>",
        unsafe_allow_html=True,
    )

# ── Tab 2: Band Power % Change ───────────────────────────────────────────────
with tab_change:
    fig_change = fig_band_change_bars(
        bp_baseline, bp_drug,
        title=f"% Change from Baseline: {drug_name} ({dose})",
    )
    st.plotly_chart(fig_change, use_container_width=True)

    st.markdown("##### Numeric Summary")
    change_cols = st.columns(len(bp_baseline))
    for col, band in zip(change_cols, bp_baseline):
        base_val = bp_baseline[band]
        drug_val = bp_drug[band]
        pct = ((drug_val - base_val) / max(base_val, 1e-10)) * 100
        col.metric(band, f"{pct:+.1f}%")

# ── Tab 3: Radar Fingerprint ─────────────────────────────────────────────────
with tab_fingerprint:
    col_r1, col_r2 = st.columns(2)

    with col_r1:
        fig_fp = fig_radar(
            rel_drug,
            title=f"{drug_name} Fingerprint",
            fill_color=drug_color,
            line_color=drug_color,
            baseline_powers=rel_baseline,
        )
        st.plotly_chart(fig_fp, use_container_width=True)

    with col_r2:
        fig_base_fp = fig_radar(
            rel_baseline,
            title=f"Baseline ({baseline_state})",
            fill_color=ACCENT_BLUE,
            line_color=ACCENT_BLUE,
        )
        st.plotly_chart(fig_base_fp, use_container_width=True)

    st.markdown(
        '<div class="info-box">'
        "The radar chart normalizes relative band powers to highlight the "
        "spectral shape (fingerprint). The left panel overlays the drug "
        "profile (solid) on the baseline (dashed) for direct comparison."
        "</div>",
        unsafe_allow_html=True,
    )

# ── Tab 4: Time Course ───────────────────────────────────────────────────────
with tab_time:
    st.markdown(
        f'<div class="info-box">'
        "Time-course visualization shows how spectral changes evolve after drug "
        "administration. Each drug has a characteristic onset, peak, and washout "
        "profile based on its pharmacokinetic properties."
        "</div>",
        unsafe_allow_html=True,
    )

    tp = DRUG_TIME_PROFILES.get(drug_name, {})
    col_pk1, col_pk2, col_pk3 = st.columns(3)
    col_pk1.metric("Onset", f"{tp.get('onset', 0)} min")
    col_pk2.metric("Peak Effect", f"{tp.get('peak', 0)} min")
    col_pk3.metric("Duration", f"{tp.get('duration', 0)} min")

    timepoint_labels, band_changes_tc = compute_time_course_data(
        baseline_state, drug_name, dose, duration, fs, seed,
    )
    fig_tc = fig_time_course(
        timepoint_labels, band_changes_tc,
        title=f"Time Course: {drug_name} ({dose})",
    )
    st.plotly_chart(fig_tc, use_container_width=True)

# ── Tab 5: Dose-Response ─────────────────────────────────────────────────────
with tab_dose:
    st.markdown(
        f'<div class="info-box">'
        "Dose-response curves show how spectral changes scale with drug dose. "
        "In pharmacology, dose-response relationships are fundamental — "
        "a true drug effect should show dose-dependent changes."
        "</div>",
        unsafe_allow_html=True,
    )

    dose_levels, band_changes_dr = compute_dose_response_data(
        baseline_state, drug_name, duration, fs, seed,
    )
    fig_dr = fig_dose_response(
        dose_levels, band_changes_dr,
        title=f"Dose-Response: {drug_name}",
    )
    st.plotly_chart(fig_dr, use_container_width=True)

    # Numeric table
    st.markdown("##### Band Power Change by Dose (%)")
    import pandas as pd
    dr_data = {"Dose": dose_levels}
    for band in BANDS.keys():
        dr_data[band] = [f"{v:+.1f}%" for v in band_changes_dr[band]]
    st.dataframe(pd.DataFrame(dr_data), use_container_width=True, hide_index=True)

# ── Tab 6: Drug Fingerprint Gallery ──────────────────────────────────────────
with tab_gallery:
    st.markdown(
        f'<div class="info-box">'
        "Overview of all drug spectral fingerprints for quick visual comparison. "
        "Each radar chart shows the normalized relative band power profile. "
        "This gallery view is used in pharma to rapidly compare compound classes."
        "</div>",
        unsafe_allow_html=True,
    )

    all_rel_powers = compute_gallery_data(baseline_state, duration, fs, seed)
    fig_gal = fig_drug_gallery(all_rel_powers, cols=3)
    st.plotly_chart(fig_gal, use_container_width=True)

# ── Tab 7: Novel Compound Profiler ───────────────────────────────────────────
with tab_profiler:
    st.markdown(
        '<div class="info-box magenta">'
        "<b>Novel Compound Profiler</b> — Define a custom spectral change profile "
        "and find which reference drugs it most resembles. This approach mimics "
        "pharmacoEEG database systems used in industry "
        "to predict therapeutic class from EEG signatures."
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("##### Set Band Power Changes (%)")
    band_names = list(BANDS.keys())
    custom_cols = st.columns(len(band_names))
    custom_profile = {}
    defaults = {"Delta": 0, "Theta": 0, "Alpha": 0, "Beta": 0, "Gamma Low": 0, "Gamma High": 0}
    for col, band in zip(custom_cols, band_names):
        custom_profile[band] = col.slider(
            band, min_value=-80, max_value=150, value=defaults[band], step=5,
            key=f"profiler_{band}",
        )

    # Check if any sliders have been moved
    has_profile = any(v != 0 for v in custom_profile.values())

    if has_profile:
        similarities = compute_drug_similarity(custom_profile)
        fig_sim = fig_similarity_bar(
            similarities,
            title="Similarity to Reference Drugs",
        )
        st.plotly_chart(fig_sim, use_container_width=True)

        # Top match callout
        top_name, top_score = similarities[0]
        st.markdown(
            f'<div class="info-box" style="border-left-color:{ACCENT_GREEN};">'
            f"<b>Top match:</b> Your compound most closely resembles "
            f"<b>{top_name}</b> (similarity: {top_score*100:.0f}%).<br>"
            f"<small>{DRUG_DESCRIPTIONS.get(top_name, '')}</small>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="info-box warn">'
            "Adjust the band power sliders above to define your compound's spectral "
            "profile. The profiler will compute cosine similarity against all reference "
            "drug fingerprints."
            "</div>",
            unsafe_allow_html=True,
        )

st.markdown(FOOTER_HTML, unsafe_allow_html=True)
