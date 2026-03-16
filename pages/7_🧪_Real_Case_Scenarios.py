"""Module 8 — Real Case Scenarios: The Bonn EEG Dataset.

Explore real EEG recordings from the University of Bonn epilepsy dataset.
Includes data exploration, spectral analysis, and seizure detection concepts.
"""

import streamlit as st
import pandas as pd
import numpy as np
from scipy.signal import welch
import plotly.graph_objects as go

from utils.style import (
    inject_css, PLOTLY_LAYOUT, ACCENT_BLUE, ACCENT_GREEN,
    ACCENT_MAGENTA, ACCENT_ORANGE, TEXT_SECONDARY, TEXT_PRIMARY,
    BG_CARD, BG_SECONDARY, GRID_COLOR, BAND_COLORS, FOOTER_HTML,
)

# ── Page config & CSS ─────────────────────────────────────────────────────────
st.markdown(inject_css(), unsafe_allow_html=True)

st.markdown(
    '<h1 class="glow-header">🧪 Real Case Scenarios</h1>',
    unsafe_allow_html=True,
)
st.caption(
    "Explore the University of Bonn EEG dataset — a benchmark for seizure detection "
    "research. Analyse real EEG recordings from healthy volunteers and epilepsy patients."
)

# ── Dataset description ───────────────────────────────────────────────────────
BONN_SETS = {
    "Set A — Healthy (eyes open)": {
        "file": "data/bonn/setA.csv",
        "desc": "Healthy volunteers, relaxed awake state, eyes open, surface electrodes.",
        "color": ACCENT_BLUE,
        "label": "A",
    },
    "Set B — Healthy (eyes closed)": {
        "file": "data/bonn/setB.csv",
        "desc": "Healthy volunteers, relaxed awake state, eyes closed, surface electrodes.",
        "color": ACCENT_GREEN,
        "label": "B",
    },
    "Set C — Epilepsy (seizure-free, opposite hemisphere)": {
        "file": "data/bonn/setC.csv",
        "desc": "Epileptic patients, seizure-free interval, hippocampal formation of the opposite hemisphere.",
        "color": ACCENT_ORANGE,
        "label": "C",
    },
    "Set D — Epilepsy (seizure-free, epileptogenic zone)": {
        "file": "data/bonn/setD.csv",
        "desc": "Epileptic patients, seizure-free interval, within the epileptogenic zone.",
        "color": ACCENT_MAGENTA,
        "label": "D",
    },
    "Set E — Epilepsy (seizure activity)": {
        "file": "data/bonn/setE.csv",
        "desc": "Epileptic patients during active seizure — segments selected from all recording sites exhibiting ictal activity.",
        "color": "#FF4444",
        "label": "E",
    },
}

# Technical constants from the Bonn dataset
SF = 173.61         # Sampling frequency in Hz
N_DATAPOINTS = 4097  # Per segment
DURATION = N_DATAPOINTS / SF  # ≈ 23.6 seconds
TIMESTAMPS = np.arange(0, DURATION, 1 / SF)[:N_DATAPOINTS]

FREQ_BANDS = {
    "Delta (0.5-4 Hz)": (0.5, 4),
    "Theta (4-8 Hz)": (4, 8),
    "Alpha (8-12 Hz)": (8, 12),
    "Beta (12-30 Hz)": (12, 30),
    "Gamma (30-80 Hz)": (30, 80),
}

BAND_COLORS_BONN = {
    "Delta (0.5-4 Hz)": "#FF6B6B",
    "Theta (4-8 Hz)": "#4ECDC4",
    "Alpha (8-12 Hz)": "#45B7D1",
    "Beta (12-30 Hz)": "#96CEB4",
    "Gamma (30-80 Hz)": "#FFEAA7",
}


# ── Cached data loading ───────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_bonn_set(filepath: str) -> pd.DataFrame:
    return pd.read_csv(filepath)


# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab_overview, tab_explore, tab_spectral, tab_compare = st.tabs([
    "Dataset Overview", "Signal Explorer", "Spectral Analysis", "Set Comparison",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Dataset Overview
# ══════════════════════════════════════════════════════════════════════════════
with tab_overview:
    st.markdown(
        '<div class="info-box magenta">'
        "The <b>Bonn dataset</b> was introduced in 2001 by Andrzejak et al. from the "
        "University of Bonn, Germany. It has become a standard benchmark in EEG analysis "
        "and seizure detection, allowing researchers to compare methods on common ground."
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("### Dataset Structure")
    st.markdown(
        "5 sets (A–E) of EEG recordings, each containing **100 single-channel segments** "
        f"of **{DURATION:.1f} seconds** ({N_DATAPOINTS} data points at {SF} Hz)."
    )

    # Set descriptions as cards
    cols = st.columns(5)
    for i, (set_name, info) in enumerate(BONN_SETS.items()):
        with cols[i]:
            st.markdown(
                f'<div class="neuro-card" style="border-left:3px solid {info["color"]};">'
                f'<h3 style="color:{info["color"]};">Set {info["label"]}</h3>'
                f'<p style="color:{TEXT_SECONDARY}; font-size:0.82rem;">{info["desc"]}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("### Technical Specifications")
    specs = pd.DataFrame([
        {"Parameter": "Sampling frequency", "Value": f"{SF} Hz"},
        {"Parameter": "Segment length", "Value": f"{DURATION:.1f} seconds ({N_DATAPOINTS} samples)"},
        {"Parameter": "Segments per set", "Value": "100"},
        {"Parameter": "Total segments", "Value": "500"},
        {"Parameter": "Channels", "Value": "1 (single-channel)"},
        {"Parameter": "Band-pass filter", "Value": "0.53–40 Hz (12 dB/oct)"},
        {"Parameter": "Electrode system", "Value": "International 10-20 (surface) / depth electrodes"},
    ])
    st.dataframe(specs, use_container_width=True, hide_index=True)

    st.markdown(
        '<div class="info-box">'
        '<b>Reference:</b> <small>Andrzejak RG, Lehnertz K, Mormann F, Rieke C, David P, Elger CE (2001). '
        '"Indications of nonlinear deterministic and finite-dimensional structures in time series of brain '
        'electrical activity: dependence on recording region and brain state." '
        '<i>Phys Rev E</i>. 64(6):061907. '
        '<a href="https://pubmed.ncbi.nlm.nih.gov/11736210/" target="_blank" style="color:#00D4FF;">'
        'PMID:11736210</a></small>'
        "</div>",
        unsafe_allow_html=True,
    )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Signal Explorer
# ══════════════════════════════════════════════════════════════════════════════
with tab_explore:
    col_sel1, col_sel2 = st.columns(2)
    with col_sel1:
        selected_set = st.selectbox("Select EEG set", list(BONN_SETS.keys()), key="explore_set")
    info = BONN_SETS[selected_set]
    df = load_bonn_set(info["file"])
    columns = df.columns.tolist()

    with col_sel2:
        selected_col = st.selectbox("Select segment", columns, key="explore_col")

    signal = df[selected_col].values

    # Time series
    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(
        x=TIMESTAMPS[:len(signal)], y=signal, mode="lines",
        line=dict(color=info["color"], width=1),
        name=selected_col,
    ))
    fig_ts.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=f"Raw EEG — {selected_set} : {selected_col}", font=dict(size=14)),
        xaxis_title="Time (s)",
        yaxis_title="Amplitude (µV)",
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        height=300,
        showlegend=False,
    )
    st.plotly_chart(fig_ts, use_container_width=True)

    # Statistics
    st.markdown("##### Segment Statistics")
    stat_cols = st.columns(5)
    stat_cols[0].metric("Mean", f"{signal.mean():.2f}")
    stat_cols[1].metric("Std Dev", f"{signal.std():.2f}")
    stat_cols[2].metric("Min", f"{signal.min():.2f}")
    stat_cols[3].metric("Max", f"{signal.max():.2f}")
    stat_cols[4].metric("Duration", f"{DURATION:.1f} s")

    # Spectrogram
    from scipy.signal import spectrogram as sp_spectrogram
    f_sg, t_sg, sxx_sg = sp_spectrogram(
        signal, fs=SF, window="hann", nperseg=128, noverlap=96,
    )
    mask_sg = f_sg <= 80
    fig_sg = go.Figure(go.Heatmap(
        x=t_sg, y=f_sg[mask_sg],
        z=10 * np.log10(sxx_sg[mask_sg, :] + 1e-20),
        colorscale="Viridis",
        colorbar=dict(title=dict(text="dB", font=dict(size=11))),
    ))
    fig_sg.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=f"Spectrogram — {selected_set} : {selected_col}", font=dict(size=14)),
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
        height=280,
    )
    st.plotly_chart(fig_sg, use_container_width=True)

    # Data table
    with st.expander("Raw data table"):
        st.dataframe(df.describe(), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Spectral Analysis
# ══════════════════════════════════════════════════════════════════════════════
with tab_spectral:
    col_sp1, col_sp2 = st.columns(2)
    with col_sp1:
        sp_set = st.selectbox("Select EEG set", list(BONN_SETS.keys()), key="spectral_set")
    sp_info = BONN_SETS[sp_set]
    sp_df = load_bonn_set(sp_info["file"])
    sp_columns = sp_df.columns.tolist()
    with col_sp2:
        sp_col = st.selectbox("Select segment", sp_columns, key="spectral_col")

    sp_signal = sp_df[sp_col].values

    # PSD
    freqs, psd = welch(sp_signal, fs=SF, nperseg=256, noverlap=128)

    fig_psd = go.Figure()
    fig_psd.add_trace(go.Scatter(
        x=freqs, y=psd, mode="lines",
        line=dict(color=ACCENT_GREEN, width=1.5),
        name="PSD",
    ))
    fig_psd.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=f"Power Spectral Density — {sp_set} : {sp_col}", font=dict(size=14)),
        xaxis_title="Frequency (Hz)",
        yaxis_title="Power Spectral Density (µV²/Hz)",
        xaxis=dict(range=[0, 80], gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(type="log", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        height=320,
        showlegend=False,
    )
    st.plotly_chart(fig_psd, use_container_width=True)

    # Band powers
    st.markdown("##### Frequency Band Powers")
    powers = {}
    for band_name, (fmin, fmax) in FREQ_BANDS.items():
        idx = np.where((freqs >= fmin) & (freqs <= fmax))[0]
        if len(idx) > 0:
            _trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
            powers[band_name] = float(_trapz(psd[idx], freqs[idx]))
        else:
            powers[band_name] = 0.0

    names = list(powers.keys())
    values = list(powers.values())
    colors = [BAND_COLORS_BONN.get(n, "#888888") for n in names]

    fig_bands = go.Figure(go.Bar(
        x=names, y=values,
        marker_color=colors,
        text=[f"{v:.2f}" for v in values],
        textposition="outside",
        textfont=dict(size=10),
    ))
    fig_bands.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Frequency Band Powers", font=dict(size=14)),
        yaxis_title="Power (µV²)",
        height=300,
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
    )
    st.plotly_chart(fig_bands, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Cross-Set Comparison
# ══════════════════════════════════════════════════════════════════════════════
with tab_compare:
    st.markdown(
        '<div class="info-box">'
        "Compare average spectral characteristics across all five Bonn sets. "
        "Key difference: <b>Set E (seizure)</b> shows dramatically elevated power "
        "across most bands, especially delta and theta, reflecting the hypersynchronous "
        "activity during epileptic seizures."
        "</div>",
        unsafe_allow_html=True,
    )

    @st.cache_data(show_spinner="Computing cross-set comparison...")
    def compute_set_averages():
        """Compute average band powers for the first 20 segments of each set."""
        results = {}
        n_segments = 20  # subsample for speed
        for set_name, info in BONN_SETS.items():
            df = load_bonn_set(info["file"])
            cols = df.columns[:n_segments]
            band_totals = {b: 0.0 for b in FREQ_BANDS}
            for col in cols:
                freqs, psd = welch(df[col].values, fs=SF, nperseg=256, noverlap=128)
                for band_name, (fmin, fmax) in FREQ_BANDS.items():
                    idx = np.where((freqs >= fmin) & (freqs <= fmax))[0]
                    if len(idx) > 0:
                        _trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
                        band_totals[band_name] += float(_trapz(psd[idx], freqs[idx]))
            avg_powers = {b: v / n_segments for b, v in band_totals.items()}
            results[info["label"]] = avg_powers
        return results

    set_avgs = compute_set_averages()

    # Grouped bar chart
    fig_comp = go.Figure()
    band_names = list(FREQ_BANDS.keys())
    set_labels = list(set_avgs.keys())
    set_colors = [BONN_SETS[k]["color"] for k in BONN_SETS]

    for i, (label, powers) in enumerate(set_avgs.items()):
        fig_comp.add_trace(go.Bar(
            name=f"Set {label}",
            x=band_names,
            y=[powers[b] for b in band_names],
            marker_color=set_colors[i],
        ))

    fig_comp.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Average Band Powers by Set (n=20 segments each)", font=dict(size=14)),
        barmode="group",
        yaxis_title="Power (µV²)",
        height=400,
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(type="log", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        legend=dict(x=0.01, y=0.99),
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    # PSD overlay of set averages
    st.markdown("##### Average PSD Overlay")

    @st.cache_data(show_spinner="Computing average PSDs...")
    def compute_avg_psds():
        """Compute average PSD for each set."""
        results = {}
        n_segments = 20
        for set_name, info in BONN_SETS.items():
            df = load_bonn_set(info["file"])
            cols = df.columns[:n_segments]
            psd_sum = None
            for col in cols:
                freqs, psd = welch(df[col].values, fs=SF, nperseg=256, noverlap=128)
                if psd_sum is None:
                    psd_sum = psd.copy()
                else:
                    psd_sum += psd
            results[info["label"]] = {
                "freqs": freqs,
                "psd": psd_sum / n_segments,
                "color": info["color"],
            }
        return results

    avg_psds = compute_avg_psds()

    fig_psd_comp = go.Figure()
    for label, data in avg_psds.items():
        fig_psd_comp.add_trace(go.Scatter(
            x=data["freqs"], y=data["psd"], mode="lines",
            line=dict(color=data["color"], width=2),
            name=f"Set {label}",
        ))
    fig_psd_comp.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Average PSD by Set", font=dict(size=14)),
        xaxis_title="Frequency (Hz)",
        yaxis_title="Power (µV²/Hz)",
        xaxis=dict(range=[0, 80], gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(type="log", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        height=380,
        legend=dict(x=0.75, y=0.95),
    )
    st.plotly_chart(fig_psd_comp, use_container_width=True)

    st.markdown(
        '<div class="info-box warn">'
        "<b>Clinical significance:</b> Set E (seizure) shows broadband power increases — "
        "this is the hallmark of epileptic ictal activity, where cortical neurons fire "
        "hypersynchronously. The delta/theta dominance reflects the large slow waves "
        "characteristic of generalized seizures. Sets C and D (interictal) may show "
        "subtle differences from healthy sets A and B, reflecting underlying epileptiform "
        "abnormalities even between seizures."
        "</div>",
        unsafe_allow_html=True,
    )

st.markdown(FOOTER_HTML, unsafe_allow_html=True)
