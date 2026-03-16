"""Module 1 — Rodent EEG Signal Simulator.

Interactive synthetic EEG generator with real-time spectral analysis.
Designed for preclinical neuroscience education and exploration.
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from utils.style import inject_css, FOOTER_HTML
from utils.signal_gen import (
    BANDS, PRESETS, RECORDING_SETUPS, EMG_PROFILES,
    generate_eeg, generate_emg, generate_cycling_signal, add_artifact,
)
from utils.spectral import (
    compute_psd,
    compute_spectrogram,
    extract_band_powers,
    extract_relative_band_powers,
    spectral_edge_frequency,
    theta_delta_ratio,
)
from utils.plotting import (
    fig_time_series,
    fig_eeg_emg,
    fig_psd,
    fig_spectrogram,
    fig_band_power_bars,
)

# ── Page config & CSS ─────────────────────────────────────────────────────────
st.markdown(inject_css(), unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
BAND_KEYS = list(BANDS.keys())
PRESET_NAMES = list(PRESETS.keys())


# ── Cached signal generation ─────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _generate_signal(
    band_amps_tuple: tuple,
    duration: float,
    fs: int,
    noise_level: float,
    emg: float,
    ecg: float,
    powerline: float,
    movement: float,
    seed: int,
):
    """Generate EEG + artifacts. Accepts tuple of (name, amp) for hashability."""
    band_amplitudes = dict(band_amps_tuple)
    t, sig = generate_eeg(band_amplitudes, duration=duration, fs=fs,
                          noise_level=noise_level, seed=seed)
    sig = add_artifact(
        sig, fs,
        emg_level=emg,
        ecg_level=ecg,
        powerline_level=powerline,
        movement_level=movement,
        seed=seed + 1,
    )
    return t, sig


@st.cache_data(show_spinner=False)
def _generate_emg_signal(state_name: str, duration: float, fs: int, seed: int):
    """Generate EMG signal for the given state."""
    return generate_emg(state_name, duration=duration, fs=fs, seed=seed)


@st.cache_data(show_spinner=False)
def _generate_cycling(duration: float, fs: int, seed: int):
    """Generate vigilance-cycling EEG+EMG signal."""
    return generate_cycling_signal(duration=duration, fs=fs, seed=seed)


# ── Preset callback ──────────────────────────────────────────────────────────
def _apply_preset():
    """Callback: copy preset values into session_state band slider keys."""
    preset = st.session_state.get("preset_select", "Custom")
    values = PRESETS.get(preset, PRESETS["Custom"])
    for band_name in BAND_KEYS:
        st.session_state[f"band_{band_name}"] = values[band_name]


# ── Initialize session state defaults ────────────────────────────────────────
if "preset_select" not in st.session_state:
    st.session_state["preset_select"] = "Awake Exploring"
    for band_name in BAND_KEYS:
        st.session_state[f"band_{band_name}"] = PRESETS["Awake Exploring"][band_name]

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(
    '<h1 class="glow-header">Rodent EEG Signal Simulator</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    "Generate synthetic preclinical EEG signals with configurable band amplitudes, "
    "brain-state presets, and common artifacts. Explore the time-domain waveform, "
    "power spectral density, spectrogram, and relative band powers in real time."
)

# ── Recording Setup selector (main area, top) ────────────────────────────────
rec_col1, rec_col2 = st.columns([1, 2])
with rec_col1:
    recording_setup = st.selectbox(
        "Recording Setup",
        options=list(RECORDING_SETUPS.keys()),
        index=0,
        help="Select a recording configuration. Each setup modifies amplitude scale and noise characteristics.",
    )
with rec_col2:
    setup_info = RECORDING_SETUPS[recording_setup]
    st.markdown(
        f'<div class="info-box" style="margin-top:0.3rem;">'
        f'{setup_info["description"]}<br>'
        f'<small>Amplitude scale: {setup_info["amplitude_scale"]}x | '
        f'Noise floor: {setup_info["noise_floor"]}</small></div>',
        unsafe_allow_html=True,
    )

# ── Feature toggles ──────────────────────────────────────────────────────────
toggle_col1, toggle_col2 = st.columns(2)
with toggle_col1:
    show_emg = st.checkbox("Show EMG channel", value=True,
                           help="Display synthetic EMG trace below EEG. Essential for vigilance state scoring.")
with toggle_col2:
    cycling_mode = st.checkbox("Vigilance State Cycling", value=False,
                               help="Auto-cycle through Wake (4s) → NREM (6s) → REM (2s) with smooth transitions.")

# ── Sidebar controls ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<h1 style="font-size:1.4rem;">Signal Controls</h1>', unsafe_allow_html=True)

    # -- Brain state preset --------------------------------------------------
    st.selectbox(
        "Brain State Preset",
        PRESET_NAMES,
        key="preset_select",
        on_change=_apply_preset,
        help="Select a preset to auto-fill band amplitudes for a typical rodent brain state.",
    )

    # -- Band amplitude sliders ----------------------------------------------
    st.markdown("#### Band Amplitudes")
    band_descriptions = {
        "Delta":      "0.5 -- 4 Hz | Slow-wave / NREM sleep",
        "Theta":      "4 -- 8 Hz | Hippocampal theta (~7 Hz), exploration",
        "Alpha":      "8 -- 13 Hz | Sensorimotor mu rhythm",
        "Beta":       "13 -- 30 Hz | Active processing, movement",
        "Gamma Low":  "30 -- 60 Hz | Local cortical computation",
        "Gamma High": "60 -- 120 Hz | High-frequency oscillations",
    }

    band_amplitudes = {}
    for band_name in BAND_KEYS:
        band_amplitudes[band_name] = st.slider(
            f"{band_name}",
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            key=f"band_{band_name}",
            help=band_descriptions.get(band_name, ""),
        )

    st.markdown("---")

    # -- Artifact injection --------------------------------------------------
    st.markdown("#### Artifact Injection")
    emg_level = st.slider(
        "EMG Burst", 0.0, 1.0, 0.0, 0.05,
        help="High-frequency muscle artifact (30-250 Hz bursts).",
    )
    ecg_level = st.slider(
        "ECG Bleed-through", 0.0, 1.0, 0.0, 0.05,
        help="Cardiac QRS-complex bleed at ~5.5 Hz (rodent heart rate ~330 bpm).",
    )
    powerline_level = st.slider(
        "50/60 Hz Powerline", 0.0, 1.0, 0.0, 0.05,
        help="Mains electrical interference at 50 Hz + 100 Hz harmonic.",
    )
    movement_level = st.slider(
        "Movement Artifact", 0.0, 1.0, 0.0, 0.05,
        help="Slow, large-amplitude deflections from cable or animal movement.",
    )

    st.markdown("---")

    # -- Acquisition settings ------------------------------------------------
    st.markdown("#### Acquisition")
    fs = st.selectbox("Sampling Rate (Hz)", [256, 512, 1024], index=1,
                      help="Nyquist theorem: to capture gamma up to 120 Hz, you need ≥240 Hz sampling rate.")
    duration = st.selectbox("Duration (s)", [2, 5, 10], index=1)
    seed = st.number_input("Random Seed", min_value=0, max_value=9999, value=42, step=1)

    nyquist = fs / 2
    st.markdown(
        f'<div class="info-box">'
        f"<b>Nyquist frequency:</b> {nyquist:.0f} Hz<br>"
        f"<small>The highest frequency that can be faithfully represented at {fs} Hz "
        f"sampling rate is {nyquist:.0f} Hz (fs/2). Frequencies above this will alias "
        f"into lower bands -- a critical consideration when choosing your sampling rate "
        f"relative to the bands of interest.</small>"
        f"</div>",
        unsafe_allow_html=True,
    )

# ── Signal generation ─────────────────────────────────────────────────────────
amp_scale = setup_info["amplitude_scale"]
noise_floor = setup_info["noise_floor"]

if cycling_mode:
    # Vigilance state cycling mode
    t, eeg_signal, emg_signal, state_labels = _generate_cycling(
        float(max(duration, 12)), int(fs), int(seed),
    )
    # Apply recording setup scaling
    eeg_signal = eeg_signal * amp_scale
    emg_signal = emg_signal * amp_scale
    signal = eeg_signal  # for spectral analysis
else:
    # Normal mode with band amplitude sliders
    scaled_amps = {k: v * amp_scale for k, v in band_amplitudes.items()}
    band_amps_tuple = tuple(sorted(scaled_amps.items()))
    t, signal = _generate_signal(
        band_amps_tuple, float(duration), int(fs),
        noise_floor,
        emg_level, ecg_level, powerline_level, movement_level,
        int(seed),
    )
    eeg_signal = signal
    preset_name = st.session_state.get("preset_select", "Custom")
    emg_signal = _generate_emg_signal(preset_name, float(duration), int(fs), int(seed) + 2)
    emg_signal = emg_signal * amp_scale
    state_labels = None

# ── Spectral analysis ────────────────────────────────────────────────────────
freqs_psd, psd = compute_psd(signal, fs)
freqs_sg, times_sg, sxx = compute_spectrogram(signal, fs, window_sec=min(1.0, duration / 2))
abs_powers = extract_band_powers(freqs_psd, psd)
rel_powers = extract_relative_band_powers(freqs_psd, psd)
sef95 = spectral_edge_frequency(freqs_psd, psd, percent=95.0)
td_ratio = theta_delta_ratio(abs_powers)

# ── Summary metrics row ──────────────────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
m1.metric("Sampling Rate", f"{fs} Hz")
m2.metric("Duration", f"{duration} s")
m3.metric("SEF-95", f"{sef95:.1f} Hz")
m4.metric("Theta/Delta", f"{td_ratio:.2f}")

# ── Visualization tabs ───────────────────────────────────────────────────────
tab_wave, tab_psd, tab_spectro, tab_bands = st.tabs([
    "Waveform", "Power Spectral Density", "Spectrogram", "Band Powers",
])

with tab_wave:
    if show_emg:
        fig_ts = fig_eeg_emg(
            t, eeg_signal, emg_signal,
            title=f"Synthetic Rodent EEG + EMG ({recording_setup})",
            state_labels=state_labels,
        )
    else:
        fig_ts = fig_time_series(t, eeg_signal,
                                 title=f"Synthetic Rodent EEG ({recording_setup})")
    st.plotly_chart(fig_ts, use_container_width=True)

    if cycling_mode:
        st.markdown(
            '<div class="info-box">'
            "Vigilance state cycling: Wake (4s) → NREM (6s) → REM (2s). "
            "Notice the spectral transitions: high theta during wake exploration, "
            "high-amplitude delta during NREM, theta-dominant with EMG atonia during REM."
            "</div>",
            unsafe_allow_html=True,
        )
    elif show_emg:
        with st.expander("About this view"):
            st.markdown(
                "**EEG** (top): The raw voltage trace of the synthetic cortical signal. "
                "**EMG** (bottom): Electromyographic activity reflecting muscle tone. "
                "In rodent sleep research, the EEG+EMG combination is essential for "
                "vigilance state scoring -- EMG atonia is the defining feature of REM sleep."
            )
    else:
        with st.expander("About this view"):
            st.markdown(
                "The **time-domain waveform** shows the raw voltage trace of the synthetic "
                "EEG signal. Each oscillatory component (delta through high-gamma) is summed "
                "together with 1/f pink noise to mimic real cortical recordings."
            )

with tab_psd:
    max_freq_psd = min(float(fs) / 2, 130.0)
    fig_p = fig_psd(
        freqs_psd, psd,
        title="Power Spectral Density (Welch)",
        max_freq=max_freq_psd,
        show_bands=True,
        log_scale=True,
    )
    st.plotly_chart(fig_p, use_container_width=True)
    with st.expander("About this view"):
        st.markdown(
            "The **PSD** decomposes the signal into its frequency components using "
            "Welch's method (overlapping Hann-windowed segments). The y-axis is "
            "log-scaled (µV²/Hz). Shaded regions correspond to the six standard "
            "rodent EEG frequency bands."
        )

with tab_spectro:
    max_freq_sg = min(float(fs) / 2, 130.0)
    fig_sg = fig_spectrogram(
        freqs_sg, times_sg, sxx,
        title="Time-Frequency Spectrogram",
        max_freq=max_freq_sg,
    )
    st.plotly_chart(fig_sg, use_container_width=True)
    with st.expander("About this view"):
        st.markdown(
            "The **spectrogram** (time x frequency heatmap) shows how spectral power "
            "evolves over time. Color intensity indicates power in dB. This view is "
            "essential for detecting transient events such as EMG bursts or movement "
            "artifacts that are localized in time."
        )

with tab_bands:
    col_abs, col_rel = st.columns(2)
    with col_abs:
        fig_abs = fig_band_power_bars(abs_powers, title="Absolute Band Power (µV²)")
        st.plotly_chart(fig_abs, use_container_width=True)
    with col_rel:
        fig_rel = fig_band_power_bars(
            rel_powers, title="Relative Band Power (%)", as_percentage=True,
        )
        st.plotly_chart(fig_rel, use_container_width=True)
    with st.expander("About this view"):
        st.markdown(
            "**Absolute power** (left) shows the integrated spectral energy within each "
            "band in µV². **Relative power** (right) normalizes these values to "
            "100%, revealing the proportional contribution of each band. Relative power "
            "is often preferred in preclinical studies because it is less sensitive to "
            "electrode impedance variation and inter-subject amplitude differences."
        )

# ── Artifact Gallery ─────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("Artifact Gallery — Visual Examples"):
    st.markdown(
        "Common EEG artifacts and their spectral signatures. "
        "Use the artifact sliders in the sidebar to inject these into the live signal."
    )

    @st.cache_data(show_spinner=False)
    def _generate_artifact_gallery(fs_val, seed_val):
        """Generate clean + artifact-contaminated signals for the gallery."""
        from utils.signal_gen import generate_eeg, add_artifact, PRESETS
        amps = PRESETS["Quiet Wake"]
        dur = 3.0
        _, clean = generate_eeg(amps, duration=dur, fs=fs_val, seed=seed_val)
        emg_art = add_artifact(clean.copy(), fs_val, emg_level=0.6, seed=seed_val)
        ecg_art = add_artifact(clean.copy(), fs_val, ecg_level=0.6, seed=seed_val)
        pwr_art = add_artifact(clean.copy(), fs_val, powerline_level=0.4, seed=seed_val)
        mov_art = add_artifact(clean.copy(), fs_val, movement_level=0.8, seed=seed_val)
        t_art = np.arange(len(clean)) / fs_val
        return t_art, clean, emg_art, ecg_art, pwr_art, mov_art

    t_art, clean_sig, emg_art, ecg_art, pwr_art, mov_art = _generate_artifact_gallery(int(fs), int(seed))

    artifact_examples = [
        ("Clean EEG (Quiet Wake)", clean_sig, "#00D4FF",
         "Baseline cortical signal with no artifact contamination."),
        ("+ EMG Burst Artifact", emg_art, "#FF6B6B",
         "High-frequency muscle artifact (30–250 Hz). Appears as broadband noise bursts."),
        ("+ ECG Bleed-through", ecg_art, "#00FF88",
         "Cardiac QRS complexes bleeding into EEG. Rhythmic ~5.5 Hz spikes (rodent heart rate)."),
        ("+ 50 Hz Powerline", pwr_art, "#FF8C00",
         "Mains electrical interference. Sharp peak at 50 Hz + 100 Hz harmonic."),
        ("+ Movement Artifact", mov_art, "#FF00E5",
         "Large slow deflections from cable movement or animal grooming."),
    ]

    from plotly.subplots import make_subplots as _ms
    fig_art = _ms(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                  subplot_titles=[e[0] for e in artifact_examples])
    for i, (label, sig_art, color, desc) in enumerate(artifact_examples, 1):
        fig_art.add_trace(go.Scatter(
            x=t_art, y=sig_art, mode="lines",
            line=dict(color=color, width=1), showlegend=False,
        ), row=i, col=1)
    fig_art.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        template="plotly_dark", font=dict(color="#E8E8E8", family="monospace"),
        height=600, margin=dict(l=50, r=20, t=30, b=30),
    )
    from utils.style import GRID_COLOR as _GC
    for i in range(1, 6):
        fig_art.update_xaxes(gridcolor=_GC, zerolinecolor=_GC, row=i, col=1)
        fig_art.update_yaxes(gridcolor=_GC, zerolinecolor=_GC, row=i, col=1)
    for ann in fig_art.layout.annotations:
        ann.font.size = 10
        ann.font.color = "#A0A0B0"
    st.plotly_chart(fig_art, use_container_width=True)

    for label, _, color, desc in artifact_examples:
        st.markdown(f'<span style="color:{color};">&#9632;</span> **{label}:** {desc}',
                    unsafe_allow_html=True)

# ── Educational footer ───────────────────────────────────────────────────────
st.markdown("---")
with st.expander("Learning notes: Rodent EEG frequency bands"):
    st.markdown(
        """
**Delta (0.5--4 Hz)** -- Dominant during NREM slow-wave sleep. High delta power
indicates deep, restorative sleep or pathological states (e.g., post-injury).

**Theta (4--8 Hz)** -- The hallmark hippocampal oscillation in rodents, prominent
during active exploration, REM sleep, and memory encoding. Peak frequency is
typically ~7 Hz. Theta/delta ratio is a key metric for sleep staging.

**Alpha/Mu (8--13 Hz)** -- Less prominent in rodents than in primates. In rodents
this range overlaps with the sensorimotor mu rhythm observed during quiet
wakefulness.

**Beta (13--30 Hz)** -- Associated with active cortical processing and motor
planning. Benzodiazepines characteristically increase beta power across species.

**Gamma Low (30--60 Hz)** -- Reflects local cortical circuit computation,
attention, and sensory binding. Sensitive to GABAergic and glutamatergic
modulation.

**Gamma High (60--120 Hz)** -- High-frequency oscillations linked to fast
cortical processing. NMDA receptor antagonists (e.g., ketamine)
characteristically boost this band.
        """
    )

st.markdown(FOOTER_HTML, unsafe_allow_html=True)
