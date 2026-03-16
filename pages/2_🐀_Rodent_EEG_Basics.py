"""Module 2 — Rodent EEG Basics (Educational).

Interactive educational page covering rodent EEG fundamentals:
electrode montages, recording techniques, vigilance states,
and human-vs-rodent comparisons.
"""

import streamlit as st
import plotly.graph_objects as go
import numpy as np

from utils.style import (
    inject_css,
    PLOTLY_LAYOUT,
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_MAGENTA,
    ACCENT_ORANGE,
    ACCENT_RED,
    BG_CARD,
    BG_SECONDARY,
    GRID_COLOR,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    FOOTER_HTML,
)

# ── CSS + Header ──────────────────────────────────────────────────────────────
st.markdown(inject_css(), unsafe_allow_html=True)
st.markdown(
    '<h1 class="glow-header">🐀 Rodent EEG Basics</h1>', unsafe_allow_html=True
)
st.markdown(
    f'<p style="color:{TEXT_SECONDARY}; font-family:monospace;">'
    "Module 2 — Foundations of rodent electroencephalography for "
    "preclinical neuroscience research.</p>",
    unsafe_allow_html=True,
)

# ═══════════════════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════════════════
tab_why, tab_montage, tab_topics, tab_compare, tab_species = st.tabs(
    ["Why PharmacoEEG?", "Electrode Montage", "Key Topics", "Human vs Rodent", "Species Comparison"]
)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 0 — Why PharmacoEEG Matters for Drug Discovery
# ═══════════════════════════════════════════════════════════════════════════════
with tab_why:
    st.markdown(
        '<div class="info-box magenta">'
        "<b>Why should a pharma company care about rodent EEG?</b><br>"
        "EEG is one of the few truly <b>translational biomarkers</b> — the same measurement "
        "can be made in rodents and humans, enabling direct comparison of drug effects "
        "across species. This makes it invaluable for early drug discovery."
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("### PharmacoEEG in Drug Discovery")
    st.markdown("""
**Spectral fingerprinting** — Every drug class produces a characteristic pattern of spectral
changes. Benzodiazepines increase beta. NMDA antagonists boost gamma. Antipsychotics increase
delta/theta. These "fingerprints" are consistent across species and can predict therapeutic class.

**IPEG guidelines** — The International Pharmaco-EEG Group (IPEG) publishes consensus guidelines
for both clinical and preclinical pharmaco-EEG methodology, standardizing how spectral biomarkers
are measured and reported.

**ML-based classification** — Platforms like PsychoGenics' NeuroCube train ML classifiers on
databases of hundreds of reference drug EEG recordings. A novel compound's spectral profile is
compared against this database to predict its therapeutic application — before any behavioral
testing or clinical trials.
    """)

    st.markdown("### Study Design Flowchart")
    st.graphviz_chart("""
    digraph {
        rankdir=LR
        node [shape=box, style="rounded,filled", fillcolor="#1E2235", fontcolor="#E8E8E8",
              color="#2A2D3E", fontname="monospace", fontsize=10]
        edge [color="#00D4FF", fontcolor="#A0A0B0", fontsize=9]

        A [label="Habituation\\n(3-5 days)"]
        B [label="Baseline\\nRecording (24h)"]
        C [label="Drug\\nAdministration"]
        D [label="Post-dose EEG\\n(4-24h)"]
        E [label="Spectral\\nAnalysis"]
        F [label="Band Power\\nExtraction"]
        G [label="Statistics\\nvs Vehicle"]
        H [label="Spectral\\nFingerprint"]

        A -> B -> C -> D -> E -> F -> G -> H
    }
    """)

    with st.expander("Step-by-step explanation"):
        st.markdown("""
1. **Habituation (3-5 days):** Animals acclimate to recording environment to minimize stress artifacts.
2. **Baseline recording (24h):** Capture normal sleep-wake architecture and spectral profile.
3. **Drug administration:** Acute (single dose) or chronic (repeated). Vehicle group runs in parallel.
4. **Post-dose EEG (4-24h):** Continuous recording captures onset, peak, and washout of drug effects.
5. **Spectral analysis:** Welch PSD or multitaper method applied to non-overlapping epochs.
6. **Band power extraction:** Absolute and relative power in standard frequency bands.
7. **Statistics vs vehicle:** ANOVA with Dunnett's post-hoc; baseline-normalized changes.
8. **Spectral fingerprint:** Radar chart of band power changes → classify by similarity to reference drugs.
        """)

    st.markdown(
        '<div class="info-box">'
        "<b>3Rs in EEG Research:</b> Telemetry enables longitudinal within-subject designs "
        "(Reduction). Automated ML sleep scoring eliminates inter-rater variability (Refinement). "
        "In silico simulation supports planning before animal use (Replacement)."
        "</div>",
        unsafe_allow_html=True,
    )

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Interactive Electrode Montage
# ═══════════════════════════════════════════════════════════════════════════════
with tab_montage:
    st.markdown(
        '<div class="neuro-card"><h3>Top-Down Rodent Skull — Electrode Montage</h3>'
        "<p>Hover over each electrode for details. Positions follow standard "
        "stereotaxic coordinates (Paxinos & Franklin atlas).</p></div>",
        unsafe_allow_html=True,
    )

    # --- skull outline (ellipse) ---
    theta_outline = np.linspace(0, 2 * np.pi, 200)
    skull_x = 4.0 * np.cos(theta_outline)
    skull_y = 5.0 * np.sin(theta_outline) + 0.5  # shifted slightly anterior

    # --- midline suture ---
    midline_y = np.linspace(-4.5, 5.5, 50)
    midline_x = np.zeros_like(midline_y)

    # --- coronal suture (bregma line) ---
    coronal_x = np.linspace(-3.8, 3.8, 50)
    coronal_y = np.zeros_like(coronal_x)

    # --- lambdoid suture ---
    lamb_x = np.linspace(-3.0, 3.0, 50)
    lamb_y = -3.5 + 0.5 * np.cos(np.linspace(-np.pi / 2, np.pi / 2, 50))

    # --- nose outline ---
    nose_t = np.linspace(-0.4, 0.4, 30)
    nose_x = 1.2 * np.sin(nose_t * np.pi / 0.8)
    nose_y = 5.5 + 1.8 * np.cos(nose_t * np.pi / 0.8) - 1.0

    # Electrode positions: (x, y, name, color, description)
    electrodes = [
        (
            -1.5, 2.0, "FL", ACCENT_BLUE,
            "Frontal Left (AP +2.0, ML -1.5)<br>Cortical EEG — frontal association cortex"
        ),
        (
            1.5, 2.0, "FR", ACCENT_BLUE,
            "Frontal Right (AP +2.0, ML +1.5)<br>Cortical EEG — frontal association cortex"
        ),
        (
            -2.0, -1.5, "PL", ACCENT_GREEN,
            "Parietal Left (AP -2.0, ML -2.0)<br>Cortical EEG — somatosensory / visual cortex"
        ),
        (
            2.0, -1.5, "PR", ACCENT_GREEN,
            "Parietal Right (AP -2.0, ML +2.0)<br>Cortical EEG — somatosensory / visual cortex"
        ),
        (
            -1.8, -2.8, "HPC", ACCENT_MAGENTA,
            "Hippocampal Depth (AP -3.0, ML -1.8, DV -2.5)<br>"
            "Depth electrode targeting CA1 stratum radiatum<br>"
            "Records local field potential including theta rhythm"
        ),
        (
            0.0, -4.0, "REF", ACCENT_ORANGE,
            "Reference Electrode<br>Placed over cerebellum — electrically quiet tissue"
        ),
        (
            2.5, -3.5, "GND", TEXT_SECONDARY,
            "Ground Electrode<br>Skull screw anterior to lambda, contralateral to REF"
        ),
    ]

    fig = go.Figure()

    # Skull outline
    fig.add_trace(go.Scatter(
        x=skull_x, y=skull_y, mode="lines",
        line=dict(color=TEXT_SECONDARY, width=2),
        hoverinfo="skip", showlegend=False,
    ))

    # Nose
    fig.add_trace(go.Scatter(
        x=nose_x, y=nose_y, mode="lines",
        line=dict(color=TEXT_SECONDARY, width=2),
        hoverinfo="skip", showlegend=False,
    ))

    # Sutures
    for sx, sy, name in [
        (midline_x, midline_y, "Sagittal suture"),
        (coronal_x, coronal_y, "Coronal suture (Bregma)"),
        (lamb_x, lamb_y, "Lambdoid suture"),
    ]:
        fig.add_trace(go.Scatter(
            x=sx, y=sy, mode="lines",
            line=dict(color=GRID_COLOR, width=1.5, dash="dash"),
            hoverinfo="text", hovertext=name, showlegend=False,
        ))

    # Bregma marker
    fig.add_trace(go.Scatter(
        x=[0], y=[0], mode="markers+text",
        marker=dict(size=8, color=TEXT_SECONDARY, symbol="x"),
        text=["Bregma"], textposition="top right",
        textfont=dict(color=TEXT_SECONDARY, size=10),
        hovertext="Bregma — stereotaxic origin (0, 0)",
        hoverinfo="text", showlegend=False,
    ))

    # Electrodes
    for ex, ey, label, color, desc in electrodes:
        fig.add_trace(go.Scatter(
            x=[ex], y=[ey], mode="markers+text",
            marker=dict(size=18, color=color, line=dict(width=2, color="white")),
            text=[label], textposition="top center",
            textfont=dict(color=color, size=12, family="monospace"),
            hovertext=desc, hoverinfo="text",
            showlegend=False,
        ))

    # Layout
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=550,
        title=dict(text="Rodent Skull — Standard Electrode Montage", font=dict(size=14)),
        xaxis=dict(
            range=[-6, 6], showgrid=False, zeroline=False,
            showticklabels=False, title="",
        ),
        yaxis=dict(
            range=[-6, 8], showgrid=False, zeroline=False,
            showticklabels=False, title="", scaleanchor="x",
        ),
    )

    # Annotations
    fig.add_annotation(x=0, y=7.0, text="ANTERIOR (Nose)", showarrow=False,
                       font=dict(color=TEXT_SECONDARY, size=11))
    fig.add_annotation(x=0, y=-5.5, text="POSTERIOR", showarrow=False,
                       font=dict(color=TEXT_SECONDARY, size=11))
    fig.add_annotation(x=-5.0, y=0.5, text="LEFT", showarrow=False,
                       font=dict(color=TEXT_SECONDARY, size=11), textangle=-90)
    fig.add_annotation(x=5.0, y=0.5, text="RIGHT", showarrow=False,
                       font=dict(color=TEXT_SECONDARY, size=11), textangle=90)

    st.plotly_chart(fig, use_container_width=True)

    # Legend card
    st.markdown(
        '<div class="info-box">'
        f'<span style="color:{ACCENT_BLUE};">&#9679;</span> <b>Frontal (FL/FR)</b> — '
        "Epidural screws over frontal cortex &nbsp;&nbsp;"
        f'<span style="color:{ACCENT_GREEN};">&#9679;</span> <b>Parietal (PL/PR)</b> — '
        "Epidural screws over parietal cortex &nbsp;&nbsp;"
        f'<span style="color:{ACCENT_MAGENTA};">&#9679;</span> <b>Hippocampal (HPC)</b> — '
        "Depth electrode to CA1 &nbsp;&nbsp;"
        f'<span style="color:{ACCENT_ORANGE};">&#9679;</span> <b>Reference</b> — '
        "Cerebellar screw &nbsp;&nbsp;"
        f'<span style="color:{TEXT_SECONDARY};">&#9679;</span> <b>Ground</b> — '
        "Skull screw"
        "</div>",
        unsafe_allow_html=True,
    )

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Key Topics (Expanders)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_topics:

    with st.expander("Why Rodents for EEG Research?", expanded=True):
        st.markdown(
            '<div class="neuro-card">'
            "<h3>Rodent Models in Neuroscience</h3>"
            "<ul>"
            "<li><b>Genetic tools</b> — Transgenic mice enable disease-specific models "
            "(e.g., APP/PS1 for Alzheimer's, Scn1a+/- for Dravet syndrome).</li>"
            "<li><b>Controlled pharmacology</b> — Precise dosing, route of administration, "
            "and washout periods in longitudinal within-subject designs.</li>"
            "<li><b>Invasive recordings</b> — Epidural and depth electrodes provide "
            "high-SNR signals impossible in healthy human subjects.</li>"
            "<li><b>24-h continuous recording</b> — Sleep architecture, circadian rhythms, "
            "and seizure monitoring across full light/dark cycles.</li>"
            "<li><b>Translational value</b> — Cortical oscillations are conserved across "
            "mammals; rodent qEEG biomarkers predict human drug effects.</li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )

    with st.expander("Electrode Implantation Surgery Overview"):
        st.markdown(
            '<div class="neuro-card">'
            "<h3>Surgical Procedure</h3>"
            "<ol>"
            "<li><b>Anesthesia</b> — Isoflurane (1.5-2.5%) or ketamine/xylazine cocktail; "
            "animal placed in stereotaxic frame.</li>"
            "<li><b>Craniotomy</b> — Small burr holes drilled through the skull at "
            "target coordinates (AP/ML from Bregma).</li>"
            "<li><b>Screw electrodes</b> — Stainless-steel or gold-plated screws (0.8-1.0 mm) "
            "threaded into burr holes until contacting dura — epidural recording.</li>"
            "<li><b>Depth electrodes</b> — Insulated tungsten or NiCr microwires lowered "
            "through cortex to target (e.g., CA1 at DV -2.5 mm) for hippocampal LFP.</li>"
            "<li><b>EMG wires</b> — Teflon-coated stainless-steel wires inserted into "
            "nuchal (neck) muscles for muscle-tone scoring.</li>"
            "<li><b>Headstage assembly</b> — Wires soldered to a miniature connector "
            "(e.g., Pinnacle or Plastics One); secured with dental acrylic cement.</li>"
            "<li><b>Recovery</b> — 7-14 day recovery period before recording; "
            "post-operative analgesia (meloxicam / buprenorphine).</li>"
            "</ol></div>",
            unsafe_allow_html=True,
        )

    with st.expander("Tethered vs Telemetry Recording"):
        col_teth, col_tele = st.columns(2)
        with col_teth:
            st.markdown(
                '<div class="neuro-card">'
                f"<h3>Tethered (Wired)</h3>"
                "<ul>"
                "<li>Commutator-based swivel allows free rotation.</li>"
                "<li>Higher channel count (8-32+ channels).</li>"
                "<li>Continuous power — no battery limits.</li>"
                "<li>Lower per-animal cost.</li>"
                "<li>Movement restricted to cage; some stress.</li>"
                "<li>Suitable for chronic sleep/EEG studies.</li>"
                "</ul></div>",
                unsafe_allow_html=True,
            )
        with col_tele:
            st.markdown(
                '<div class="neuro-card">'
                f"<h3>Telemetry (Wireless)</h3>"
                "<ul>"
                "<li>Subcutaneous transmitter or head-mounted device.</li>"
                "<li>Fewer channels (typically 2-4 EEG + 1 EMG).</li>"
                "<li>Battery-limited (weeks to months).</li>"
                "<li>Higher per-animal cost.</li>"
                "<li>Truly free-moving — lower stress, social housing possible.</li>"
                "<li>Preferred for behavioral + EEG co-registration.</li>"
                "</ul></div>",
                unsafe_allow_html=True,
            )

    with st.expander("Vigilance State Scoring (Wake / NREM / REM)"):
        st.markdown(
            '<div class="neuro-card">'
            "<h3>Sleep-Wake Classification</h3>"
            "<p>Rodent EEG is typically scored in <b>4-10 second epochs</b> into three "
            "vigilance states based on EEG and EMG patterns:</p>"
            "<table style='width:100%; border-collapse:collapse; margin-top:0.5rem;'>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<th style='text-align:left; padding:6px; color:{ACCENT_BLUE};'>State</th>"
            f"<th style='text-align:left; padding:6px; color:{ACCENT_BLUE};'>EEG Pattern</th>"
            f"<th style='text-align:left; padding:6px; color:{ACCENT_BLUE};'>EMG</th>"
            f"<th style='text-align:left; padding:6px; color:{ACCENT_BLUE};'>Key Features</th></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            "<td style='padding:6px;'><b>Wake</b></td>"
            "<td style='padding:6px;'>Low-amplitude, high-frequency (desynchronized)</td>"
            "<td style='padding:6px;'>High tonic + phasic activity</td>"
            "<td style='padding:6px;'>Theta (6-9 Hz) during active exploration</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            "<td style='padding:6px;'><b>NREM</b></td>"
            "<td style='padding:6px;'>High-amplitude, low-frequency (synchronized)</td>"
            "<td style='padding:6px;'>Low tonic, no phasic bursts</td>"
            "<td style='padding:6px;'>Delta (0.5-4 Hz) dominance; sleep spindles (10-15 Hz)</td></tr>"
            "<tr>"
            "<td style='padding:6px;'><b>REM</b></td>"
            "<td style='padding:6px;'>Low-amplitude, regular theta rhythm</td>"
            "<td style='padding:6px;'>Atonia (flat EMG)</td>"
            "<td style='padding:6px;'>Prominent hippocampal theta (6-9 Hz); occasional twitches</td></tr>"
            "</table></div>",
            unsafe_allow_html=True,
        )

    with st.expander("Common Artifacts in Rodent EEG"):
        st.markdown(
            '<div class="neuro-card">'
            "<h3>Artifact Recognition</h3>"
            "<ul>"
            f'<li><b style="color:{ACCENT_RED};">Movement artifact</b> — Large, irregular '
            "deflections correlated with high EMG; common during grooming and eating.</li>"
            f'<li><b style="color:{ACCENT_ORANGE};">Chewing / mastication</b> — Rhythmic '
            "high-frequency bursts (~3-5 Hz) in frontal channels; coincide with feeding.</li>"
            f'<li><b style="color:{ACCENT_MAGENTA};">50/60 Hz line noise</b> — Power-line '
            "interference; mitigated by Faraday cage and notch filter.</li>"
            f'<li><b style="color:{ACCENT_BLUE};">Cable / connector artifact</b> — '
            "Intermittent high-amplitude spikes from loose headstage connections.</li>"
            f'<li><b style="color:{ACCENT_GREEN};">ECG bleed-through</b> — Cardiac rhythm '
            "visible in referential montages; removed by re-referencing or ICA.</li>"
            "</ul>"
            "<p><i>Best practice:</i> Always record EMG alongside EEG so artifacts correlated "
            "with muscle activity can be identified and excluded during analysis.</p>"
            "</div>",
            unsafe_allow_html=True,
        )

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Human vs Rodent EEG Comparison
# ═══════════════════════════════════════════════════════════════════════════════
with tab_compare:

    st.markdown(
        '<div class="neuro-card"><h3>Side-by-Side Comparison</h3>'
        "<p>While cortical oscillations are evolutionarily conserved, key differences "
        "exist between human scalp EEG and rodent epidural/depth recordings.</p></div>",
        unsafe_allow_html=True,
    )

    col_human, col_rodent = st.columns(2)

    with col_human:
        st.markdown(
            '<div class="neuro-card">'
            f'<h3 style="color:{ACCENT_BLUE};">Human EEG</h3>'
            f"<table style='width:100%; border-collapse:collapse;'>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Recording</td>"
            "<td style='padding:6px;'>Scalp electrodes (non-invasive)</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Channels</td>"
            "<td style='padding:6px;'>19-256 (10-20 / high-density)</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Amplitude</td>"
            "<td style='padding:6px;'>10-100 &mu;V (scalp)</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Delta</td>"
            "<td style='padding:6px;'>0.5-4 Hz</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Theta</td>"
            "<td style='padding:6px;'>4-8 Hz</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Alpha</td>"
            "<td style='padding:6px;'>8-13 Hz (posterior dominant rhythm)</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Beta</td>"
            "<td style='padding:6px;'>13-30 Hz</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Gamma</td>"
            "<td style='padding:6px;'>30-100 Hz</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Dominant awake</td>"
            "<td style='padding:6px;'>Alpha (8-13 Hz) — eyes closed</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Sleep cycle</td>"
            "<td style='padding:6px;'>~90 min (ultradian)</td></tr>"
            f"<tr>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Context</td>"
            "<td style='padding:6px;'>Clinical / cognitive research</td></tr>"
            "</table></div>",
            unsafe_allow_html=True,
        )

    with col_rodent:
        st.markdown(
            '<div class="neuro-card">'
            f'<h3 style="color:{ACCENT_GREEN};">Rodent EEG</h3>'
            f"<table style='width:100%; border-collapse:collapse;'>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Recording</td>"
            "<td style='padding:6px;'>Epidural screws / depth electrodes (invasive)</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Channels</td>"
            "<td style='padding:6px;'>2-16 (typically 4-6 EEG + EMG)</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Amplitude</td>"
            "<td style='padding:6px;'>100-1000+ &mu;V (epidural/depth)</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Delta</td>"
            "<td style='padding:6px;'>0.5-4 Hz</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Theta</td>"
            "<td style='padding:6px;'>6-9 Hz (hippocampal theta)</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Alpha</td>"
            "<td style='padding:6px;'>No clear equivalent; sigma/spindles (10-15 Hz) in NREM</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Beta</td>"
            "<td style='padding:6px;'>15-30 Hz</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Gamma</td>"
            "<td style='padding:6px;'>30-100 Hz (high SNR at depth)</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Dominant awake</td>"
            "<td style='padding:6px;'>Theta (6-9 Hz) — active exploration</td></tr>"
            f"<tr style='border-bottom:1px solid {GRID_COLOR};'>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Sleep cycle</td>"
            "<td style='padding:6px;'>~12 min (rapid cycling)</td></tr>"
            f"<tr>"
            f"<td style='padding:6px; color:{TEXT_SECONDARY};'>Context</td>"
            "<td style='padding:6px;'>Preclinical pharmacology / disease models</td></tr>"
            "</table></div>",
            unsafe_allow_html=True,
        )

    # ── Key Differences Callout ───────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        '<div class="info-box magenta">'
        f'<h3 style="color:{ACCENT_MAGENTA}; margin-top:0;">Key Differences to Remember</h3>'
        "<ol>"
        "<li><b>Hippocampal theta prominence</b> — In rodents, a robust 6-9 Hz theta "
        "rhythm is the hallmark of active wakefulness and REM sleep. It is generated in "
        "the hippocampus and easily recorded with depth electrodes. Humans show a weaker, "
        "less regular theta that is more cortically diffuse.</li>"
        "<li><b>Faster sleep cycles</b> — Rodent NREM-REM cycles last approximately "
        "<b>12 minutes</b>, compared to ~90 minutes in humans. Rodents are also "
        "polyphasic sleepers, distributing sleep across the 24-h period (predominantly "
        "during the light phase).</li>"
        "<li><b>Higher EEG amplitudes</b> — Epidural screw electrodes sit directly on the "
        "dura, bypassing skull and scalp attenuation. This yields signals 10-100x larger "
        "than human scalp EEG, with superior signal-to-noise ratio for high-frequency "
        "(gamma) analysis.</li>"
        "<li><b>No posterior alpha rhythm</b> — Rodents lack a clear resting-state alpha "
        "equivalent. Instead, the dominant awake oscillation is hippocampal theta during "
        "locomotion and quiet-wake desynchronization at rest.</li>"
        "</ol></div>",
        unsafe_allow_html=True,
    )

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — Species Comparison
# ═══════════════════════════════════════════════════════════════════════════════
with tab_species:
    import pandas as pd

    st.markdown(
        '<div class="neuro-card"><h3>Species Comparison</h3>'
        "<p>Interactive comparison of EEG characteristics across mouse, rat, and human.</p></div>",
        unsafe_allow_html=True,
    )

    species_data = pd.DataFrame([
        {
            "Parameter": "Typical electrode count",
            "Mouse": "2-4 EEG + 1 EMG",
            "Rat": "4-8 EEG + 1-2 EMG",
            "Human": "19-256 (scalp)",
        },
        {
            "Parameter": "Dominant awake frequency",
            "Mouse": "Theta 6-10 Hz",
            "Rat": "Theta 6-9 Hz",
            "Human": "Alpha 8-13 Hz",
        },
        {
            "Parameter": "Sleep cycle duration",
            "Mouse": "~12 minutes",
            "Rat": "~12 minutes",
            "Human": "~90 minutes",
        },
        {
            "Parameter": "Signal amplitude",
            "Mouse": "100-500 µV (epidural)",
            "Rat": "200-1000 µV (epidural)",
            "Human": "10-100 µV (scalp)",
        },
        {
            "Parameter": "Common electrode positions",
            "Mouse": "Frontal, Parietal, HPC",
            "Rat": "Frontal, Parietal, Occipital, HPC",
            "Human": "10-20 system (Fp, F, C, P, O, T)",
        },
        {
            "Parameter": "Recording duration (typical)",
            "Mouse": "24-48h continuous",
            "Rat": "24-48h continuous",
            "Human": "20-60 min (routine) / overnight (sleep)",
        },
        {
            "Parameter": "Sleep pattern",
            "Mouse": "Polyphasic (many bouts)",
            "Rat": "Polyphasic (many bouts)",
            "Human": "Monophasic (consolidated night)",
        },
        {
            "Parameter": "Heart rate",
            "Mouse": "~600 bpm",
            "Rat": "~350 bpm",
            "Human": "~70 bpm",
        },
    ])

    st.dataframe(species_data, use_container_width=True, hide_index=True, height=350)

    st.markdown("### Translational Bridge")
    st.markdown(
        '<div class="info-box">'
        "<b>What translates well:</b><br>"
        "- Rodent frontal EEG ↔ Human Fz/F3/F4 (frontal cortical activity)<br>"
        "- Rodent parietal EEG ↔ Human Pz/P3/P4 (parietal cortical activity)<br>"
        "- Delta power changes with sedatives ↔ Consistent across species<br>"
        "- Beta increase with benzodiazepines ↔ Best translational biomarker<br>"
        "- Gamma changes with NMDA antagonists ↔ Excellent translation<br><br>"
        "<b>What doesn't translate well:</b><br>"
        "- Rodent hippocampal theta (navigation/exploration) ≠ Human theta (error processing/working memory)<br>"
        "- Rodent depth electrode LFP ≠ Human scalp EEG (different signal generators)<br>"
        "- Sleep architecture details (polyphasic vs monophasic)<br>"
        "- Dose-response relationships (allometric scaling differences)"
        "</div>",
        unsafe_allow_html=True,
    )

st.markdown(FOOTER_HTML, unsafe_allow_html=True)
