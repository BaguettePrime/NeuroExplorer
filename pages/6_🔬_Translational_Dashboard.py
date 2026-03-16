"""Module 7 — Translational Dashboard.

Show how preclinical EEG findings translate to clinical outcomes.
Bridges the gap between animal lab and clinical trial.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils.style import (
    inject_css, ACCENT_BLUE, ACCENT_GREEN, ACCENT_MAGENTA,
    TEXT_SECONDARY, TEXT_PRIMARY, BG_CARD, BG_SECONDARY,
    GRID_COLOR, PLOTLY_LAYOUT, FOOTER_HTML,
)
from utils.signal_gen import DRUG_PROFILES, DRUG_DESCRIPTIONS, DRUG_REFERENCES, DRUG_THERAPEUTIC_AREAS

# ── Page config & CSS ─────────────────────────────────────────────────────────
st.markdown(inject_css(), unsafe_allow_html=True)

st.markdown('<h1 class="glow-header">🔬 Translational Dashboard</h1>', unsafe_allow_html=True)
st.caption("Explore how preclinical EEG biomarkers translate to clinical neuroscience and drug development.")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Rodent → Human Translation
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("Rodent → Human Translation")

# Translation data: drug → {band: {rodent, human, quality, notes}}
TRANSLATION_DATA = {
    "Diazepam": {
        "Delta": {"rodent": "Decreased", "human": "Decreased", "quality": 4, "notes": "Consistent across species"},
        "Theta": {"rodent": "Decreased", "human": "Decreased", "quality": 3, "notes": "Functional theta differs"},
        "Beta": {"rodent": "Increased (hallmark)", "human": "Increased (hallmark)", "quality": 5, "notes": "Best translational biomarker for BZDs"},
        "Gamma": {"rodent": "Mild increase", "human": "Mild increase", "quality": 3, "notes": "Less studied"},
    },
    "Ketamine": {
        "Delta": {"rodent": "Decreased", "human": "Decreased", "quality": 3, "notes": "Dose-dependent"},
        "Theta": {"rodent": "Mild decrease", "human": "Variable", "quality": 2, "notes": "Species-specific theta"},
        "Beta": {"rodent": "Increased", "human": "Increased", "quality": 4, "notes": "Consistent"},
        "Gamma": {"rodent": "Strong increase", "human": "Strong increase", "quality": 5, "notes": "Excellent translation, linked to NMDA blockade"},
    },
    "Amphetamine": {
        "Delta": {"rodent": "Strongly decreased", "human": "Decreased", "quality": 4, "notes": "Desynchronization"},
        "Theta": {"rodent": "Decreased", "human": "Variable", "quality": 2, "notes": "Hippocampal vs cortical theta"},
        "Beta": {"rodent": "Increased", "human": "Increased", "quality": 4, "notes": "Arousal marker"},
        "Gamma": {"rodent": "Increased", "human": "Increased", "quality": 4, "notes": "Consistent activation"},
    },
    "Haloperidol": {
        "Delta": {"rodent": "Strongly increased", "human": "Increased", "quality": 4, "notes": "Sedation marker"},
        "Theta": {"rodent": "Increased", "human": "Increased", "quality": 3, "notes": "Consistent but clinical relevance debated"},
        "Beta": {"rodent": "Decreased", "human": "Decreased", "quality": 3, "notes": "D2 blockade effect"},
        "Gamma": {"rodent": "Decreased", "human": "Decreased", "quality": 3, "notes": "Cortical deactivation"},
    },
    "Fluoxetine": {
        "Delta": {"rodent": "Mild increase", "human": "Mild increase", "quality": 3, "notes": "Subtle effect"},
        "Theta": {"rodent": "Decreased (REM)", "human": "Variable", "quality": 2, "notes": "REM suppression translates, theta changes differ"},
        "Beta": {"rodent": "Minimal change", "human": "Minimal change", "quality": 3, "notes": "Not a strong SSRI marker"},
        "Gamma": {"rodent": "Minimal change", "human": "Variable", "quality": 2, "notes": "Subtle effects"},
    },
    "Donepezil": {
        "Delta": {"rodent": "Decreased", "human": "Decreased (AD patients)", "quality": 3, "notes": "Reversal of pathological slowing"},
        "Theta": {"rodent": "Increased (hippocampal)", "human": "Variable", "quality": 2, "notes": "Hippocampal theta not directly measured in humans"},
        "Beta": {"rodent": "Minimal change", "human": "Minimal change", "quality": 3, "notes": "Not a primary marker"},
        "Gamma": {"rodent": "Increased", "human": "Increased", "quality": 4, "notes": "Pro-cognitive cholinergic effect"},
    },
    "Psilocybin": {
        "Delta": {"rodent": "Mild decrease", "human": "Decreased", "quality": 3, "notes": "Broadband changes"},
        "Theta": {"rodent": "Mild decrease", "human": "Variable", "quality": 2, "notes": "Complex 5-HT2A effects"},
        "Beta": {"rodent": "Mild increase", "human": "Decreased alpha/beta", "quality": 2, "notes": "Alpha suppression more prominent in humans"},
        "Gamma": {"rodent": "Increased", "human": "Increased", "quality": 4, "notes": "5-HT2A-mediated gamma increase translates"},
    },
}

# Drug selector
available_drugs = list(TRANSLATION_DATA.keys())
selected_drug = st.selectbox("Select drug for translational analysis", available_drugs)

# Show drug description with references
desc = DRUG_DESCRIPTIONS.get(selected_drug, "")
refs = DRUG_REFERENCES.get(selected_drug, [])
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
st.markdown(f'<div class="info-box magenta">{desc}{ref_html}</div>', unsafe_allow_html=True)

# Side-by-side comparison
drug_data = TRANSLATION_DATA[selected_drug]
bands = list(drug_data.keys())

col_rodent, col_human = st.columns(2)

with col_rodent:
    st.markdown(f"#### Rodent ({selected_drug})")
    profile = DRUG_PROFILES.get(selected_drug, {})
    for band in bands:
        change = drug_data[band]["rodent"]
        st.markdown(f"**{band}:** {change}")

with col_human:
    st.markdown(f"#### Human ({selected_drug})")
    for band in bands:
        change = drug_data[band]["human"]
        quality = drug_data[band]["quality"]
        stars = "★" * quality + "☆" * (5 - quality)
        st.markdown(f"**{band}:** {change} &nbsp; [{stars}]")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Biomarker Scorecard
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.subheader("Biomarker Translation Scorecard")

scorecard_data = []
for band in bands:
    d = drug_data[band]
    quality = d["quality"]
    quality_label = {1: "Poor", 2: "Fair", 3: "Good", 4: "Very Good", 5: "Excellent"}[quality]
    scorecard_data.append({
        "Biomarker": f"{band} power",
        "Preclinical Signal": d["rodent"],
        "Clinical Signal": d["human"],
        "Translation Quality": f"{'★' * quality} ({quality_label})",
        "Notes": d["notes"],
    })

df_scorecard = pd.DataFrame(scorecard_data)
st.dataframe(df_scorecard, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Why Translation Fails
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.subheader("Why Translation Fails")

st.markdown(
    '<div class="info-box warn">'
    "Preclinical-to-clinical EEG translation is imperfect. Understanding the limitations "
    "is as important as knowing the successes."
    "</div>",
    unsafe_allow_html=True,
)

fail_reasons = {
    "Electrode Placement Differences": (
        "**Rodent:** Epidural screws directly on dura → high-amplitude, low-noise cortical signal. "
        "**Human:** Scalp electrodes with skull and tissue attenuation → lower amplitude, more noise, "
        "spatial smearing. Depth electrodes are rare in humans except in epilepsy surgery."
    ),
    "Species-Specific Theta Rhythms": (
        "Rodent hippocampal theta (4-8 Hz) is a continuous oscillation during exploration and REM. "
        "Human theta is less prominent, more often associated with error processing and working memory. "
        "**The same frequency band has different functional roles across species.**"
    ),
    "Dose Scaling Challenges": (
        "Allometric scaling from rodent to human doses is approximate. Metabolic rates differ: "
        "mice metabolize drugs ~12x faster than humans (per kg). A 'medium' dose in rodents "
        "may correspond to a 'high' dose in humans, confounding spectral comparisons."
    ),
    "Sleep Architecture Differences": (
        "Rodent sleep cycles are ~12 minutes; human cycles are ~90 minutes. Rodents are polyphasic "
        "(sleep in many bouts). Sleep staging criteria differ. Direct comparison of sleep EEG "
        "features requires careful epoch matching and normalization."
    ),
    "Anesthesia Confounds": (
        "Some preclinical recordings (especially acute) use anesthesia, which profoundly alters EEG. "
        "Isoflurane increases delta, suppresses gamma. Recordings under anesthesia cannot be directly "
        "compared to awake human EEG. Chronic freely-moving recordings avoid this but require surgery recovery."
    ),
}

for title, explanation in fail_reasons.items():
    with st.expander(title, expanded=False):
        st.markdown(explanation)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Clinical Trial EEG Endpoints
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.subheader("Clinical Trial EEG Endpoints")

st.markdown(
    '<div class="info-box">'
    "Preclinical pharmacoEEG aims to predict these clinical endpoints early in drug development, "
    "reducing attrition in costly Phase II/III trials."
    "</div>",
    unsafe_allow_html=True,
)

clinical_endpoints = {
    "Alzheimer's Disease": {
        "EEG Biomarkers": "Slowing of alpha peak frequency, increased theta/delta ratio, "
                         "decreased complexity (reduced entropy)",
        "Preclinical Predictor": "Rodent AChE inhibitors (donepezil) reverse delta increase "
                                "and restore gamma — these predict clinical cognitive benefit",
        "Clinical Status": "qEEG used as secondary endpoint in AD trials; FDA-qualified "
                          "enrichment biomarker (EEG slowing predicts conversion from MCI to AD)",
    },
    "Depression": {
        "EEG Biomarkers": "Frontal alpha asymmetry (relative left hypoactivation), "
                         "reduced alpha peak frequency, REM latency changes",
        "Preclinical Predictor": "Rodent REM suppression by SSRIs/ketamine, gamma increase "
                                "by rapid-acting antidepressants",
        "Clinical Status": "Alpha asymmetry under investigation as treatment-response predictor; "
                          "not yet FDA-qualified",
    },
    "Schizophrenia": {
        "EEG Biomarkers": "Mismatch negativity (MMN) reduction, gamma-band response deficits, "
                         "increased delta/theta in chronic patients",
        "Preclinical Predictor": "Rodent NMDA antagonist models show gamma deficits; "
                                "antipsychotics reverse delta/theta increases",
        "Clinical Status": "MMN is a well-validated translational biomarker; "
                          "used in proof-of-concept trials",
    },
    "Sleep Disorders": {
        "EEG Biomarkers": "Sleep architecture changes (sleep latency, WASO, sleep efficiency), "
                         "slow-wave activity (SWA) during NREM, spindle density",
        "Preclinical Predictor": "Rodent sleep scoring provides direct translational readout; "
                                "Z-drugs increase sleep time and delta power in both species",
        "Clinical Status": "Sleep EEG is a primary endpoint in insomnia trials; "
                          "FDA-accepted for drug approval",
    },
    "Epilepsy": {
        "EEG Biomarkers": "Interictal spike frequency, seizure frequency and duration, "
                         "background EEG normalization",
        "Preclinical Predictor": "Rodent seizure models with EEG monitoring directly predict "
                                "anticonvulsant efficacy (MES, PTZ, kindling models)",
        "Clinical Status": "EEG-confirmed seizure reduction is the primary endpoint in "
                          "epilepsy drug trials",
    },
}

for disease, info in clinical_endpoints.items():
    with st.expander(disease, expanded=False):
        st.markdown(f"**EEG Biomarkers:** {info['EEG Biomarkers']}")
        st.markdown(f"**Preclinical Predictor:** {info['Preclinical Predictor']}")
        st.markdown(f"**Clinical Status:** {info['Clinical Status']}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Electrode Translation Map
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.subheader("Electrode Position Translation")

translation_map = pd.DataFrame([
    {"Rodent Site": "Frontal EEG (AP +1.5, ML ±1.5)", "Human Equivalent": "Fz / F3 / F4",
     "Signal Type": "Frontal cortical activity", "Translation": "★★★★ Good"},
    {"Rodent Site": "Parietal EEG (AP -3.0, ML ±2.0)", "Human Equivalent": "Pz / P3 / P4",
     "Signal Type": "Parietal cortical activity", "Translation": "★★★★ Good"},
    {"Rodent Site": "Occipital EEG (AP -6.0, ML ±1.5)", "Human Equivalent": "Oz / O1 / O2",
     "Signal Type": "Visual cortex", "Translation": "★★★ Moderate"},
    {"Rodent Site": "Hippocampal depth (AP -3.5, DV -2.5)", "Human Equivalent": "MEG source / depth electrode",
     "Signal Type": "Hippocampal LFP / theta", "Translation": "★★ Fair (access differs)"},
    {"Rodent Site": "Nuchal EMG", "Human Equivalent": "Submental EMG",
     "Signal Type": "Muscle tone (sleep staging)", "Translation": "★★★★★ Excellent"},
])

st.dataframe(translation_map, use_container_width=True, hide_index=True)

st.markdown(
    '<div class="info-box">'
    "<b>Key insight:</b> Cortical surface EEG translates reasonably well between species "
    "because the underlying neural generators (cortical pyramidal cells) are conserved. "
    "Hippocampal signals translate poorly because rodent hippocampal theta reflects a "
    "fundamentally different network dynamic than human hippocampal activity measured "
    "via scalp EEG or MEG."
    "</div>",
    unsafe_allow_html=True,
)

st.markdown(FOOTER_HTML, unsafe_allow_html=True)
