"""Module 9 — Glossary of EEG & Neuroscience Terms."""

import streamlit as st
from utils.style import inject_css, ACCENT_BLUE, TEXT_SECONDARY, GRID_COLOR, FOOTER_HTML

st.markdown(inject_css(), unsafe_allow_html=True)
st.markdown('<h1 class="glow-header">📖 Glossary</h1>', unsafe_allow_html=True)
st.caption("Quick reference for EEG, pharmacoEEG, and neuroscience terminology.")

# ── Glossary entries ──────────────────────────────────────────────────────────
GLOSSARY = {
    "1/f noise (pink noise)": (
        "Noise whose power spectral density is inversely proportional to frequency. "
        "It dominates the aperiodic background of real EEG and reflects the scale-free "
        "nature of neural activity."
    ),
    "Alpha rhythm": (
        "8–13 Hz oscillation prominent in posterior regions during relaxed wakefulness "
        "with eyes closed in humans. Less prominent in rodents."
    ),
    "Aperiodic component": (
        "The non-oscillatory, 1/f-like background of the power spectrum. Increasingly "
        "recognised as carrying information about excitation/inhibition balance."
    ),
    "Artifact": (
        "Non-neural signal contamination in EEG. Common sources include muscle (EMG), "
        "eye movements (EOG), cardiac (ECG), movement, and electrical interference."
    ),
    "Band power": (
        "The integral of the power spectral density within a defined frequency range "
        "(e.g., delta 0.5–4 Hz). Can be expressed as absolute (µV²) or relative (%)."
    ),
    "Beta activity": (
        "13–30 Hz oscillations associated with active cortical processing. "
        "Characteristically increased by benzodiazepines across species."
    ),
    "Biomarker": (
        "A measurable biological characteristic used as an indicator of a biological "
        "state, condition, or drug effect. EEG spectral changes serve as pharmacodynamic "
        "biomarkers in drug development."
    ),
    "Bregma": (
        "Anatomical landmark where the coronal and sagittal sutures meet on the rodent "
        "skull. Used as the stereotaxic origin (0, 0) for electrode placement."
    ),
    "Cross-validation": (
        "Statistical technique that partitions data into training and validation sets "
        "multiple times to assess model generalization. Stratified k-fold preserves "
        "class proportions in each fold."
    ),
    "Delta activity": (
        "0.5–4 Hz slow oscillations dominant during NREM deep sleep. Increased delta "
        "is a marker of sedation; decreased delta signals arousal."
    ),
    "Desynchronization": (
        "Reduction in amplitude and increase in frequency of EEG rhythms, reflecting "
        "increased cortical activation. Seen with stimulants and during alertness."
    ),
    "Dunnett's test": (
        "A post-hoc statistical test comparing multiple treatment groups against a single "
        "control group (vehicle). Standard in pharmacoEEG dose-response analysis."
    ),
    "EEG (Electroencephalography)": (
        "Recording of electrical activity produced by the brain, measured by electrodes "
        "placed on the scalp (human) or epidurally/intracranially (rodent)."
    ),
    "EMG (Electromyography)": (
        "Recording of electrical activity from muscles. In rodent EEG, nuchal EMG is "
        "essential for vigilance state scoring (muscle atonia defines REM sleep)."
    ),
    "Epidural screw electrode": (
        "Stainless-steel or gold-plated screw threaded through the skull to rest on the "
        "dura mater. Standard method for chronic cortical EEG recording in rodents."
    ),
    "Epoch": (
        "A fixed-length time window used for spectral analysis and sleep scoring. "
        "Typical lengths: 4–10 seconds (rodent), 30 seconds (clinical)."
    ),
    "FFT (Fast Fourier Transform)": (
        "Algorithm to decompose a time-domain signal into its constituent frequency "
        "components. Basis of spectral analysis in EEG."
    ),
    "Gamma oscillations": (
        "30–120 Hz fast oscillations reflecting local cortical processing. Low gamma "
        "(30–60 Hz) and high gamma (60–120 Hz) are distinguished in preclinical work."
    ),
    "IPEG": (
        "International Pharmaco-EEG Group. Publishes consensus guidelines for pharmaco-EEG "
        "methodology in both clinical and preclinical settings."
    ),
    "LFP (Local Field Potential)": (
        "Extracellular electrical potential recorded from within the brain using depth "
        "electrodes. Reflects the summed synaptic activity of local neuronal populations."
    ),
    "Montage": (
        "The arrangement and referencing scheme of recording electrodes. Bipolar montages "
        "record the difference between two active electrodes; referential montages use a "
        "common reference."
    ),
    "NREM sleep": (
        "Non-rapid eye movement sleep, characterised by high-amplitude slow waves (delta) "
        "in the EEG and reduced but present muscle tone."
    ),
    "Nyquist frequency": (
        "Half the sampling rate. The highest frequency that can be faithfully represented "
        "in a digitised signal. Frequencies above Nyquist alias into lower bands."
    ),
    "PharmacoEEG": (
        "The study of drug effects on EEG. Quantitative analysis of spectral changes "
        "to characterise drug pharmacodynamics and predict therapeutic class."
    ),
    "Power spectral density (PSD)": (
        "Distribution of signal power as a function of frequency, typically estimated "
        "using Welch's method or multitaper analysis. Units: µV²/Hz."
    ),
    "REM sleep": (
        "Rapid eye movement sleep, characterised by theta-dominant low-amplitude EEG, "
        "muscle atonia (flat EMG), and rapid eye movements."
    ),
    "Spectral edge frequency (SEF)": (
        "The frequency below which a specified percentage (typically 95%) of the total "
        "power resides. A summary measure of spectral content."
    ),
    "Spectral fingerprint": (
        "The characteristic pattern of band power changes produced by a drug. Used in "
        "pharma databases to classify novel compounds by comparing against reference profiles."
    ),
    "Stereotaxic coordinates": (
        "Three-dimensional coordinates (AP, ML, DV) measured from Bregma, used to target "
        "specific brain structures for electrode implantation or injection."
    ),
    "Synchronization": (
        "Increase in amplitude and regularity of EEG rhythms, reflecting coordinated "
        "neuronal firing. Seen during NREM sleep (delta) and seizures."
    ),
    "Telemetry": (
        "Wireless EEG recording using a subcutaneous or head-mounted transmitter. "
        "Allows free movement and reduced stress compared to tethered recording."
    ),
    "Theta rhythm": (
        "4–8 Hz oscillation. In rodents, prominent hippocampal theta (~7 Hz) during "
        "exploration and REM. In humans, associated with working memory and error processing."
    ),
    "Theta/Delta ratio": (
        "Ratio of theta to delta band power. Used as a key metric for vigilance state "
        "scoring — high values indicate active wake or REM; low values indicate NREM."
    ),
    "Translational biomarker": (
        "A biomarker that can be measured in both preclinical (animal) and clinical (human) "
        "settings. EEG is one of the few truly translational tools in neuroscience."
    ),
    "Vigilance state": (
        "One of the three primary brain states: Wake, NREM sleep, or REM sleep. Scored "
        "from EEG + EMG patterns in fixed-length epochs."
    ),
    "Welch's method": (
        "Widely used PSD estimation technique that averages periodograms computed from "
        "overlapping, windowed segments of the signal. Reduces variance compared to a "
        "single FFT."
    ),
    "3Rs": (
        "Replacement, Reduction, Refinement — ethical framework for animal research. "
        "EEG telemetry supports all three: in silico planning (Replacement), within-subject "
        "designs (Reduction), and automated scoring (Refinement)."
    ),
}

# ── Search/filter ─────────────────────────────────────────────────────────────
search = st.text_input("Search glossary", placeholder="Type to filter terms...")

# Filter entries
if search:
    filtered = {k: v for k, v in GLOSSARY.items() if search.lower() in k.lower() or search.lower() in v.lower()}
else:
    filtered = GLOSSARY

st.markdown(f"**{len(filtered)}** terms found" + (f" matching \"{search}\"" if search else ""))
st.markdown("---")

# Display terms
for term, definition in sorted(filtered.items()):
    with st.expander(f"**{term}**"):
        st.markdown(definition)

st.markdown(FOOTER_HTML, unsafe_allow_html=True)
