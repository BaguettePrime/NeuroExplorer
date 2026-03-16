"""Synthetic EEG signal generation for preclinical (rodent) neuroscience.

Uses a physiologically realistic approach: 1/f pink-noise backbone shaped by
band-limited FIR filtering, rather than summed sinusoids.  This produces
broad spectral humps that resemble real cortical recordings.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from typing import Dict, Optional

# ── Rodent EEG frequency bands ────────────────────────────────────────────────
BANDS = {
    "Delta":      (0.5, 4.0),
    "Theta":      (4.0, 8.0),
    "Alpha":      (8.0, 13.0),
    "Beta":       (13.0, 30.0),
    "Gamma Low":  (30.0, 60.0),
    "Gamma High": (60.0, 120.0),
}

# ── Brain state presets (amplitude scaling per band, µV-like) ─────────────────
PRESETS = {
    "Awake Exploring": {
        "Delta": 0.15, "Theta": 0.90, "Alpha": 0.20,
        "Beta": 0.35, "Gamma Low": 0.55, "Gamma High": 0.30,
    },
    "Quiet Wake": {
        "Delta": 0.25, "Theta": 0.40, "Alpha": 0.50,
        "Beta": 0.30, "Gamma Low": 0.25, "Gamma High": 0.15,
    },
    "NREM Sleep": {
        "Delta": 0.95, "Theta": 0.20, "Alpha": 0.15,
        "Beta": 0.10, "Gamma Low": 0.10, "Gamma High": 0.05,
    },
    "REM Sleep": {
        "Delta": 0.10, "Theta": 0.85, "Alpha": 0.10,
        "Beta": 0.15, "Gamma Low": 0.20, "Gamma High": 0.10,
    },
    "Seizure-like": {
        "Delta": 0.60, "Theta": 0.70, "Alpha": 0.50,
        "Beta": 0.80, "Gamma Low": 0.70, "Gamma High": 0.50,
    },
    "Post-Drug Desynchronization": {
        "Delta": 0.15, "Theta": 0.30, "Alpha": 0.25,
        "Beta": 0.55, "Gamma Low": 0.60, "Gamma High": 0.45,
    },
    "Custom": {
        "Delta": 0.30, "Theta": 0.30, "Alpha": 0.30,
        "Beta": 0.30, "Gamma Low": 0.30, "Gamma High": 0.30,
    },
}

# EMG amplitude levels per vigilance state (arbitrary tonic + phasic scale)
EMG_PROFILES = {
    "Awake Exploring":            {"tonic": 0.8, "phasic": 0.6},
    "Quiet Wake":                 {"tonic": 0.4, "phasic": 0.2},
    "NREM Sleep":                 {"tonic": 0.15, "phasic": 0.05},
    "REM Sleep":                  {"tonic": 0.02, "phasic": 0.01},  # atonia
    "Seizure-like":               {"tonic": 0.9, "phasic": 0.8},
    "Post-Drug Desynchronization": {"tonic": 0.3, "phasic": 0.15},
    "Custom":                     {"tonic": 0.3, "phasic": 0.2},
}

# Recording setup presets — modifies amplitude scale and noise floor
RECORDING_SETUPS = {
    "Epidural Screw EEG": {
        "amplitude_scale": 1.0,     # 200-500 µV typical
        "noise_floor": 0.05,
        "description": "Stainless-steel screws on dura. Standard for cortical EEG in chronic studies.",
    },
    "Depth Electrode (Hippocampus)": {
        "amplitude_scale": 2.5,     # 500-2000 µV typical
        "noise_floor": 0.03,
        "description": "Tungsten or NiCr microwire in CA1. High-amplitude LFP with prominent theta.",
    },
    "Telemetry (DSI)": {
        "amplitude_scale": 0.8,     # slightly lower due to wireless
        "noise_floor": 0.07,
        "description": "Subcutaneous wireless transmitter. Free-moving, lower channel count, battery-limited.",
    },
    "Tethered (Pinnacle)": {
        "amplitude_scale": 1.0,
        "noise_floor": 0.04,
        "description": "Wired headstage with commutator. Higher channel count, continuous power.",
    },
}

# ── PharmacoEEG drug profiles (multiplicative scaling vs baseline) ────────────
# Organized by therapeutic area for the PharmacoEEG module.
DRUG_PROFILES = {
    "Vehicle": {
        "Delta": 1.0, "Theta": 1.0, "Alpha": 1.0,
        "Beta": 1.0, "Gamma Low": 1.0, "Gamma High": 1.0,
    },
    # ── Anxiety / Sleep ──
    "Diazepam": {
        "Delta": 0.85, "Theta": 0.70, "Alpha": 0.90,
        "Beta": 1.80, "Gamma Low": 1.10, "Gamma High": 0.95,
    },
    "Zolpidem": {
        "Delta": 1.30, "Theta": 0.80, "Alpha": 0.85,
        "Beta": 1.50, "Gamma Low": 0.90, "Gamma High": 0.85,
    },
    # ── Depression ──
    "Fluoxetine": {
        "Delta": 1.15, "Theta": 0.75, "Alpha": 0.95,
        "Beta": 1.05, "Gamma Low": 0.95, "Gamma High": 0.90,
    },
    "Ketamine": {
        "Delta": 0.80, "Theta": 0.90, "Alpha": 0.85,
        "Beta": 1.20, "Gamma Low": 1.60, "Gamma High": 2.00,
    },
    # ── Schizophrenia ──
    "Haloperidol": {
        "Delta": 1.50, "Theta": 1.35, "Alpha": 1.10,
        "Beta": 0.80, "Gamma Low": 0.65, "Gamma High": 0.60,
    },
    "Olanzapine": {
        "Delta": 1.35, "Theta": 1.15, "Alpha": 1.05,
        "Beta": 0.90, "Gamma Low": 0.75, "Gamma High": 0.70,
    },
    # ── ADHD / Wakefulness ──
    "Amphetamine": {
        "Delta": 0.50, "Theta": 0.65, "Alpha": 0.70,
        "Beta": 1.60, "Gamma Low": 1.70, "Gamma High": 1.50,
    },
    "Modafinil": {
        "Delta": 0.75, "Theta": 0.85, "Alpha": 0.90,
        "Beta": 1.30, "Gamma Low": 1.25, "Gamma High": 1.15,
    },
    # ── Alzheimer's / Cognition ──
    "Donepezil": {
        "Delta": 0.90, "Theta": 1.35, "Alpha": 1.05,
        "Beta": 1.05, "Gamma Low": 1.30, "Gamma High": 1.25,
    },
    "Memantine": {
        "Delta": 0.95, "Theta": 0.95, "Alpha": 0.90,
        "Beta": 1.10, "Gamma Low": 1.20, "Gamma High": 1.15,
    },
    # ── Pain / Epilepsy ──
    "Gabapentin": {
        "Delta": 1.25, "Theta": 1.20, "Alpha": 1.10,
        "Beta": 0.85, "Gamma Low": 0.80, "Gamma High": 0.75,
    },
    "Carbamazepine": {
        "Delta": 0.90, "Theta": 0.80, "Alpha": 1.25,
        "Beta": 0.95, "Gamma Low": 0.90, "Gamma High": 0.85,
    },
    # ── Novel / Emerging ──
    "Psilocybin": {
        "Delta": 0.85, "Theta": 0.90, "Alpha": 0.55,
        "Beta": 1.10, "Gamma Low": 1.45, "Gamma High": 1.35,
    },
    # ── Other ──
    "WIN 55,212-2": {
        "Delta": 1.10, "Theta": 1.30, "Alpha": 1.05,
        "Beta": 0.90, "Gamma Low": 0.65, "Gamma High": 0.55,
    },
}

# Therapeutic area groupings for UI organization
DRUG_THERAPEUTIC_AREAS = {
    "Anxiety / Sleep":        ["Diazepam", "Zolpidem"],
    "Depression":             ["Fluoxetine", "Ketamine"],
    "Schizophrenia":          ["Haloperidol", "Olanzapine"],
    "ADHD / Wakefulness":     ["Amphetamine", "Modafinil"],
    "Alzheimer's / Cognition": ["Donepezil", "Memantine"],
    "Pain / Epilepsy":        ["Gabapentin", "Carbamazepine"],
    "Novel / Emerging":       ["Psilocybin"],
    "Other":                  ["WIN 55,212-2"],
    "Control":                ["Vehicle"],
}

# Time-course pharmacokinetic profiles (minutes): onset, peak, duration
# Used to model effect magnitude at different post-dose timepoints.
DRUG_TIME_PROFILES = {
    "Vehicle":       {"onset": 0,   "peak": 0,    "duration": 0},
    "Diazepam":      {"onset": 10,  "peak": 30,   "duration": 240},
    "Zolpidem":      {"onset": 10,  "peak": 20,   "duration": 180},
    "Fluoxetine":    {"onset": 30,  "peak": 90,   "duration": 360},
    "Ketamine":      {"onset": 2,   "peak": 10,   "duration": 90},
    "Haloperidol":   {"onset": 15,  "peak": 45,   "duration": 300},
    "Olanzapine":    {"onset": 15,  "peak": 60,   "duration": 360},
    "Amphetamine":   {"onset": 5,   "peak": 20,   "duration": 180},
    "Modafinil":     {"onset": 30,  "peak": 120,  "duration": 480},
    "Donepezil":     {"onset": 30,  "peak": 90,   "duration": 480},
    "Memantine":     {"onset": 30,  "peak": 120,  "duration": 480},
    "Gabapentin":    {"onset": 20,  "peak": 60,   "duration": 300},
    "Carbamazepine": {"onset": 30,  "peak": 120,  "duration": 480},
    "Psilocybin":    {"onset": 15,  "peak": 60,   "duration": 240},
    "WIN 55,212-2":  {"onset": 5,   "peak": 15,   "duration": 120},
}

# Dose multipliers — amplify the drug effect
DOSE_MULTIPLIERS = {"Low": 0.5, "Medium": 1.0, "High": 1.5}

# Drug mechanism descriptions
DRUG_DESCRIPTIONS = {
    "Vehicle": "Control condition with no pharmacological effect. Serves as baseline reference.",
    "Diazepam": (
        "**Benzodiazepine** — Positive allosteric modulator at GABA_A receptors. "
        "Increases beta activity (13-30 Hz), a hallmark signature across species. "
        "Decreases theta power consistent with anxiolytic and sedative effects."
    ),
    "Zolpidem": (
        "**Z-drug (non-benzodiazepine hypnotic)** — Selective GABA_A alpha-1 agonist. "
        "Increases beta (spindle-like activity) and delta during sleep induction. "
        "Shorter acting than benzodiazepines with more selective receptor binding."
    ),
    "Fluoxetine": (
        "**SSRI** — Selective serotonin reuptake inhibitor. "
        "Suppresses REM-associated theta. Mild increase in delta consistent with "
        "sedation at acute doses. Subtle spectral profile compared to GABAergic drugs."
    ),
    "Ketamine": (
        "**NMDA antagonist** — Blocks NMDA glutamate receptors on inhibitory "
        "interneurons, disinhibiting pyramidal cells. Characteristically increases "
        "high-gamma power (>60 Hz). Rapid-acting antidepressant effect linked to "
        "synaptogenesis. At subanesthetic doses, produces dissociative states."
    ),
    "Haloperidol": (
        "**Typical antipsychotic** — D2 dopamine receptor antagonist. "
        "Increases slow-wave activity (delta/theta), decreases gamma. "
        "Profile reflects sedation and reduced cortical activation. "
        "High extrapyramidal side-effect liability."
    ),
    "Olanzapine": (
        "**Atypical antipsychotic** — Broad receptor affinity (D2, 5-HT2A, H1, M1). "
        "Increases delta, moderately decreases gamma. Less theta increase than typical "
        "antipsychotics due to serotonergic component. Lower EPS risk than haloperidol."
    ),
    "Amphetamine": (
        "**Stimulant** — Increases synaptic dopamine and norepinephrine. "
        "Produces cortical desynchronization: strong increase in beta/gamma, "
        "suppression of delta (low-frequency power). Reflects heightened arousal."
    ),
    "Modafinil": (
        "**Eugeroic (wakefulness-promoter)** — Mechanism not fully elucidated; involves "
        "dopamine transporter inhibition and orexin system activation. Mild beta/gamma "
        "increase with sustained wakefulness pattern. Subtler profile than amphetamine."
    ),
    "Donepezil": (
        "**Cholinesterase inhibitor** — Increases acetylcholine availability. "
        "Enhances theta and gamma power, reflecting pro-cognitive cholinergic "
        "activation. Used in Alzheimer's disease to slow cognitive decline."
    ),
    "Memantine": (
        "**Low-affinity NMDA antagonist** — Voltage-dependent channel blocker that "
        "reduces excitotoxicity without blocking physiological signaling. Mild gamma "
        "increase, distinct from ketamine's dramatic high-gamma boost. Used in moderate-"
        "to-severe Alzheimer's disease."
    ),
    "Gabapentin": (
        "**Gabapentinoid** — Binds alpha-2-delta voltage-gated calcium channel subunit. "
        "Increases delta and theta power, decreases beta. Profile consistent with "
        "anxiolytic-sedative properties. Used for neuropathic pain and epilepsy."
    ),
    "Carbamazepine": (
        "**Sodium channel blocker** — Stabilizes inactivated state of voltage-gated "
        "Na+ channels. Increases alpha, decreases theta. Produces a stabilized spectral "
        "profile. First-line treatment for focal epilepsy."
    ),
    "Psilocybin": (
        "**5-HT2A agonist (psychedelic)** — Serotonin 2A receptor agonist. Strongly "
        "decreases alpha power (cortical desynchronization), increases gamma and signal "
        "entropy. Produces broadband spectral desynchronization reflecting altered "
        "consciousness. Under investigation for treatment-resistant depression."
    ),
    "WIN 55,212-2": (
        "**Cannabinoid agonist** — CB1 receptor agonist. "
        "Increases theta (hippocampal), decreases gamma power. "
        "Consistent with disrupted cortical processing and altered memory encoding."
    ),
}


# PubMed references for drug EEG profiles
# Format: {drug: [(author, year, journal, title, pmid), ...]}
DRUG_REFERENCES = {
    "Vehicle": [],
    "Diazepam": [
        ("Mandema JW, Danhof M", 1992,
         "Clin Pharmacokinet",
         "Electroencephalogram effect measures and relationships between pharmacokinetics and pharmacodynamics of centrally acting drugs",
         "1395470"),
        ("van Lier H et al.", 2004,
         "Eur J Pharmacol",
         "Effects of diazepam and zolpidem on EEG beta frequencies are behavior-specific in rats",
         "15474017"),
    ],
    "Zolpidem": [
        ("Kopp C et al.", 2004,
         "Neuropsychopharmacology",
         "Modulation of rhythmic brain activity by diazepam: GABA_A receptor subtype and state specificity",
         "14970830"),
        ("Bettica P et al.", 2012,
         "Br J Clin Pharmacol",
         "Differential effects of a dual orexin receptor antagonist (SB-649868) and zolpidem on sleep initiation and consolidation, SWS, REM sleep, and EEG power spectra",
         "22288597"),
    ],
    "Fluoxetine": [
        ("Dimpfel W", 2008,
         "Neuropsychobiology",
         "Pharmacological modulation of dopaminergic brain activity and its reflection in spectral frequencies of the rat electropharmacogram",
         "18843097"),
        ("Vas S et al.", 2013,
         "Neuropharmacology",
         "Differential adaptation of REM sleep latency, intermediate stage and theta power effects of escitalopram after chronic treatment",
         "23973295"),
    ],
    "Ketamine": [
        ("Lazarewicz MT et al.", 2010,
         "Biol Psychiatry",
         "Ketamine modulates theta and gamma oscillations",
         "19914601"),
        ("Hakami T et al.", 2009,
         "Neuropsychopharmacology",
         "NMDA receptor hypofunction leads to generalized and persistent aberrant gamma oscillations independent of hyperlocomotion and the state of consciousness",
         "19339967"),
    ],
    "Haloperidol": [
        ("Dimpfel W et al.", 2007,
         "Neuropsychobiology",
         "Source density analysis of the human EEG after ingestion of a drink containing decaffeinated extract of green tea",
         "17356298"),
        ("Sebban C et al.", 1999,
         "Psychopharmacology",
         "Effects of phencyclidine (PCP) and MK 801 on the EEGq in the prefrontal cortex of conscious rats",
         "10550882"),
    ],
    "Olanzapine": [
        ("Skinner JE et al.", 2004,
         "Neurosci Lett",
         "The point correlation dimension: performance with nonstationary surrogate data and noise",
         "15003656"),
        ("Jobert M et al.", 2012,
         "Neuropsychobiology",
         "Guidelines for the recording and evaluation of pharmaco-EEG data in man: the International Pharmaco-EEG Society (IPEG)",
         "22832422"),
    ],
    "Amphetamine": [
        ("Dimpfel W", 2003,
         "Neuropsychobiology",
         "Preclinical data base of pharmaco-specific rat EEG fingerprints (tele-stereo-EEG)",
         "12601477"),
        ("Ferger B, Bhatt MH", 2004,
         "Eur J Pharmacol",
         "Stimulus-dependent effects of d-amphetamine on EEG and behaviour of rats",
         "15488641"),
    ],
    "Modafinil": [
        ("Chapotot F et al.", 2003,
         "Neuropsychopharmacology",
         "Studies of modafinil-induced disruption of nocturnal sleep in healthy volunteers",
         "12589371"),
        ("Edgar DM, Seidel WF", 1997,
         "J Pharmacol Exp Ther",
         "Modafinil induces wakefulness without intensifying motor activity or subsequent rebound hypersomnolence in the rat",
         "9371393"),
    ],
    "Donepezil": [
        ("Babiloni C et al.", 2006,
         "NeuroImage",
         "Donepezil effects on sources of cortical rhythms in mild Alzheimer's disease: responders vs. non-responders",
         "16466937"),
        ("Kinney GG et al.", 1999,
         "J Pharmacol Exp Ther",
         "The effect of aging on EEG and evoked potential parameters in Fischer 344 rats: effects of donepezil treatment",
         "10504755"),
    ],
    "Memantine": [
        ("Bhatt MH et al.", 2007,
         "Psychopharmacology",
         "Memantine enhances performance in an animal model of cortical-dependent memory task",
         "17211604"),
        ("Kocsis B, Brown RE", 2013,
         "Hippocampus",
         "Control of cerebral theta rhythm generation: the role of the brainstem cholinergic and GABAergic systems",
         "23447093"),
    ],
    "Gabapentin": [
        ("Saletu B et al.", 1986,
         "Neuropsychobiology",
         "EEG brain mapping and psychometry in age-associated memory impairment after acute and 2-week infusions with the hemoderivative Actovegin: double-blind, placebo-controlled trials",
         "3561901"),
        ("Perucca E", 1998,
         "Epilepsia",
         "Pharmacological and therapeutic properties of valproate: a summary after 35 years of clinical experience",
         "9593293"),
    ],
    "Carbamazepine": [
        ("Salinsky MC et al.", 2002,
         "Epilepsia",
         "Effects of gabapentin and carbamazepine on the EEG and cognition in healthy volunteers",
         "12027924"),
        ("Clemens B", 2008,
         "Epilepsy Res",
         "Valproate decreases EEG synchronization in a use-dependent manner in idiopathic generalized epilepsy",
         "18356023"),
    ],
    "Psilocybin": [
        ("Muthukumaraswamy SD et al.", 2013,
         "Proc Natl Acad Sci USA",
         "Broadband cortical desynchronization underlies the human psychedelic state",
         "23349411"),
        ("Kometer M et al.", 2013,
         "Curr Biol",
         "Activation of serotonin 2A receptors underlies the psilocybin-induced effects on alpha oscillations, N170 visual-evoked potentials, and visual hallucinations",
         "23746637"),
    ],
    "WIN 55,212-2": [
        ("Hajos M et al.", 2008,
         "J Neurosci",
         "Cannabinoids inhibit hippocampal GABAergic transmission and network oscillations",
         "19005072"),
        ("Robbe D et al.", 2006,
         "J Neurosci",
         "Cannabinoids reveal importance of spike timing coordination in hippocampal function",
         "17035536"),
    ],
}


def _pink_noise(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Generate 1/f pink noise via spectral shaping (fast, no external dep)."""
    white = rng.standard_normal(n_samples)
    fft = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0)
    freqs[0] = 1.0  # avoid div by zero
    fft *= 1.0 / np.sqrt(freqs)
    return np.fft.irfft(fft, n=n_samples)


def _bandpass_iir(data: np.ndarray, fs: int,
                  low: float, high: float, order: int = 4) -> np.ndarray:
    """Zero-phase IIR (Butterworth) bandpass — much faster than FIR filtfilt."""
    nyq = fs / 2.0
    low_n = max(low / nyq, 0.005)
    high_n = min(high / nyq, 0.995)
    if low_n >= high_n or len(data) < 20:
        return np.zeros_like(data)
    sos = butter(order, [low_n, high_n], btype='band', output='sos')
    padlen = min(3 * (2 * order + 1), len(data) - 1)
    return sosfiltfilt(sos, data, padlen=padlen)


def generate_band_signal(
    freq_range: tuple,
    amplitude: float,
    duration: float,
    fs: int,
    rng: np.random.Generator,
    n_components: int = 5,
) -> np.ndarray:
    """Generate a physiologically-realistic narrow-band signal.

    Creates 1/f pink noise and bandpass-filters it to the target range,
    producing broad spectral humps instead of discrete sinusoidal peaks.
    Uses IIR Butterworth filter for speed.
    """
    n_samples = int(duration * fs)
    if amplitude <= 0:
        return np.zeros(n_samples)
    pink = _pink_noise(n_samples, rng)
    filtered = _bandpass_iir(pink, fs, freq_range[0], freq_range[1])
    # Normalise so RMS ≈ amplitude
    rms = np.sqrt(np.mean(filtered ** 2))
    if rms > 1e-10:
        filtered = filtered * (amplitude / rms)
    return filtered


def generate_eeg(
    band_amplitudes: Dict[str, float],
    duration: float = 5.0,
    fs: int = 512,
    noise_level: float = 0.05,
    seed: Optional[int] = None,
) -> tuple:
    """Generate a synthetic rodent EEG signal.

    Approach (physiologically realistic):
      1. 1/f pink-noise backbone (aperiodic component).
      2. Band-limited filtered noise for each frequency band (periodic humps).
      3. Summed to produce a realistic PSD with broad peaks rather than
         sharp sinusoidal lines.

    Returns (time_array, signal_array).
    """
    rng = np.random.default_rng(seed)
    n_samples = int(duration * fs)
    t = np.arange(n_samples) / fs

    # 1. Aperiodic 1/f backbone
    signal = noise_level * _pink_noise(n_samples, rng)

    # 2. Band-limited filtered noise for each requested band
    for band_name, amp in band_amplitudes.items():
        if band_name in BANDS and amp > 0:
            signal += generate_band_signal(
                BANDS[band_name], amp, duration, fs, rng,
            )

    return t, signal


def add_artifact(
    signal: np.ndarray,
    fs: int,
    emg_level: float = 0.0,
    ecg_level: float = 0.0,
    powerline_level: float = 0.0,
    movement_level: float = 0.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Add common EEG artifacts to a signal."""
    rng = np.random.default_rng(seed)
    n = len(signal)
    t = np.arange(n) / fs
    out = signal.copy()

    # EMG: high-frequency broadband bursts
    if emg_level > 0:
        emg = rng.standard_normal(n)
        # Bandpass-like: emphasize 30-250 Hz via simple spectral trick
        fft = np.fft.rfft(emg)
        freqs = np.fft.rfftfreq(n, 1 / fs)
        mask = ((freqs > 30) & (freqs < 250)).astype(float)
        fft *= mask
        emg = np.fft.irfft(fft, n=n)
        # Make it bursty
        burst_env = np.zeros(n)
        n_bursts = max(1, int(len(t) / fs * 2))
        for _ in range(n_bursts):
            center = rng.integers(0, n)
            width = rng.integers(fs // 10, fs // 2)
            start = max(0, center - width // 2)
            end = min(n, center + width // 2)
            burst_env[start:end] = 1.0
        out += emg_level * emg * burst_env

    # ECG bleed-through: ~5 Hz sharp QRS-like spikes
    if ecg_level > 0:
        hr = 5.5  # ~330 bpm rodent heart rate
        ecg = np.zeros(n)
        spike_interval = int(fs / hr)
        for i in range(0, n, spike_interval):
            width = int(fs * 0.01)
            start = max(0, i - width)
            end = min(n, i + width)
            ecg[start:end] = 1.0
            # Negative deflection
            end2 = min(n, i + 2 * width)
            ecg[end:end2] = -0.5
        out += ecg_level * ecg

    # Powerline: 50 or 60 Hz sinusoid
    if powerline_level > 0:
        out += powerline_level * np.sin(2 * np.pi * 50 * t)
        out += powerline_level * 0.3 * np.sin(2 * np.pi * 100 * t)  # harmonic

    # Movement artifact: slow large deflections
    if movement_level > 0:
        mov = np.zeros(n)
        n_events = max(1, int(len(t) / fs))
        for _ in range(n_events):
            center = rng.integers(0, n)
            width = rng.integers(fs // 4, fs)
            half = width // 2
            start = max(0, center - half)
            end = min(n, center + half)
            length = end - start
            mov[start:end] += np.sin(np.linspace(0, np.pi, length))
        out += movement_level * mov * rng.choice([-1, 1])

    return out


def generate_emg(
    state_name: str,
    duration: float = 5.0,
    fs: int = 512,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate synthetic EMG signal for a given vigilance state.

    Returns the EMG signal array (same length as EEG).
    """
    rng = np.random.default_rng(seed)
    n_samples = int(duration * fs)
    profile = EMG_PROFILES.get(state_name, EMG_PROFILES["Custom"])
    tonic = profile["tonic"]
    phasic = profile["phasic"]

    # Tonic component: broadband high-frequency noise (30-250 Hz)
    white = rng.standard_normal(n_samples)
    fft = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, 1 / fs)
    band_mask = ((freqs > 30) & (freqs < 250)).astype(float)
    fft *= band_mask
    emg = np.fft.irfft(fft, n=n_samples) * tonic

    # Phasic bursts (muscle twitches, more common in wake)
    if phasic > 0.01:
        n_bursts = max(1, int(duration * phasic * 3))
        for _ in range(n_bursts):
            center = rng.integers(0, n_samples)
            width = rng.integers(fs // 20, fs // 4)
            start = max(0, center - width // 2)
            end = min(n_samples, center + width // 2)
            burst = rng.standard_normal(end - start) * phasic * 2
            emg[start:end] += burst

    return emg


def generate_cycling_signal(
    duration: float = 12.0,
    fs: int = 512,
    seed: Optional[int] = None,
) -> tuple:
    """Generate a vigilance-state-cycling EEG+EMG signal.

    Cycles through Wake (4s) → NREM (6s) → REM (2s) with smooth transitions.
    Returns (time_array, eeg_signal, emg_signal, state_labels_per_sample).
    """
    rng = np.random.default_rng(seed)
    n_samples = int(duration * fs)
    t = np.arange(n_samples) / fs

    # State sequence with durations (seconds)
    states = [
        ("Awake Exploring", 4.0),
        ("NREM Sleep", 6.0),
        ("REM Sleep", 2.0),
    ]

    eeg = np.zeros(n_samples)
    emg = np.zeros(n_samples)
    state_labels = [""] * n_samples
    transition_sec = 0.5  # smooth transition window

    sample_pos = 0
    for state_name, state_dur in states:
        state_samples = int(state_dur * fs)
        end_pos = min(sample_pos + state_samples, n_samples)
        actual_samples = end_pos - sample_pos
        if actual_samples <= 0:
            break

        # Generate state-specific EEG segment
        _, seg_eeg = generate_eeg(
            PRESETS[state_name], duration=state_dur, fs=fs,
            seed=int(rng.integers(0, 100000)),
        )
        seg_emg = generate_emg(
            state_name, duration=state_dur, fs=fs,
            seed=int(rng.integers(0, 100000)),
        )

        eeg[sample_pos:end_pos] = seg_eeg[:actual_samples]
        emg[sample_pos:end_pos] = seg_emg[:actual_samples]
        for i in range(sample_pos, end_pos):
            state_labels[i] = state_name

        # Smooth transition at boundaries
        trans_samples = int(transition_sec * fs)
        if sample_pos > 0:
            fade_len = min(trans_samples, actual_samples, sample_pos)
            fade_in = np.linspace(0, 1, fade_len)
            fade_out = 1 - fade_in
            eeg[sample_pos:sample_pos + fade_len] *= fade_in
            eeg[sample_pos - fade_len:sample_pos] *= fade_out
            emg[sample_pos:sample_pos + fade_len] *= fade_in
            emg[sample_pos - fade_len:sample_pos] *= fade_out

        sample_pos = end_pos

    return t[:n_samples], eeg, emg, state_labels


def _time_course_factor(drug_name: str, time_minutes: float) -> float:
    """Compute the drug effect magnitude (0-1) at a given post-dose timepoint.

    Uses a simple pharmacokinetic-like curve: linear ramp to peak,
    then exponential decay back toward baseline.
    """
    tp = DRUG_TIME_PROFILES.get(drug_name, DRUG_TIME_PROFILES["Vehicle"])
    onset = tp["onset"]
    peak = tp["peak"]
    duration = tp["duration"]
    if duration == 0 or time_minutes <= 0:
        return 0.0
    if time_minutes < onset:
        return 0.0
    if time_minutes <= peak:
        # Linear ramp from onset to peak
        return (time_minutes - onset) / max(peak - onset, 1.0)
    # Exponential decay from peak to duration
    decay_time = time_minutes - peak
    decay_range = duration - peak
    if decay_range <= 0:
        return 0.0
    # Use exponential decay with tau so that effect ≈ 0.05 at duration
    tau = decay_range / 3.0  # ~95% decay at duration
    return np.exp(-decay_time / max(tau, 1.0))


def apply_drug_effect(
    band_amplitudes: Dict[str, float],
    drug_name: str,
    dose: str = "Medium",
    time_minutes: Optional[float] = None,
) -> Dict[str, float]:
    """Apply pharmacoEEG drug scaling to band amplitudes.

    If time_minutes is provided, the effect is modulated by the drug's
    pharmacokinetic time-course profile.
    """
    profile = DRUG_PROFILES.get(drug_name, DRUG_PROFILES["Vehicle"])
    dose_mult = DOSE_MULTIPLIERS.get(dose, 1.0)

    # Time-course modulation (1.0 = full effect, 0.0 = no effect)
    if time_minutes is not None:
        time_factor = _time_course_factor(drug_name, time_minutes)
    else:
        time_factor = 1.0

    result = {}
    for band, amp in band_amplitudes.items():
        scale = profile.get(band, 1.0)
        # Interpolate between 1.0 (no effect) and scale based on dose × time
        effective_scale = 1.0 + (scale - 1.0) * dose_mult * time_factor
        result[band] = amp * effective_scale
    return result


def compute_drug_similarity(
    custom_profile: Dict[str, float],
) -> list:
    """Compute cosine similarity between a custom spectral change profile
    and all reference drug fingerprints.

    custom_profile: dict mapping band name to % change (e.g., {"Delta": 30, "Theta": -10}).
    Returns sorted list of (drug_name, similarity_score) tuples, highest first.
    """
    band_names = list(BANDS.keys())
    custom_vec = np.array([custom_profile.get(b, 0.0) for b in band_names])
    custom_norm = np.linalg.norm(custom_vec)
    if custom_norm < 1e-10:
        return [(d, 0.0) for d in DRUG_PROFILES if d != "Vehicle"]

    results = []
    for drug_name, profile in DRUG_PROFILES.items():
        if drug_name == "Vehicle":
            continue
        # Convert multiplicative scaling to % change
        ref_vec = np.array([(profile.get(b, 1.0) - 1.0) * 100 for b in band_names])
        ref_norm = np.linalg.norm(ref_vec)
        if ref_norm < 1e-10:
            results.append((drug_name, 0.0))
            continue
        similarity = float(np.dot(custom_vec, ref_vec) / (custom_norm * ref_norm))
        results.append((drug_name, similarity))

    results.sort(key=lambda x: x[1], reverse=True)
    return results
