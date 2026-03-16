"""Module 5 — Quiz Challenge.

Interactive quiz with three difficulty tracks covering EEG frequency bands,
rodent EEG facts, pharmacoEEG drug effects, ML concepts, signal processing,
and visual identification from generated plots.
"""

import streamlit as st
import numpy as np
import random

from utils.style import (
    inject_css, ACCENT_BLUE, ACCENT_GREEN, ACCENT_MAGENTA,
    ACCENT_ORANGE, ACCENT_RED, TEXT_SECONDARY, BAND_COLORS,
    FOOTER_HTML,
)
from utils.signal_gen import generate_eeg, PRESETS, DRUG_PROFILES, apply_drug_effect, BANDS
from utils.spectral import compute_psd, extract_band_powers
from utils.plotting import fig_psd, fig_time_series

# ── Page config & CSS ─────────────────────────────────────────────────────────
st.markdown(inject_css(), unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────────
FS = 512
DURATION = 5.0

CATEGORIES = [
    "EEG Basics",
    "Rodent EEG",
    "PharmacoEEG",
    "ML Concepts",
    "Signal Processing",
    "Visual ID",
]

DIFFICULTY_LEVELS = ["Student", "Researcher", "Industry Expert"]

# ── Visual question figure generators ──────────────────────────────────────────

def _make_psd_figure(preset_name, drug_name=None, seed=100):
    amps = dict(PRESETS[preset_name])
    if drug_name:
        amps = apply_drug_effect(amps, drug_name, dose="Medium")
    _, sig = generate_eeg(amps, duration=DURATION, fs=FS, seed=seed)
    freqs, psd = compute_psd(sig, FS)
    title = "Unknown EEG — Identify the State"
    if drug_name:
        title = "Unknown Drug Effect — Identify the Compound"
    return fig_psd(freqs, psd, title=title, max_freq=120.0, show_bands=True)


def _make_timeseries_figure(preset_name, seed=200):
    amps = dict(PRESETS[preset_name])
    t, sig = generate_eeg(amps, duration=2.0, fs=FS, seed=seed)
    return fig_time_series(t, sig, title="Unknown EEG — Identify the State")


# ── Question bank by difficulty ───────────────────────────────────────────────

def build_student_questions():
    """Basic EEG concepts, frequency band definitions, simple identification."""
    return [
        {
            "question": "Which frequency band spans 0.5 - 4 Hz?",
            "options": ["Theta", "Delta", "Alpha", "Beta"],
            "correct": 1, "category": "EEG Basics", "visual_fig": None,
        },
        {
            "question": "What is the frequency range of the Theta band in rodent EEG?",
            "options": ["0.5 - 4 Hz", "4 - 8 Hz", "8 - 13 Hz", "13 - 30 Hz"],
            "correct": 1, "category": "EEG Basics", "visual_fig": None,
        },
        {
            "question": "Gamma Low oscillations occupy which frequency range?",
            "options": ["13 - 30 Hz", "30 - 60 Hz", "60 - 120 Hz", "8 - 13 Hz"],
            "correct": 1, "category": "EEG Basics", "visual_fig": None,
        },
        {
            "question": "Which frequency band is most associated with deep NREM sleep?",
            "options": ["Beta", "Gamma High", "Delta", "Theta"],
            "correct": 2, "category": "EEG Basics", "visual_fig": None,
        },
        {
            "question": "What is the dominant frequency band during rodent active exploration?",
            "options": ["Delta", "Alpha", "Theta", "Beta"],
            "correct": 2, "category": "Rodent EEG", "visual_fig": None,
        },
        {
            "question": "What is the typical duration of a rodent sleep cycle?",
            "options": ["~90 minutes", "~30 minutes", "~12 minutes", "~5 minutes"],
            "correct": 2, "category": "Rodent EEG", "visual_fig": None,
        },
        {
            "question": "Which brain region is the primary generator of theta rhythm in rodents?",
            "options": ["Prefrontal cortex", "Hippocampus", "Cerebellum", "Thalamus"],
            "correct": 1, "category": "Rodent EEG", "visual_fig": None,
        },
        {
            "question": "What does the Nyquist theorem state about sampling rate?",
            "options": [
                "It must equal the maximum frequency of interest",
                "It must be at least 2x the maximum frequency of interest",
                "It must be at least 10x the maximum frequency",
                "It is unrelated to the signal frequency content",
            ],
            "correct": 1, "category": "Signal Processing", "visual_fig": None,
        },
        {
            "question": "What is a spectrogram?",
            "options": [
                "A plot of amplitude vs time only",
                "A frequency-domain representation at a single time point",
                "A time-frequency representation showing how power changes over time",
                "A histogram of EEG amplitudes",
            ],
            "correct": 2, "category": "Signal Processing", "visual_fig": None,
        },
        {
            "question": "In a confusion matrix, what does the diagonal represent?",
            "options": ["False positives", "Correctly classified samples",
                       "Misclassified samples", "Feature importances"],
            "correct": 1, "category": "ML Concepts", "visual_fig": None,
        },
    ]


def build_researcher_questions():
    """Artifact identification, sleep state classification, signal processing depth."""
    return [
        {
            "question": "Examine the PSD below. What brain state does this signal represent?",
            "options": ["Awake Exploring", "NREM Sleep", "REM Sleep", "Seizure-like"],
            "correct": 1, "category": "Visual ID",
            "visual_fig": lambda: _make_psd_figure("NREM Sleep", seed=101),
        },
        {
            "question": "Examine the time-series below. Which brain state is most consistent?",
            "options": ["NREM Sleep", "Quiet Wake", "Awake Exploring", "REM Sleep"],
            "correct": 2, "category": "Visual ID",
            "visual_fig": lambda: _make_timeseries_figure("Awake Exploring", seed=103),
        },
        {
            "question": "A rodent EEG recording shows 50 Hz and 100 Hz peaks superimposed on the signal. What is this artifact?",
            "options": ["EMG burst", "ECG bleed-through", "Powerline interference", "Movement artifact"],
            "correct": 2, "category": "Signal Processing", "visual_fig": None,
        },
        {
            "question": "High-frequency broadband noise (30-250 Hz) appearing in bursts is characteristic of which artifact?",
            "options": ["Powerline interference", "ECG bleed-through", "EMG muscle artifact", "Electrode pop"],
            "correct": 2, "category": "Signal Processing", "visual_fig": None,
        },
        {
            "question": "Welch's method averages periodograms of overlapping segments. What does this averaging primarily reduce?",
            "options": ["Frequency resolution", "Variance of the PSD estimate",
                       "Signal amplitude", "Number of frequency bins"],
            "correct": 1, "category": "Signal Processing", "visual_fig": None,
        },
        {
            "question": "What is the purpose of a train/test split in machine learning?",
            "options": ["To speed up training", "To evaluate generalization to unseen data",
                       "To increase training data", "To reduce feature count"],
            "correct": 1, "category": "ML Concepts", "visual_fig": None,
        },
        {
            "question": "Which metric is the harmonic mean of precision and recall?",
            "options": ["Accuracy", "AUC-ROC", "F1 Score", "Specificity"],
            "correct": 2, "category": "ML Concepts", "visual_fig": None,
        },
        {
            "question": "In rodent sleep scoring, what signal distinguishes REM from NREM?",
            "options": ["EEG delta power only", "EMG atonia (low muscle tone)",
                       "Heart rate increase", "EEG alpha power"],
            "correct": 1, "category": "Rodent EEG", "visual_fig": None,
        },
        {
            "question": "Which drug characteristically increases beta power via GABA_A modulation?",
            "options": ["Ketamine", "Amphetamine", "Diazepam", "Haloperidol"],
            "correct": 2, "category": "PharmacoEEG", "visual_fig": None,
        },
        {
            "question": "Ketamine (an NMDA antagonist) characteristically increases which band?",
            "options": ["Delta", "Alpha", "Theta", "Gamma High"],
            "correct": 3, "category": "PharmacoEEG", "visual_fig": None,
        },
    ]


def build_expert_questions():
    """Spectral fingerprint matching, study design, industry scenarios."""
    return [
        {
            "question": "Examine the PSD below. Which drug was administered? (Baseline: Quiet Wake)",
            "options": ["Diazepam", "Ketamine", "Haloperidol", "Fluoxetine"],
            "correct": 1, "category": "Visual ID",
            "visual_fig": lambda: _make_psd_figure("Quiet Wake", drug_name="Ketamine", seed=102),
        },
        {
            "question": "Your novel compound shows increased beta, increased gamma, and decreased delta. It most resembles:",
            "options": ["Benzodiazepine (Diazepam)", "Stimulant (Amphetamine)",
                       "Antipsychotic (Haloperidol)", "Gabapentinoid (Gabapentin)"],
            "correct": 1, "category": "PharmacoEEG", "visual_fig": None,
        },
        {
            "question": "A CRO reports unexpected increased delta and increased theta after dosing. This pattern suggests:",
            "options": ["Stimulant properties", "Sedative/antipsychotic properties",
                       "Recording artifact", "No drug effect"],
            "correct": 1, "category": "PharmacoEEG", "visual_fig": None,
        },
        {
            "question": "Your automated sleep scorer shows 95% accuracy on training data but 62% on new recordings. The most likely issue is:",
            "options": ["Underfitting", "Overfitting", "Class imbalance", "Incorrect sampling rate"],
            "correct": 1, "category": "ML Concepts", "visual_fig": None,
        },
        {
            "question": "In a crossover pharmacoEEG study, why is a washout period between treatments essential?",
            "options": ["To reduce animal stress", "To eliminate carryover drug effects",
                       "To save on drug costs", "To improve electrode impedance"],
            "correct": 1, "category": "PharmacoEEG", "visual_fig": None,
        },
        {
            "question": "Which EEG biomarker has the BEST translation from rodent to human for benzodiazepines?",
            "options": ["Delta power decrease", "Theta power decrease",
                       "Beta power increase", "Gamma power increase"],
            "correct": 2, "category": "PharmacoEEG", "visual_fig": None,
        },
        {
            "question": "Psilocybin (a 5-HT2A agonist) produces which characteristic spectral change?",
            "options": ["Strong alpha increase", "Strong alpha decrease + gamma increase",
                       "Strong delta increase", "No spectral change"],
            "correct": 1, "category": "PharmacoEEG", "visual_fig": None,
        },
        {
            "question": "For a pharmacoEEG study with N=10/group and expected effect size d=0.8, what power does a two-sample t-test provide at alpha=0.05?",
            "options": ["~50%", "~65%", "~80%", "~95%"],
            "correct": 2, "category": "Signal Processing", "visual_fig": None,
        },
        {
            "question": "Haloperidol (typical antipsychotic) typically shows which spectral profile?",
            "options": [
                "Increased delta/theta, decreased gamma",
                "Increased beta/gamma, decreased delta",
                "Increased alpha, no other changes",
                "Decreased all bands equally",
            ],
            "correct": 0, "category": "PharmacoEEG", "visual_fig": None,
        },
        {
            "question": "Why does rodent hippocampal theta NOT directly translate to human theta?",
            "options": [
                "Rodents don't have theta oscillations",
                "Rodent theta reflects navigation/exploration; human theta reflects different cognitive processes",
                "Human EEG sampling rates are too low",
                "The frequency ranges are completely different",
            ],
            "correct": 1, "category": "Rodent EEG", "visual_fig": None,
        },
    ]


# ── Session state ─────────────────────────────────────────────────────────────

def init_quiz(difficulty="Student"):
    """Initialise or reset quiz session state for the given difficulty."""
    builders = {
        "Student": build_student_questions,
        "Researcher": build_researcher_questions,
        "Industry Expert": build_expert_questions,
    }
    questions = builders.get(difficulty, build_student_questions)()
    order = list(range(len(questions)))
    random.shuffle(order)
    st.session_state["quiz_difficulty"] = difficulty
    st.session_state["quiz_questions"] = questions
    st.session_state["quiz_order"] = order
    st.session_state["quiz_index"] = 0
    st.session_state["quiz_answers"] = [None] * len(questions)
    st.session_state["quiz_score"] = 0
    st.session_state["quiz_submitted"] = [False] * len(questions)
    st.session_state["quiz_finished"] = False
    st.session_state["quiz_retry_mode"] = False
    st.session_state["quiz_retry_indices"] = []
    st.session_state["quiz_retry_pos"] = 0


if "quiz_questions" not in st.session_state:
    init_quiz("Student")

questions = st.session_state["quiz_questions"]
order = st.session_state["quiz_order"]
total_q = len(order)
current_diff = st.session_state.get("quiz_difficulty", "Student")

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<h1 class="glow-header">🎮 Quiz Challenge</h1>', unsafe_allow_html=True)
st.markdown(
    f'<p style="color:{TEXT_SECONDARY};">Test your knowledge of EEG analysis, '
    f"rodent neuroscience, pharmacoEEG, ML, and signal processing.</p>",
    unsafe_allow_html=True,
)

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Quiz Controls")

    new_diff = st.selectbox(
        "Difficulty Track",
        DIFFICULTY_LEVELS,
        index=DIFFICULTY_LEVELS.index(current_diff),
        help="Student: basic EEG concepts. Researcher: artifact ID, sleep scoring. "
             "Industry Expert: spectral fingerprint matching, study design.",
    )

    diff_descriptions = {
        "Student": "Basic EEG concepts, frequency band definitions, simple identification",
        "Researcher": "Artifact identification, sleep state classification from plots, deeper signal processing",
        "Industry Expert": "Spectral fingerprint → drug class matching, study design, translational questions",
    }
    st.markdown(
        f'<div class="info-box" style="font-size:0.85rem;">{diff_descriptions[new_diff]}</div>',
        unsafe_allow_html=True,
    )

    if st.button("Start / Restart Quiz", use_container_width=True, type="primary"):
        init_quiz(new_diff)
        st.rerun()


# ── Helpers ──────────────────────────────────────────────────────────────────

def _get_current_q_index():
    if st.session_state["quiz_retry_mode"]:
        retry_list = st.session_state["quiz_retry_indices"]
        pos = st.session_state["quiz_retry_pos"]
        if pos < len(retry_list):
            return retry_list[pos]
        return None
    else:
        idx_pos = st.session_state["quiz_index"]
        if idx_pos < total_q:
            return order[idx_pos]
        return None


def show_results():
    """Display the final score and performance summary."""
    score = st.session_state["quiz_score"]
    pct = score / total_q * 100
    difficulty = st.session_state.get("quiz_difficulty", "Student")

    st.markdown("---")
    st.markdown(
        f'<div style="text-align:center; margin: 2rem 0;">'
        f'<h2 style="color:{ACCENT_BLUE};">Quiz Complete! ({difficulty})</h2>'
        f'<div class="score-badge" style="font-size:1.8rem; padding:10px 30px;">'
        f'{score} / {total_q} ({pct:.0f}%)</div></div>',
        unsafe_allow_html=True,
    )

    if pct >= 90:
        tier_msg, tier_color = "Outstanding! Expert-level understanding.", ACCENT_GREEN
    elif pct >= 70:
        tier_msg, tier_color = "Good job! Solid foundation with some areas to strengthen.", ACCENT_BLUE
    elif pct >= 50:
        tier_msg, tier_color = "Decent start. Review the topics below to improve.", ACCENT_ORANGE
    else:
        tier_msg, tier_color = "Keep studying! Focus on the areas listed below.", ACCENT_RED

    st.markdown(
        f'<div class="info-box" style="border-left-color:{tier_color}; text-align:center;">'
        f'<strong>{tier_msg}</strong></div>',
        unsafe_allow_html=True,
    )

    # Per-category breakdown
    cat_correct = {}
    cat_total = {}
    missed_indices = []
    for i in range(total_q):
        qi = order[i]
        q = questions[qi]
        cat = q["category"]
        cat_total[cat] = cat_total.get(cat, 0) + 1
        if st.session_state["quiz_answers"][qi] == q["correct"]:
            cat_correct[cat] = cat_correct.get(cat, 0) + 1
        else:
            missed_indices.append(qi)

    st.markdown("### Performance by Category")
    cols = st.columns(min(len(cat_total), 3))
    for idx, (cat, tot) in enumerate(cat_total.items()):
        correct = cat_correct.get(cat, 0)
        col = cols[idx % len(cols)]
        with col:
            cat_pct = correct / tot * 100
            if cat_pct >= 80:
                c = ACCENT_GREEN
            elif cat_pct >= 50:
                c = ACCENT_ORANGE
            else:
                c = ACCENT_RED
            st.markdown(
                f'<div class="neuro-card" style="text-align:center;">'
                f'<h4 style="color:{ACCENT_BLUE}; margin-bottom:0.3rem;">{cat}</h4>'
                f'<span style="color:{c}; font-size:1.4rem; font-weight:bold;">'
                f'{correct}/{tot}</span></div>',
                unsafe_allow_html=True,
            )

    # Areas to review with module links
    weak_cats = [cat for cat, tot in cat_total.items()
                 if cat_correct.get(cat, 0) / tot < 0.75]
    if weak_cats:
        st.markdown("### Areas to Review")
        review_tips = {
            "EEG Basics": "Review frequency band definitions (Delta through Gamma High). → Module 2: Rodent EEG Basics",
            "Rodent EEG": "Study rodent-specific EEG: theta during exploration, 12-min sleep cycles, hippocampal theta. → Module 2: Rodent EEG Basics",
            "PharmacoEEG": "Revisit drug spectral signatures: Diazepam→beta, Ketamine→gamma, Haloperidol→delta/theta. → Module 3: PharmacoEEG",
            "ML Concepts": "Review confusion matrices, train/test splits, cross-validation, overfitting. → Module 4: ML Classifier",
            "Signal Processing": "Study Nyquist theorem, Welch's PSD, spectrogram interpretation. → Module 1: Signal Simulator",
            "Visual ID": "Practice identifying states and drug effects from PSD and waveform patterns. → Modules 1 & 3",
        }
        for cat in weak_cats:
            tip = review_tips.get(cat, "Review this topic area.")
            st.markdown(
                f'<div class="info-box warn"><strong>{cat}:</strong> {tip}</div>',
                unsafe_allow_html=True,
            )

    # Question review
    st.markdown("### Question Review")
    for i in range(total_q):
        qi = order[i]
        q = questions[qi]
        user_ans = st.session_state["quiz_answers"][qi]
        correct_ans = q["correct"]
        is_correct = user_ans == correct_ans
        icon = "+" if is_correct else "x"
        with st.expander(f"{'[OK]' if is_correct else '[MISS]'} Q{i+1}: {q['question'][:80]}..."):
            st.markdown(f"**Your answer:** {q['options'][user_ans] if user_ans is not None else 'Skipped'}")
            if not is_correct:
                st.markdown(f"**Correct answer:** {q['options'][correct_ans]}")
            st.markdown(f"*Category: {q['category']}*")

    # Retry missed
    if missed_indices:
        st.markdown("---")
        if st.button("Retry Missed Questions", use_container_width=True):
            st.session_state["quiz_retry_mode"] = True
            st.session_state["quiz_retry_indices"] = missed_indices
            st.session_state["quiz_retry_pos"] = 0
            st.session_state["quiz_finished"] = False
            for qi in missed_indices:
                st.session_state["quiz_answers"][qi] = None
                st.session_state["quiz_submitted"][qi] = False
            st.rerun()


# ── Main quiz flow ────────────────────────────────────────────────────────────

if st.session_state["quiz_finished"]:
    show_results()
else:
    q_idx = _get_current_q_index()

    if q_idx is None:
        st.session_state["quiz_finished"] = True
        st.rerun()
    else:
        q = questions[q_idx]

        # Progress info
        if st.session_state["quiz_retry_mode"]:
            retry_list = st.session_state["quiz_retry_indices"]
            pos = st.session_state["quiz_retry_pos"]
            current_num = pos + 1
            total_retry = len(retry_list)
            progress_label = f"Retry: Question {current_num} of {total_retry}"
            progress_val = current_num / total_retry
        else:
            current_num = st.session_state["quiz_index"] + 1
            progress_label = f"Question {current_num} of {total_q}"
            progress_val = current_num / total_q

        score = st.session_state["quiz_score"]
        top_cols = st.columns([3, 1])
        with top_cols[0]:
            st.markdown(f"**{progress_label}** | Difficulty: **{current_diff}**")
            st.progress(progress_val)
        with top_cols[1]:
            st.markdown(
                f'<div class="score-badge">Score: {score}</div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # Category tag
        st.markdown(
            f'<span style="background:{ACCENT_BLUE}20; border:1px solid {ACCENT_BLUE}60; '
            f'border-radius:12px; padding:3px 12px; font-size:0.8rem; color:{ACCENT_BLUE};">'
            f'{q["category"]}</span>',
            unsafe_allow_html=True,
        )
        st.markdown("")

        # Visual figure
        if q["visual_fig"] is not None:
            fig = q["visual_fig"]()
            st.plotly_chart(fig, use_container_width=True)

        st.markdown(f'### {q["question"]}')

        already_submitted = st.session_state["quiz_submitted"][q_idx]

        if not already_submitted:
            selected = st.radio(
                "Select your answer:",
                options=list(range(len(q["options"]))),
                format_func=lambda i: q["options"][i],
                key=f"radio_{q_idx}",
                index=None,
            )

            col1, col2 = st.columns([1, 4])
            with col1:
                submit_pressed = st.button("Submit Answer", type="primary",
                                           use_container_width=True,
                                           disabled=selected is None)

            if submit_pressed and selected is not None:
                st.session_state["quiz_answers"][q_idx] = selected
                st.session_state["quiz_submitted"][q_idx] = True
                if selected == q["correct"]:
                    st.session_state["quiz_score"] += 1
                st.rerun()
        else:
            user_ans = st.session_state["quiz_answers"][q_idx]
            correct_ans = q["correct"]
            is_correct = user_ans == correct_ans

            for i, opt in enumerate(q["options"]):
                if i == correct_ans:
                    st.markdown(
                        f'<div style="background:{ACCENT_GREEN}18; border:1px solid {ACCENT_GREEN}; '
                        f'border-radius:8px; padding:8px 14px; margin:4px 0; color:{ACCENT_GREEN};">'
                        f'[OK] {opt}</div>',
                        unsafe_allow_html=True,
                    )
                elif i == user_ans and not is_correct:
                    st.markdown(
                        f'<div style="background:{ACCENT_RED}18; border:1px solid {ACCENT_RED}; '
                        f'border-radius:8px; padding:8px 14px; margin:4px 0; color:{ACCENT_RED};">'
                        f'[X] {opt}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div style="background:#1E223518; border:1px solid #2A2D3E; '
                        f'border-radius:8px; padding:8px 14px; margin:4px 0; color:{TEXT_SECONDARY};">'
                        f'{opt}</div>',
                        unsafe_allow_html=True,
                    )

            if is_correct:
                st.markdown(
                    f'<div class="info-box" style="border-left-color:{ACCENT_GREEN};">'
                    f'<strong>Correct!</strong></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="info-box warn">'
                    f'<strong>Incorrect.</strong> The correct answer is: '
                    f'<em>{q["options"][correct_ans]}</em></div>',
                    unsafe_allow_html=True,
                )

            st.markdown("")
            col1, col2 = st.columns([1, 4])
            with col1:
                if st.button("Next →", type="primary", use_container_width=True):
                    if st.session_state["quiz_retry_mode"]:
                        st.session_state["quiz_retry_pos"] += 1
                        if st.session_state["quiz_retry_pos"] >= len(
                            st.session_state["quiz_retry_indices"]
                        ):
                            st.session_state["quiz_finished"] = True
                    else:
                        st.session_state["quiz_index"] += 1
                        if st.session_state["quiz_index"] >= total_q:
                            st.session_state["quiz_finished"] = True
                    st.rerun()

st.markdown(FOOTER_HTML, unsafe_allow_html=True)
