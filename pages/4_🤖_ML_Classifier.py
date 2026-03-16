"""Module 4 — AI Sleep Scoring & Drug Classification.

Train ML classifiers on synthetic EEG epochs to distinguish vigilance states
(Wake, NREM, REM) and drug conditions (Stimulant, Sedative, Psychedelic, Antipsychotic).
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from utils.style import (
    inject_css, ACCENT_BLUE, ACCENT_GREEN, ACCENT_MAGENTA,
    ACCENT_ORANGE, TEXT_SECONDARY, TEXT_PRIMARY, BG_CARD, BG_SECONDARY,
    GRID_COLOR, PLOTLY_LAYOUT, BAND_COLORS, FOOTER_HTML,
)
from utils.ml_models import (
    generate_dataset, generate_sleep_dataset, generate_drug_dataset,
    train_classifier, run_cross_validation, run_all_models,
    extract_features, extract_sleep_features, extract_drug_features,
    FEATURE_NAMES, SLEEP_FEATURE_NAMES, DRUG_FEATURE_NAMES,
    CLASS_PROFILES, SLEEP_CLASS_PROFILES, DRUG_CLASS_PROFILES,
)
from utils.plotting import fig_confusion_matrix, fig_feature_importance
from utils.signal_gen import generate_eeg, generate_emg

# ── Page config & CSS ─────────────────────────────────────────────────────────
st.markdown(inject_css(), unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<h1 class="glow-header">🤖 AI Sleep Scoring & Drug Classification</h1>', unsafe_allow_html=True)
st.markdown(
    f'<p style="color:{TEXT_SECONDARY}; font-family:monospace;">'
    "Train classifiers on synthetic EEG epochs for automated vigilance state "
    "scoring and pharmacological compound classification."
    "</p>",
    unsafe_allow_html=True,
)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### How It Works")
    st.markdown(
        "This module demonstrates ML-based EEG analysis — the core technology "
        "behind automated sleep scoring tools (AccuSleep, SPINDLE) and pharma "
        "platforms."
    )

    with st.expander("Feature Engineering", expanded=False):
        st.markdown("""
**Why features matter:** Raw EEG signals are high-dimensional and noisy.
Feature extraction compresses each epoch into a small set of informative numbers.

**Key discriminative features:**
- **Theta/Delta ratio** separates REM from NREM (both have low EMG, but REM has high theta)
- **EMG RMS** separates Wake from Sleep (muscle tone drops during sleep)
- **Beta power** elevated by benzodiazepines vs. suppressed by antipsychotics
- **Gamma power** differentiates drug classes (high for ketamine/psilocybin, low for haloperidol)
""")

    with st.expander("Cross-Validation", expanded=False):
        st.markdown("""
**K-fold cross-validation** prevents overfitting to one train/test split.

The data is split into K equal folds. The model trains on K-1 folds and
tests on the held-out fold, rotating through all folds. The final accuracy
is the average across all folds.

In real preclinical studies, you would use **leave-one-animal-out** CV to
ensure the model generalizes across subjects.
""")

    with st.expander("Model Guide", expanded=False):
        st.markdown("""
| Model | Strengths | Watch out for |
|-------|-----------|---------------|
| **Random Forest** | Robust, feature importance, handles non-linearity | Can overfit with too many trees |
| **SVM (RBF)** | Excellent in high-D space | Sensitive to scaling (handled) |
| **Logistic Regression** | Fast, interpretable | Assumes linear separability |
| **k-NN** | Simple, no training | Slow prediction, curse of dimensionality |

Random Forest typically wins on tabular EEG features — its ensemble
averaging reduces variance while capturing non-linear class boundaries.
""")

# ── Main tabs ─────────────────────────────────────────────────────────────────
tab_sleep, tab_drug = st.tabs([
    "Vigilance State Scoring",
    "Drug Class Prediction",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB A — Vigilance State Scoring
# ══════════════════════════════════════════════════════════════════════════════
with tab_sleep:
    st.markdown(
        '<div class="info-box">'
        "Automated sleep scoring replaces hours of manual annotation. "
        "Tools like AccuSleep and SPINDLE use similar ML approaches in real labs. "
        "This tab generates synthetic Wake/NREM/REM epochs with EEG + EMG features."
        "</div>",
        unsafe_allow_html=True,
    )

    # ── Dataset generation ────────────────────────────────────────────────────
    st.subheader("1 - Generate Sleep Epochs")
    col_s1, col_s2 = st.columns([2, 1])
    with col_s1:
        n_sleep = st.slider(
            "Epochs per class", 50, 200, 100, 10,
            key="n_sleep",
            help="Number of synthetic EEG+EMG epochs per class (Wake, NREM, REM).",
        )
    with col_s2:
        st.markdown(
            f'<div class="info-box" style="margin-top:0.5rem;">'
            f'<b>Classes (3):</b> Wake, NREM, REM<br>'
            f'<b>Features:</b> Band powers + EMG RMS + ratios</div>',
            unsafe_allow_html=True,
        )

    if st.button("Generate Sleep Dataset", type="primary", use_container_width=True, key="gen_sleep"):
        with st.spinner("Generating sleep epochs..."):
            df_s, labels_s, names_s = generate_sleep_dataset(n_sleep)
            st.session_state["sleep_df"] = df_s
            st.session_state["sleep_labels"] = labels_s
            st.session_state["sleep_names"] = names_s
        st.success(f"Dataset: **{len(df_s)}** epochs x **{len(SLEEP_FEATURE_NAMES)}** features")

    if "sleep_df" in st.session_state:
        df_s = st.session_state["sleep_df"]
        labels_s = st.session_state["sleep_labels"]
        names_s = st.session_state["sleep_names"]

        # ── Feature distributions ─────────────────────────────────────────────
        st.subheader("2 - Feature Distributions")
        df_plot = df_s.copy()
        df_plot["Class"] = [names_s[l] for l in labels_s]

        # Key 2D scatter showing why features matter
        feat_x = st.selectbox("X-axis feature", SLEEP_FEATURE_NAMES,
                              index=SLEEP_FEATURE_NAMES.index("Theta/Delta Ratio"), key="sleep_fx")
        feat_y = st.selectbox("Y-axis feature", SLEEP_FEATURE_NAMES,
                              index=SLEEP_FEATURE_NAMES.index("EMG RMS"), key="sleep_fy")

        fig_sc = px.scatter(
            df_plot, x=feat_x, y=feat_y, color="Class",
            opacity=0.6, height=400,
            title=f"Feature Space: {feat_x} vs {feat_y}",
        )
        fig_sc.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=BG_SECONDARY,
            font=dict(color=TEXT_PRIMARY, family="monospace"),
        )
        st.plotly_chart(fig_sc, use_container_width=True)

        st.markdown(
            '<div class="info-box">'
            "<b>Why these features?</b> Theta/Delta ratio separates REM (high theta) from NREM "
            "(high delta). EMG RMS separates Wake (high muscle tone) from sleep states. "
            "Together, these two features alone can achieve reasonable classification."
            "</div>",
            unsafe_allow_html=True,
        )

        # ── Train model ───────────────────────────────────────────────────────
        st.subheader("3 - Train Classifier")
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            model_sleep = st.selectbox("Model", ["Random Forest", "SVM", "Logistic Regression", "k-NN"],
                                       key="sleep_model")
        with col_m2:
            train_pct_s = st.slider("Training %", 60, 90, 75, 5, key="sleep_train_pct")

        if st.button("Train Sleep Classifier", type="primary", use_container_width=True, key="train_sleep"):
            test_sz = round(1.0 - train_pct_s / 100.0, 2)
            with st.spinner(f"Training {model_sleep}..."):
                result_s = train_classifier(df_s.values, labels_s, model_name=model_sleep, test_size=test_sz)
                st.session_state["sleep_result"] = result_s
                st.session_state["sleep_model_name"] = model_sleep

        if "sleep_result" in st.session_state:
            result_s = st.session_state["sleep_result"]

            st.subheader("4 - Results")
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Accuracy", f"{result_s['accuracy']:.1%}")
            mc2.metric("Test Samples", int(len(result_s["y_test"])))
            mc3.metric("Model", st.session_state["sleep_model_name"])

            col_cm, col_fi = st.columns(2)
            with col_cm:
                fig_cm = fig_confusion_matrix(result_s["confusion_matrix"], names_s, title="Confusion Matrix")
                st.plotly_chart(fig_cm, use_container_width=True)
            with col_fi:
                if result_s["feature_importance"] is not None:
                    fig_fi = fig_feature_importance(SLEEP_FEATURE_NAMES, result_s["feature_importance"],
                                                   title="Feature Importance")
                    st.plotly_chart(fig_fi, use_container_width=True)
                else:
                    st.info("Feature importance is only available for Random Forest.")

            # ── Cross-validation ──────────────────────────────────────────────
            st.subheader("5 - Cross-Validation")
            if st.button("Run 5-Fold CV", key="cv_sleep"):
                with st.spinner("Running cross-validation..."):
                    scores, mean_acc, std_acc = run_cross_validation(
                        df_s.values, labels_s, model_name=st.session_state["sleep_model_name"],
                    )
                    st.session_state["sleep_cv"] = (scores, mean_acc, std_acc)

            if "sleep_cv" in st.session_state:
                scores, mean_acc, std_acc = st.session_state["sleep_cv"]
                fig_cv = go.Figure(go.Bar(
                    x=[f"Fold {i+1}" for i in range(len(scores))],
                    y=scores,
                    marker_color=[ACCENT_BLUE] * len(scores),
                    text=[f"{s:.1%}" for s in scores],
                    textposition="outside",
                ))
                fig_cv.add_hline(y=mean_acc, line_dash="dash", line_color=ACCENT_GREEN,
                                annotation_text=f"Mean: {mean_acc:.1%} ± {std_acc:.1%}")
                fig_cv.update_layout(**PLOTLY_LAYOUT, title="5-Fold Cross-Validation",
                                    yaxis_title="Accuracy", yaxis=dict(range=[0, 1.15], gridcolor=GRID_COLOR),
                                    height=300)
                st.plotly_chart(fig_cv, use_container_width=True)

            # ── Model comparison ──────────────────────────────────────────────
            st.subheader("6 - Model Comparison")
            if st.button("Compare All Models", key="compare_sleep"):
                with st.spinner("Training all 4 models..."):
                    comparisons = run_all_models(df_s.values, labels_s,
                                                test_size=round(1.0 - train_pct_s / 100.0, 2))
                    st.session_state["sleep_compare"] = comparisons

            if "sleep_compare" in st.session_state:
                comp = st.session_state["sleep_compare"]
                model_names = list(comp.keys())
                accs = [comp[m]["accuracy"] for m in model_names]
                best_idx = int(np.argmax(accs))
                colors = [ACCENT_GREEN if i == best_idx else ACCENT_BLUE for i in range(len(model_names))]

                fig_comp = go.Figure(go.Bar(
                    x=model_names, y=accs, marker_color=colors,
                    text=[f"{a:.1%}" for a in accs], textposition="outside",
                ))
                fig_comp.update_layout(**PLOTLY_LAYOUT, title="Model Accuracy Comparison",
                                      yaxis=dict(range=[0, 1.15], gridcolor=GRID_COLOR), height=320)
                st.plotly_chart(fig_comp, use_container_width=True)
                st.markdown(
                    f'<div class="info-box">'
                    f"<b>Best model:</b> {model_names[best_idx]} ({accs[best_idx]:.1%}). "
                    f"Random Forest typically wins on tabular EEG features because its ensemble "
                    f"of decision trees captures non-linear band power interactions."
                    f"</div>",
                    unsafe_allow_html=True,
                )


# ══════════════════════════════════════════════════════════════════════════════
# TAB B — Drug Class Prediction
# ══════════════════════════════════════════════════════════════════════════════
with tab_drug:
    st.markdown(
        '<div class="info-box magenta">'
        "This mimics platforms which uses ML classifiers "
        "trained on databases of reference drugs to predict therapeutic applications "
        "of novel compounds from their EEG spectral fingerprints."
        "</div>",
        unsafe_allow_html=True,
    )

    st.subheader("1 - Generate Drug Epochs")
    col_d1, col_d2 = st.columns([2, 1])
    with col_d1:
        n_drug = st.slider(
            "Epochs per class", 50, 200, 100, 10, key="n_drug",
        )
    with col_d2:
        st.markdown(
            f'<div class="info-box" style="margin-top:0.5rem;">'
            f'<b>Classes (5):</b> Vehicle, Stimulant, Sedative, Psychedelic, Antipsychotic</div>',
            unsafe_allow_html=True,
        )

    if st.button("Generate Drug Dataset", type="primary", use_container_width=True, key="gen_drug"):
        with st.spinner("Generating drug epochs..."):
            df_d, labels_d, names_d = generate_drug_dataset(n_drug)
            st.session_state["drug_df"] = df_d
            st.session_state["drug_labels"] = labels_d
            st.session_state["drug_names"] = names_d
        st.success(f"Dataset: **{len(df_d)}** epochs x **{len(DRUG_FEATURE_NAMES)}** features")

    if "drug_df" in st.session_state:
        df_d = st.session_state["drug_df"]
        labels_d = st.session_state["drug_labels"]
        names_d = st.session_state["drug_names"]

        # ── Feature distributions ─────────────────────────────────────────────
        st.subheader("2 - Feature Space")
        df_dplot = df_d.copy()
        df_dplot["Class"] = [names_d[l] for l in labels_d]

        feat_dx = st.selectbox("X-axis", DRUG_FEATURE_NAMES,
                               index=DRUG_FEATURE_NAMES.index("Beta Power"), key="drug_fx")
        feat_dy = st.selectbox("Y-axis", DRUG_FEATURE_NAMES,
                               index=DRUG_FEATURE_NAMES.index("Gamma High Power"), key="drug_fy")

        fig_dsc = px.scatter(
            df_dplot, x=feat_dx, y=feat_dy, color="Class",
            opacity=0.6, height=400,
            title=f"Drug Feature Space: {feat_dx} vs {feat_dy}",
        )
        fig_dsc.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=BG_SECONDARY,
            font=dict(color=TEXT_PRIMARY, family="monospace"),
        )
        st.plotly_chart(fig_dsc, use_container_width=True)

        # ── Train model ───────────────────────────────────────────────────────
        st.subheader("3 - Train Drug Classifier")
        col_dm1, col_dm2 = st.columns(2)
        with col_dm1:
            model_drug = st.selectbox("Model", ["Random Forest", "SVM", "Logistic Regression", "k-NN"],
                                      key="drug_model")
        with col_dm2:
            train_pct_d = st.slider("Training %", 60, 90, 75, 5, key="drug_train_pct")

        if st.button("Train Drug Classifier", type="primary", use_container_width=True, key="train_drug"):
            test_sz = round(1.0 - train_pct_d / 100.0, 2)
            with st.spinner(f"Training {model_drug}..."):
                result_d = train_classifier(df_d.values, labels_d, model_name=model_drug, test_size=test_sz)
                st.session_state["drug_result"] = result_d
                st.session_state["drug_model_name"] = model_drug

        if "drug_result" in st.session_state:
            result_d = st.session_state["drug_result"]

            st.subheader("4 - Results")
            md1, md2, md3 = st.columns(3)
            md1.metric("Accuracy", f"{result_d['accuracy']:.1%}")
            md2.metric("Test Samples", int(len(result_d["y_test"])))
            md3.metric("Model", st.session_state["drug_model_name"])

            col_cm2, col_fi2 = st.columns(2)
            with col_cm2:
                fig_cm2 = fig_confusion_matrix(result_d["confusion_matrix"], names_d, title="Confusion Matrix")
                st.plotly_chart(fig_cm2, use_container_width=True)
            with col_fi2:
                if result_d["feature_importance"] is not None:
                    fig_fi2 = fig_feature_importance(DRUG_FEATURE_NAMES, result_d["feature_importance"],
                                                    title="Feature Importance")
                    st.plotly_chart(fig_fi2, use_container_width=True)
                else:
                    st.info("Feature importance is only available for Random Forest.")

            # ── Blind test ────────────────────────────────────────────────────
            st.subheader("5 - Blind Test")
            st.markdown(
                f'<p style="color:{TEXT_SECONDARY};">Generate a random drug epoch. '
                f"Can you guess the drug class before the model reveals its prediction?</p>",
                unsafe_allow_html=True,
            )

            if st.button("Generate Blind Epoch", type="primary", key="blind_drug"):
                rng = np.random.default_rng()
                true_idx = int(rng.integers(0, len(names_d)))
                profile = list(DRUG_CLASS_PROFILES.values())[true_idx]
                noisy_profile = {
                    k: max(0.01, v + np.random.normal(0, v * 0.15))
                    for k, v in profile.items()
                }
                _, sig_ep = generate_eeg(noisy_profile, duration=2.0, fs=512, seed=None)
                feats_ep = extract_drug_features(sig_ep, 512)

                scaler = result_d["scaler"]
                model = result_d["model"]
                feats_scaled = scaler.transform(feats_ep.reshape(1, -1))
                pred_idx = int(model.predict(feats_scaled)[0])
                proba = model.predict_proba(feats_scaled)[0]

                st.session_state["blind_epoch"] = {
                    "true_class": names_d[true_idx],
                    "pred_class": names_d[pred_idx],
                    "proba": proba,
                    "correct": pred_idx == true_idx,
                }

            if "blind_epoch" in st.session_state:
                ep = st.session_state["blind_epoch"]
                badge_color = ACCENT_GREEN if ep["correct"] else ACCENT_MAGENTA
                badge_text = "CORRECT" if ep["correct"] else "INCORRECT"

                bc1, bc2, bc3 = st.columns(3)
                bc1.metric("True Class", ep["true_class"])
                bc2.metric("Predicted", ep["pred_class"])
                bc3.markdown(
                    f'<div style="text-align:center; padding-top:0.8rem;">'
                    f'<span class="score-badge" style="border-color:{badge_color}; '
                    f'color:{badge_color};">{badge_text}</span></div>',
                    unsafe_allow_html=True,
                )

                fig_conf = go.Figure(go.Bar(
                    x=names_d, y=ep["proba"],
                    marker_color=[ACCENT_GREEN if i == np.argmax(ep["proba"]) else ACCENT_BLUE
                                  for i in range(len(names_d))],
                    text=[f"{p:.1%}" for p in ep["proba"]],
                    textposition="outside",
                ))
                fig_conf.update_layout(**PLOTLY_LAYOUT, title="Prediction Confidence",
                                      yaxis=dict(range=[0, 1.15], gridcolor=GRID_COLOR), height=300)
                st.plotly_chart(fig_conf, use_container_width=True)

            # ── Model comparison ──────────────────────────────────────────────
            st.subheader("6 - Model Comparison")
            if st.button("Compare All Models", key="compare_drug"):
                with st.spinner("Training all 4 models..."):
                    comparisons_d = run_all_models(df_d.values, labels_d,
                                                   test_size=round(1.0 - train_pct_d / 100.0, 2))
                    st.session_state["drug_compare"] = comparisons_d

            if "drug_compare" in st.session_state:
                comp_d = st.session_state["drug_compare"]
                model_ns = list(comp_d.keys())
                accs_d = [comp_d[m]["accuracy"] for m in model_ns]
                best_i = int(np.argmax(accs_d))
                colors_d = [ACCENT_GREEN if i == best_i else ACCENT_BLUE for i in range(len(model_ns))]

                fig_comp_d = go.Figure(go.Bar(
                    x=model_ns, y=accs_d, marker_color=colors_d,
                    text=[f"{a:.1%}" for a in accs_d], textposition="outside",
                ))
                fig_comp_d.update_layout(**PLOTLY_LAYOUT, title="Model Accuracy Comparison",
                                        yaxis=dict(range=[0, 1.15], gridcolor=GRID_COLOR), height=320)
                st.plotly_chart(fig_comp_d, use_container_width=True)

st.markdown(FOOTER_HTML, unsafe_allow_html=True)
