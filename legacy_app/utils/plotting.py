"""Reusable Plotly figure builders for NeuroEEG Explorer."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional
from utils.style import (
    PLOTLY_LAYOUT, BAND_COLORS, ACCENT_BLUE, ACCENT_GREEN,
    ACCENT_MAGENTA, TEXT_SECONDARY, BG_SECONDARY, GRID_COLOR,
)
from utils.signal_gen import BANDS


def _hex_to_rgba(hex_color: str, alpha: float = 0.15) -> str:
    """Convert hex color to rgba string with given alpha."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def fig_eeg_emg(
    t: np.ndarray,
    eeg: np.ndarray,
    emg: np.ndarray,
    title: str = "EEG + EMG",
    state_labels: list = None,
) -> go.Figure:
    """Dual-trace EEG (top) and EMG (bottom) plot with optional state shading."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.06,
        subplot_titles=["EEG", "EMG"],
    )
    fig.add_trace(go.Scatter(
        x=t, y=eeg, mode="lines",
        line=dict(color=ACCENT_BLUE, width=1), name="EEG", showlegend=False,
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=t, y=emg, mode="lines",
        line=dict(color=ACCENT_GREEN, width=1), name="EMG", showlegend=False,
    ), row=2, col=1)

    # State shading if provided
    if state_labels and len(state_labels) == len(t):
        state_colors = {
            "Awake Exploring": "rgba(0,212,255,0.08)",
            "Quiet Wake": "rgba(0,212,255,0.05)",
            "NREM Sleep": "rgba(255,107,107,0.08)",
            "REM Sleep": "rgba(78,205,196,0.08)",
        }
        prev_state = state_labels[0]
        start_t = t[0]
        for i in range(1, len(state_labels)):
            if state_labels[i] != prev_state or i == len(state_labels) - 1:
                color = state_colors.get(prev_state, "rgba(128,128,128,0.05)")
                for row in [1, 2]:
                    fig.add_vrect(
                        x0=float(start_t), x1=float(t[i]),
                        fillcolor=color, layer="below", line_width=0,
                        row=row, col=1,
                    )
                # Add label at midpoint (EEG row only)
                mid_t = (start_t + t[i]) / 2
                short_name = prev_state.replace("Awake Exploring", "Wake").replace(" Sleep", "")
                fig.add_annotation(
                    x=float(mid_t), y=max(eeg) * 0.9,
                    text=short_name, showarrow=False,
                    font=dict(size=9, color=TEXT_SECONDARY),
                    row=1, col=1,
                )
                prev_state = state_labels[i]
                start_t = t[i]

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        template="plotly_dark",
        font=dict(color="#E8E8E8", family="monospace"),
        height=400,
        margin=dict(l=50, r=20, t=40, b=40),
        title=dict(text=title, font=dict(size=14)),
    )
    fig.update_xaxes(title_text="Time (s)", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, row=2, col=1)
    fig.update_yaxes(title_text="µV", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, row=1, col=1)
    fig.update_yaxes(title_text="µV", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, row=2, col=1)
    # Style subplot titles
    for ann in fig.layout.annotations:
        ann.font.size = 11
        ann.font.color = ACCENT_BLUE
    return fig


def fig_time_series(
    t: np.ndarray,
    signal: np.ndarray,
    title: str = "EEG Signal",
    y_label: str = "Amplitude (µV)",
) -> go.Figure:
    """Time-domain waveform plot."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=signal, mode="lines",
        line=dict(color=ACCENT_BLUE, width=1),
        name="EEG",
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=title, font=dict(size=14)),
        xaxis_title="Time (s)",
        yaxis_title=y_label,
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        height=280,
        showlegend=False,
    )
    return fig


def fig_psd(
    freqs: np.ndarray,
    psd: np.ndarray,
    title: str = "Power Spectral Density",
    max_freq: float = 130.0,
    show_bands: bool = True,
    log_scale: bool = True,
) -> go.Figure:
    """PSD plot with optional shaded frequency bands."""
    fig = go.Figure()

    # Shaded bands
    if show_bands:
        mask = freqs <= max_freq
        y_max = float(np.max(psd[mask])) * 1.5 if log_scale else float(np.max(psd[mask])) * 1.2
        for name, (fmin, fmax) in BANDS.items():
            color = BAND_COLORS.get(name, "#888888")
            fig.add_vrect(
                x0=fmin, x1=min(fmax, max_freq),
                fillcolor=color, opacity=0.08,
                layer="below", line_width=0,
                annotation_text=name, annotation_position="top left",
                annotation=dict(font_size=9, font_color=color),
            )

    fig.add_trace(go.Scatter(
        x=freqs, y=psd, mode="lines",
        line=dict(color=ACCENT_GREEN, width=1.5),
        name="PSD",
    ))
    yaxis_type = "log" if log_scale else "linear"
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=title, font=dict(size=14)),
        xaxis_title="Frequency (Hz)",
        yaxis_title="Power (µV²/Hz)",
        xaxis=dict(range=[0, max_freq], gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(type=yaxis_type, gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        height=300,
        showlegend=False,
    )
    return fig


def fig_psd_overlay(
    freqs: np.ndarray,
    psd_baseline: np.ndarray,
    psd_drug: np.ndarray,
    drug_name: str = "Drug",
    max_freq: float = 130.0,
) -> go.Figure:
    """Overlay baseline vs drug PSD."""
    fig = go.Figure()
    # Shaded bands
    for name, (fmin, fmax) in BANDS.items():
        color = BAND_COLORS.get(name, "#888888")
        fig.add_vrect(
            x0=fmin, x1=min(fmax, max_freq),
            fillcolor=color, opacity=0.06,
            layer="below", line_width=0,
        )
    fig.add_trace(go.Scatter(
        x=freqs, y=psd_baseline, mode="lines",
        line=dict(color=TEXT_SECONDARY, width=1.5, dash="dash"),
        name="Baseline",
    ))
    fig.add_trace(go.Scatter(
        x=freqs, y=psd_drug, mode="lines",
        line=dict(color=ACCENT_MAGENTA, width=2),
        name=drug_name,
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=f"PSD: Baseline vs {drug_name}", font=dict(size=14)),
        xaxis_title="Frequency (Hz)",
        yaxis_title="Power (µV²/Hz)",
        xaxis=dict(range=[0, max_freq], gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(type="log", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        height=350,
        legend=dict(x=0.75, y=0.95),
    )
    return fig


def fig_spectrogram(
    freqs: np.ndarray,
    times: np.ndarray,
    sxx: np.ndarray,
    title: str = "Spectrogram",
    max_freq: float = 130.0,
) -> go.Figure:
    """Time-frequency spectrogram heatmap."""
    mask = freqs <= max_freq
    fig = go.Figure(go.Heatmap(
        x=times,
        y=freqs[mask],
        z=10 * np.log10(sxx[mask, :] + 1e-20),
        colorscale="Viridis",
        colorbar=dict(title=dict(text="dB", font=dict(size=11))),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=title, font=dict(size=14)),
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
        height=300,
    )
    return fig


def fig_band_power_bars(
    band_powers: Dict[str, float],
    title: str = "Band Powers",
    as_percentage: bool = False,
) -> go.Figure:
    """Bar chart of frequency band powers."""
    names = list(band_powers.keys())
    values = list(band_powers.values())
    colors = [BAND_COLORS.get(n, "#888888") for n in names]
    y_label = "Relative Power (%)" if as_percentage else "Power (µV²)"

    fig = go.Figure(go.Bar(
        x=names, y=values,
        marker_color=colors,
        text=[f"{v:.1f}" for v in values],
        textposition="outside",
        textfont=dict(size=10),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=title, font=dict(size=14)),
        yaxis_title=y_label,
        height=300,
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
    )
    return fig


def fig_band_change_bars(
    baseline_powers: Dict[str, float],
    drug_powers: Dict[str, float],
    title: str = "% Change from Baseline",
) -> go.Figure:
    """Bar chart showing % change per band."""
    names = list(baseline_powers.keys())
    changes = []
    for n in names:
        base = baseline_powers.get(n, 1e-10)
        drug = drug_powers.get(n, 0.0)
        changes.append(((drug - base) / max(base, 1e-10)) * 100)
    colors = [ACCENT_GREEN if c >= 0 else ACCENT_MAGENTA for c in changes]

    fig = go.Figure(go.Bar(
        x=names, y=changes,
        marker_color=colors,
        text=[f"{c:+.1f}%" for c in changes],
        textposition="outside",
        textfont=dict(size=10),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=title, font=dict(size=14)),
        yaxis_title="Change (%)",
        height=300,
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
    )
    fig.add_hline(y=0, line_dash="dash", line_color=TEXT_SECONDARY, line_width=1)
    return fig


def fig_radar(
    band_powers: Dict[str, float],
    title: str = "Spectral Fingerprint",
    fill_color: Optional[str] = None,
    line_color: Optional[str] = None,
    baseline_powers: Optional[Dict[str, float]] = None,
) -> go.Figure:
    """Radar/spider chart for spectral fingerprints."""
    categories = list(band_powers.keys())
    values = list(band_powers.values())
    # Normalize to max = 1
    max_val = max(values) if max(values) > 0 else 1
    values_norm = [v / max_val for v in values]
    # Close the polygon
    categories_closed = categories + [categories[0]]
    values_closed = values_norm + [values_norm[0]]

    fig = go.Figure()

    if baseline_powers is not None:
        base_vals = [baseline_powers.get(c, 0) for c in categories]
        base_max = max(base_vals) if max(base_vals) > 0 else 1
        base_norm = [v / base_max for v in base_vals] + [base_vals[0] / base_max]
        fig.add_trace(go.Scatterpolar(
            r=base_norm, theta=categories_closed,
            fill="toself", fillcolor=_hex_to_rgba(TEXT_SECONDARY, 0.08),
            line=dict(color=TEXT_SECONDARY, dash="dash", width=1),
            name="Baseline",
        ))

    fig.add_trace(go.Scatterpolar(
        r=values_closed, theta=categories_closed,
        fill="toself",
        fillcolor=_hex_to_rgba(fill_color or ACCENT_BLUE, 0.15),
        line=dict(color=line_color or ACCENT_BLUE, width=2),
        name=title,
    ))

    fig.update_layout(
        polar=dict(
            bgcolor=BG_SECONDARY,
            radialaxis=dict(visible=True, range=[0, 1.1], gridcolor=GRID_COLOR,
                           tickfont=dict(size=8, color=TEXT_SECONDARY)),
            angularaxis=dict(gridcolor=GRID_COLOR,
                            tickfont=dict(size=10, color=ACCENT_BLUE)),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E8E8E8", family="monospace"),
        title=dict(text=title, font=dict(size=14, color="#E8E8E8")),
        height=350,
        showlegend=baseline_powers is not None,
        legend=dict(x=0.75, y=0.95),
        margin=dict(l=60, r=60, t=50, b=40),
    )
    return fig


def fig_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    title: str = "Confusion Matrix",
) -> go.Figure:
    """Plotly confusion matrix heatmap."""
    # Normalize per row for display
    cm_norm = cm.astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_pct = cm_norm / row_sums * 100

    text = [[f"{cm[i][j]}<br>({cm_pct[i][j]:.0f}%)" for j in range(len(labels))]
            for i in range(len(labels))]

    fig = go.Figure(go.Heatmap(
        z=cm, x=labels, y=labels,
        colorscale=[[0, BG_SECONDARY], [1, ACCENT_BLUE]],
        text=text, texttemplate="%{text}",
        textfont=dict(size=11),
        showscale=False,
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=title, font=dict(size=14)),
        xaxis_title="Predicted",
        yaxis_title="Actual",
        yaxis=dict(autorange="reversed", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        height=400,
    )
    return fig


def fig_time_course(
    timepoints: list,
    band_powers_over_time: Dict[str, list],
    title: str = "Band Power Time Course",
) -> go.Figure:
    """Line chart showing band power changes over post-dose timepoints."""
    fig = go.Figure()
    for band_name, values in band_powers_over_time.items():
        color = BAND_COLORS.get(band_name, "#888888")
        fig.add_trace(go.Scatter(
            x=timepoints, y=values, mode="lines+markers",
            name=band_name,
            line=dict(color=color, width=2),
            marker=dict(size=6),
        ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=title, font=dict(size=14)),
        xaxis_title="Time Post-Dose",
        yaxis_title="Change (%)",
        height=380,
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        legend=dict(x=1.02, y=1, xanchor="left"),
    )
    fig.add_hline(y=0, line_dash="dash", line_color=TEXT_SECONDARY, line_width=1)
    return fig


def fig_dose_response(
    doses: list,
    band_changes_by_dose: Dict[str, list],
    title: str = "Dose-Response",
) -> go.Figure:
    """Line chart showing band power changes across dose levels."""
    fig = go.Figure()
    for band_name, values in band_changes_by_dose.items():
        color = BAND_COLORS.get(band_name, "#888888")
        fig.add_trace(go.Scatter(
            x=doses, y=values, mode="lines+markers",
            name=band_name,
            line=dict(color=color, width=2),
            marker=dict(size=8),
        ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=title, font=dict(size=14)),
        xaxis_title="Dose Level",
        yaxis_title="Change from Baseline (%)",
        height=350,
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        legend=dict(x=1.02, y=1, xanchor="left"),
    )
    fig.add_hline(y=0, line_dash="dash", line_color=TEXT_SECONDARY, line_width=1)
    return fig


def fig_drug_gallery(
    all_drug_powers: Dict[str, Dict[str, float]],
    cols: int = 3,
) -> go.Figure:
    """Grid of small radar charts for all drugs (fingerprint gallery)."""
    drug_names = list(all_drug_powers.keys())
    n_drugs = len(drug_names)
    rows = (n_drugs + cols - 1) // cols

    fig = make_subplots(
        rows=rows, cols=cols,
        subplot_titles=drug_names,
        specs=[[{"type": "polar"} for _ in range(cols)] for _ in range(rows)],
        vertical_spacing=0.08,
        horizontal_spacing=0.06,
    )

    categories = list(BANDS.keys())
    categories_closed = categories + [categories[0]]

    for i, (drug, powers) in enumerate(all_drug_powers.items()):
        row = i // cols + 1
        col = i % cols + 1
        values = [powers.get(c, 0) for c in categories]
        max_val = max(values) if max(values) > 0 else 1
        values_norm = [v / max_val for v in values] + [values[0] / max_val]

        from utils.style import DRUG_COLORS as _DC
        drug_color = _DC.get(drug, ACCENT_BLUE)

        fig.add_trace(
            go.Scatterpolar(
                r=values_norm, theta=categories_closed,
                fill="toself",
                fillcolor=_hex_to_rgba(drug_color, 0.15),
                line=dict(color=drug_color, width=2),
                name=drug, showlegend=False,
            ),
            row=row, col=col,
        )

    fig.update_polars(
        bgcolor=BG_SECONDARY,
        radialaxis=dict(visible=True, range=[0, 1.1], gridcolor=GRID_COLOR,
                       tickfont=dict(size=7, color=TEXT_SECONDARY), showticklabels=False),
        angularaxis=dict(gridcolor=GRID_COLOR,
                        tickfont=dict(size=8, color=ACCENT_BLUE)),
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E8E8E8", family="monospace", size=10),
        height=320 * rows,
        margin=dict(l=40, r=40, t=40, b=20),
        title=dict(text="Drug Fingerprint Gallery", font=dict(size=14, color="#E8E8E8")),
    )
    # Style subplot titles
    for ann in fig.layout.annotations:
        ann.font.size = 11
        ann.font.color = ACCENT_BLUE
    return fig


def fig_similarity_bar(
    similarities: list,
    title: str = "Compound Similarity",
) -> go.Figure:
    """Horizontal bar chart of cosine similarity scores to reference drugs."""
    names = [s[0] for s in similarities]
    scores = [s[1] * 100 for s in similarities]  # convert to %
    from utils.style import DRUG_COLORS as _DC
    colors = [_DC.get(n, ACCENT_BLUE) for n in names]

    fig = go.Figure(go.Bar(
        x=scores, y=names, orientation="h",
        marker_color=colors,
        text=[f"{s:.0f}%" for s in scores],
        textposition="outside",
        textfont=dict(size=10),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=title, font=dict(size=14)),
        xaxis_title="Similarity (%)",
        xaxis=dict(range=[-100, 100], gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, autorange="reversed"),
        height=max(300, len(names) * 30),
    )
    return fig


def fig_feature_importance(
    feature_names: List[str],
    importances: np.ndarray,
    title: str = "Feature Importance",
) -> go.Figure:
    """Horizontal bar chart for feature importance."""
    sorted_idx = np.argsort(importances)
    fig = go.Figure(go.Bar(
        x=importances[sorted_idx],
        y=[feature_names[i] for i in sorted_idx],
        orientation="h",
        marker_color=ACCENT_BLUE,
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=title, font=dict(size=14)),
        xaxis_title="Importance",
        height=max(250, len(feature_names) * 28),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
    )
    return fig
