"""Spectral analysis utilities: PSD, spectrogram, band power extraction."""

import numpy as np
from scipy import signal as scipy_signal
from typing import Dict, Tuple
from utils.signal_gen import BANDS


def compute_psd(
    sig: np.ndarray,
    fs: int,
    nperseg: int = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute PSD using Welch's method.

    Returns (frequencies, psd_values).
    """
    if nperseg is None:
        nperseg = min(len(sig), fs * 2)  # 2-second windows
    freqs, psd = scipy_signal.welch(
        sig, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2
    )
    return freqs, psd


def compute_spectrogram(
    sig: np.ndarray,
    fs: int,
    window_sec: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute spectrogram using scipy.signal.spectrogram.

    Returns (frequencies, times, Sxx power matrix).
    """
    nperseg = int(window_sec * fs)
    noverlap = nperseg // 2
    freqs, times, sxx = scipy_signal.spectrogram(
        sig, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap
    )
    return freqs, times, sxx


def extract_band_powers(
    freqs: np.ndarray,
    psd: np.ndarray,
    bands: Dict[str, tuple] = None,
) -> Dict[str, float]:
    """Extract absolute power in each frequency band from PSD."""
    if bands is None:
        bands = BANDS
    powers = {}
    freq_res = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    for name, (fmin, fmax) in bands.items():
        mask = (freqs >= fmin) & (freqs <= fmax)
        powers[name] = np.sum(psd[mask]) * freq_res
    return powers


def extract_relative_band_powers(
    freqs: np.ndarray,
    psd: np.ndarray,
    bands: Dict[str, tuple] = None,
) -> Dict[str, float]:
    """Extract relative (%) power in each frequency band."""
    abs_powers = extract_band_powers(freqs, psd, bands)
    total = sum(abs_powers.values())
    if total == 0:
        return {k: 0.0 for k in abs_powers}
    return {k: v / total * 100 for k, v in abs_powers.items()}


def spectral_edge_frequency(
    freqs: np.ndarray, psd: np.ndarray, percent: float = 95.0
) -> float:
    """Frequency below which `percent`% of total power resides."""
    cumulative = np.cumsum(psd)
    total = cumulative[-1]
    idx = np.searchsorted(cumulative, total * percent / 100.0)
    return freqs[min(idx, len(freqs) - 1)]


def signal_entropy(sig: np.ndarray, bins: int = 50) -> float:
    """Compute Shannon entropy of the signal amplitude distribution."""
    hist, _ = np.histogram(sig, bins=bins, density=True)
    hist = hist[hist > 0]
    return -np.sum(hist * np.log2(hist)) * (sig.max() - sig.min()) / bins


def theta_delta_ratio(band_powers: Dict[str, float]) -> float:
    """Compute Theta/Delta power ratio (useful for sleep staging)."""
    delta = band_powers.get("Delta", 1e-10)
    theta = band_powers.get("Theta", 0.0)
    return theta / max(delta, 1e-10)
