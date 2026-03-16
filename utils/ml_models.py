"""Machine learning utilities for EEG classification."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from utils.signal_gen import (
    generate_eeg, generate_emg, PRESETS, apply_drug_effect, BANDS, EMG_PROFILES,
)
from utils.spectral import (
    compute_psd, extract_band_powers, spectral_edge_frequency, signal_entropy,
    theta_delta_ratio,
)

# ── Vigilance state scoring classes ──────────────────────────────────────────
SLEEP_CLASS_PROFILES = {
    "Wake": PRESETS["Awake Exploring"],
    "NREM": PRESETS["NREM Sleep"],
    "REM": PRESETS["REM Sleep"],
}

# ── Drug classification classes ──────────────────────────────────────────────
DRUG_CLASS_PROFILES = {
    "Vehicle": apply_drug_effect(PRESETS["Quiet Wake"], "Vehicle", "Medium"),
    "Stimulant": apply_drug_effect(PRESETS["Quiet Wake"], "Amphetamine", "Medium"),
    "Sedative": apply_drug_effect(PRESETS["Quiet Wake"], "Diazepam", "Medium"),
    "Psychedelic": apply_drug_effect(PRESETS["Quiet Wake"], "Psilocybin", "Medium"),
    "Antipsychotic": apply_drug_effect(PRESETS["Quiet Wake"], "Haloperidol", "Medium"),
}

# Legacy combined profiles (backwards compatibility)
CLASS_PROFILES = {
    "Wake": PRESETS["Awake Exploring"],
    "NREM": PRESETS["NREM Sleep"],
    "REM": PRESETS["REM Sleep"],
    "Drug-A (Ketamine)": apply_drug_effect(PRESETS["Quiet Wake"], "Ketamine", "Medium"),
    "Drug-B (Diazepam)": apply_drug_effect(PRESETS["Quiet Wake"], "Diazepam", "Medium"),
}

FEATURE_NAMES = [
    "Delta Power", "Theta Power", "Alpha Power",
    "Beta Power", "Gamma Low Power", "Gamma High Power",
    "Theta/Delta Ratio", "Spectral Edge 95%", "Signal Entropy",
    "Total Power", "Beta/Theta Ratio",
]

# Extended feature set for sleep scoring (includes EMG)
SLEEP_FEATURE_NAMES = FEATURE_NAMES + ["EMG RMS"]

# Drug classification feature set (spectral ratios)
DRUG_FEATURE_NAMES = [
    "Delta Power", "Theta Power", "Alpha Power",
    "Beta Power", "Gamma Low Power", "Gamma High Power",
    "Theta/Delta Ratio", "Spectral Edge 95%", "Signal Entropy",
    "Total Power", "Beta/Theta Ratio",
    "Spectral Centroid",
]


def extract_features(sig: np.ndarray, fs: int) -> np.ndarray:
    """Extract feature vector from a single EEG epoch."""
    freqs, psd = compute_psd(sig, fs)
    bp = extract_band_powers(freqs, psd)

    features = [
        bp.get("Delta", 0),
        bp.get("Theta", 0),
        bp.get("Alpha", 0),
        bp.get("Beta", 0),
        bp.get("Gamma Low", 0),
        bp.get("Gamma High", 0),
        theta_delta_ratio(bp),
        spectral_edge_frequency(freqs, psd),
        signal_entropy(sig),
        sum(bp.values()),
        bp.get("Beta", 0) / max(bp.get("Theta", 1e-10), 1e-10),
    ]
    return np.array(features)


def extract_sleep_features(eeg_sig: np.ndarray, emg_sig: np.ndarray, fs: int) -> np.ndarray:
    """Extract feature vector for sleep scoring (EEG + EMG RMS)."""
    base_feats = extract_features(eeg_sig, fs)
    emg_rms = float(np.sqrt(np.mean(emg_sig ** 2)))
    return np.append(base_feats, emg_rms)


def extract_drug_features(sig: np.ndarray, fs: int) -> np.ndarray:
    """Extract feature vector for drug classification (includes spectral centroid)."""
    base_feats = extract_features(sig, fs)
    freqs, psd = compute_psd(sig, fs)
    # Spectral centroid
    total = np.sum(psd)
    centroid = float(np.sum(freqs * psd) / max(total, 1e-10))
    return np.append(base_feats, centroid)


def generate_dataset(
    n_per_class: int = 100,
    fs: int = 512,
    epoch_duration: float = 2.0,
) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """Generate synthetic EEG dataset with extracted features.

    Returns (feature_dataframe, labels_array, class_names).
    """
    all_features = []
    all_labels = []
    class_names = list(CLASS_PROFILES.keys())

    for class_idx, (class_name, profile) in enumerate(CLASS_PROFILES.items()):
        for i in range(n_per_class):
            # Add per-epoch variability
            noisy_profile = {
                k: max(0.01, v + np.random.normal(0, v * 0.15))
                for k, v in profile.items()
            }
            _, sig = generate_eeg(
                noisy_profile, duration=epoch_duration, fs=fs,
                noise_level=0.05, seed=None,
            )
            feats = extract_features(sig, fs)
            all_features.append(feats)
            all_labels.append(class_idx)

    df = pd.DataFrame(all_features, columns=FEATURE_NAMES)
    labels = np.array(all_labels)
    return df, labels, class_names


def generate_sleep_dataset(
    n_per_class: int = 100,
    fs: int = 512,
    epoch_duration: float = 2.0,
) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """Generate synthetic sleep-scoring dataset (Wake/NREM/REM) with EMG features."""
    all_features = []
    all_labels = []
    class_names = list(SLEEP_CLASS_PROFILES.keys())

    for class_idx, (class_name, profile) in enumerate(SLEEP_CLASS_PROFILES.items()):
        # Map to EMG profile name
        emg_state_map = {"Wake": "Awake Exploring", "NREM": "NREM Sleep", "REM": "REM Sleep"}
        emg_state = emg_state_map.get(class_name, "Custom")

        for i in range(n_per_class):
            noisy_profile = {
                k: max(0.01, v + np.random.normal(0, v * 0.15))
                for k, v in profile.items()
            }
            _, sig = generate_eeg(
                noisy_profile, duration=epoch_duration, fs=fs,
                noise_level=0.05, seed=None,
            )
            emg_sig = generate_emg(emg_state, duration=epoch_duration, fs=fs, seed=None)
            feats = extract_sleep_features(sig, emg_sig, fs)
            all_features.append(feats)
            all_labels.append(class_idx)

    df = pd.DataFrame(all_features, columns=SLEEP_FEATURE_NAMES)
    labels = np.array(all_labels)
    return df, labels, class_names


def generate_drug_dataset(
    n_per_class: int = 100,
    fs: int = 512,
    epoch_duration: float = 2.0,
) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """Generate synthetic drug classification dataset."""
    all_features = []
    all_labels = []
    class_names = list(DRUG_CLASS_PROFILES.keys())

    for class_idx, (class_name, profile) in enumerate(DRUG_CLASS_PROFILES.items()):
        for i in range(n_per_class):
            noisy_profile = {
                k: max(0.01, v + np.random.normal(0, v * 0.15))
                for k, v in profile.items()
            }
            _, sig = generate_eeg(
                noisy_profile, duration=epoch_duration, fs=fs,
                noise_level=0.05, seed=None,
            )
            feats = extract_drug_features(sig, fs)
            all_features.append(feats)
            all_labels.append(class_idx)

    df = pd.DataFrame(all_features, columns=DRUG_FEATURE_NAMES)
    labels = np.array(all_labels)
    return df, labels, class_names


def run_cross_validation(
    X: np.ndarray,
    y: np.ndarray,
    model_name: str = "Random Forest",
    n_folds: int = 5,
) -> Tuple[np.ndarray, float, float]:
    """Run stratified k-fold cross-validation. Returns (fold_scores, mean, std)."""
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "SVM": SVC(kernel="rbf", probability=True, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "k-NN": KNeighborsClassifier(n_neighbors=5),
    }
    clf = models.get(model_name, models["Random Forest"])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X_scaled, y, cv=cv, scoring="accuracy")
    return scores, float(scores.mean()), float(scores.std())


def run_all_models(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.25,
) -> Dict:
    """Train all 4 models and return comparison results."""
    model_names = ["Random Forest", "SVM", "Logistic Regression", "k-NN"]
    results = {}
    for name in model_names:
        res = train_classifier(X, y, model_name=name, test_size=test_size)
        results[name] = {
            "accuracy": res["accuracy"],
            "confusion_matrix": res["confusion_matrix"],
        }
    return results


def train_classifier(
    X: np.ndarray,
    y: np.ndarray,
    model_name: str = "Random Forest",
    test_size: float = 0.25,
) -> dict:
    """Train a classifier and return results dict."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y,
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1,
        ),
        "SVM": SVC(kernel="rbf", probability=True, random_state=42),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42,
        ),
        "k-NN": KNeighborsClassifier(n_neighbors=5),
    }

    clf = models.get(model_name, models["Random Forest"])
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)
    y_proba = clf.predict_proba(X_test_s) if hasattr(clf, "predict_proba") else None

    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    result = {
        "model": clf,
        "scaler": scaler,
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "classification_report": report,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "X_test": X_test_s,
        "feature_importance": None,
    }

    if model_name == "Random Forest":
        result["feature_importance"] = clf.feature_importances_

    return result
