"""Hand-crafted vibration features + random forest (classical condition-monitoring baseline).

Per channel and window:
  * time domain: RMS, kurtosis, skewness, crest factor, peak-to-peak
  * spectrum: log power in log-spaced frequency bands (Hann window)
  * envelope spectrum: the signal is high-passed (lowest 1/8 of the band removed), demodulated
    with the Hilbert transform, and the log power of the envelope is taken in log-spaced bands.
    Bearing defects show up as impacts that modulate high-frequency resonances, so their
    fault frequencies appear in the envelope spectrum rather than the raw spectrum.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import irfft, rfft
from scipy.signal import hilbert
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


def _band_edges(n_bins: int, n_bands: int) -> np.ndarray:
    """Start indices of log-spaced bands over bins 1..n_bins-1 (DC excluded); duplicates removed."""
    return np.unique(np.round(np.geomspace(1, n_bins - 1, n_bands + 1)[:-1]).astype(int))


def _band_logpower(P: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """P: (..., n_bins) power spectrum -> (..., n_bands) log mean power per band."""
    sums = np.add.reduceat(P, edges, axis=-1)
    widths = np.diff(np.append(edges, P.shape[-1]))
    return np.log10(sums / widths + 1e-12)


def spectral_features(X: np.ndarray, channel_names: list[str], n_bands: int = 24, n_env_bands: int = 16,
                      chunk: int = 256) -> tuple[np.ndarray, list[str]]:
    """X: (N, C, T) windows -> features (N, C * F) float32 and their names."""
    N, C, T = X.shape
    n_bins = T // 2 + 1
    e_spec, e_env = _band_edges(n_bins, n_bands), _band_edges(n_bins, n_env_bands)
    hann = np.hanning(T).astype(np.float32)
    feats = []
    for i in range(0, N, chunk):
        x = X[i:i + chunk].astype(np.float32)
        x = x - x.mean(-1, keepdims=True)
        rms = np.sqrt((x ** 2).mean(-1)) + 1e-12
        time_f = np.stack([np.log10(rms), kurtosis(x, axis=-1), skew(x, axis=-1),
                           np.abs(x).max(-1) / rms, np.log10(np.ptp(x, axis=-1) + 1e-12)], -1)
        F = rfft(x * hann, axis=-1)
        spec_f = _band_logpower(np.abs(F) ** 2, e_spec)
        F[..., : n_bins // 8] = 0                                  # high-pass before demodulation
        env = np.abs(hilbert(irfft(F, n=T, axis=-1), axis=-1))
        env = env - env.mean(-1, keepdims=True)
        env_f = _band_logpower(np.abs(rfft(env * hann, axis=-1)) ** 2, e_env)
        feats.append(np.concatenate([time_f, spec_f, env_f], -1).reshape(len(x), -1))
    per_ch = (["log_rms", "kurtosis", "skewness", "crest", "log_p2p"]
              + [f"spec_band{b}" for b in range(len(e_spec))] + [f"env_band{b}" for b in range(len(e_env))])
    names = [f"{c}:{f}" for c in channel_names for f in per_ch]
    out = np.nan_to_num(np.concatenate(feats).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return out, names


def train_spectral_rf(F_tr: np.ndarray, y_tr: np.ndarray, F_va: np.ndarray | None = None,
                      y_va: np.ndarray | None = None, n_estimators: int = 300, seed: int = 0,
                      verbose: bool = True) -> RandomForestClassifier:
    """Random forest on the features (fixed, standard settings; nothing is tuned on the test set).
    Gradient boosting was tried and dropped: ~1 s per boosting round on ~900 features is too slow for Colab."""
    rf = RandomForestClassifier(n_estimators=n_estimators, max_features="sqrt", min_samples_leaf=2,
                                class_weight="balanced", n_jobs=-1, random_state=seed).fit(F_tr, y_tr)
    if verbose and F_va is not None and len(y_va):
        print(f"validation recordings: macro-F1 {f1_score(y_va, rf.predict(F_va), average='macro'):.3f}")
    return rf


def predict_proba_full(model, F: np.ndarray, n_classes: int) -> np.ndarray:
    """Class probabilities with one column per class index, also if a class was absent in training."""
    P = np.zeros((len(F), n_classes))
    P[:, model.classes_] = model.predict_proba(F)
    return P


def channel_importance(model, F: np.ndarray, y: np.ndarray, feature_names: list[str], n_repeats: int = 2,
                       seed: int = 0) -> "pd.Series":
    """Drop in macro-F1 when all features of one channel are shuffled together (grouped permutation)."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    chans = [n.split(":")[0] for n in feature_names]
    base = f1_score(y, model.predict(F), average="macro")
    out = {}
    for ch in dict.fromkeys(chans):
        cols = [i for i, c in enumerate(chans) if c == ch]
        drops = []
        for _ in range(n_repeats):
            Fp = F.copy()
            Fp[:, cols] = F[rng.permutation(len(F))][:, cols]
            drops.append(base - f1_score(y, model.predict(Fp), average="macro"))
        out[ch] = float(np.mean(drops))
    return pd.Series(out, name="macro_F1_drop").sort_values(ascending=False)
