"""SHAP explanations.

Anomaly model: Kernel SHAP over *sensors*. A coalition keeps some sensors and
replaces the others with their normal-operation value (0 after scaling) for the
whole window; the model output is the anomaly score of the window. The Shapley
value of a sensor is then its contribution to the anomaly score.

CNN: GradientExplainer on the input; |SHAP| summed over time gives per-channel
importance for each fault class.
"""
from __future__ import annotations

import numpy as np
import torch

from windpm.anomaly.lstm_ae import device


def anomaly_shap(model, windows: np.ndarray, nsamples: int = 300, baseline: np.ndarray | None = None,
                 ref: np.ndarray | None = None, top_k: int = 0):
    """windows: (N, T, F) scaled windows to explain. Returns (N, F) SHAP values on the
    last-timestep anomaly score. With ``ref`` (per-sensor normal error level) and ``top_k``
    this is the same score the detector thresholds (mean of the top_k normalised errors)."""
    import shap
    dev = device(); model.eval().to(dev)
    N, T, F = windows.shape
    base = np.zeros(F, np.float32) if baseline is None else baseline.astype(np.float32)
    out = np.zeros((N, F), np.float32)
    r = torch.as_tensor(np.ones(F, np.float32) if ref is None else ref.astype(np.float32), device=dev)
    for n in range(N):
        w = windows[n]

        def f(masks: np.ndarray) -> np.ndarray:
            m = masks.astype(np.float32)[:, None, :]           # (M, 1, F)
            X = m * w[None] + (1 - m) * base[None, None, :]    # (M, T, F)
            res = []
            with torch.no_grad():
                for i in range(0, len(X), 512):
                    xb = torch.from_numpy(X[i:i + 512]).to(dev)
                    z = ((model(xb) - xb)[:, -1] ** 2) / r
                    z = torch.topk(z, top_k, dim=-1).values.mean(-1) if top_k else z.mean(-1)
                    res.append(z.cpu().numpy())
            return np.concatenate(res)

        ex = shap.KernelExplainer(f, np.zeros((1, F)))
        out[n] = ex.shap_values(np.ones((1, F)), nsamples=nsamples, silent=True)[0]
    return out


def top_features(shap_vals: np.ndarray, names: list[str], k: int = 10):
    """Rank sensors by mean SHAP contribution (positive = pushes score up)."""
    import pandas as pd
    s = pd.Series(shap_vals.mean(0), index=names).sort_values(ascending=False)
    return s.head(k)


def cnn_channel_shap(model, X_background: np.ndarray, X_explain: np.ndarray, channel_names: list[str]):
    """Returns DataFrame (channels x classes) of mean |SHAP|."""
    import pandas as pd
    import shap
    dev = device(); model.eval().to(dev)
    ex = shap.GradientExplainer(model, torch.from_numpy(X_background).to(dev))
    sv = ex.shap_values(torch.from_numpy(X_explain).to(dev))
    sv = np.asarray(sv)
    # shap returns either list[classes] of (N,C,T) or array (N,C,T,classes)
    if sv.ndim == 4 and sv.shape[-1] != X_explain.shape[-1]:
        sv = np.moveaxis(sv, -1, 0)
    imp = np.abs(sv).mean(axis=(1, 3))  # (classes, C)
    return pd.DataFrame(imp.T, index=channel_names)
