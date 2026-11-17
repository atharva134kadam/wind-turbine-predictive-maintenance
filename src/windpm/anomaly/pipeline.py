"""Shared scoring/thresholding/evaluation loop for CARE events.

Scoring (tuned on CARE Wind Farm A):
* the model gives a reconstruction error per sensor, shape (T, F)
* each sensor's error is divided by that turbine's normal error level for the sensor
  (99th percentile on held-out normal data), so every sensor is on the same scale
* the anomaly score is the mean of the ``top_k`` largest normalised errors: a fault usually
  shows in one or two sensors, and averaging over all ~50 sensors dilutes it
* optional rolling-mean smoothing, then a per-turbine percentile threshold and persistence rule
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from windpm.anomaly import evaluate as ev


def val_part(p, frac: float = 0.1):
    """Last ``frac`` of the turbine's normal history (held out from training)."""
    return p.X_train[int(len(p.X_train) * (1 - frac)):]


def train_part(p, frac: float = 0.1):
    return p.X_train[: int(len(p.X_train) * (1 - frac))]


def aggregate(E: np.ndarray, ref: np.ndarray, top_k: int = 3, smooth: int = 1) -> np.ndarray:
    Z = E / ref
    s = np.sort(Z, axis=1)[:, -top_k:].mean(1) if top_k else Z.mean(1)
    if smooth > 1:
        s = pd.Series(s).rolling(smooth, min_periods=1).mean().to_numpy()
    return s


def run_events(events: dict, feature_scorer: Callable[[np.ndarray], np.ndarray], *, warmup: int = 0,
               percentile: float = 95.0, persist: int = 1, crit_threshold: int = 72,
               top_k: int = 3, smooth: int = 1, cache: dict | None = None):
    """Score every event's prediction period and evaluate.

    feature_scorer: X (T, F) -> per-sensor reconstruction error (T, F).
    cache: optional dict reused across calls to avoid re-running the model.
    Returns (summary dict, per-event DataFrame, scores DataFrame, per-event sensor refs)."""
    cache = {} if cache is None else cache
    res, rows, refs = [], [], {}
    for e, p in events.items():
        if e not in cache:
            cache[e] = (feature_scorer(val_part(p))[warmup:], feature_scorer(p.X_test))
        Ev, Et = cache[e]
        ref = np.percentile(Ev, 99, axis=0) + 1e-6
        refs[e] = ref
        sv, s = aggregate(Ev, ref, top_k, smooth), aggregate(Et, ref, top_k, smooth)
        thr = ev.threshold_from_normal(sv, percentile)
        pred = ev.persistence(s > thr, persist)
        res.append(ev.evaluate_event(e, p.is_anomaly, p.time, pred, p.y_test, p.normal_test,
                                     p.event_start, p.event_end, crit_threshold))
        rows.append(pd.DataFrame({"event_id": e, "time": p.time, "score": s, "threshold": thr, "pred": pred,
                                  "y": p.y_test, "normal": p.normal_test, "is_anomaly": p.is_anomaly}))
    return ev.summarize(res), pd.DataFrame([r.__dict__ for r in res]), pd.concat(rows, ignore_index=True), refs
