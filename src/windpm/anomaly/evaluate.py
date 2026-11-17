"""Thresholding, persistence, and CARE-style evaluation of anomaly scores.

The CARE score here follows the description in Gück et al. (2024): Coverage
(pointwise F0.5 on anomaly events), Accuracy (true-negative rate on normal
events), Earliness (weighted detection in the early part of the event window),
Reliability (event-level F0.5 using a criticality counter). It is an
approximation for internal comparison; report the official score from the
``energy-fault-detector`` package if you need exact benchmark numbers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def threshold_from_normal(scores: np.ndarray, percentile: float = 99.0) -> float:
    return float(np.percentile(scores, percentile))


def persistence(alarm: np.ndarray, k: int) -> np.ndarray:
    """True at t only if the last ``k`` raw alarms (t-k+1..t) are all True."""
    if k <= 1:
        return alarm.astype(bool)
    a = alarm.astype(int)
    c = np.convolve(a, np.ones(k, int), mode="full")[: len(a)]
    return c >= k


def criticality(pred: np.ndarray, normal_status: np.ndarray) -> np.ndarray:
    crit, out = 0, np.zeros(len(pred), int)
    for i, (p, n) in enumerate(zip(pred, normal_status)):
        if n:
            crit = crit + 1 if p else max(0, crit - 1)
        out[i] = crit
    return out


def fbeta(tp, fp, fn, beta=0.5):
    b2 = beta * beta
    d = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / d if d else 0.0


@dataclass
class EventResult:
    event_id: int
    is_anomaly: bool
    tp: int
    fp: int
    fn: int
    tn: int
    earliness: float
    max_criticality: int
    detected: bool
    lead_time_h: float | None


def evaluate_event(event_id, is_anomaly, time, pred, y_true, normal_status,
                   event_start=None, event_end=None, crit_threshold: int = 72) -> EventResult:
    pred = pred.astype(bool)
    y_true = y_true.astype(bool)
    m = normal_status | y_true  # ignore abnormal-status rows outside the event window
    tp = int((pred & y_true & m).sum()); fp = int((pred & ~y_true & m).sum())
    fn = int((~pred & y_true & m).sum()); tn = int((~pred & ~y_true & m).sum())
    crit = criticality(pred, normal_status)
    detected = bool(crit.max(initial=0) >= crit_threshold)

    earl, lead = 0.0, None
    if is_anomaly and y_true.any():
        idx = np.where(y_true)[0]
        n = len(idx)
        pos = np.arange(n) / max(n - 1, 1)
        w = np.where(pos <= 0.5, 1.0, 2 * (1 - pos))  # full weight first half, linear decay to 0
        earl = float((w * pred[idx]).sum() / w.sum())
        hits = idx[pred[idx]]
        if len(hits) and event_end is not None and pd.notna(event_end):
            lead = (pd.Timestamp(event_end) - pd.Timestamp(time[hits[0]])).total_seconds() / 3600
    return EventResult(event_id, is_anomaly, tp, fp, fn, tn, earl, int(crit.max(initial=0)), detected, lead)


def summarize(results: list[EventResult], beta: float = 0.5) -> dict:
    an = [r for r in results if r.is_anomaly]
    no = [r for r in results if not r.is_anomaly]
    coverage = float(np.mean([fbeta(r.tp, r.fp, r.fn, beta) for r in an])) if an else float("nan")
    accuracy = float(np.mean([r.tn / max(r.tn + r.fp, 1) for r in no])) if no else float("nan")
    earliness = float(np.mean([r.earliness for r in an])) if an else float("nan")
    etp = sum(r.detected for r in an); efn = len(an) - etp; efp = sum(r.detected for r in no)
    reliability = fbeta(etp, efp, efn, beta)
    care = (coverage + earliness + reliability + 2 * accuracy) / 5
    if accuracy < 0.5:
        care = accuracy
    TP = sum(r.tp for r in results); FP = sum(r.fp for r in results)
    FN = sum(r.fn for r in results); TN = sum(r.tn for r in results)
    prec = TP / max(TP + FP, 1); rec = TP / max(TP + FN, 1)
    leads = [r.lead_time_h for r in an if r.lead_time_h is not None]
    return {
        "CARE_score_approx": care, "coverage_F0.5": coverage, "accuracy_normal_events": accuracy,
        "earliness": earliness, "reliability_event_F0.5": reliability,
        "events_detected": f"{etp}/{len(an)} anomaly, {efp}/{len(no)} normal (false)",
        "pointwise_precision": prec, "pointwise_recall": rec,
        "pointwise_F1": 2 * prec * rec / max(prec + rec, 1e-9),
        "false_alarm_rate": FP / max(FP + TN, 1),
        "median_lead_time_h": float(np.median(leads)) if leads else float("nan"),
    }
