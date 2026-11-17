"""Alarm-gated RUL with a conformal interval.

On CARE farm A the anomaly-score health indicator alone does not separate failing from
healthy turbines well enough to regress RUL directly (see notebook 03). A more robust
design for small data:

1. A turbine gets an RUL estimate only once the detector's event-level alarm fires
   (CARE criticality counter >= threshold). Without an alarm it is treated as healthy.
2. From past faults we know the lead time L = (failure time - first alarm time).
   At t hours after the alarm the RUL point estimate is median(L) - t, and the
   interval comes from split-conformal residuals |L_i - median(L)| (leave-one-event-out).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from windpm.anomaly.evaluate import criticality


def first_alarm_times(scores: pd.DataFrame, events: pd.DataFrame, crit_threshold: int = 72) -> pd.DataFrame:
    """scores: notebook-01 output (event_id, time, pred, normal). events: event_id, is_anomaly, event_end.
    Returns one row per event: alarm_time (NaT if never), lead_h for anomaly events."""
    rows = []
    for e, d in scores.sort_values("time").groupby("event_id"):
        c = criticality(d["pred"].to_numpy(bool), d["normal"].to_numpy(bool))
        hit = np.where(c >= crit_threshold)[0]
        t_alarm = d["time"].iloc[hit[0]] if len(hit) else pd.NaT
        m = events[events.event_id == e].iloc[0]
        lead = ((pd.Timestamp(m.event_end) - t_alarm).total_seconds() / 3600
                if m.is_anomaly and pd.notna(t_alarm) else np.nan)
        rows.append({"event_id": e, "is_anomaly": bool(m.is_anomaly), "alarm_time": t_alarm,
                     "event_end": m.event_end, "lead_h": lead})
    return pd.DataFrame(rows)


@dataclass
class AlarmRUL:
    alpha: float = 0.10

    def fit(self, lead_h: np.ndarray):
        lead_h = np.asarray(lead_h, float)
        lead_h = lead_h[np.isfinite(lead_h)]
        self.median = float(np.median(lead_h))
        n = len(lead_h)
        # leave-one-out residuals -> conformal quantile
        res = np.array([abs(lead_h[i] - np.median(np.delete(lead_h, i))) for i in range(n)]) if n > 1 else np.array([self.median])
        k = min(n, int(np.ceil((n + 1) * (1 - self.alpha))))
        self.q = float(np.sort(res)[k - 1])
        return self

    def predict(self, hours_since_alarm: float):
        md = self.median - hours_since_alarm
        return max(0.0, md - self.q), max(0.0, md), max(0.0, md + self.q)


def loo_evaluate(alarms: pd.DataFrame, alpha: float = 0.10) -> tuple[pd.DataFrame, dict]:
    """Leave-one-event-out: predict each detected fault's lead time from the others."""
    det = alarms[alarms.is_anomaly & alarms.lead_h.notna()].reset_index(drop=True)
    rows = []
    for i, r in det.iterrows():
        m = AlarmRUL(alpha).fit(det.lead_h.drop(i).to_numpy())
        lo, md, hi = m.predict(0.0)
        rows.append({"event_id": r.event_id, "true_lead_h": r.lead_h, "pred_lo": lo, "pred_med": md, "pred_hi": hi})
    out = pd.DataFrame(rows)
    if out.empty:
        return out, {}
    y = out.true_lead_h.to_numpy()
    metrics = {
        "detected_faults": f"{len(out)}/{int(alarms.is_anomaly.sum())}",
        "MAE_h": float(np.mean(np.abs(out.pred_med - y))),
        "RMSE_h": float(np.sqrt(np.mean((out.pred_med - y) ** 2))),
        "PI_coverage": float(np.mean((y >= out.pred_lo) & (y <= out.pred_hi))),
        "mean_PI_width_h": float(np.mean(out.pred_hi - out.pred_lo)),
        "median_lead_h": float(np.median(y)),
    }
    return out, metrics
