"""Health indicator from anomaly scores + RUL with conformalized quantile regression (CQR).

Simplified for the deadline: gradient-boosted quantile regressors on hand-made
health-indicator features instead of an LSTM quantile model. The conformal step
(Romano et al., 2019) is the same and gives a calibrated 90% interval.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

STEPS_PER_HOUR = 6  # CARE is 10-minute data


def health_indicator(score: np.ndarray, threshold: float, span_steps: int = 36) -> np.ndarray:
    """Smoothed anomaly score relative to the alarm threshold (1.0 = at threshold)."""
    return pd.Series(score / threshold).ewm(span=span_steps, adjust=False).mean().to_numpy()


def hi_features(hi: np.ndarray) -> pd.DataFrame:
    s = pd.Series(hi)
    h = STEPS_PER_HOUR
    f = pd.DataFrame({
        "hi": s,
        "hi_mean_24h": s.rolling(24 * h, min_periods=1).mean(),
        "hi_mean_72h": s.rolling(72 * h, min_periods=1).mean(),
        "hi_max_7d": s.rolling(168 * h, min_periods=1).max(),
        "frac_above_72h": (s > 1).rolling(72 * h, min_periods=1).mean(),
        "slope_24h": s.diff(24 * h).fillna(0) / 24,
        "slope_72h": s.diff(72 * h).fillna(0) / 72,
    })
    return f


def rul_targets(time: np.ndarray, event_end, cap_h: float) -> np.ndarray:
    """Hours until the fault (event_end), capped (piecewise-linear RUL). NaN after the fault."""
    if event_end is None or pd.isna(event_end):
        return np.full(len(time), cap_h)
    h = (np.datetime64(pd.Timestamp(event_end)) - time.astype("datetime64[ns]")) / np.timedelta64(1, "h")
    h = np.where(h < 0, np.nan, h)
    return np.minimum(h, cap_h)


@dataclass
class CQR:
    alpha: float = 0.10
    cap_h: float = 720.0

    def fit(self, X_tr, y_tr, X_cal, y_cal):
        kw = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31)
        self.lo = HistGradientBoostingRegressor(loss="quantile", quantile=self.alpha / 2, **kw).fit(X_tr, y_tr)
        self.md = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, **kw).fit(X_tr, y_tr)
        self.hi = HistGradientBoostingRegressor(loss="quantile", quantile=1 - self.alpha / 2, **kw).fit(X_tr, y_tr)
        lo, hi = self.lo.predict(X_cal), self.hi.predict(X_cal)
        E = np.maximum(lo - y_cal, y_cal - hi)
        n = len(E)
        self.q = float(np.quantile(E, min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)))
        return self

    def predict(self, X):
        lo = np.clip(self.lo.predict(X) - self.q, 0, self.cap_h)
        hi = np.clip(self.hi.predict(X) + self.q, 0, self.cap_h)
        md = np.clip(self.md.predict(X), lo, hi)
        return lo, md, hi


def rul_metrics(y, lo, md, hi) -> dict:
    return {
        "MAE_h": float(np.mean(np.abs(md - y))),
        "RMSE_h": float(np.sqrt(np.mean((md - y) ** 2))),
        "PI_coverage": float(np.mean((y >= lo) & (y <= hi))),
        "mean_PI_width_h": float(np.mean(hi - lo)),
    }
