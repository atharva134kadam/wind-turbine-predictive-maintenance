"""Live end-to-end pipeline (no precomputed scores), used by the web app.

raw CARE SCADA rows -> cleaning + per-turbine scaling -> detector (the normal behaviour model ensemble
from notebook 01 / scripts/train_nbm.py; the LSTM autoencoder if no NBM is saved) -> normalised per-sensor
error -> anomaly score, threshold, persistence -> CARE
criticality alarm -> alarm-gated RUL with 90 % interval -> maintenance day from the MILP ->
retrieval-augmented work order. Every step is timed.

The scoring reuses ``windpm.anomaly.pipeline.run_events`` with the notebook's settings, so the
live result is the same computation as notebook 01 (checked in tests/test_live.py).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from windpm.anomaly.evaluate import criticality
from windpm.anomaly.lstm_ae import load, score_series
from windpm.anomaly.pipeline import run_events, val_part
from windpm.data.care import CareFarm, _find_root, prepare_event

# notebook 01 settings
PERCENTILE, PERSIST, SMOOTH, TOP_K, CRIT_THRESHOLD = 95, 6, 36, 3, 72


@dataclass
class Setup:
    farm: CareFarm
    model: object                              # LSTM autoencoder (defines the prepared columns)
    meta: dict
    raw_columns: list[str]
    nbm: object = None                         # NBMEnsemble, the deployed detector when present

    @property
    def detector(self) -> str:
        return "normal behaviour model" if self.nbm is not None else "LSTM autoencoder"


def load_setup(care_dir: str | Path, model_path: str | Path, farm_id: str = "A") -> Setup:
    root = _find_root(Path(care_dir))
    if root is None:
        raise FileNotFoundError(f"CARE data not found under {care_dir}")
    farm = CareFarm(root, farm_id)
    model, meta = load(str(model_path))
    model.eval()
    raw = []                                   # model columns -> raw sensor names (angles were split into sin/cos)
    for c in meta["columns"]:
        base = c[:-4] if c.endswith(("_sin", "_cos")) and farm.is_angle(c[:-4]) else c
        if base not in raw:
            raw.append(base)
    nbm = None
    nbm_path = Path(model_path).with_name(f"nbm_farm{farm_id}.pt")
    if nbm_path.exists():
        from windpm.anomaly.nbm import NBMEnsemble
        nbm = NBMEnsemble.load(nbm_path)
        if nbm.columns != meta["columns"]:
            raise ValueError("NBM was trained on different columns than the LSTM autoencoder")
    return Setup(farm, model, meta, raw, nbm)


@dataclass
class LiveResult:
    event_id: int
    scores: pd.DataFrame                       # time, score, threshold, pred, y, normal
    Z: np.ndarray                              # (T, F) per-sensor error / normal error level
    columns: list[str]
    timings: dict = field(default_factory=dict)
    injected: str | None = None


def inject_fault(X: np.ndarray, col: int, magnitude: float, start_frac: float, clip: float = 10.0) -> np.ndarray:
    """Synthetic degradation: a linear drift on one sensor from ``start_frac`` of the period to the end,
    reaching ``magnitude`` (in that sensor's normal standard deviations)."""
    X = X.copy()
    s = int(len(X) * start_frac)
    X[s:, col] = np.clip(X[s:, col] + np.linspace(0, magnitude, len(X) - s), -clip, clip)
    return X


def score_event(setup: Setup, event_id: int, fault: tuple[str, float, float] | None = None) -> LiveResult:
    """fault: optional (column, magnitude in std, start fraction) injected before scoring."""
    tm = {}
    t = time.time()
    p = prepare_event(setup.farm, event_id, setup.raw_columns)
    if p.columns != setup.meta["columns"]:
        raise ValueError("prepared columns differ from the model's training columns")
    tm["1 data preparation"] = time.time() - t
    injected = None
    if fault is not None:
        col, mag, start = fault
        p.X_test = inject_fault(p.X_test, p.columns.index(col), mag, start)
        injected = f"{col}: drift to {mag:+.1f} std from {start:.0%} of the period"
    t = time.time()
    W = setup.meta["window"]
    if setup.nbm is not None:                  # deployed detector: temperatures vs operating conditions
        Ev, Et, cols = setup.nbm.errors(val_part(p))[W:], setup.nbm.errors(p.X_test), setup.nbm.target_columns
    else:
        Ev = score_series(setup.model, val_part(p), W, per_feature=True)[W:]
        Et, cols = score_series(setup.model, p.X_test, W, per_feature=True), p.columns
    tm[f"2 {setup.detector} inference"] = time.time() - t
    t = time.time()
    _, _, sc, refs = run_events({event_id: p}, None, warmup=W, percentile=PERCENTILE, persist=PERSIST,
                                smooth=SMOOTH, top_k=TOP_K, crit_threshold=CRIT_THRESHOLD,
                                cache={event_id: (Ev, Et)})
    tm["3 scoring + threshold"] = time.time() - t
    return LiveResult(event_id, sc.reset_index(drop=True), Et / refs[event_id], cols, tm, injected)


def decision_at(res: LiveResult, i: int, other_leads_h: np.ndarray, alpha: float = 0.10) -> dict:
    """State of the system at row ``i`` of the prediction period (only data up to i is used)."""
    from windpm.rul.alarm import AlarmRUL
    d = res.scores.iloc[: i + 1]
    crit = criticality(d["pred"].to_numpy(bool), d["normal"].to_numpy(bool))
    hit = np.where(crit >= CRIT_THRESHOLD)[0]
    out = {"time": d["time"].iloc[-1], "score": float(d["score"].iloc[-1]), "threshold": float(d["threshold"].iloc[-1]),
           "criticality": int(crit[-1]), "criticality_series": crit, "alarm": bool(len(hit)),
           "alarm_time": d["time"].iloc[hit[0]] if len(hit) else None, "rul": None}
    if len(hit):
        since = (out["time"] - out["alarm_time"]).total_seconds() / 3600
        out["rul"] = AlarmRUL(alpha).fit(other_leads_h).predict(since)
    top = np.argsort(-res.Z[i])[:3]
    out["top_sensors"] = [(res.columns[j], float(res.Z[i, j])) for j in top]
    return out


def plan_visit(rul: tuple[float, float, float], seed: int = 0, horizon: int = 30) -> dict:
    """Plan this turbine with the MILP against a synthetic 30-day wind forecast."""
    from windpm.scheduling.milp import schedule
    rng = np.random.default_rng(seed)
    wind = np.clip(rng.weibull(2.0, horizon) * 8.5, 0, 25)
    turb = pd.DataFrame([{"turbine": "this turbine", "rul_lo_h": rul[0], "rul_med_h": rul[1], "rul_hi_h": rul[2]}])
    plan, _ = schedule(turb, wind, crews_per_day=2)
    r = plan.iloc[0]
    return {"day": None if pd.isna(r.day) else int(r.day), "expected_cost": float(r.expected_cost),
            "p_fail_in_horizon": float(r.p_fail_in_horizon), "wind": wind}
