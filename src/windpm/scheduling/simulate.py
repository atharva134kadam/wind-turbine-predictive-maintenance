"""Scenario simulation for the maintenance scheduler, scored on what actually happened.

Each scenario draws a decision time inside every turbine's CARE prediction period and a
synthetic 30-day wind forecast. The MILP plans visits from the alarm-gated RUL; every policy
is then charged with the *true* failure times (see ``realized_cost``).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from windpm.rul.alarm import AlarmRUL
from windpm.scheduling.milp import Costs, fixed_plan, realized_cost, schedule

POLICIES = ["MILP (alarm-gated RUL)", "Run-to-failure", "Fixed: all turbines from day 0", "Fixed: all turbines from day 15"]


def run_scenarios(alarms: pd.DataFrame, spans: pd.DataFrame, costs: Costs = Costs(), fleet_failing=None,
                  n_scenarios: int = 30, horizon: int = 30, crews_per_day: int = 2, alpha: float = 0.10,
                  cap_h: float = 720, seed: int = 42):
    """alarms: output of ``first_alarm_times``; spans: per event_id min/max time of the prediction period.
    fleet_failing=None: every turbine in ``alarms`` (CARE farm A: 12/22 fail, failure-enriched).
    fleet_failing=(1, 2): realistic fleet = all healthy turbines + 1-2 randomly chosen failing ones.
    Returns (per-scenario results DataFrame, example (plan, true_rul) or None)."""
    rng = np.random.default_rng(seed)
    rows, example = [], None
    healthy, failing = alarms[~alarms.is_anomaly], alarms[alarms.is_anomaly]
    for sc in range(n_scenarios):
        wind = np.clip(rng.weibull(2.0, horizon) * 8.5, 0, 25)        # synthetic wind forecast (Weibull k=2)
        fleet = alarms if fleet_failing is None else pd.concat(
            [healthy, failing.sample(int(rng.integers(fleet_failing[0], fleet_failing[1] + 1)),
                                     random_state=int(rng.integers(1e9)))])
        turb, true_rul = [], {}
        for _, a in fleet.iterrows():
            t0, t1 = spans.loc[a.event_id, "min"], spans.loc[a.event_id, "max"]
            now = t0 + (t1 - t0) * rng.uniform(0, 0.9)                 # decision time inside the prediction period
            name = f"E{a.event_id}"
            true_rul[name] = (a.event_end - now).total_seconds() / 3600 if a.is_anomaly else np.inf
            if pd.notna(a.alarm_time) and a.alarm_time <= now:         # alarm active: RUL from the other faults
                others = alarms[alarms.event_id != a.event_id].lead_h.dropna().to_numpy()
                lo, md, hi = AlarmRUL(alpha).fit(others).predict((now - a.alarm_time).total_seconds() / 3600)
            else:                                                      # no alarm: treated as healthy
                lo, md, hi = 10 * cap_h, 20 * cap_h, 30 * cap_h
            turb.append({"turbine": name, "rul_lo_h": lo, "rul_med_h": md, "rul_hi_h": hi})
        turb = pd.DataFrame(turb)
        plan, _ = schedule(turb, wind, costs, crews_per_day=crews_per_day)
        milp_days = {r.turbine: (None if pd.isna(r.day) else int(r.day)) for r in plan.itertuples()}
        names = list(turb.turbine)
        days = dict(zip(POLICIES, [milp_days, {}, fixed_plan(names, wind, 0, crews_per_day),
                                   fixed_plan(names, wind, 15, crews_per_day)]))
        for pol, d in days.items():
            rows.append({"scenario": sc, "policy": pol, **realized_cost(d, true_rul, wind, costs)})
        if example is None and len(plan) and plan.day.notna().any():
            example = (plan.merge(turb, on="turbine"), true_rul)
    return pd.DataFrame(rows), example


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    return res.groupby("policy")[["total", "failures", "preventive_visits", "unneeded_visits"]].mean().round(1)


def sensitivity(alarms, spans, base: Costs = Costs(), fleet_failing=(1, 2), n_scenarios: int = 30, seed: int = 42,
                failure=(60_000, 120_000, 240_000), preventive=(7_500, 15_000, 30_000), crews=(1, 2, 3)):
    """One-at-a-time sensitivity of the realised cost to the assumed cost figures and crew capacity.
    The same random scenarios (seed) are used for every setting, so differences come from the setting only."""
    settings = ([("failure cost (EUR)", v, replace(base, failure=float(v)), 2) for v in failure]
                + [("preventive cost (EUR)", v, replace(base, preventive=float(v)), 2) for v in preventive]
                + [("crews per day", v, base, v) for v in crews])
    rows = []
    for param, value, c, k in settings:
        res, _ = run_scenarios(alarms, spans, c, fleet_failing, n_scenarios, crews_per_day=k, seed=seed)
        tot = res.pivot(index="scenario", columns="policy", values="total")
        best_other = tot.drop(columns=POLICIES[0]).mean().min()
        milp = tot[POLICIES[0]].mean()
        rows.append({"parameter": param, "value": value, **tot.mean().round(0).to_dict(),
                     "MILP_saving_vs_best_alternative_%": round(100 * (best_other - milp) / best_other, 1),
                     "MILP_cheapest_in_%_of_scenarios": round(100 * (tot[POLICIES[0]] <= tot.drop(columns=POLICIES[0]).min(axis=1)).mean(), 0)})
    return pd.DataFrame(rows)
