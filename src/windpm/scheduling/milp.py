"""Cost-based maintenance scheduling as a MILP (prototype).

Decision x[i, d] = 1 if turbine i is maintained on day d of the horizon.
Expected cost of choosing day d for turbine i:
    preventive_cost + energy_loss(i, d) + P(fail before d) * failure_cost
P(fail before d) comes from the RUL interval (normal approximation from the
5% / 50% / 95% quantiles). Constraints: each at-risk turbine is scheduled at
most once (exactly once if its failure probability within the horizon is high),
crew capacity per day, and weather windows (no work if wind > limit).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass
class Costs:
    preventive: float = 15_000.0     # planned repair (EUR)
    failure: float = 120_000.0       # corrective repair after failure + crane etc.
    downtime_days: float = 1.0       # days offline for preventive work
    failure_downtime_days: float = 14.0
    energy_price: float = 60.0       # EUR / MWh
    rated_mw: float = 2.0


def failure_prob(rul_lo_h, rul_med_h, rul_hi_h, day: int) -> float:
    sigma = max((rul_hi_h - rul_lo_h) / (2 * 1.645), 1.0)
    return float(norm.cdf(day * 24, loc=rul_med_h, scale=sigma))


def schedule(turbines: pd.DataFrame, wind_forecast: np.ndarray, costs: Costs = Costs(),
             crews_per_day: int = 2, wind_limit: float = 12.0, must_fix_prob: float = 0.5):
    """turbines: columns [turbine, rul_lo_h, rul_med_h, rul_hi_h]
    wind_forecast: (days,) mean wind speed m/s; also used for energy loss via a simple power curve."""
    import pulp
    D = len(wind_forecast)
    cf = np.clip((wind_forecast - 3) / (12 - 3), 0, 1) ** 3  # crude capacity factor from power curve
    daily_mwh = costs.rated_mw * 24 * cf
    prob = pulp.LpProblem("maintenance", pulp.LpMinimize)
    x, cost, info = {}, {}, {}
    for _, t in turbines.iterrows():
        i = t["turbine"]
        p_h = failure_prob(t.rul_lo_h, t.rul_med_h, t.rul_hi_h, D)
        info[i] = p_h
        for d in range(D):
            if wind_forecast[d] > wind_limit:
                continue
            pf = failure_prob(t.rul_lo_h, t.rul_med_h, t.rul_hi_h, d)
            c = (costs.preventive + daily_mwh[d] * costs.downtime_days * costs.energy_price
                 + pf * (costs.failure + costs.failure_downtime_days * daily_mwh.mean() * costs.energy_price))
            x[i, d] = pulp.LpVariable(f"x_{i}_{d}", cat="Binary")
            cost[i, d] = c
        # cost of NOT maintaining within the horizon
        x[i, None] = pulp.LpVariable(f"skip_{i}", cat="Binary")
        cost[i, None] = p_h * (costs.failure + costs.failure_downtime_days * daily_mwh.mean() * costs.energy_price)
        prob += pulp.lpSum(v for (j, _), v in x.items() if j == i) == 1
        if p_h >= must_fix_prob:
            prob += x[i, None] == 0
    for d in range(D):
        prob += pulp.lpSum(v for (j, dd), v in x.items() if dd == d) <= crews_per_day
    prob += pulp.lpSum(cost[k] * v for k, v in x.items())
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    rows = []
    for (i, d), v in x.items():
        if v.value() and v.value() > 0.5:
            rows.append({"turbine": i, "day": d, "expected_cost": round(cost[i, d]),
                         "p_fail_in_horizon": round(info[i], 3)})
    plan = pd.DataFrame(rows).sort_values(["day"], na_position="last").reset_index(drop=True)
    return plan, pulp.value(prob.objective)


def realized_cost(maint_day: dict, true_rul_h: dict, wind_forecast: np.ndarray, costs: Costs = Costs()) -> dict:
    """Cost of a plan given what actually happened.
    maint_day: turbine -> day maintained (None = not maintained in the horizon).
    true_rul_h: turbine -> true hours until failure (np.inf if it does not fail).
    A turbine fails if its failure comes before its maintenance day."""
    D = len(wind_forecast)
    cf = np.clip((wind_forecast - 3) / (12 - 3), 0, 1) ** 3
    daily_mwh = costs.rated_mw * 24 * cf
    fail_cost = costs.failure + costs.failure_downtime_days * daily_mwh.mean() * costs.energy_price
    tot = {"total": 0.0, "failures": 0, "preventive_visits": 0, "unneeded_visits": 0}
    for t, rul in true_rul_h.items():
        d = maint_day.get(t)
        fails_first = rul < D * 24 and (d is None or rul < d * 24)
        if fails_first:
            tot["total"] += fail_cost; tot["failures"] += 1
        elif d is not None:
            tot["total"] += costs.preventive + daily_mwh[d] * costs.downtime_days * costs.energy_price
            tot["preventive_visits"] += 1
            tot["unneeded_visits"] += int(not np.isfinite(rul))
    return tot


def fixed_plan(turbines: list, wind_forecast: np.ndarray, start_day: int, crews_per_day: int = 2,
               wind_limit: float = 12.0) -> dict:
    """Non-predictive plan: visit every turbine in order from start_day (same crews/weather limits)."""
    slots = [d for d in range(start_day, len(wind_forecast)) if wind_forecast[d] <= wind_limit
             for _ in range(crews_per_day)]
    return {t: (slots[i] if i < len(slots) else None) for i, t in enumerate(turbines)}


def baseline_costs(turbines: pd.DataFrame, wind_forecast: np.ndarray, costs: Costs = Costs(),
                   start_day: int | None = None, crews_per_day: int = 2, wind_limit: float = 12.0) -> float:
    """Same cost model, non-predictive policies.
    start_day=None: run-to-failure (never maintain within the horizon).
    start_day=d: fixed plan — maintain every turbine in list order from day d onward, using the same
    crew capacity and wind limit as the MILP; turbines that do not fit in the horizon are not maintained."""
    D = len(wind_forecast)
    cf = np.clip((wind_forecast - 3) / (12 - 3), 0, 1) ** 3
    daily_mwh = costs.rated_mw * 24 * cf
    fail_cost = costs.failure + costs.failure_downtime_days * daily_mwh.mean() * costs.energy_price
    slots = [] if start_day is None else [d for d in range(start_day, D) if wind_forecast[d] <= wind_limit
                                          for _ in range(crews_per_day)]
    total = 0.0
    for k, (_, t) in enumerate(turbines.iterrows()):
        if k < len(slots):
            d = slots[k]
            pf = failure_prob(t.rul_lo_h, t.rul_med_h, t.rul_hi_h, d)
            total += costs.preventive + daily_mwh[d] * costs.downtime_days * costs.energy_price + pf * fail_cost
        else:
            total += failure_prob(t.rul_lo_h, t.rul_med_h, t.rul_hi_h, D) * fail_cost
    return total
