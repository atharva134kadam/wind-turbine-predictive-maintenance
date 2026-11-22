// Single-turbine maintenance plan, computed in the browser for the online (static) version.
// Mirrors windpm.scheduling.milp.schedule for one turbine: with one turbine the crew limit never binds,
// so the MILP optimum is the cheapest workable day (or no visit). Checked against the Python solver
// in tests/test_static_site.py.

// Normal CDF via erf (Abramowitz & Stegun 7.1.26, |error| < 1.5e-7)
function erf(x) {
  const s = Math.sign(x); x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const ncdf = (x, mu, sd) => 0.5 * (1 + erf((x - mu) / (sd * Math.SQRT2)));

export function failureProb(lo, md, hi, day) {
  const sigma = Math.max((hi - lo) / (2 * 1.645), 1.0);
  return ncdf(day * 24, md, sigma);
}

export function planOne(lo, md, hi, cfg) {
  const { wind, costs, wind_limit: limit = 12.0, must_fix_prob: mustFix = 0.5 } = cfg;
  const D = wind.length;
  const mwh = wind.map((w) => costs.rated_mw * 24 * Math.pow(Math.min(Math.max((w - 3) / 9, 0), 1), 3));
  const mean = mwh.reduce((a, b) => a + b, 0) / D;
  const failCost = costs.failure + costs.failure_downtime_days * mean * costs.energy_price;
  const pH = failureProb(lo, md, hi, D);
  let best = { day: null, cost: pH >= mustFix ? Infinity : pH * failCost };
  for (let d = 0; d < D; d++) {
    if (wind[d] > limit) continue;
    const c = costs.preventive + mwh[d] * costs.downtime_days * costs.energy_price + failureProb(lo, md, hi, d) * failCost;
    if (c < best.cost) best = { day: d, cost: c };
  }
  return { day: best.day, expected_cost: Math.round(best.cost), p_fail: Math.round(pH * 1000) / 1000, wind };
}
