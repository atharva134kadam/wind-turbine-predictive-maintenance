// Maintenance planner: optimised 30-day schedule for the fleet + validated policy comparison + sensitivity.
import { api } from "../api.js";
import { axis, base, mount, tokens } from "../charts.js";
import { go, state, topbar } from "../app.js";
import { replayControl } from "./fleet.js";
import { banner, card, fmt, h, kpi, pill, table } from "../ui.js";

const POLICY_SHORT = {
  "MILP (alarm-gated RUL)": "Optimised (WindPM)",
  "Run-to-failure": "Run to failure",
  "Fixed: all turbines from day 0": "Visit all now",
  "Fixed: all turbines from day 15": "Visit all from day 15",
};

export async function render(root, _args, ctx) {
  const rerender = () => { root.replaceChildren(); render(root, _args, ctx); };
  topbar("Maintenance planner", "Cost-optimal visit plan from remaining-useful-life estimates, crew capacity and weather windows",
    replayControl(rerender));
  const d = await api.get(`/api/planner?p=${state.p}`);
  if (!ctx.isCurrent()) return;
  const t = tokens();
  const plan = d.plan, wind = plan.wind;
  const alarmed = d.turbines.filter((x) => x.rul);
  const noWork = wind.map((w) => w > plan.wind_limit);

  root.append(h("div", { class: "grid g4" },
    kpi("Turbines needing a decision", alarmed.length, "in alarm with an RUL estimate", "alert"),
    kpi("Visits planned (30 days)", plan.visits.length, `${plan.crews} crews per day`, "calendar"),
    kpi("Days without safe access", noWork.filter(Boolean).length, `forecast wind above ${plan.wind_limit} m/s`, "wave"),
    kpi("Expected cost (30 days)", fmt.eur(plan.expected_cost), "visits, lost energy and residual failure risk", "euro")));

  // ---------------------------------------------------------------- schedule
  const windEl = h("div", { class: "chart sm" });
  const days = wind.map((_, k) => `D${k}`);
  const gantt = h("div", { class: "gantt", style: { gridTemplateColumns: `220px repeat(${wind.length}, minmax(22px, 1fr))` } });
  gantt.append(h("div", { class: "cell head name" }, "Turbine · RUL"), ...days.map((dd, k) => h("div", { class: "cell head" + (noWork[k] ? " nowork" : "") }, k)));
  if (!alarmed.length) {
    gantt.append(h("div", { class: "cell", style: { gridColumn: `1 / span ${wind.length + 1}` } }, h("span", { class: "muted" }, "No turbine in alarm at this replay position.")));
  }
  for (const tb of alarmed) {
    const v = plan.visits.find((x) => x.id === tb.id);
    gantt.append(h("div", { class: "cell name", style: { cursor: "pointer" }, onclick: () => go(`turbine/${tb.id}`) },
      pill(tb.status), h("span", {}, `WT-${String(tb.asset).padStart(2, "0")} · ${tb.id}`), h("span", { class: "muted small num" }, fmt.h(tb.rul[1]))));
    wind.forEach((_, k) => gantt.append(h("div", { class: "cell" + (noWork[k] ? " nowork" : "") },
      v && v.day === k ? h("div", { class: "visit", title: `Visit on day ${k} · failure risk ${fmt.pct(v.p_fail)} · expected cost €${fmt.n(v.expected_cost)}` }, "✓") : null)));
  }
  root.append(card({ title: "30-day schedule", sub: "Visits chosen by a mixed-integer program that trades failure risk against visit cost and lost energy; hatched days are not workable",
    right: h("div", { class: "legend" }, h("span", {}, h("i", { style: { background: "var(--series-1)" } }), "planned visit"),
      h("span", {}, h("i", { style: { background: "repeating-linear-gradient(135deg, transparent 0 3px, var(--line-2) 3px 4px)", border: "1px solid var(--line-2)" } }), "no access (wind)")) },
    windEl, h("div", { class: "table-wrap", style: { marginTop: "6px" } }, gantt)));
  mount(windEl, base({
    grid: { left: 58, right: 18, top: 18, bottom: 26 },
    tooltip: { trigger: "axis", valueFormatter: (v) => `${fmt.n(v, 1)} m/s` },
    xAxis: axis("category", { data: days, splitLine: { show: false } }),
    yAxis: axis("value", { axisLabel: { color: t.ink3, fontSize: 11, formatter: (v) => `${v} m/s` } }),
    series: [{ name: "forecast wind", type: "bar", barMaxWidth: 16, data: wind.map((w, k) => ({ value: w, itemStyle: { color: noWork[k] ? t.neutral : t.s1, borderRadius: [4, 4, 0, 0] } })),
      markLine: { symbol: "none", silent: true, data: [{ yAxis: plan.wind_limit, lineStyle: { color: t.ink3, type: "dashed" }, label: { formatter: `access limit ${plan.wind_limit} m/s`, color: t.ink3, fontSize: 11, position: "insideEndTop" } }] } }],
  }));

  // ---------------------------------------------------------------- validated policy comparison
  if (d.policies.length) {
    const fleets = [...new Set(d.policies.map((p) => p.fleet))];
    const charts = fleets.map((f) => {
      const el = h("div", { class: "chart sm" });
      const rows = d.policies.filter((p) => p.fleet === f);
      setTimeout(() => mount(el, base({
        grid: { left: 150, right: 60, top: 10, bottom: 24 },
        tooltip: { trigger: "item", formatter: (p) => `${p.name}<br><b>${fmt.eur(p.value)}</b> per 30 days` },
        xAxis: axis("value", { axisLabel: { color: t.ink3, fontSize: 11, formatter: (v) => fmt.eur(v) } }),
        yAxis: axis("category", { data: rows.map((r) => POLICY_SHORT[r.policy] || r.policy), inverse: true, splitLine: { show: false } }),
        series: [{ type: "bar", barMaxWidth: 20, data: rows.map((r) => ({ value: r.total, itemStyle: { color: r.policy.startsWith("MILP") ? t.s1 : t.neutral, borderRadius: [0, 4, 4, 0] } })),
          label: { show: true, position: "right", color: t.ink2, fontSize: 11, formatter: (p) => fmt.eur(p.value) } }],
      })), 0);
      return h("div", {}, h("h3", { style: { marginBottom: "4px" } }, f), el);
    });
    root.append(card({ title: "Does optimisation pay off? (validated)", sub: "Average cost per 30 days over 30 replayed scenarios, charged against the turbines' recorded failures: a missed failure costs a corrective repair and 14 days of downtime, a visit to a healthy turbine is wasted" },
      h("div", { class: "grid g2" }, charts),
      h("div", { class: "muted small", style: { marginTop: "8px" } },
        "The realistic fleet has 1–2 failing turbines among healthy ones; the CARE record set is failure-enriched (12 of 22), where visiting everything wins.")));
  }

  // ---------------------------------------------------------------- sensitivity
  if (d.sensitivity.length) {
    const params = [...new Set(d.sensitivity.map((r) => r.parameter))];
    const pols = Object.keys(POLICY_SHORT).filter((p) => p in d.sensitivity[0]);
    const colors = [t.s1, t.s2, t.s3, t.s4];
    const charts = params.map((param) => {
      const el = h("div", { class: "chart sm" });
      const rows = d.sensitivity.filter((r) => r.parameter === param);
      setTimeout(() => mount(el, base({
        grid: { left: 58, right: 30, top: 14, bottom: 30 },
        tooltip: { trigger: "axis", valueFormatter: (v) => fmt.eur(v) },
        xAxis: axis("category", { data: rows.map((r) => (param.includes("EUR") ? fmt.eur(r.value) : r.value)), boundaryGap: false, splitLine: { show: false } }),
        yAxis: axis("value", { axisLabel: { color: t.ink3, fontSize: 11, formatter: (v) => fmt.eur(v) } }),
        series: pols.map((p, k) => ({ name: POLICY_SHORT[p], type: "line", data: rows.map((r) => r[p]), symbolSize: 8,
          lineStyle: { width: 2, color: colors[k] }, itemStyle: { color: colors[k], borderColor: t.surface, borderWidth: 2 } })),
      })), 0);
      return h("div", {}, h("h3", { style: { marginBottom: "4px" } }, param.replace("(EUR)", "").replace(/^\w/, (c) => c.toUpperCase())), el);
    });
    root.append(card({ title: "Sensitivity to cost assumptions", sub: "One assumption changed at a time; same scenarios for every setting",
      right: h("div", { class: "legend" }, pols.map((p, k) => h("span", {}, h("i", { style: { background: colors[k] } }), POLICY_SHORT[p]))) },
      h("div", { class: "grid g3" }, charts),
      table([
        { label: "Assumption", render: (r) => r.parameter },
        { label: "Value", render: (r) => (r.parameter.includes("EUR") ? fmt.eur(r.value) : r.value), num: true },
        { label: "Optimised plan vs best alternative", align: "r", num: true, render: (r) => { const s = r["MILP_saving_vs_best_alternative_%"]; return s >= 0 ? `${fmt.n(s, 1)} % cheaper` : `${fmt.n(-s, 1)} % more expensive`; } },
        { label: "Cheapest in % of scenarios", align: "r", num: true, render: (r) => `${fmt.n(r["MILP_cheapest_in_%_of_scenarios"])} %` },
      ], d.sensitivity)));
  } else {
    root.append(banner("info", "Sensitivity results are not in the results folder yet (run notebook 03)."));
  }
}
