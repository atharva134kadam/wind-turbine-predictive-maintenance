// Fleet overview: status of every monitored turbine at the replay position.
import { api, STATIC } from "../api.js";
import { go, save, state, topbar } from "../app.js";
import { banner, card, fmt, h, icon, kpi, pill, sparkline, table } from "../ui.js";

export function replayControl(onChange) {
  const val = h("span", { class: "val num" }, `${Math.round(state.p * 100)} %`);
  const input = h("input", { type: "range", min: 0, max: 100, step: STATIC ? 5 : 1, value: Math.round(state.p * 100),
    "aria-label": "Replay position in the historical record",
    oninput: (e) => { val.textContent = `${e.target.value} %`; },
    onchange: (e) => { state.p = Number(e.target.value) / 100; save(); onChange(); } });
  return h("div", { class: "replay", title: "Historical replay: position within each turbine's recorded period" },
    icon("clock"), h("span", { class: "lbl" }, "Replay"), input, val);
}

export function truthToggle(onChange) {
  const cb = h("input", { type: "checkbox", checked: state.truth || null,
    onchange: (e) => { state.truth = e.target.checked; save(); onChange(); } });
  return h("label", { class: "switch", title: "Show what actually happened (for validation only; not used by the models)" },
    cb, "Show recorded outcome");
}

const ORDER = { alarm: 0, watch: 1, failed: 2, normal: 3 };

export async function render(root, _args, ctx) {
  const rerender = () => { root.replaceChildren(); render(root, _args, ctx); };
  topbar("Fleet overview", "Wind farm A · live condition monitoring from 10-minute SCADA data",
    replayControl(rerender), truthToggle(rerender));
  const data = await api.get(`/api/fleet?p=${state.p}`);
  if (!ctx.isCurrent()) return;
  const k = data.kpis;
  const rows = [...data.turbines].sort((a, b) => ORDER[a.status] - ORDER[b.status] || (b.criticality - a.criticality));

  root.append(
    banner("info", h("b", {}, "Historical replay. "),
      "The fleet is replayed from the CARE wind-farm A records (10-minute SCADA data). The slider sets how far into each "
      + "turbine's record the system is; everything shown uses only data up to that point."),
    h("div", { class: "grid g5" },
      kpi("Active alarms", k.alarm, "need a maintenance decision", "alert"),
      kpi("On watch", k.watch, "anomaly building, no alarm yet", "eye"),
      kpi("Normal", k.normal, `of ${k.monitored} monitored`, "check"),
      kpi("Visits in next 7 days", k.visits_7d, "optimised plan", "calendar"),
      kpi("Expected cost (30 days)", fmt.eur(k.planned_cost), "planned visits + residual risk", "euro")),
    card({ title: "Turbines", sub: "Sorted by urgency. Select a turbine for live analysis, explanation and work order." , flush: true },
      table([
        { label: "Turbine", render: (t) => h("div", {}, h("b", {}, `WT-${String(t.asset).padStart(2, "0")}`),
          h("div", { class: "muted small" }, `case ${t.id} · ${fmt.dt(t.time)}`)) },
        { label: "Status", render: (t) => pill(t.status) },
        { label: "Anomaly score, last 48 h", render: (t) => h("div", { style: { display: "flex", alignItems: "center", gap: "10px" } },
          sparkline(t.spark, t.threshold), h("span", { class: "num small ink2" }, `${fmt.n(t.score, 2)} / ${fmt.n(t.threshold, 2)}`)) },
        { label: "Criticality", align: "r", num: true, render: (t) => fmt.n(t.criticality) },
        { label: "Remaining useful life (90 % interval)", num: true, render: (t) => t.rul ? fmt.rul(t.rul) : h("span", { class: "muted" }, t.status === "failed" ? "–" : "no alarm") },
        { label: "Planned visit", render: (t) => t.visit_day === null || t.visit_day === undefined ? h("span", { class: "muted" }, "–")
          : h("span", { class: "pill info" }, icon("tool"), t.visit_day === 0 ? "today" : `in ${t.visit_day} d`) },
        ...(state.truth ? [{ label: "Recorded outcome", render: (t) => t.truth.fault
          ? h("span", {}, h("b", {}, t.truth.description || "failure"), h("div", { class: "muted small" }, `at ${fmt.dt(t.truth.failure_time)}`))
          : h("span", { class: "muted" }, "no failure") }] : []),
      ], rows, { onRow: (t) => go(`turbine/${t.id}`) })),
    h("div", { class: "muted small" },
      "Status: Alarm = criticality reached 72 (≈12 h of sustained anomaly); Watch = anomaly counter above zero; "
      + "Failure recorded = the turbine's failure is in the event log. Status colours always come with an icon and a label."));
}
