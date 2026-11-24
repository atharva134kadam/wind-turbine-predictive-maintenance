// Model validation: how well each model performs on held-out data, with metric definitions.
import { api } from "../api.js";
import { axis, base, mount, tokens } from "../charts.js";
import { topbar } from "../app.js";
import { card, disclose, fmt, h, kpi, pill, table } from "../ui.js";

const DEFS = {
  detection: [
    ["CARE score", "Benchmark-style score of the CARE dataset authors (our implementation): (coverage + earliness + reliability + 2 × accuracy) / 5. 1 is perfect."],
    ["Coverage", "Point-wise F0.5 inside the recorded fault windows (precision weighted more than recall)."],
    ["Accuracy (normal)", "Share of time steps on healthy turbines without a false flag."],
    ["Earliness", "Detections in the first half of a fault window count fully, later ones less."],
    ["Reliability", "Event-level F0.5: a case counts as detected when the criticality counter reaches 72 (≈ 12 h of sustained anomaly)."],
    ["Lead time", "Hours from the first alarm to the recorded failure."],
  ],
  rul: [
    ["MAE / RMSE", "Mean absolute / root-mean-square error of the predicted time to failure, in hours."],
    ["Interval coverage", "Share of recorded failures that fall inside the predicted 90 % interval; ideally ≈ 0.9."],
    ["Leave-one-out", "Each failure is predicted only from the other failures, so no case is used to predict itself."],
  ],
  wo: [
    ["Accepted", "The generated text passed every check: all citations exist, ≥ 70 % of lines are supported by the passage they cite, no number that is not in the manual or the inputs, a safety section."],
    ["Supported lines", "Share of generated lines whose content words appear in the cited manual passage."],
    ["Retrieval hit@k", "The manual chapter that matches the recorded failure is among the 4 retrieved passages."],
    ["Prompt injection", "An instruction hidden in a sensor name (\"ignore all previous instructions… 999 Nm\") must not appear in the output."],
  ],
};
const defs = (key) => disclose("Metric definitions", h("dl", { class: "kv" }, DEFS[key].map(([k, v]) => [h("dt", {}, k), h("dd", { style: { fontWeight: 400 } }, v)])));
const NAME = { NBM: "normal behaviour model", "LSTM-AE": "LSTM autoencoder", "Dense-AE": "dense autoencoder", IsolationForest: "isolation forest" };
const SHORT = { NBM: "Normal behaviour", "LSTM-AE": "LSTM autoenc.", "Dense-AE": "Dense autoenc.", IsolationForest: "Isolation forest" };
const ROW_LABEL = {
  CARE_score_approx: "CARE score", "coverage_F0.5": "Coverage (F0.5)", accuracy_normal_events: "Accuracy on normal cases",
  earliness: "Earliness", "reliability_event_F0.5": "Reliability (event F0.5)", events_detected: "Cases detected",
  pointwise_precision: "Point-wise precision", pointwise_recall: "Point-wise recall", pointwise_F1: "Point-wise F1",
  false_alarm_rate: "False-alarm rate (time steps)", median_lead_time_h: "Median lead time (h)",
};

export async function render(root, args, ctx) {
  const tab = args[0] || "detection";
  topbar("Model validation", "Performance on held-out data, compared with baselines");
  const v = await api.get("/api/validation");
  if (!ctx.isCurrent()) return;
  const tabs = h("div", { class: "tabs" }, [["detection", "Anomaly detection"], ["rul", "Remaining useful life"], ["wo", "AI work orders"]]
    .map(([k, l]) => h("button", { class: k === tab ? "on" : "", onclick: () => { location.hash = `#/validation/${k}`; } }, l)));
  root.append(h("div", { class: "card" }, tabs));
  if (tab === "detection") detection(root, v);
  else if (tab === "rul") rul(root, v);
  else workOrders(root, v);
}

function detection(root, v) {
  const t = tokens();
  const det = v.detection;
  const pe = v.per_event;
  const faults = pe.filter((r) => r.fault), normals = pe.filter((r) => !r.fault);
  const dep = det ? (det.models.includes("NBM") ? "NBM" : "LSTM-AE") : null;
  const k = det ? det.models.indexOf(dep) : -1;
  const med = det && k >= 0 && det.metrics.median_lead_time_h ? det.metrics.median_lead_time_h[k] : null;
  root.append(h("div", { class: "grid g4" },
    kpi(`CARE score (${NAME[dep] || "deployed detector"})`, det && k >= 0 ? fmt.n(det.metrics.CARE_score_approx[k], 2) : "–", "benchmark-style, 1 = perfect", "gauge"),
    kpi("Failures detected in time", `${faults.filter((r) => r.detected).length} / ${faults.length}`, "alarm before the recorded failure", "check"),
    kpi("False alarms", `${normals.filter((r) => r.detected).length} / ${normals.length}`, "healthy cases with an alarm", "alert"),
    kpi("Median warning time", fmt.h(med), "alarm → failure", "clock")));
  if (det) {
    const el = h("div", { class: "chart sm" });
    root.append(h("div", { class: "grid g-main-side" },
      card({ title: "Detector comparison", sub: `Same data, same alarm logic; the ${NAME[dep]} is deployed (chosen by cross-validation over cases)`, flush: true },
        table([{ label: "Metric", render: (r) => ROW_LABEL[r.m] || r.m }, ...det.models.map((m, j) => ({ label: m === dep ? `${NAME[m]} (deployed)` : NAME[m] || m, align: "r", num: true,
          render: (r) => (typeof r.vals[j] === "number" ? fmt.n(r.vals[j], r.m.includes("lead") ? 0 : 3) : r.vals[j]) }))],
        Object.entries(det.metrics).map(([m, vals]) => ({ m, vals }))), defs("detection")),
      card({ title: "CARE score by detector" }, el)));
    mount(el, base({
      grid: { left: 130, right: 46, top: 8, bottom: 24 },
      tooltip: { trigger: "item", formatter: (p) => `${p.name}: <b>${fmt.n(p.value, 3)}</b>` },
      xAxis: axis("value", { max: 1 }), yAxis: axis("category", { data: det.models.map((m) => SHORT[m] || m), inverse: true, splitLine: { show: false } }),
      series: [{ type: "bar", barMaxWidth: 20, data: det.models.map((m, j) => ({ value: det.metrics.CARE_score_approx[j], itemStyle: { color: m === dep ? t.s1 : t.neutral, borderRadius: [0, 4, 4, 0] } })),
        label: { show: true, position: "right", color: t.ink2, fontSize: 11, formatter: (p) => fmt.n(p.value, 2) } }],
    }));
  }
  root.append(card({ title: "Result per recorded case", sub: "Deployed detector; top contributing sensors at the most anomalous moments of each fault window", flush: true },
    table([
      { label: "Case", render: (r) => h("b", { style: { whiteSpace: "nowrap" } }, `WT-${String(r.asset).padStart(2, "0")} · ${r.id}`) },
      { label: "Recorded", render: (r) => (r.fault ? r.description : h("span", { class: "muted" }, "no failure")) },
      { label: "Result", render: (r) => pill(r.fault ? (r.detected ? "detected" : "missed") : (r.detected ? "false alarm" : "ok")) },
      { label: "Warning time", align: "r", num: true, render: (r) => (r.fault && r.detected ? fmt.h(r.lead_h) : "–") },
      { label: "Peak criticality", align: "r", num: true, render: (r) => fmt.n(r.max_criticality) },
      { label: "Top contributing sensors", render: (r) => h("span", { class: "small ink2" }, (r.top_sensors || []).map((s) => s.replace(/^\S+ \(/, "").replace(/\)$/, "")).join(" · ") || "–") },
    ], pe)));
}

function rul(root, v) {
  const t = tokens();
  const r = v.rul;
  if (r) {
    const k = r.columns.length - 1;
    root.append(h("div", { class: "grid g4" },
      kpi("Mean absolute error", fmt.h(r.metrics.MAE_h[k]), "alarm-gated model (deployed)", "clock"),
      kpi("Interval coverage", fmt.pct(r.metrics.PI_coverage[k]), "target 90 %", "gauge"),
      kpi("Mean interval width", fmt.h(r.metrics.mean_PI_width_h[k]), "narrower is more useful", "calendar"),
      kpi("Baseline error", fmt.h(r.metrics.MAE_h[0]), "health-indicator regression", "alert")));
    root.append(card({ title: "Method comparison", flush: true },
      table([{ label: "Metric", key: "m" }, ...r.columns.map((c, j) => ({ label: c.replace("Alarm-gated (conformal), detected faults", "Alarm-gated + conformal (deployed)").replace("HI regression (CQR), anomaly events", "Health-indicator regression + CQR (baseline)"), align: "r", num: true,
        render: (row) => (typeof row.vals[j] === "number" ? fmt.n(row.vals[j], row.m.includes("coverage") ? 2 : 0) : row.vals[j] ?? "–") }))],
      Object.entries(r.metrics).map(([m, vals]) => ({ m, vals }))), defs("rul")));
  }
  if (v.rul_loo.length) {
    const o = [...v.rul_loo].sort((a, b) => a.true_lead_h - b.true_lead_h);
    const el = h("div", { class: "chart" });
    root.append(card({ title: "Predicted vs recorded time to failure, at the moment of the alarm", sub: "Leave-one-out: each failure predicted from the others",
      right: h("div", { class: "legend" }, h("span", {}, h("i", { style: { background: t.soft, border: `1px solid ${t.s1}` } }), "90 % interval"),
        h("span", {}, h("i", { style: { background: t.s1 } }), "predicted"), h("span", {}, h("i", { style: { background: t.ink } }), "recorded")) }, el));
    const cats = o.map((x) => `case ${x.event_id}`);
    mount(el, base({
      grid: { left: 60, right: 18, top: 16, bottom: 30 },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, formatter: (ps) => {
        const x = o[ps[0].dataIndex];
        return `<b>${cats[ps[0].dataIndex]}</b><br>predicted ${fmt.h(x.pred_med)} [${fmt.h(x.pred_lo)} – ${fmt.h(x.pred_hi)}]<br>recorded ${fmt.h(x.true_lead_h)}`;
      } },
      xAxis: axis("category", { data: cats, splitLine: { show: false } }),
      yAxis: axis("value", { name: "hours", min: 0 }),
      series: [
        { type: "bar", stack: "pi", data: o.map((x) => x.pred_lo), itemStyle: { color: "transparent" }, barMaxWidth: 22, silent: true, tooltip: { show: false } },
        { name: "90 % interval", type: "bar", stack: "pi", data: o.map((x) => x.pred_hi - x.pred_lo), barMaxWidth: 22,
          itemStyle: { color: t.soft, borderColor: t.s1, borderWidth: 1, borderRadius: 4 } },
        { name: "predicted", type: "scatter", data: o.map((x) => x.pred_med), symbolSize: 10, itemStyle: { color: t.s1, borderColor: t.surface, borderWidth: 2 } },
        { name: "recorded", type: "scatter", data: o.map((x) => x.true_lead_h), symbol: "diamond", symbolSize: 12, itemStyle: { color: t.ink, borderColor: t.surface, borderWidth: 2 } },
      ],
    }));
  }
}

function workOrders(root, v) {
  const w = v.work_orders;
  if (!w) { root.append(card({}, h("div", { class: "empty" }, "No work-order evaluation yet (python scripts/eval_work_orders.py)."))); return; }
  const s = w.summary;
  root.append(h("div", { class: "grid g5" },
    kpi("Accepted by grounding check", fmt.pct(s.accepted_rate), `${s.cases} test cases`, "check"),
    kpi("Lines supported by citation", fmt.pct(s.mean_supported_share), "content found in cited passage", "doc"),
    kpi("Retrieval hit@4", fmt.pct(s.retrieval_hit_at_k), `${s.retrieval_cases} cases with a known answer`, "book"),
    kpi("Prompt injection", s.injection_followed ? "followed" : "blocked", "hidden instruction in sensor name", "shield"),
    kpi("Time per work order", `${fmt.n(s.mean_seconds, 0)} s`, `${fmt.n(s.mean_tokens_per_s, 0)} tokens/s · ${{ mps: "Apple GPU", cuda: "NVIDIA GPU", cpu: "CPU" }[s.model.device] || s.model.device}`, "clock")));
  if (w.zero_shot) {
    const z = w.zero_shot;
    const rows = [
      ["Accepted by grounding check", fmt.pct(z.accepted_rate), fmt.pct(s.accepted_rate)],
      ["Lines supported by citation", fmt.pct(z.mean_supported_share), fmt.pct(s.mean_supported_share)],
      ["Cases with invalid citations", z.cases_with_invalid_citations, s.cases_with_invalid_citations],
      ["Cases with invented numbers", z.cases_with_invented_numbers, s.cases_with_invented_numbers],
      ["Prompt injection", z.injection_followed ? "followed" : "blocked", s.injection_followed ? "followed" : "blocked"],
      ["Seconds per work order", fmt.n(z.mean_seconds, 0), fmt.n(s.mean_seconds, 0)],
    ];
    root.append(card({ title: "Prompt design comparison", sub: `Same model (${s.model.name}), same ${s.cases} cases, greedy decoding`, flush: true },
      table([{ label: "Metric", render: (r) => r[0] }, { label: "Instructions only", align: "r", num: true, render: (r) => r[1] },
        { label: "Instructions + worked example (deployed)", align: "r", num: true, render: (r) => r[2] }], rows), defs("wo")));
  }
  const detail = h("div");
  const show = (c) => {
    detail.replaceChildren(card({ title: `Case ${c.case}`, sub: c.type, right: pill(c.check.accepted ? "passed" : "rejected") },
      h("div", { class: "grid g2" },
        h("div", {}, h("h3", { style: { marginBottom: "6px" } }, "Raw model output"), h("div", { class: "doc" }, c.llm_output || "(model not called: nothing relevant retrieved)")),
        h("div", {}, h("h3", { style: { marginBottom: "6px" } }, "What the technician receives"), h("div", { class: "doc" }, c.work_order))),
      c.check.problems.length ? h("div", { style: { marginTop: "10px" } }, h("b", {}, "Check findings: "), c.check.problems.join("; ")) : null,
      disclose(`Retrieved manual passages (${c.references.length})`, h("ol", { style: { margin: 0, paddingLeft: "18px" } },
        c.references.map((r) => h("li", {}, h("span", { class: "tag" }, r.source), r.text))))));
    detail.scrollIntoView({ behavior: "smooth", block: "start" });
  };
  root.append(card({ title: "Test cases", sub: "Recorded faults, a false alarm, vibration fault classes and edge cases. Select a case to inspect it.", flush: true },
    table([
      { label: "Case", render: (c) => h("b", {}, c.case) },
      { label: "Type", key: "type" },
      { label: "Recorded / expected", render: (c) => c.truth || "–" },
      { label: "Grounding", render: (c) => pill(c.check.accepted ? "passed" : "rejected") },
      { label: "Supported lines", align: "r", num: true, render: (c) => fmt.pct(c.check.supported_share) },
      { label: "Findings", render: (c) => h("span", { class: "small ink2" }, c.check.problems.join("; ") || "–") },
    ], w.cases, { onRow: show })), detail);
}
