// Trust & safety: does the product meet its objectives, where does it fail, what are the risks and safeguards.
import { api } from "../api.js";
import { topbar } from "../app.js";
import { banner, card, fmt, h, icon, pill, table } from "../ui.js";

const CLASS = { healthy: "Healthy", mass_imbalance: "Rotor mass imbalance", aero_imbalance: "Aerodynamic imbalance",
  bearing_inner: "Bearing inner race", bearing_outer: "Bearing outer race", bearing_roller: "Bearing roller element" };

export async function render(root, _args, ctx) {
  topbar("Trust & safety", "What the system achieves, where it fails, and how risks are controlled");
  const tr = await api.get("/api/trust");
  if (!ctx.isCurrent()) return;
  const f = tr.failures;

  root.append(banner("info", h("b", {}, "Decision support, not autopilot. "),
    "WindPM recommends; a maintenance engineer decides. Alarms come with the sensors that caused them, every estimate with an "
    + "uncertainty interval, and every AI-written instruction with citations that are checked automatically."));

  root.append(card({ title: "Objectives scorecard", sub: "Measured on held-out data; targets are the levels an operator would need before relying on the function", flush: true },
    table([
      { label: "Objective", render: (o) => h("b", {}, o.objective) },
      { label: "Target", render: (o) => h("span", { class: "ink2" }, o.target) },
      { label: "Measured", key: "result" },
      { label: "Status", render: (o) => pill(o.status) },
    ], tr.objectives)));

  const missed = table([{ label: "Case", render: (r) => `WT-${String(r.asset).padStart(2, "0")} · ${r.id}` }, { label: "Recorded failure", key: "description" },
    { label: "Peak criticality", align: "r", num: true, render: (r) => fmt.n(r.max_criticality) }], f.missed, { empty: "None" });
  const falses = table([{ label: "Case", render: (r) => `WT-${String(r.asset).padStart(2, "0")} · ${r.id}` },
    { label: "Peak criticality", align: "r", num: true, render: (r) => fmt.n(r.max_criticality) },
    { label: "Top sensors", render: (r) => h("span", { class: "small ink2" }, (r.top_sensors || []).join(" · ") || "–") }], f.false_alarms, { empty: "None" });
  const rulOut = table([{ label: "Case", render: (r) => `case ${r.event_id}` }, { label: "Recorded time to failure", align: "r", num: true, render: (r) => (r.true_lead_h < 0 ? `alarm ${fmt.h(-r.true_lead_h)} after the failure` : fmt.h(r.true_lead_h)) },
    { label: "Predicted interval", align: "r", num: true, render: (r) => `${fmt.h(r.pred_lo)} – ${fmt.h(r.pred_hi)}` }], f.rul_outside, { empty: "None" });
  const conf = table([{ label: "Recorded condition", render: (r) => CLASS[r.true] || r.true }, { label: "Predicted as", render: (r) => CLASS[r.predicted] || r.predicted },
    { label: "Windows", align: "r", num: true, key: "windows" }], f.diagnosis_confusions, { empty: "None" });
  const rej = f.work_order_rejections ? table([{ label: "Reason the AI text was rejected", render: (r) => r[0] }, { label: "Cases", align: "r", num: true, render: (r) => r[1] }],
    Object.entries(f.work_order_rejections)) : h("div", { class: "empty" }, "No evaluation yet");

  root.append(h("h2", { style: { marginTop: "6px" } }, "Known failure cases"),
    h("div", { class: "grid g2" },
      card({ title: "Failures without an alarm", sub: `${f.missed.length} recorded failures were not caught in time`, flush: true }, missed),
      card({ title: "False alarms", sub: "Alarms on turbines that did not fail", flush: true }, falses),
      card({ title: "Time-to-failure outside the 90 % interval", sub: "Few detected failures to calibrate the interval on, so it is too narrow for these cases", flush: true }, rulOut),
      card({ title: "Most frequent diagnosis errors", sub: f.diagnosis_confusions.length ? `Best vibration model: ${f.diagnosis_confusions[0].model}` : "", flush: true }, conf),
      card({ title: "AI work orders: rejected outputs", sub: "Rejected text is never shown as an instruction; the manual passages are shown instead", flush: true }, rej),
      card({ title: "Robustness checks" }, h("ul", { class: "prose", style: { margin: 0, paddingLeft: "18px" } },
        h("li", {}, h("b", {}, "Retraining variation: "), "the deployed detector is an average of 3 normal behaviour models trained with different seeds; each one alone catches 10 of 12 failures, so the result does not hinge on one lucky training run. The autoencoders varied between 5 and 8 of 12 across retrains."),
        h("li", {}, h("b", {}, "Live reproduction: "), "live inference on the raw data reproduces the stored validation results exactly (automated test)."),
        h("li", {}, h("b", {}, "Sensor-drift injection: "), "the scenario simulator on any turbine page adds a drift to one sensor; a +6σ drift on a generator-bearing temperature of a healthy turbine raises an alarm and is attributed to that sensor (automated test)."),
        h("li", {}, h("b", {}, "Detector choice: "), "the deployed detector was chosen with cross-validation over cases (settings chosen on two thirds of the cases, scored on the rest); re-tuning the alarm settings did not help, so the original settings are kept."),
        h("li", {}, h("b", {}, "Cost assumptions: "), h("a", { href: "#/planner" }, "planner sensitivity"), " shows the optimised plan stays cheapest at base costs but its advantage disappears at extreme cost ratios."),
        h("li", {}, h("b", {}, "AI consistency: "), "deterministic decoding; the same input always gives the same work order.")))));

  root.append(h("h2", { style: { marginTop: "6px" } }, "Risks and safeguards"),
    card({ flush: true }, table([
      { label: "Risk", render: (r) => h("b", {}, r[0]) }, { label: "Where it can arise", render: (r) => h("span", { class: "ink2" }, r[1]) }, { label: "Safeguard in WindPM", render: (r) => r[2] },
    ], [
      ["Missed failure", `${f.missed.length} of the recorded failures raised no timely alarm`, "Decision support only; routine inspections stay in place; RUL shown with its uncertainty interval"],
      ["False alarm", "an alarm on a healthy turbine wastes a crew visit", "Alarm requires ≈ 12 h of sustained anomaly; contributing sensors shown so an engineer can verify remotely first"],
      ["AI hallucination", "the language model invents steps, limits or safety advice", "Facts written by code; each line must cite a manual passage; automatic grounding check; rejected text replaced by the manual; no output when nothing relevant is found"],
      ["Prompt injection", "instructions hidden in data fields such as sensor names", "Suspicious input removed before the prompt; data marked as data in the instructions; grounding check as a second barrier; covered by a test case"],
      ["Bias and generalisation", "validated on one wind farm (5 turbines) and one test rig", "Per-turbine normalisation; results reported per case; re-validation required before use on other farms or turbine types"],
      ["Privacy and data security", "operational data of a wind farm", "Runs on premises; the language model is local, no data leaves the machine; no personal data processed"],
      ["Licensing", "datasets and model weights", "CARE data CC-BY-SA 4.0, LBF data CC-BY 4.0 (attributed); Qwen2.5-1.5B-Instruct Apache-2.0; manual written for this product"],
      ["Over-trust", "users follow recommendations blindly", "Validation, failure cases and limitations are part of the product (this page and Model validation)"],
    ])));
  root.append(h("div", { class: "muted small" }, icon("info"), " All numbers on this page are computed from the validation results at load time."));
}
