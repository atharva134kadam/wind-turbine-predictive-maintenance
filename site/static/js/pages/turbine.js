// Turbine detail: live inference on raw SCADA data, explanation, RUL, plan, AI work order, scenario simulator.
import { api, OFFLINE_MSG, STATIC } from "../api.js";
import { axis, base, mount, tokens } from "../charts.js";
import { go, state, topbar } from "../app.js";
import { truthToggle } from "./fleet.js";
import { banner, card, disclose, fmt, h, icon, pill, table, toast } from "../ui.js";

const scenarios = new Map();          // turbine id -> {sensor, magnitude, start}
const CRIT = 72;
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const parseT = (s) => Date.parse(String(s).replace(" ", "T"));   // Safari needs the ISO "T"

function query(inj) {
  return inj ? `?sensor=${encodeURIComponent(inj.sensor)}&magnitude=${inj.magnitude}&start=${inj.start}` : "";
}

function rulAt(d, i) {
  if (d.alarm_index === null || i < d.alarm_index) return null;
  const since = (parseT(d.time[i]) - parseT(d.time[d.alarm_index])) / 3.6e6;
  const md = d.rul_model.median_h - since, q = d.rul_model.q_h;
  return [Math.max(0, md - q), Math.max(0, md), Math.max(0, md + q)];
}

function statusAt(d, i) {
  if (state.truth && d.truth.fault && d.truth.failure_time && parseT(d.time[i]) >= parseT(d.truth.failure_time)) return "failed";
  if (d.alarm_index !== null && i >= d.alarm_index) return "alarm";
  return d.criticality[i] > 0 ? "watch" : "normal";
}

export async function render(root, args, ctx) {
  const id = Number(args[0]);
  const inj = scenarios.get(id) || null;
  const rerender = () => { root.replaceChildren(); render(root, args, ctx); };
  const simBtn = h("button", { class: "btn", title: STATIC ? OFFLINE_MSG : "Inject a sensor drift and re-run the pipeline",
    onclick: () => (STATIC ? toast(OFFLINE_MSG, 6000) : simPanel.toggleAttribute("hidden")) }, icon("flask"), "Scenario simulator");
  topbar(`Turbine case ${id}`, "Live inference on raw SCADA data",
    h("button", { class: "btn", onclick: () => go("fleet") }, icon("back"), "Fleet"), truthToggle(rerender), simBtn);
  const simPanel = h("div", { hidden: true });
  root.append(simPanel);
  const holder = h("div", { class: "skeleton", style: { minHeight: "420px" } });
  root.append(holder);
  let d;
  try {
    d = await api.get(`/api/turbines/${id}${query(inj)}`);
  } catch (err) {
    holder.replaceWith(banner("warn", h("b", {}, "Live inference is not available here. "), err.message,
      " The fleet, planner and validation views still work from the stored model outputs."));
    return;
  }
  if (!ctx.isCurrent()) return;
  holder.remove();
  const T = d.time.length;
  let i = T - 1;
  if (!inj && state.p < 1) i = Math.round(state.p * (T - 1));   // open at the fleet replay position
  topbar(`WT-${String(d.asset).padStart(2, "0")} · case ${d.id}`,
    STATIC ? `${cap(d.detector || "detector")} on the raw SCADA data · results pre-computed for the online version`
      : `Live inference on raw SCADA data · ${d.detector || "detector"} · computed in ${fmt.n(d.served_in_s, 1)} s`,
    h("button", { class: "btn", onclick: () => go("fleet") }, icon("back"), "Fleet"), truthToggle(rerender), simBtn);

  // ---------------------------------------------------------------- simulator panel
  const meta = state.meta || await api.get("/api/meta");
  const sensorSel = h("select", {}, meta.sensors.map((s) => h("option", { value: s.id, selected: (inj ? inj.sensor : "sensor_14_avg") === s.id || null },
    `${s.name} (${s.id})`)));
  const mag = h("input", { type: "range", min: 1, max: 10, step: 0.5, value: inj ? inj.magnitude : 6 });
  const st = h("input", { type: "range", min: 10, max: 90, step: 5, value: inj ? Math.round(inj.start * 100) : 50 });
  const magV = h("b", { class: "num" }, `${mag.value} σ`), stV = h("b", { class: "num" }, `${st.value} %`);
  mag.oninput = () => { magV.textContent = `${mag.value} σ`; };
  st.oninput = () => { stV.textContent = `${st.value} %`; };
  simPanel.append(card({ title: "Scenario simulator", sub: "Add a gradual sensor drift to the recorded data and see whether and when the system reacts. Used to test robustness; the stored record is never changed." },
    h("div", { class: "grid g4", style: { alignItems: "end" } },
      h("label", { class: "field" }, "Sensor", sensorSel),
      h("label", { class: "field" }, h("span", {}, "Drift size (normal std): ", magV), mag),
      h("label", { class: "field" }, h("span", {}, "Drift starts at ", stV, " of the record"), st),
      h("div", { style: { display: "flex", gap: "8px" } },
        h("button", { class: "btn primary", onclick: () => { scenarios.set(id, { sensor: sensorSel.value, magnitude: Number(mag.value), start: Number(st.value) / 100 }); rerender(); } }, icon("play"), "Run scenario"),
        inj ? h("button", { class: "btn", onclick: () => { scenarios.delete(id); rerender(); } }, "Back to recorded data") : null))));
  if (inj) {
    root.append(banner("warn", h("b", {}, "Simulated scenario. "), `${d.injected}. All results below are computed live on the modified data.`));
  }

  // ---------------------------------------------------------------- layout
  const scrub = h("input", { type: "range", min: 0, max: T - 1, step: 1, value: i, "aria-label": "Decision time" });
  const timeLbl = h("b", { class: "num" });
  const playBtn = h("button", { class: "btn sm icon-btn", title: "Play" }, icon("play"));
  const scoreEl = h("div", { class: "chart lg" });
  const critEl = h("div", { class: "chart sm" });
  const side = h("div", { class: "grid", style: { alignContent: "start" } });
  const statusCard = h("div"), rulCard = h("div"), sensorCard = h("div"), planCard = h("div"), woCard = h("div");
  side.append(statusCard, rulCard, sensorCard, planCard);

  root.append(h("div", { class: "grid g-main-side" },
    h("div", { class: "grid", style: { alignContent: "start" } },
      card({ title: "Anomaly score", sub: d.detector === "normal behaviour model"
        ? "How much hotter or colder the components run than their operating conditions explain, relative to this turbine's normal (log scale)"
        : "Reconstruction error relative to this turbine's normal behaviour (log scale)",
        right: h("div", { class: "legend" }, h("span", {}, h("i", { style: { background: "var(--series-1)" } }), "score"),
          h("span", {}, h("i", { style: { background: "var(--crit)" } }), "alarm threshold"), state.truth && d.truth.fault ? h("span", {}, h("i", { style: { background: "var(--warn)" } }), "recorded fault period") : null) },
        h("div", { style: { display: "flex", alignItems: "center", gap: "12px", marginBottom: "6px" } }, playBtn, scrub,
          h("span", { class: "small muted", style: { whiteSpace: "nowrap" } }, "Decision time ", timeLbl)),
        scoreEl),
      card({ title: "Criticality counter", sub: "Rises while the score stays above threshold in normal operation, falls otherwise; an alarm is raised at 72 (≈ 12 h)" }, critEl),
      woCard),
    side));

  // ---------------------------------------------------------------- charts
  const t = tokens();
  const markLines = () => {
    const ml = [{ yAxis: d.threshold, lineStyle: { color: t.crit, type: "dashed", width: 1.5 }, label: { show: false } },
      { xAxis: d.time[i], lineStyle: { color: t.ink, width: 1.5, type: "solid" }, label: { show: false } }];
    if (d.alarm_index !== null) ml.push({ xAxis: d.time[d.alarm_index], lineStyle: { color: t.crit, width: 1.5, type: "solid" },
      label: { show: true, formatter: "alarm", color: t.crit, position: "insideEndTop", fontSize: 11 } });
    return ml;
  };
  const idxAt = (iso) => { const ms = parseT(iso); const k = d.time.findIndex((x) => parseT(x) >= ms); return k < 0 ? T - 1 : k; };
  const truthArea = state.truth && d.truth.fault && d.truth.fault_start && d.truth.failure_time
    ? { silent: true, itemStyle: { color: t.warn, opacity: 0.14 },
        data: [[{ xAxis: d.time[idxAt(d.truth.fault_start)] }, { xAxis: d.time[idxAt(d.truth.failure_time)] }]] }
    : undefined;
  const scoreChart = mount(scoreEl, base({
    grid: { left: 52, right: 18, top: 18, bottom: 56 },
    tooltip: { trigger: "axis", valueFormatter: (v) => fmt.n(v, 3) },
    dataZoom: [{ type: "inside" }, { type: "slider", height: 18, bottom: 8, borderColor: t.line, fillerColor: t.soft, handleSize: 14 }],
    xAxis: axis("category", { data: d.time, boundaryGap: false, splitLine: { show: false },
      axisLabel: { color: t.ink3, fontSize: 11, formatter: (v) => v.slice(5, 10) } }),
    yAxis: axis("log", { min: (v) => Math.max(v.min, 0.01), axisLabel: { color: t.ink3, fontSize: 11, formatter: (v) => (v >= 1 ? fmt.n(v) : fmt.n(v, 2)) } }),
    series: [{ id: "score", name: "anomaly score", type: "line", data: d.score, showSymbol: false, lineStyle: { width: 1.4, color: t.s1 },
      itemStyle: { color: t.s1 }, markLine: { symbol: "none", silent: true, data: markLines() }, markArea: truthArea }],
  }));
  const critChart = mount(critEl, base({
    grid: { left: 52, right: 18, top: 14, bottom: 28 },
    xAxis: axis("category", { data: d.time, boundaryGap: false, splitLine: { show: false }, axisLabel: { color: t.ink3, fontSize: 11, formatter: (v) => v.slice(5, 10) } }),
    yAxis: axis("value", { min: 0 }),
    series: [{ id: "crit", name: "criticality", type: "line", data: d.criticality, showSymbol: false, step: "end",
      lineStyle: { width: 1.4, color: t.s1 }, itemStyle: { color: t.s1 }, areaStyle: { color: t.s1, opacity: 0.08 },
      markLine: { symbol: "none", silent: true, data: [{ yAxis: CRIT, lineStyle: { color: t.crit, type: "dashed" }, label: { formatter: "alarm level 72", color: t.crit, fontSize: 11, position: "insideEndTop" } },
        { xAxis: d.time[i], lineStyle: { color: t.ink, width: 1.5, type: "solid" }, label: { show: false } }] } }],
  }));
  scoreChart.on("click", (p) => { if (typeof p.dataIndex === "number") { scrub.value = p.dataIndex; update(p.dataIndex); } });

  // ---------------------------------------------------------------- side panels
  let planTimer = null, lastPlanKey = null;
  function update(ni) {
    i = ni;
    timeLbl.textContent = d.time[i];
    const status = statusAt(d, i), rul = rulAt(d, i);
    scoreChart.setOption({ series: [{ id: "score", markLine: { data: markLines() } }] });
    critChart.setOption({ series: [{ id: "crit", markLine: { data: [{ yAxis: CRIT, lineStyle: { color: t.crit, type: "dashed" }, label: { formatter: "alarm level 72", color: t.crit, fontSize: 11, position: "insideEndTop" } },
      { xAxis: d.time[i], lineStyle: { color: t.ink, width: 1.5 }, label: { show: false } }] } }] });

    statusCard.replaceChildren(card({ title: "Condition", right: pill(status) },
      h("dl", { class: "kv" },
        h("dt", {}, "Anomaly score"), h("dd", { class: "num" }, `${fmt.n(d.score[i], 2)} (threshold ${fmt.n(d.threshold, 2)})`),
        h("dt", {}, "Criticality"), h("dd", { class: "num" }, `${d.criticality[i]} / 72`),
        h("dt", {}, "Alarm raised"), h("dd", {}, d.alarm_index !== null && i >= d.alarm_index ? fmt.dt(d.time[d.alarm_index]) : "–"),
        state.truth && d.truth.fault ? [h("dt", {}, "Recorded failure"), h("dd", {}, `${d.truth.description} · ${fmt.dt(d.truth.failure_time)}`)] : null)));

    if (rul) {
      const span = Math.max(rul[2] * 1.15, 72);
      const pos = (v) => `${Math.min(100, (v / span) * 100)}%`;
      rulCard.replaceChildren(card({ title: "Remaining useful life", sub: "Median time to failure and 90 % interval (conformal, from past alarms)" },
        h("div", { class: "value num", style: { fontSize: "26px", fontWeight: 650 } }, fmt.h(rul[1])),
        h("div", { class: "interval" }, h("div", { class: "axis" }),
          h("div", { class: "range", style: { left: pos(rul[0]), width: `calc(${pos(rul[2])} - ${pos(rul[0])})` } }),
          h("div", { class: "med", style: { left: `calc(${pos(rul[1])} - 1px)` } })),
        h("div", { class: "interval-scale num" }, h("span", {}, "0 h"), h("span", {}, `90 % interval ${fmt.h(rul[0])} – ${fmt.h(rul[2])}`), h("span", {}, fmt.h(span)))));
    } else {
      rulCard.replaceChildren(card({ title: "Remaining useful life" }, h("div", { class: "muted" },
        "No alarm at this time, so no failure is expected within the planning horizon. An estimate appears as soon as an alarm is raised.")));
    }

    const ids = d.top_idx[i], vals = d.top_val[i];
    const mx = Math.max(vals[0], 3);
    sensorCard.replaceChildren(card({ title: "Contributing signals", sub: "Largest deviations from the expected value now, as a multiple of the turbine's normal error level" },
      h("div", { class: "bar-list" }, ids.map((j, k) => h("div", { class: "bar-row" },
        h("div", { class: "top" }, h("span", {}, d.sensors[j].name, h("span", { class: "muted small" }, ` · ${d.sensors[j].id}`)), h("b", { class: "num" }, `${fmt.n(vals[k], 1)}×`)),
        h("div", { class: "track" }, h("div", { class: "fill", style: { width: `${Math.min(100, (vals[k] / mx) * 100)}%`, background: vals[k] > 1 ? "var(--series-1)" : "var(--axis)" } })))))));

    clearTimeout(planTimer);
    if (!rul) {
      planCard.replaceChildren(card({ title: "Maintenance plan" }, h("div", { class: "muted" }, "No visit needed while the turbine is not in alarm.")));
    } else {
      const key = rul.map((v) => Math.round(v)).join(",");
      if (key !== lastPlanKey) {
        planCard.replaceChildren(card({ title: "Maintenance plan" }, h("div", { class: "muted" }, h("span", { class: "spin" }), " optimising…")));
        planTimer = setTimeout(async () => {
          try {
            const [lo, md, hi] = key.split(",");
            const p = await api.get(`/api/plan?lo=${lo}&md=${md}&hi=${hi}`);
            lastPlanKey = key;
            const day = p.day;
            planCard.replaceChildren(card({ title: "Maintenance plan", sub: "Mixed-integer optimisation over a 30-day wind forecast, 2 crews/day, no work above 12 m/s" },
              h("dl", { class: "kv" },
                h("dt", {}, "Recommended visit"), h("dd", {}, day === null ? "not within 30 days" : day === 0 ? "today" : `in ${day} days`),
                h("dt", {}, "Failure risk (30 d)"), h("dd", { class: "num" }, fmt.pct(p.p_fail)),
                h("dt", {}, "Expected cost"), h("dd", { class: "num" }, `€${fmt.n(p.expected_cost)}`),
                h("dt", {}, "Wind on visit day"), h("dd", { class: "num" }, day === null ? "–" : `${fmt.n(p.wind[day], 1)} m/s`))));
          } catch (err) { planCard.replaceChildren(card({ title: "Maintenance plan" }, banner("warn", err.message))); }
        }, 250);
      }
    }
  }

  // ---------------------------------------------------------------- work order
  const woBody = h("div", {}, h("div", { class: "muted" },
    "Creates a work order for the selected decision time from the alarm, the contributing signals, the RUL and the maintenance manual."));
  const draftBtn = h("button", { class: "btn" }, icon("doc"), "Draft from manual");
  const aiBtn = h("button", { class: "btn primary", disabled: meta.llm_available ? null : true,
    title: meta.llm_available ? "Local LLM (Qwen2.5-1.5B-Instruct) writes the procedure with citations; a grounding check verifies it" : "Local LLM not installed on this server" }, icon("spark"), "Generate with AI");
  woCard.append(card({ title: "Work order", sub: "Retrieval from the maintenance manual · optional local LLM with citations and an automatic grounding check",
    right: h("div", { style: { display: "flex", gap: "8px" } }, draftBtn, aiBtn) }, woBody));
  async function makeWO(useLLM) {
    if (d.alarm_index === null || (!STATIC && i < d.alarm_index)) { toast("No alarm at the selected time, so no work order is needed."); return; }
    draftBtn.disabled = aiBtn.disabled = true;
    woBody.replaceChildren(h("div", { class: "muted" }, h("span", { class: "spin" }), useLLM && !STATIC ? "  Generating with the local LLM (first use loads the model, about a minute)…" : "  Retrieving procedures…"));
    try {
      const o = await api.post(`/api/turbines/${id}/work-order`, { index: i, use_llm: useLLM, inject: inj });
      woBody.replaceChildren(renderWO(o));
    } catch (err) { woBody.replaceChildren(banner("warn", err.message)); }
    draftBtn.disabled = false; aiBtn.disabled = !meta.llm_available;
  }
  draftBtn.onclick = () => makeWO(false);
  aiBtn.onclick = () => makeWO(true);

  // ---------------------------------------------------------------- timing
  root.append(card({ title: "Pipeline timing", sub: STATIC ? "Measured when the results were computed (laptop CPU)" : "Measured for this request on this machine" },
    table([{ label: "Step", key: "k" }, { label: "Seconds", key: "v", align: "r", num: true }],
      Object.entries(d.timings).sort().map(([k, v]) => ({ k: k.replace(/^\d /, ""), v: fmt.n(v, 3) })))));

  // ---------------------------------------------------------------- scrubbing + playback
  scrub.oninput = (e) => update(Number(e.target.value));
  let timer = null;
  playBtn.onclick = () => {
    if (timer) { clearInterval(timer); timer = null; playBtn.replaceChildren(icon("play")); return; }
    if (i >= T - 1) i = 0;
    playBtn.replaceChildren(icon("pause"));
    const step = Math.max(1, Math.ceil(T / 240));
    timer = setInterval(() => {
      if (!document.body.contains(scrub)) { clearInterval(timer); return; }
      const ni = Math.min(T - 1, i + step);
      scrub.value = ni; update(ni);
      if (ni >= T - 1) { clearInterval(timer); timer = null; playBtn.replaceChildren(icon("play")); }
    }, 60);
  };
  update(i);
}

export function renderWO(o) {
  const note = o.note ? h("div", { style: { marginBottom: "10px" } }, banner("info", o.note)) : null;
  const facts = h("dl", { class: "kv", style: { marginBottom: "12px" } },
    h("dt", {}, "Priority"), h("dd", {}, o.priority),
    h("dt", {}, "Remaining useful life"), h("dd", { class: "num" }, o.rul ? fmt.rul(o.rul) : "–"),
    h("dt", {}, "Evidence"), h("dd", {}, o.sensors.join("; ")));
  const refs = disclose(`Manual passages used (${o.references.length})`,
    h("ol", { style: { margin: 0, paddingLeft: "18px" } }, o.references.map((r) => h("li", { style: { marginBottom: "6px" } },
      h("span", { class: "tag" }, r.source), r.text))));
  if (o.mode === "llm" && o.check && o.check.accepted) {
    const sections = [];
    let cur = null;
    for (const line of o.raw.split("\n")) {
      const s = line.trim();
      if (!s) continue;
      const m = s.match(/^(LIKELY CAUSE|INSPECTION|ACTIONS|SAFETY|PARTS)\s*:\s*(.*)$/i);
      if (m) { cur = { title: m[1], items: [] }; sections.push(cur); if (m[2]) cur.items.push(m[2]); }
      else if (cur) cur.items.push(s.replace(/^[-*•]\s*|^\d+[.)]\s*/, ""));
    }
    const withCites = (txt) => {
      const parts = txt.split(/(\[\d+\])/g);
      return parts.map((p) => /^\[\d+\]$/.test(p) ? h("span", { class: "cite" }, p.slice(1, -1)) : p);
    };
    return h("div", {}, note,
      h("div", { style: { display: "flex", gap: "8px", alignItems: "center", marginBottom: "10px" } }, pill("passed"),
        h("span", { class: "muted small" }, `${o.model} · ${fmt.n(o.seconds, 1)} s · ${o.check.n_bullets} lines, ${fmt.pct(o.check.supported_share)} supported by the cited passage`)),
      facts,
      sections.map((s) => h("div", { class: "wo-section" }, h("h4", {}, s.title.toLowerCase().replace(/^\w/, (c) => c.toUpperCase())),
        h("ul", {}, s.items.map((it) => h("li", {}, withCites(it)))))),
      refs);
  }
  return h("div", {}, note,
    o.mode === "llm"
      ? h("div", { style: { marginBottom: "10px" } }, banner("warn", h("b", {}, "AI text rejected by the grounding check: "),
          (o.check.problems || []).join("; "), ". The procedures below are the manual passages themselves, so nothing unverified reaches the technician."),
          disclose("Show the rejected AI text", h("div", { class: "doc" }, o.raw)))
      : h("div", { class: "muted small", style: { marginBottom: "8px" } }, `Drafted from the manual in ${fmt.n(o.seconds * 1000, 0)} ms.`),
    h("div", { class: "doc" }, o.text), refs);
}
