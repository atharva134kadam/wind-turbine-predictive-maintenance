// Vibration diagnostics: which fault the drivetrain has, from accelerometer data (Fraunhofer LBF test rig).
import { api } from "../api.js";
import { axis, base, mount, tokens } from "../charts.js";
import { topbar } from "../app.js";
import { banner, card, fmt, h, kpi, table } from "../ui.js";

const CLASS = {
  healthy: "Healthy", mass_imbalance: "Rotor mass imbalance", aero_imbalance: "Aerodynamic imbalance",
  bearing_inner: "Bearing inner race", bearing_outer: "Bearing outer race", bearing_roller: "Bearing roller element",
};
const nice = (c) => CLASS[c] || c;

export async function render(root, _args, ctx) {
  topbar("Vibration diagnostics", "Fault type classification from 21 drivetrain and tower accelerometers");
  const d = await api.get("/api/diagnostics");
  if (!ctx.isCurrent()) return;
  if (!d.available) { root.append(banner("info", "No diagnosis results yet (run notebook 02).")); return; }
  const t = tokens();
  const best = d.models.reduce((a, b) => (b.macro_F1 > a.macro_F1 ? b : a));
  const worst = Object.entries(best.recall_per_class).reduce((a, b) => (b[1] < a[1] ? b : a));
  const s = d.settings;

  root.append(
    banner("info", h("b", {}, "Validated on unseen recordings. "),
      "Every score below comes from recordings the models never saw during training (split by recording, not by window)."
      + (s ? ` Run: ${s.device.toUpperCase()}, ${s.files_per_folder} recordings per fault folder, ${fmt.n(s.train_val_test_windows[2])} test windows.` : "")),
    h("div", { class: "grid g4" },
      kpi("Best model", best.name, `selected by macro-F1`, "check"),
      kpi("Macro-F1", fmt.n(best.macro_F1, 2), "average F1 over the 6 classes", "gauge"),
      kpi("Accuracy", fmt.pct(best.accuracy), "share of test windows correct", "check"),
      kpi("Weakest class", nice(worst[0]), `recall ${fmt.n(worst[1], 2)}`, "alert")));

  // model comparison: single measure across models -> one colour, best highlighted
  const cmpEl = h("div", { class: "chart sm" });
  const recEl = h("div", { class: "chart" });
  root.append(h("div", { class: "grid g2" },
    card({ title: "Model comparison", sub: "Macro-F1 on held-out recordings" }, cmpEl),
    card({ title: "Recall per condition", sub: "Share of each condition's test windows recognised correctly",
      right: h("div", { class: "legend" }, d.models.map((m, k) => h("span", {}, h("i", { style: { background: [t.s1, t.s2, t.s3, t.s4][k] } }), m.name.split(" (")[0]))) }, recEl)));
  mount(cmpEl, base({
    grid: { left: 210, right: 50, top: 8, bottom: 24 },
    tooltip: { trigger: "item", formatter: (p) => `${p.name}<br><b>${fmt.n(p.value, 3)}</b>` },
    xAxis: axis("value", { max: 1 }),
    yAxis: axis("category", { data: d.models.map((m) => m.name), inverse: true, splitLine: { show: false } }),
    series: [{ type: "bar", barMaxWidth: 20, data: d.models.map((m) => ({ value: m.macro_F1, itemStyle: { color: m === best ? t.s1 : t.neutral, borderRadius: [0, 4, 4, 0] } })),
      label: { show: true, position: "right", color: t.ink2, fontSize: 11, formatter: (p) => fmt.n(p.value, 2) } }],
  }));
  mount(recEl, base({
    grid: { left: 44, right: 14, top: 14, bottom: 52 },
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v) => fmt.n(v, 2) },
    xAxis: axis("category", { data: d.classes.map(nice), splitLine: { show: false }, axisLabel: { color: t.ink3, fontSize: 11, interval: 0, width: 90, overflow: "break" } }),
    yAxis: axis("value", { max: 1 }),
    series: d.models.map((m, k) => ({ name: m.name, type: "bar", barMaxWidth: 14, barGap: "15%",
      data: d.classes.map((c) => m.recall_per_class[c]), itemStyle: { color: [t.s1, t.s2, t.s3, t.s4][k], borderRadius: [4, 4, 0, 0] } })),
  }));

  // confusion matrix with model switch
  const cmEl = h("div", { class: "chart lg" });
  const sel = h("select", {}, d.models.map((m) => h("option", { value: m.key, selected: m === best || null }, m.name)));
  const drawCM = () => {
    const m = d.models.find((x) => x.key === sel.value);
    const cm = m.confusion_matrix, n = d.classes.length;
    const rowSum = cm.map((r) => r.reduce((a, b) => a + b, 0) || 1);
    const data = [];
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const share = cm[i][j] / rowSum[i];
      const strong = t.dark ? share > 0.6 : share > 0.45;          // label ink that stays readable on the cell
      data.push({ value: [j, i, cm[i][j], share], label: { color: strong ? (t.dark ? "#0b0b0b" : "#ffffff") : t.ink } });
    }
    mount(cmEl, base({
      grid: { left: 150, right: 20, top: 10, bottom: 70 },
      tooltip: { trigger: "item", formatter: (p) => `true <b>${nice(d.classes[p.value[1]])}</b><br>predicted <b>${nice(d.classes[p.value[0]])}</b><br>${p.value[2]} windows (${fmt.pct(p.value[3])} of the class)` },
      xAxis: axis("category", { data: d.classes.map(nice), name: "predicted", nameLocation: "middle", nameGap: 52, splitLine: { show: false }, axisLabel: { color: t.ink3, fontSize: 11, interval: 0, width: 90, overflow: "break" } }),
      yAxis: axis("category", { data: d.classes.map(nice), inverse: true, splitLine: { show: false } }),
      visualMap: { show: false, min: 0, max: 1, dimension: 3, inRange: { color: t.seq } },
      series: [{ type: "heatmap", data, itemStyle: { borderColor: t.surface, borderWidth: 2, borderRadius: 4 },
        label: { show: true, formatter: (p) => (p.value[2] ? p.value[2] : ""), fontSize: 11 }, emphasis: { itemStyle: { borderColor: t.ink, borderWidth: 1 } } }],
    }));
  };
  sel.onchange = drawCM;
  root.append(card({ title: "Confusion matrix", sub: "Rows: true condition · columns: predicted · colour: share of the true class", right: sel }, cmEl));
  drawCM();

  // channel importance
  if (d.cnn_channel_importance || d.rf_channel_importance) {
    const parts = [];
    if (d.cnn_channel_importance) {
      const el = h("div", { class: "chart lg" });
      const classes = Object.keys(d.cnn_channel_importance), chans = Object.keys(d.cnn_channel_importance[classes[0]]);
      const data = [];
      classes.forEach((c, i) => chans.forEach((ch, j) => data.push([j, i, d.cnn_channel_importance[c][ch]])));
      const mx = Math.max(...data.map((x) => x[2]));
      parts.push(card({ title: "Where the CNN looks", sub: "Share of SHAP attribution per accelerometer channel, per condition (brng = bearing housing, Nacl = nacelle, bot/top = tower bottom/top)" }, el));
      setTimeout(() => mount(el, base({
        grid: { left: 150, right: 20, top: 10, bottom: 50 },
        tooltip: { trigger: "item", formatter: (p) => `${nice(classes[p.value[1]])} · ${chans[p.value[0]]}<br><b>${fmt.pct(p.value[2], 1)}</b> of attribution` },
        xAxis: axis("category", { data: chans, splitLine: { show: false }, axisLabel: { color: t.ink3, fontSize: 10, rotate: 45, interval: 0 } }),
        yAxis: axis("category", { data: classes.map(nice), inverse: true, splitLine: { show: false } }),
        visualMap: { show: false, min: 0, max: mx, inRange: { color: t.seq } },
        series: [{ type: "heatmap", data, itemStyle: { borderColor: t.surface, borderWidth: 1 } }],
      })), 0);
    }
    if (d.rf_channel_importance) {
      const el = h("div", { class: "chart lg" });
      const e = Object.entries(d.rf_channel_importance).sort((a, b) => b[1] - a[1]);
      parts.push(card({ title: "Where the spectral model looks", sub: "Drop in macro-F1 when one channel's features are shuffled" }, el));
      setTimeout(() => mount(el, base({
        grid: { left: 80, right: 40, top: 10, bottom: 24 },
        tooltip: { trigger: "item", formatter: (p) => `${p.name}: <b>${fmt.n(p.value, 3)}</b>` },
        xAxis: axis("value"), yAxis: axis("category", { data: e.map((x) => x[0]), inverse: true, splitLine: { show: false } }),
        series: [{ type: "bar", barMaxWidth: 12, data: e.map((x) => x[1]), itemStyle: { color: t.s1, borderRadius: [0, 4, 4, 0] } }],
      })), 0);
    }
    root.append(h("div", { class: parts.length > 1 ? "grid g-main-side" : "grid" }, parts));
  }

  root.append(card({ title: "Per-condition results", flush: true }, table(
    [{ label: "Condition", render: (r) => nice(r.c) }, ...d.models.map((m) => ({ label: m.name, align: "r", num: true, render: (r) => fmt.n(m.recall_per_class[r.c], 2) }))],
    d.classes.map((c) => ({ c })))));
}
