// How it works: problem, users, data, architecture, models, configuration, references.
import { api, STATIC } from "../api.js";
import { topbar } from "../app.js";
import { card, fmt, h, table } from "../ui.js";

const REFERENCES = [
  "Gück, C., Roelofs, C., Faulstich, S. (2024). CARE to Compare: a real-world benchmark dataset for early fault detection in wind turbine data. Data 9(12):138. doi:10.3390/data9120138",
  "Mostafavi, A., Friedmann, A. (2024). Wind turbine condition monitoring dataset of Fraunhofer LBF. Scientific Data 11:1108. doi:10.1038/s41597-024-03934-5",
  "Malhotra, P. et al. (2016). LSTM-based encoder-decoder for multi-sensor anomaly detection. arXiv:1607.00148",
  "Lundberg, S., Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS.",
  "Romano, Y., Patterson, E., Candès, E. (2019). Conformalized quantile regression. NeurIPS.",
  "Randall, R. B., Antoni, J. (2011). Rolling element bearing diagnostics: a tutorial. Mechanical Systems and Signal Processing 25(2):485-520.",
  "Lewis, P. et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. NeurIPS.",
  "Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115",
];

export async function render(root, _args, ctx) {
  topbar("How it works", "Problem, users, data, models and design decisions");
  const a = await api.get("/api/about");
  if (!ctx.isCurrent()) return;
  const m = a.models;

  root.append(h("div", { class: "grid g2" },
    card({ title: "The problem" }, h("div", { class: "prose" },
      h("p", {}, "Unplanned failures of gearboxes, generator bearings, hydraulic pitch systems and transformers stop a wind turbine for weeks and need expensive corrective repairs, often with a crane. Turbines already record ",
        h("strong", {}, "SCADA data every 10 minutes"), " and many have vibration sensors, but failures are ", h("strong", {}, "rare and mostly unlabelled"),
        ": fixed alarm limits react late or raise many false alarms."),
      h("p", {}, "Operators also have to turn an alarm into a decision: what is wrong, how urgent it is, when to send a crew in a safe weather window, and what the crew should do."))),
    card({ title: "Who it is for" }, h("div", { class: "prose" }, h("ul", {},
      h("li", {}, h("strong", {}, "Control-room engineers"), ": early alarms with the sensors that explain them (Fleet overview, Turbine view)."),
      h("li", {}, h("strong", {}, "Maintenance planners"), ": remaining useful life with uncertainty and a cost-optimal visit plan (Planner)."),
      h("li", {}, h("strong", {}, "Technicians"), ": a work order with inspection steps, actions, safety and parts, traceable to the manual (Turbine view)."),
      h("li", {}, h("strong", {}, "Reliability engineers"), ": vibration-based fault type (Diagnostics) and the evidence behind every model (Validation, Trust & safety)."))))));

  root.append(card({ title: "Objectives and how they are measured", flush: true }, table([
    { label: "Objective", render: (r) => h("b", {}, r[0]) }, { label: "Input → output", render: (r) => r[1] }, { label: "Measured by", render: (r) => h("span", { class: "ink2" }, r[2]) },
  ], [
    ["Detect developing faults early", "10-min SCADA (50 signals) → anomaly score, alarm, explaining sensors", "CARE score, failures detected, false alarms, warning time"],
    ["Identify the fault type", "accelerometer windows (21 channels) → condition class", "macro-F1, recall per class, confusion matrix"],
    ["Estimate time to failure", "alarm history → RUL with 90 % interval", "MAE, interval coverage"],
    ["Plan maintenance at lower cost", "RUL of all turbines + wind forecast + costs → visit plan", "realised cost against recorded failures, sensitivity"],
    ["Give technicians grounded instructions", "fault, sensors, RUL + maintenance manual → work order", "grounding check, retrieval hit, injection test"],
  ])));

  root.append(card({ title: "Architecture", sub: "Every step runs on one machine; no cloud service is needed" },
    h("div", { class: "flow" },
      [["SCADA data", "10-min sensor averages"], ["Preparation", "gap filling, angle sin/cos, per-turbine scaling"], ["LSTM autoencoder", "reconstructs normal behaviour"],
        ["Anomaly score", "per-sensor error vs normal level, top-3"]]
        .map(([b, s]) => h("div", { class: "step" }, h("b", {}, b), h("span", {}, s)))),
    h("div", { class: "flow" },
      [["Alarm", "threshold, persistence, criticality ≥ 72"], ["RUL", "alarm-gated + conformal 90 % interval"],
        ["Planner", "mixed-integer program, crews, wind"], ["Work order", "retrieval + local LLM + grounding check"]]
        .map(([b, s]) => h("div", { class: "step" }, h("b", {}, b), h("span", {}, s)))),
    h("div", { class: "muted small", style: { margin: "2px 0 6px" } }, "In parallel, for drivetrains with accelerometers:"),
    h("div", { class: "flow", style: { marginTop: "4px" } },
      [["Vibration data", "21 accelerometers"], ["Windowing", "2048 samples, split by recording"], ["1D CNN / spectral + forest", "condition class"], ["SHAP / permutation", "which channels matter"]]
        .map(([b, s]) => h("div", { class: "step" }, h("b", {}, b), h("span", {}, s)))),
    h("div", { class: "muted small", style: { marginTop: "8px" } },
      "Software: Python, PyTorch, scikit-learn, SHAP, PuLP (CBC solver), Hugging Face transformers, FastAPI; web interface in plain HTML/CSS/JavaScript with Apache ECharts. Models are trained in Jupyter notebooks (Google Colab); the app serves them through a JSON API (",
      STATIC ? "available on the on-premises server" : h("a", { href: "/api/docs", target: "_blank" }, "API docs"), ").",
      STATIC ? " This online version serves pre-computed results of the same pipeline; live inference, the scenario simulator and on-demand AI generation run on the on-premises server." : null)));

  root.append(card({ title: "Data", flush: true }, table([
    { label: "Dataset", render: (d) => h("b", {}, d.name) }, { label: "Type", key: "kind" }, { label: "Size", key: "size" },
    { label: "Source", key: "source" }, { label: "Licence", key: "licence" },
  ], a.datasets)));

  root.append(h("div", { class: "grid g2" },
    card({ title: "SCADA preparation" }, h("ul", { class: "prose", style: { margin: 0, paddingLeft: "18px" } },
      h("li", {}, "Only each turbine's normal-operation training rows are used to learn normal behaviour."),
      h("li", {}, "Gaps up to 1 h are interpolated, longer ones filled."),
      h("li", {}, "Angles (pitch, wind and nacelle direction) become sine/cosine pairs, so 359° → 0° is not a jump."),
      h("li", {}, "Each turbine is scaled with its own normal mean and standard deviation (floored for near-constant signals) and clipped to ±10."),
      h("li", {}, "6-hour windows (36 steps); the last 10 % of normal data is held out for validation and alarm thresholds."))),
    card({ title: "Vibration and manual preparation" }, h("ul", { class: "prose", style: { margin: 0, paddingLeft: "18px" } },
      h("li", {}, "Recordings are read directly from the published archives; sensors logged at different rates are resampled to ≈ 2.96 kHz."),
      h("li", {}, "2048-sample windows with 50 % overlap; train, validation and test are split by recording, never by window."),
      h("li", {}, "Spectral model: per channel 5 signal statistics plus band powers of the spectrum and the envelope spectrum."),
      h("li", {}, "Maintenance manual split into passages of ≤ 120 words and indexed with TF-IDF; the query is the fault plus the explaining sensors.")))));

  if (a.sample) {
    root.append(card({ title: "Prepared SCADA data (sample)", sub: `First rows of one turbine's monitored period after preparation · ${fmt.n(a.sample.train_rows)} normal training rows, ${fmt.n(a.sample.test_rows)} monitored rows × ${a.sample.features} features (first 10 shown)`, flush: true },
      table(a.sample.columns.map((c, j) => ({ label: c, align: "r", num: true, render: (r) => fmt.n(r[j], 2) })), a.sample.rows)));
  }

  root.append(card({ title: "Models and configuration", flush: true }, table([
    { label: "Function", render: (r) => h("b", {}, r[0]) }, { label: "Model", render: (r) => r[1] }, { label: "Parameters", align: "r", num: true, render: (r) => r[2] },
    { label: "Key configuration", render: (r) => h("span", { class: "small ink2" }, r[3]) }, { label: "Why this choice", render: (r) => h("span", { class: "small ink2" }, r[4]) },
  ], [
    ["Anomaly detection", `LSTM autoencoder: LSTM(${m.n_features || "F"}→64) → 16-d latent → LSTM(64) → ${m.n_features || "F"} outputs`, m.lstm_params ? fmt.n(m.lstm_params) : "–",
      "6 h windows, Adam 1e-3, batch 256, ≤ 25 epochs, early stopping; alarm: 95th-percentile threshold, 6 consecutive points, criticality ≥ 72",
      "Failures are rare: learning only normal behaviour needs no fault labels; the LSTM captures temporal patterns across all sensors. Compared with a dense autoencoder and an isolation forest."],
    ["Explanation", "Kernel SHAP over sensors (validation); normalised per-sensor error (live)", "–", "300 coalitions per explained window", "Engineers must see why an alarm fired before dispatching a crew."],
    ["Vibration diagnosis", "1D CNN: 4 conv blocks (32→128 channels, first kernel 64), global pooling", m.cnn_params ? fmt.n(m.cnn_params) : "–",
      "Adam 1e-3, batch 128, epoch chosen on validation recordings", "Convolutions learn frequency filters from raw signals; compared with spectral features + random forest and an autoencoder baseline."],
    ["Remaining useful life", "Alarm-gated lead time + leave-one-out conformal interval", "–", "α = 0.10 (90 % interval)",
      "With only 12 recorded failures a complex regressor over-fits; conformal intervals have a coverage guarantee. Compared with health-indicator quantile regression."],
    ["Scheduling", "Mixed-integer linear program (PuLP / CBC)", "–", "30-day horizon, 2 crews/day, no work above 12 m/s, preventive €15k, failure €120k + 14 days downtime",
      "Exact optimum over crews, weather windows and failure risk; compared with run-to-failure and fixed schedules."],
    ["Work orders", m.llm ? `${m.llm.name}, local, greedy decoding` : "Qwen2.5-1.5B-Instruct", m.llm ? `${fmt.n(m.llm.parameters / 1e9, 2)} B` : "1.5 B",
      "one worked example in the prompt, 4 retrieved passages, ≤ 400 new tokens", "Turns manual passages into readable instructions; small open model runs on site without an API key; citations make it checkable."],
  ])));

  root.append(h("div", { class: "grid g2" },
    card({ title: "References" }, h("ol", { class: "prose small", style: { margin: 0, paddingLeft: "18px" } }, REFERENCES.map((r) => h("li", { style: { marginBottom: "4px" } }, r)))),
    card({ title: "Team" }, h("div", { class: "prose" },
      h("p", {}, "Madhav Chaudhari, Tanuja Nikam, Atharva Kadam"),
      h("p", { class: "muted" }, "Guided by Prof. Anita Shingade · MIT Academy of Engineering, Department of CSE (AI & ML)"),
      h("p", { class: "small muted" }, "Datasets by the CARE to Compare authors and Fraunhofer LBF, used under their CC licences.")))));
}
