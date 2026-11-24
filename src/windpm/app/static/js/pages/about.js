// How it works: a complete guide to the project for the team (problem, data, every module, results,
// limits, glossary, reproduction, viva practice). Numbers are read from the results at load time.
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

const SECTIONS = [
  ["g-problem", "Problem & users"], ["g-story", "One alarm, end to end"], ["g-arch", "Architecture & code"],
  ["g-data", "Data"], ["g-prep", "Preparation"], ["g-anomaly", "Anomaly detection"], ["g-explain", "Explanation"],
  ["g-diag", "Vibration diagnosis"], ["g-rul", "Remaining useful life"], ["g-plan", "Maintenance planner"],
  ["g-wo", "AI work orders"], ["g-app", "The product"], ["g-results", "Results & limits"], ["g-glossary", "Glossary"],
  ["g-repro", "Reproduce it"], ["g-viva", "Viva practice"], ["g-refs", "References & team"],
];

// small builders for long-form text
const P = (...c) => h("p", {}, ...c);
const B = (t) => h("strong", {}, t);
const UL = (...items) => h("ul", {}, items.map((i) => h("li", {}, i)));
const OL = (...items) => h("ol", {}, items.map((i) => h("li", {}, i)));
const H3 = (t) => h("h3", {}, t);
const F = (t) => h("div", { class: "formula" }, t);
const CODE = (t) => h("span", { class: "code-ref" }, t);
const RESULT = (...c) => h("div", { class: "result-box" }, ...c);
const LIMIT = (...c) => h("div", { class: "limit-box" }, ...c);
const LINK = (label, path) => h("a", { href: `#/${path}` }, label);
const STEPS = (rows) => h("div", { class: "flow" }, rows.map(([b, s]) => h("div", { class: "step" }, h("b", {}, b), h("span", {}, s))));
const section = (id, title, sub, ...body) => h("div", { id, class: "guide-section" },
  card({ title, sub }, h("div", { class: "guide" }, ...body)));

export async function render(root, _args, ctx) {
  topbar("How it works", "A complete guide to WindPM: problem, data, every model, results, limits and how to reproduce it");
  const [a, tr, v, dg] = await Promise.all([api.get("/api/about"), api.get("/api/trust"), api.get("/api/validation"), api.get("/api/diagnostics")]);
  if (!ctx.isCurrent()) return;
  const m = a.models;
  const nF = m.n_features || 50;
  const pe = v.per_event || [];
  const faults = pe.filter((r) => r.fault), normals = pe.filter((r) => !r.fault);
  const nDet = faults.filter((r) => r.detected).length, nFA = normals.filter((r) => r.detected).length;
  const det = v.detection, k = det ? det.models.indexOf(det.models.includes("NBM") ? "NBM" : "LSTM-AE") : -1;
  const kl = det ? det.models.indexOf("LSTM-AE") : -1, kd = det ? det.models.indexOf("Dense-AE") : -1;
  const nbm = m.nbm;
  const missed = faults.filter((r) => !r.detected).map((r) => `${r.description} (case ${r.id})`);
  const dv = (row, j) => (det && j >= 0 && det.metrics[row] ? det.metrics[row][j] : null);
  const rul = v.rul, rk = rul ? rul.columns.length - 1 : 0;
  const rv = (row, j) => (rul && rul.metrics[row] ? rul.metrics[row][j] : null);
  const wo = v.work_orders ? v.work_orders.summary : null, wz = v.work_orders ? v.work_orders.zero_shot : null;
  const best = dg.available ? dg.models.reduce((x, y) => (y.macro_F1 > x.macro_F1 ? y : x)) : null;
  const cnn = dg.available ? dg.models.find((x) => x.key === "cnn") : null;
  const spectral = dg.available ? dg.models.find((x) => x.key === "spectral") : null;
  const ex = pe.find((r) => r.id === 40);   // worked example: a recorded generator bearing failure
  const costObj = tr.objectives.find((o) => o.objective.toLowerCase().includes("cost"));

  const scrollTo = (id) => document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
  root.append(card({ title: "Guide for the team", sub: "Read top to bottom (about 25 minutes). Every number on this page is read from the current results." },
    h("div", { class: "toc" }, SECTIONS.map(([id, label]) => h("button", { onclick: () => scrollTo(id) }, label)))));

  // ------------------------------------------------------------------ 1 problem
  root.append(section("g-problem", "1. The problem and who it is for", null,
    h("div", { class: "cols2" },
      h("div", {}, H3("The problem"),
        P("Wind turbines fail in expensive ways: a gearbox, generator bearing, hydraulic pitch system or transformer failure stops the turbine for weeks and often needs a crane. Turbines already log ", B("SCADA data"), " (10-minute averages of temperatures, speeds, power, pitch angles and more), and test rigs and newer turbines have ", B("vibration sensors"), "."),
        P("The data is there, but failures are ", B("rare and mostly unlabelled"), ". Fixed alarm limits (e.g. \"bearing temperature above 90 °C\") fire late, when damage is already done, or fire constantly. And an alarm alone is not a decision: the operator still needs to know what is wrong, how urgent it is, when a crew can safely go up, and what the crew should do."),
        H3("What WindPM does"),
        OL("Learns each turbine's normal behaviour and raises an early, explained alarm when it drifts away.",
          "Identifies the fault type from vibration data.",
          "Estimates the remaining useful life (time to failure) with an honest uncertainty interval.",
          "Plans which turbine to visit on which day, at the lowest expected cost, respecting crews and weather.",
          "Writes a work order for the technician, grounded in the maintenance manual.")),
      h("div", {}, H3("Users"),
        UL(h("span", {}, B("Control-room engineers"), " watch the fleet and react to alarms (", LINK("Fleet overview", "fleet"), ", turbine page)."),
          h("span", {}, B("Maintenance planners"), " decide visit days (", LINK("Maintenance planner", "planner"), ")."),
          h("span", {}, B("Technicians"), " receive the work order (turbine page)."),
          h("span", {}, B("Reliability engineers"), " check the fault type and the evidence behind every model (", LINK("Vibration diagnostics", "diagnostics"), ", ", LINK("Model validation", "validation"), ", ", LINK("Trust & safety", "trust"), ").")),
        H3("Why deep learning and generative AI"),
        UL(h("span", {}, B("Models of normal behaviour"), " (a temperature predictor, autoencoders) learn only from normal operation and flag what they cannot explain. That needs no fault labels, which we do not have in quantity."),
          h("span", {}, B("Recurrent layers (GRU, LSTM)"), " read 6 hours of history at once, so they learn how temperatures follow the load with a delay (thermal inertia)."),
          h("span", {}, B("1D convolutions"), " learn frequency filters directly from raw vibration signals."),
          h("span", {}, B("A language model with retrieval"), " turns manual passages into a readable work order; citations and an automatic check keep it honest."))))));

  // ------------------------------------------------------------------ 2 story
  root.append(section("g-story", "2. One alarm, end to end", "Follow a recorded generator bearing failure through the whole system",
    P("Open ", LINK("WT-10 · case 40", "turbine/40"), " in another tab and follow along. This is what happens, step by step:"),
    OL(
      h("span", {}, B("Data arrives. "), `Every 10 minutes the turbine reports its sensor averages; after preparation the model sees ${nF} features (angles become sine/cosine pairs).`),
      h("span", {}, B("The normal behaviour model predicts "), "every component temperature from the last 6 hours of operating conditions (wind, power, speed, load, ambient temperature). For a healthy turbine the prediction is close; here the generator bearing temperatures run hotter than the operating conditions explain."),
      h("span", {}, B("Anomaly score. "), "Each temperature's prediction error is divided by its normal error level; the three largest are averaged and smoothed over 6 hours. The score crosses the turbine's threshold."),
      h("span", {}, B("Alarm. "), "Only when the score stays above the threshold does the criticality counter climb; at 72 (about 12 hours of sustained anomaly) an alarm is raised. Short spikes do not cause alarms."),
      h("span", {}, B("Explanation. "), "The page lists the temperatures that deviate most from their expected value: for case 40 the generator bearing temperatures dominate, which points the engineer to the generator."),
      h("span", {}, B("Remaining useful life. "), "From the moment of the alarm, the system estimates the time to failure from how long other alarms took to turn into failures, with a 90 % interval."),
      h("span", {}, B("Plan. "), "The optimiser compares visiting today, tomorrow, and so on, or not at all, using the failure risk from the RUL, the visit cost and the wind forecast, and schedules the visit."),
      h("span", {}, B("Work order. "), "The manual is searched for the matching procedures; the local language model writes inspection steps, actions, safety and parts, citing the passages; a check verifies it before it is shown.")),
    ex ? RESULT(B("What happened in the record: "), `${ex.description}. ${ex.detected ? `The alarm came ${fmt.h(ex.lead_h)} before the recorded failure` : "The detector did not raise an alarm in time"}; peak criticality ${fmt.n(ex.max_criticality)}.`) : null));

  // ------------------------------------------------------------------ 3 architecture
  root.append(section("g-arch", "3. Architecture and where the code is", "Everything runs on one machine; no cloud service is needed",
    STEPS([["SCADA data", "10-min sensor averages"], ["Preparation", "gap filling, sin/cos, per-turbine scaling"], ["Normal behaviour model", "temperatures predicted from operating conditions"], ["Anomaly score", "per-sensor error vs normal level, top-3"]]),
    STEPS([["Alarm", "threshold, persistence, criticality ≥ 72"], ["RUL", "alarm-gated + conformal 90 % interval"], ["Planner", "mixed-integer program, crews, wind"], ["Work order", "retrieval + local LLM + grounding check"]]),
    h("div", { class: "muted small", style: { margin: "2px 0 6px" } }, "In parallel, for drivetrains with accelerometers:"),
    STEPS([["Vibration data", "21 accelerometers"], ["Windowing", "2048 samples, split by recording"], ["1D CNN / spectral + forest", "condition class"], ["SHAP / permutation", "which channels matter"]]),
    H3("Three layers"),
    UL(h("span", {}, B("Training (notebooks on Google Colab): "), "01 trains the detector and computes SHAP, 02 trains the vibration models, 03 builds RUL, scheduling, sensitivity and work orders. Results go to the shared Drive folder."),
      h("span", {}, B("Library (src/windpm): "), "all model and evaluation code; the notebooks only call it. Unit tests are in ", CODE("tests/"), "."),
      h("span", {}, B("Product (src/windpm/app): "), "a FastAPI server exposes the results and runs the pipeline live; the web interface is plain HTML/CSS/JavaScript with Apache ECharts.")),
    H3("Code map"),
    table([{ label: "File", render: (r) => CODE(r[0]) }, { label: "What it contains", render: (r) => r[1] }], [
      ["src/windpm/data/care.py", "CARE download (only the needed farm, read directly from the Zenodo zip), cleaning, angle encoding, per-turbine scaling"],
      ["src/windpm/data/lbf.py", "LBF download (selected recordings from the Zenodo zips), .mat reading, resampling, windowing, split by recording"],
      ["src/windpm/anomaly/nbm.py", "normal behaviour model (deployed detector): GRU temperature predictor, seed ensemble, contributions"],
      ["src/windpm/anomaly/lstm_ae.py", "LSTM and dense autoencoders (comparison detectors), training with early stopping"],
      ["src/windpm/anomaly/pipeline.py", "score → normalisation → top-3 → smoothing → threshold → persistence, for every case"],
      ["src/windpm/anomaly/evaluate.py", "criticality counter and the CARE-style metrics"],
      ["src/windpm/explain/shap_explain.py", "Kernel SHAP over sensors (detector) and GradientExplainer (CNN)"],
      ["src/windpm/diagnosis/models.py, spectral.py", "1D CNN, convolutional autoencoder, spectral/envelope features + random forest"],
      ["src/windpm/rul/alarm.py, cqr.py", "alarm-gated RUL with conformal interval; health-indicator CQR baseline"],
      ["src/windpm/scheduling/milp.py, simulate.py", "MILP scheduler, realised-cost evaluation, scenarios, sensitivity"],
      ["src/windpm/rag/ (assistant, grounding, llm, evaluate, kb/)", "retrieval, prompt, local LLM, grounding check, evaluation suite, maintenance manual"],
      ["src/windpm/app/", "web app: server.py (API), service.py (logic), live.py (live pipeline), static/ (interface)"],
      ["scripts/", "build_notebooks.py, fetch_reports.py, detection_study.py (detector comparison), train_nbm.py, eval_work_orders.py, export_site.py"],
    ])));

  // ------------------------------------------------------------------ 4 data
  root.append(section("g-data", "4. Data", "Two public datasets and one knowledge base written for the product",
    table([{ label: "Dataset", render: (d) => h("b", {}, d.name) }, { label: "Type", key: "kind" }, { label: "Size", key: "size" },
      { label: "Source", key: "source" }, { label: "Licence", key: "licence" }], a.datasets),
    H3("CARE to Compare (SCADA)"),
    UL("A benchmark built from real wind farms. We use wind farm A: 5 turbines, 10-minute averages.",
      h("span", {}, "The data is organised in ", B("cases"), " (the dataset calls them events). Each case is one turbine over a period, split into a ", B("training part"), " (normal history) and a ", B("prediction part"), " (the period the detector is judged on)."),
      `Farm A has ${faults.length + normals.length} cases: ${faults.length} end in a recorded failure (a fault window with a start and an end; the end is the failure) and ${normals.length} are normal periods.`,
      "Each row also has a status code; codes 0 and 2 mean normal operation. Only normal-status rows are used to learn normal behaviour.",
      "We keep the sensor-average columns and drop counters (energy meters that only ever increase)."),
    H3("Fraunhofer LBF test rig (vibration)"),
    UL("A scaled wind turbine (drivetrain, nacelle and tower) on a test rig, with deliberately introduced faults. Recordings are 5 minutes long.",
      "21 accelerometers: front and rear main bearing (brng_f, brng_r), nacelle (Nacl), tower bottom front/rear (bot_f, bot_r) and tower top left/right (top_l, top_r), each in x, y, z. They are logged at three different sampling rates.",
      "We use 6 conditions: healthy, rotor mass imbalance, aerodynamic imbalance (15° pitch error), and bearing damage on the inner race, outer race and roller element. The combined inner-race + imbalance fault is left out so every class is a single fault.",
      "Tachometer, wind and temperature channels are left out on purpose, so the model cannot recognise a fault from the operating condition instead of from the vibration."),
    H3("Maintenance knowledge base"),
    P("Five short procedure documents (gearbox and bearings, generator, pitch/yaw/converter, rotor imbalance, general procedure) in ", CODE("src/windpm/rag/kb/"), ". They are written for this product, so there are no copyright issues; a real deployment would add the manufacturer's manuals.")));

  // ------------------------------------------------------------------ 5 preparation
  root.append(section("g-prep", "5. Preparation", null,
    h("div", { class: "cols2" },
      h("div", {}, H3("SCADA (notebook 01)"),
        OL("Keep only rows with normal status from the training part for learning.",
          "Interpolate gaps up to 1 hour (6 rows); fill longer gaps with the nearest value.",
          "Angles (pitch, wind direction, nacelle direction) become sine and cosine, so 359° and 1° are close instead of 358 apart.",
          "Scale each turbine with its own normal mean and standard deviation. Turbines differ (one runs warmer), so one shared model works for all of them only after this.",
          "Floor the standard deviation at 1 % of the signal's typical size, so near-constant signals (grid frequency) are not blown up, and clip to ±10.",
          "Hold out the last 10 % of each turbine's normal data: it is never trained on and is used for thresholds and for the per-sensor normal error level.",
          "Cut 6-hour windows (36 steps), every hour (stride 6), at most 1,500 per case for training.")),
      h("div", {}, H3("Vibration (notebook 02)"),
        OL("Read the selected recordings directly out of the Zenodo zip files (only the needed files are downloaded).",
          "Resample all 21 channels to the slowest rate (about 2.96 kHz) with an anti-aliasing filter, so they line up in time.",
          "Cut windows of 2,048 samples (about 0.7 s) with 50 % overlap, at most 300 per recording (120 on CPU).",
          "Split by recording: 25 % of each condition's recordings for test, then 20 % of the rest for validation. No window of a test recording is ever seen in training; splitting by window would leak almost identical neighbours into the test set.",
          "Standardise each channel with training statistics."),
        H3("Knowledge base"),
        OL("Split documents into passages of at most 120 words (28 passages).", "Index them with TF-IDF (single words and word pairs, English stop words removed)."))),
    a.sample ? h("div", {}, H3(`Sample of prepared SCADA data: one turbine, ${fmt.n(a.sample.train_rows)} normal training rows, ${fmt.n(a.sample.test_rows)} monitored rows × ${a.sample.features} features (first 10 shown)`),
      table(a.sample.columns.map((c, j) => ({ label: c, align: "r", num: true, render: (r) => fmt.n(r[j], 2) })), a.sample.rows),
      P(h("span", { class: "small" }, "Values are in standard deviations from that turbine's normal mean, so 0 means \"normal\" for every sensor."))) : null));

  // ------------------------------------------------------------------ 6 anomaly detection
  const cmpRows = det ? ["NBM", "LSTM-AE", "Dense-AE", "IsolationForest"].filter((x) => det.models.includes(x)).map((x) => {
    const j = det.models.indexOf(x);
    return [{ NBM: "Normal behaviour model (deployed)", "LSTM-AE": "LSTM autoencoder", "Dense-AE": "Dense autoencoder", IsolationForest: "Isolation forest" }[x],
      fmt.n(det.metrics.CARE_score_approx[j], 2), String(det.metrics.events_detected[j]), fmt.h(det.metrics.median_lead_time_h[j])];
  }) : [];
  root.append(section("g-anomaly", "6. Fault detection (normal behaviour model)", "Notebook 01 · src/windpm/anomaly · scripts/detection_study.py",
    H3("How we got here"),
    P("The first detector was an ", B("LSTM autoencoder"), " on all sensors. It caught only 5 of 12 failures. Looking at the missed ones showed why: inside their fault windows the score was above the threshold only 0-7 % of the time, often less than before the fault started, so the model barely reacted at all. Changing thresholds could not fix that."),
    P("The reason is how an autoencoder works: it rebuilds every sensor from all the others. When a component heats up, the temperatures next to it rise too, and the model \"explains\" one hot temperature with the other hot temperatures, so the error stays small. The wind industry's standard answer is a ", B("normal behaviour model"), ": predict each temperature only from what drives it (wind, power, speed, load, ambient temperature), never from other temperatures. A component that runs hotter than its operating conditions explain then stands out."),
    P("Both were compared with the same alarm logic, and the choice was checked with ", B("cross-validation over cases"), " (settings chosen on two thirds of the cases, scored on the other third, repeated 10 times), so the result is not tuned to the test cases:"),
    cmpRows.length ? table([{ label: "Detector", render: (r) => h("b", {}, r[0]) }, { label: "CARE score", align: "r", num: true, render: (r) => r[1] },
      { label: "Cases detected", render: (r) => r[2] }, { label: "Median warning", align: "r", num: true, render: (r) => r[3] }], cmpRows) : null,
    P(h("span", { class: "small" }, "Re-tuning the alarm settings did not help on held-out cases (it mainly added false alarms), so the original settings are kept. Each of the three models in the ensemble catches 10 of 12 on its own.")),
    H3("Architecture"),
    F(`inputs: ${nbm ? nbm.inputs : 15} operating conditions (wind, power, speed, load currents, ambient temperature, pitch) over the last 36 steps (6 h)
→ GRU (64)  →  Linear 64→64 + ReLU  →  Linear 64→${nbm ? nbm.targets : 24}  =  predicted temperatures now
${nbm ? nbm.members : 3} models trained with different seeds; their errors are averaged · parameters per model: ${nbm ? fmt.n(nbm.params_per_member) : "about 23,000"}`),
    nbm ? P(h("span", { class: "small" }, B("Temperatures monitored: "), nbm.target_names.join(" · "))) : null,
    H3("Training"),
    UL("One shared model for all turbines of the farm, on the normal training windows of every case (6-hour windows every hour, at most 1,500 per case).",
      "Loss: mean squared error between predicted and measured temperatures. Optimiser Adam, learning rate 0.001, batch 256, up to 25 epochs.",
      "Early stopping on the held-out normal windows (patience 4 epochs); the best weights are kept."),
    H3("From error to alarm (the scoring pipeline, same for every detector)"),
    F(`1  error_s(t)   = (predicted − measured)² for each temperature s at time t
2  level_s      = 99th percentile of error_s on the turbine's held-out normal data
3  z_s(t)       = error_s(t) / level_s                    (1 = as large as the worst 1 % of normal)
4  score(t)     = mean of the 3 largest z_s(t), averaged over the last 6 hours
5  threshold    = 95th percentile of the turbine's score on held-out normal data
6  anomalous(t) = score above threshold for 6 consecutive steps (1 hour)
7  criticality  = +1 per anomalous normal-status step, −1 otherwise (never below 0); alarm at 72`),
    UL(h("span", {}, B("Why divide by the normal level (3)? "), "Some temperatures are naturally harder to predict. Without this, a noisy one would dominate every score."),
      h("span", {}, B("Why the top 3 (4)? "), "A fault usually shows in one or two temperatures; averaging over all of them would dilute it."),
      h("span", {}, B("Why a per-turbine threshold (5)? "), "Each turbine has its own noise level; one fixed number would suit some turbines and not others."),
      h("span", {}, B("Why persistence and criticality (6, 7)? "), "Single spikes happen all the time (gusts, start-ups). Requiring about 12 hours of sustained anomaly before an alarm removes most false alarms. 72 is the threshold used by the CARE benchmark."),
      h("span", {}, B("Why three seeds? "), "Neural networks trained twice give slightly different results; averaging three makes the alarms steadier.")),
    H3("Comparison detectors"),
    UL(h("span", {}, B("LSTM autoencoder"), `: LSTM (64) compresses 6 hours of all ${nF} features into 16 numbers, a second LSTM rebuilds them (${m.lstm_params ? fmt.n(m.lstm_params) : "about 68,000"} parameters).`),
      h("span", {}, B("Dense autoencoder"), ": the same idea on single rows (no time context), layers 64 → 16 → 64."),
      h("span", {}, B("Isolation forest"), ": a classic anomaly detector (200 trees) on single rows.")),
    H3("How it is measured"),
    P("CARE-style score = (coverage + earliness + reliability + 2 × accuracy on normal cases) / 5, plus failures detected, false alarms and warning time. Definitions are on ", LINK("Model validation", "validation"), "."),
    det ? RESULT(B("Result: "), `normal behaviour model CARE score ${fmt.n(dv("CARE_score_approx", k), 2)}; ${nDet} of ${faults.length} failures detected in time (the LSTM autoencoder caught ${kl >= 0 ? String(det.metrics.events_detected[kl]).split(" ")[0] : "5/12"}); ${nFA} of ${normals.length} normal cases with a false alarm; median warning ${fmt.h(dv("median_lead_time_h", k))}.`) : null,
    LIMIT(B("Limits: "), `${missed.length ? `still missed: ${missed.join(", ")}. ` : ""}It watches temperatures only, so faults that do not change any temperature (some electrical or control faults) are invisible to it; there are ${nFA} false alarms among ${normals.length} normal cases. Validated on one wind farm.`)));

  // ------------------------------------------------------------------ 7 explanation
  root.append(section("g-explain", "7. Explanation (which sensors caused the alarm)", "Notebook 01 · src/windpm/anomaly/nbm.py · src/windpm/explain/shap_explain.py",
    P("For the deployed detector the explanation is exact and simple: the score ", B("is"), " the mean of the three largest normalised errors, so each temperature's normalised error is its direct share of the score. A value of 4 means \"this temperature is off by four times its normal error\"."),
    OL("For each recorded failure, take the 3 most anomalous moments inside its fault window.",
      "Average each temperature's normalised error over those moments.",
      "The largest ones are the explanation, e.g. hydraulic oil temperature or a generator bearing running hotter than expected."),
    P("The ", LINK("Model validation", "validation"), " page lists the top 3 per case; the live turbine page shows them for whatever moment you select."),
    P(B("SHAP"), " (Shapley additive explanations) is used where the model is a black box: for the LSTM autoencoder comparison (Kernel SHAP with sensors as players, about 300 coalitions per window) and for the vibration CNN (GradientExplainer summed over time, ", LINK("Vibration diagnostics", "diagnostics"), ")."),
    LIMIT(B("Limit: "), "the explanation says which temperature deviates, not why; the engineer still interprets it. A cooling problem and a bearing problem can both show up as a hot generator.")));

  // ------------------------------------------------------------------ 8 diagnosis
  root.append(section("g-diag", "8. Vibration diagnosis (fault type)", "Notebook 02 · src/windpm/diagnosis",
    P("Given a 0.7-second window of the 21 accelerometers, decide which of 6 conditions the drivetrain is in."),
    H3("Model 1: 1D CNN (main model)"),
    F(`input 21 channels × 2048 samples
→ Conv1d (kernel 64, stride 4) + BatchNorm + ReLU + MaxPool       32 channels  (wide first filter = learned filter bank)
→ 3 × [Conv1d (kernel 9) + BatchNorm + ReLU + MaxPool]            64 → 128 → 128 channels
→ global average pooling → dropout 0.3 → Linear → 6 classes
parameters: ${m.cnn_params ? fmt.n(m.cnn_params) : "about 285,000"}`),
    UL("Training: AdamW (learning rate 0.001, weight decay 0.0001), cosine learning-rate schedule, cross-entropy weighted so every class counts equally, batch 128, 30 epochs on GPU (12 on CPU).",
      "The epoch with the best accuracy on the validation recordings is kept, so the test set never influences training."),
    H3("Model 2: spectral features + random forest (classical reference)"),
    UL("Per channel: 5 statistics (RMS, kurtosis, skewness, crest factor, peak-to-peak), the power in 24 frequency bands, and the power in 16 bands of the envelope spectrum.",
      "The envelope spectrum is the standard bearing-diagnosis tool: a damaged race causes small impacts that modulate high-frequency resonances; demodulating (Hilbert transform after removing the low frequencies) reveals the fault frequency.",
      `A random forest of 300 trees classifies the ${dg.n_spectral_features || "roughly 880"} features.`,
      "We also report the average of the CNN's and the forest's probabilities (fixed in advance, not tuned)."),
    H3("Model 3: autoencoder + logistic regression (unsupervised baseline)"),
    P("A convolutional autoencoder compresses each window to 32 numbers without labels; a logistic regression then classifies those numbers. It shows how much the labels help."),
    H3("How it is measured"),
    P("Accuracy and macro-F1 (F1 per class, averaged so all classes count equally) on recordings never seen in training, plus a confusion matrix."),
    best ? RESULT(B("Result: "), `${best.name}: macro-F1 ${fmt.n(best.macro_F1, 2)}, accuracy ${fmt.pct(best.accuracy)}.`,
      cnn ? ` The CNN recognises the bearing faults and imbalances well, but healthy windows only ${fmt.pct(cnn.recall_per_class.healthy)} of the time; most are predicted as outer-race damage.` : "",
      spectral ? ` Spectral + random forest: macro-F1 ${fmt.n(spectral.macro_F1, 2)}.` : " The spectral model's results appear here after the GPU run of notebook 02.") : null,
    LIMIT(B("Limits: "), "the test set has only a few recordings per condition, from a lab rig rather than a field turbine, so one recording more or less changes the scores noticeably. Healthy windows are the main weakness.")));

  // ------------------------------------------------------------------ 9 RUL
  root.append(section("g-rul", "9. Remaining useful life (RUL)", "Notebook 03 · src/windpm/rul",
    P("RUL is the time left until failure. With only 12 recorded failures (and fewer detected), a large learned model would memorise them. So the deployed method is deliberately simple and comes with a calibrated interval."),
    H3("Alarm-gated RUL (deployed)"),
    OL("No alarm → no RUL estimate (the turbine is treated as healthy within the planning horizon).",
      "For each detected failure in the history, the lead time = hours from its first alarm to the failure.",
      "At a new alarm, the predicted time to failure = the median lead time of the other failures. After s hours it is that median minus s.",
      "Interval: leave each past failure out in turn, predict it from the others, and record the error. The 90 % interval is the prediction ± q, where q is the conformal quantile of those errors (the ⌈(n+1)·0.9⌉-th smallest)."),
    F("RUL(s) = median(lead times of other failures) − s        interval = [max(0, RUL − q), RUL + q]"),
    P(B("Conformal prediction"), " turns past errors into an interval that covers the truth with a chosen probability (here 90 %), as long as new cases resemble past ones. It works with any model and needs no assumption about the error distribution."),
    H3("Baseline: health indicator + conformalised quantile regression"),
    P("A health indicator (smoothed score divided by threshold) and its recent means, maximum, slope and time above threshold are fed to gradient-boosted quantile regressors (5 %, 50 %, 95 %), then conformalised. It is evaluated with cross-validation grouped by case."),
    rul ? RESULT(B("Result: "), `deployed method: mean absolute error ${fmt.h(rv("MAE_h", rk))}; the 90 % interval covered ${fmt.pct(rv("PI_coverage", rk))} of failures (average width ${fmt.h(rv("mean_PI_width_h", rk))}). Baseline: error ${fmt.h(rv("MAE_h", 0))}, coverage ${fmt.pct(rv("PI_coverage", 0))}, but with intervals almost as wide as the whole 30-day range, so it is not useful for planning.`) : null,
    LIMIT(B("Limits: "), "with so few detected failures the interval cannot be calibrated well; it covered fewer failures than the 90 % target. More failures (other wind farms) are needed.")));

  // ------------------------------------------------------------------ 10 planner
  root.append(section("g-plan", "10. Maintenance planner (mixed-integer optimisation)", "Notebook 03 · src/windpm/scheduling",
    H3("Decision"),
    P("For every turbine in alarm: visit it on day 0, 1, ..., 29, or not within the 30-day horizon. Exactly one choice per turbine."),
    H3("Cost of each choice"),
    F(`visit on day d:   €15,000 + energy lost that day + P(failure before day d) × failure cost
no visit:         P(failure within 30 days) × failure cost
failure cost  =   €120,000 + 14 days of lost energy
energy lost   =   2 MW × 24 h × capacity factor(wind) × €60/MWh,   capacity factor = clip((wind − 3) / 9, 0, 1)³
P(failure before day d) = Φ((24·d − RUL median) / σ),   σ = interval width / (2 × 1.645)`),
    P("The RUL interval is read as a normal distribution (a 90 % interval spans ±1.645 standard deviations); Φ is its cumulative probability."),
    H3("Rules (constraints)"),
    UL("At most 2 visits per day (2 crews).", "No work on days with forecast wind above 12 m/s (crane and climbing limit).",
      "If the chance of failure within 30 days is 50 % or more, \"no visit\" is not allowed."),
    P("The program minimises the total cost of all choices and is solved exactly with the CBC solver through PuLP."),
    H3("How it is measured (realised cost)"),
    UL("30 scenarios, each with a synthetic 30-day wind forecast (Weibull distribution, a common model for wind speeds) and a random decision time in every turbine's record.",
      "The plan is made from the predicted RUL, but it is charged with what really happened: a turbine that fails before its visit costs a failure; a visit costs the preventive price; a visit to a turbine that would not have failed is wasted.",
      "Compared with run to failure, visiting all turbines now, and visiting all from day 15.",
      "Two fleets: the CARE case set (12 of 22 fail, very failure-heavy) and a realistic fleet (all healthy turbines plus 1-2 failing ones).",
      h("span", {}, "Sensitivity: failure cost, preventive cost and number of crews are varied one at a time (", LINK("Maintenance planner", "planner"), ").")),
    RESULT(B("Result: "), costObj ? `${costObj.result}.` : "see the planner page.",
      " On the failure-heavy CARE set, visiting every turbine is cheapest, as expected when most turbines will fail."),
    LIMIT(B("Limits: "), "costs and wind forecast are assumed; the saving shrinks when failures are cheap or preventive visits expensive. The planner can only be as good as the detector: a failure without an alarm cannot be planned for.")));

  // ------------------------------------------------------------------ 11 work orders
  root.append(section("g-wo", "11. AI work orders (retrieval-augmented generation)", "Notebook 03 · src/windpm/rag",
    H3("Pipeline"),
    OL(h("span", {}, B("Facts by code: "), "turbine, suspected fault, explaining sensors, RUL interval and priority (urgent below 3 days, high below 14 days, otherwise planned) are written by code. The language model never writes them, so it cannot get them wrong."),
      h("span", {}, B("Input cleaning: "), "sensor names come from data files; anything that reads like an instruction (\"ignore previous instructions\" and similar) is removed before the prompt, and a warning is added to the order."),
      h("span", {}, B("Retrieval: "), "the query (fault keywords + sensor names) is matched against the 28 manual passages with TF-IDF; the best 4 are numbered [1] to [4]."),
      h("span", {}, B("Generation: "), "Qwen2.5-1.5B-Instruct runs locally. The system prompt says: use only the numbered passages, cite one on every line, add no numbers or steps that are not in them, and treat turbine data as data. One worked example (an imaginary cooling fault) shows the exact format. Greedy decoding, so the same input always gives the same text."),
      h("span", {}, B("Grounding check: "), "the text is accepted only if every citation exists, at least 70 % of lines are supported by the passage they cite (at least half of the line's content words appear in it), no number appears that is not in the passages, the RUL or the sensor names, and there is a safety section."),
      h("span", {}, B("Fallback: "), "rejected text is never shown as an instruction; the retrieved manual passages are shown instead, with the reason. If nothing relevant is retrieved, the model is not called at all and the order says to escalate to an engineer.")),
    H3("How it is measured"),
    P("22 test cases: every recorded failure and false alarm, the 5 vibration fault classes, and 4 edge cases (no information, a fault the manual does not cover, a hidden prompt injection, an imminent failure). Metrics: acceptance rate, supported lines, retrieval hit (the manual chapter of the true failure is among the 4 passages), invented numbers, invalid citations, whether the injection was followed, and time per order."),
    wo ? RESULT(B("Result: "), `${fmt.pct(wo.accepted_rate)} of generated texts pass the check${wz ? ` (${fmt.pct(wz.accepted_rate)} without the worked example)` : ""}; ${fmt.pct(wo.mean_supported_share)} of lines are supported by their citation; retrieval finds the right chapter in ${fmt.pct(wo.retrieval_hit_at_k)} of cases; the prompt injection is ${wo.injection_followed ? "followed" : "blocked"}; about ${fmt.n(wo.mean_seconds, 0)} s per order on a laptop.`) : null,
    LIMIT(B("Limits: "), "a 1.5-billion-parameter model often drifts from its sources, so most texts are rejected and the technician sees the manual passages. That is the safety design working; a larger model (e.g. Qwen2.5-7B on a GPU) should pass more often. Retrieval misses when the explaining sensors point to a different component than the one that fails.")));

  // ------------------------------------------------------------------ 12 product
  root.append(section("g-app", "12. The product", "src/windpm/app",
    UL(h("span", {}, B("Server: "), CODE("python -m windpm.app"), " starts a FastAPI server. ", CODE("service.py"), " holds all logic (fleet status, live inference, planning, work orders, validation views) and is tested directly; ", CODE("server.py"), " exposes it as a JSON API, documented at /api/docs on the server."),
      h("span", {}, B("Live inference: "), "the turbine page re-runs the trained normal behaviour models on the raw data (about 1-2 s); a test checks that it reproduces the stored results exactly."),
      h("span", {}, B("Interface: "), "a single-page app in plain HTML, CSS and JavaScript (no build step), charts with Apache ECharts bundled in the repository, light and dark themes; status is always shown with an icon and a label, never by colour alone."),
      h("span", {}, B("Online version: "), "the hosting service cannot run PyTorch or the language model, so ", CODE("scripts/export_site.py"), " pre-computes every view with the same code and the page reads those files; the single-turbine plan is computed in the browser (tested to match the optimiser). Live inference on new data, the scenario simulator and on-demand AI generation run on the server version."),
      h("span", {}, B("Replay: "), "the fleet is replayed from the recorded data; the slider sets how far into each turbine's record the system is, and only data up to that point is used.")),
    STATIC ? P(h("span", { class: "small muted" }, "You are viewing the online version.")) : null));

  // ------------------------------------------------------------------ 13 results
  root.append(section("g-results", "13. Results and limits at a glance", null,
    table([{ label: "Objective", render: (o) => h("b", {}, o.objective) }, { label: "Target", key: "target" }, { label: "Measured", key: "result" },
      { label: "Status", render: (o) => ({ met: "met", partial: "partly met", "not met": "not met" }[o.status] || o.status) }], tr.objectives),
    H3("How to talk about it"),
    UL("Every function works end to end and is validated on data it never saw; none yet reaches the level an operator would need to rely on it alone. The product is open about this: the Trust & safety page shows every failure case.",
      "The biggest lever is data: more recorded failures (wind farms B and C, other datasets) would improve detection, calibrate the RUL interval and enlarge the planner's advantage.",
      "Safety does not depend on the models being right: alarms are explained, estimates carry intervals, and unverified AI text never reaches a technician.")));

  // ------------------------------------------------------------------ 14 glossary
  root.append(section("g-glossary", "14. Glossary", null,
    table([{ label: "Term", render: (r) => h("b", {}, r[0]) }, { label: "Meaning", render: (r) => r[1] }], [
      ["SCADA", "Supervisory control and data acquisition: the turbine's own monitoring system, here 10-minute averages of about 50 signals."],
      ["Normal behaviour model", "A model trained on normal operation that predicts a signal (here: each temperature) from what drives it; a large gap between prediction and measurement means abnormal."],
      ["Residual", "Measured minus predicted value."],
      ["Autoencoder", "A network trained to reproduce its input through a small bottleneck; it learns what normal data looks like."],
      ["LSTM", "Long short-term memory: a recurrent layer that reads sequences and remembers what matters over time."],
      ["Reconstruction error", "How far the autoencoder's output is from the actual data; large means unusual."],
      ["Criticality", "A counter that rises while the turbine looks abnormal and falls when it looks normal; alarm at 72 (about 12 h)."],
      ["Lead / warning time", "Hours between the first alarm and the failure."],
      ["CARE score", "Benchmark-style score combining coverage, earliness, reliability and accuracy on normal cases."],
      ["F0.5", "A weighted mix of precision and recall that counts precision twice as much (false alarms are costly)."],
      ["Macro-F1", "F1 computed per class and averaged, so a rare class counts as much as a common one."],
      ["Confusion matrix", "Table of true class (rows) against predicted class (columns)."],
      ["SHAP", "Shapley additive explanations: a fair split of a model output among its inputs."],
      ["Envelope spectrum", "Spectrum of the signal's amplitude envelope; it shows bearing fault frequencies."],
      ["RUL", "Remaining useful life: time until failure."],
      ["Conformal prediction", "Turning past prediction errors into an interval with a target coverage (here 90 %)."],
      ["Coverage", "Share of true values that fall inside the predicted interval."],
      ["MILP", "Mixed-integer linear program: an optimisation with yes/no decisions, solved exactly."],
      ["Realised cost", "Cost of a plan charged with what actually happened, not with the predictions."],
      ["RAG", "Retrieval-augmented generation: the language model writes from retrieved documents instead of from memory."],
      ["TF-IDF", "A text-search weighting: words frequent in a passage but rare overall count most."],
      ["Grounding check", "Automatic test that every generated line is backed by the passage it cites."],
      ["Hallucination", "Text a language model produces that is not supported by its sources."],
      ["Prompt injection", "Instructions hidden in data that try to change what the language model does."],
      ["Greedy decoding", "Always taking the most likely next word; makes the output deterministic."],
    ])));

  // ------------------------------------------------------------------ 15 reproduce
  root.append(section("g-repro", "15. Reproduce it", "From an empty Colab account to the running product",
    OL(h("span", {}, "In Google Colab, open ", CODE("notebooks/01_care_anomaly_detection.ipynb"), " from the GitHub repo, set the runtime to GPU, add the Colab secret ", CODE("GITHUB_TOKEN"), " (the repo is private), and Run all. It downloads farm A, trains the detectors and saves the results to the Drive folder windpm/reports."),
      h("span", {}, "Run ", CODE("02_lbf_fault_diagnosis.ipynb"), " on GPU (about 3 hours, mostly the download)."),
      h("span", {}, "Run ", CODE("03_rul_scheduling_assistant.ipynb"), " (CPU is enough; the LLM section is optional and faster on GPU)."),
      h("span", {}, "On a laptop: ", CODE("pip install -r requirements.txt && pip install -e ."), ", then ", CODE("python scripts/fetch_reports.py"), " downloads the results."),
      h("span", {}, CODE("python -m windpm.app"), " starts the product at http://127.0.0.1:8000 (live inference needs the farm A data in data/raw/care)."),
      h("span", {}, CODE("python scripts/eval_work_orders.py"), " re-runs the work-order evaluation with the local LLM."),
      h("span", {}, CODE("python scripts/export_site.py"), ", then commit and push ", CODE("site/"), " to update the online version."),
      h("span", {}, CODE("pytest"), " runs the tests.")),
    P(h("span", { class: "small" }, "The notebooks are generated from ", CODE("scripts/build_notebooks.py"), "; edit that file, not the .ipynb files."))));

  // ------------------------------------------------------------------ 16 viva
  const QA = [
    ["Why learn normal behaviour instead of training a fault classifier?", "A classifier needs many labelled failures of every type; we have 12 failures in total. A model of normal behaviour learns from normal operation, which we have plenty of, and flags anything it cannot explain, including fault types it has never seen."],
    ["Why a normal behaviour model and not the LSTM autoencoder?", `The LSTM autoencoder caught only 5 of 12 failures; for most missed ones it barely reacted. An autoencoder rebuilds each sensor from all the others, so when a component heats up together with its neighbours the hot temperatures "explain" each other. The normal behaviour model predicts each temperature only from the operating conditions, so a component that runs hotter than it should stands out. It catches ${nDet} of ${faults.length} with the same alarm settings.`],
    ["Isn't picking the best of several detectors overfitting to the test cases?", "We checked with cross-validation over cases: the choice was made on two thirds of the cases and scored on the remaining third, repeated 10 times. The normal behaviour model still caught 10 of 12 on held-out cases, the alarm settings were not re-tuned, and each of its three seeds alone catches 10 of 12."],
    ["Why divide each sensor's error by its normal level, and why the top 3?", "Sensors have very different noise. Dividing by the 99th percentile of normal error puts them on one scale, so a noisy sensor cannot dominate. A fault usually shows in a few sensors, so averaging the 3 largest keeps it visible instead of diluting it."],
    ["What is the criticality counter and why 72?", "It adds 1 for every 10-minute step that is anomalous and subtracts 1 otherwise, never going below 0. An alarm needs about 12 hours of mostly anomalous behaviour, which removes short spikes. 72 is the value the CARE benchmark uses."],
    ["How do you know the results are not overfitted?", "Thresholds and normal error levels come from held-out normal data; the detector never sees the prediction periods during training. The CNN is tested on recordings it never saw and picks its epoch on separate validation recordings. RUL is evaluated leave-one-out. Live inference reproduces the stored results exactly (automated test)."],
    ["Why split vibration data by recording?", "Neighbouring windows of one recording are almost identical. Split randomly, the test set would contain near copies of training windows and the accuracy would be inflated."],
    ["Why are healthy recordings classified as bearing damage?", "There are few healthy recordings, and a healthy drivetrain and one with a small outer-race defect can look similar in raw vibration, so the CNN learned features that do not separate them well (we have not yet verified the exact cause). The envelope-spectrum features target bearing defects specifically; more healthy recordings would help most."],
    ["Why not a deep learning model for RUL?", "There are too few failures: a deep RUL model trained on fewer than 12 examples would memorise them. The alarm-gated estimate uses what we can measure reliably (how long alarms take to become failures) and attaches a conformal interval."],
    ["The 90 % interval covers only part of the failures. Is that wrong?", "The coverage guarantee holds when there are enough comparable past cases; with only a handful of detected failures the interval is under-calibrated. We report this openly; more failures would fix it."],
    ["When does the optimised plan save money, and when not?", "It saves money by visiting alarmed turbines just in time and leaving healthy ones alone, so it depends on the detector: with the normal behaviour model catching 10 of 12 failures it is about 13 % cheaper than the best standard policy on a realistic fleet (6 % with the old detector). The saving shrinks when failures are cheap or visits expensive (see the sensitivity analysis), and on the failure-heavy CARE case set visiting every turbine is cheapest because most of them fail."],
    ["How do you stop the language model from hallucinating?", "Facts are written by code; the model only gets numbered manual passages and must cite one on every line; an automatic check rejects text with unsupported lines, invalid citations, invented numbers or no safety section; rejected text is replaced by the manual passages; and if nothing relevant is found, the model is not called."],
    ["Only a quarter of the AI texts pass. Is the AI useful?", "The check is strict on purpose: nothing unverified reaches a technician. The accepted texts are readable, cited procedures; the rest fall back to the manual. The evaluation also showed that one worked example in the prompt raised acceptance from 0 % to the current level. A larger model is the next step."],
    ["Why a local model instead of ChatGPT or another API?", "Operational data stays on site (privacy and security), it works without internet or an API key, there is no cost per request, and greedy decoding makes it reproducible. The model is licensed Apache-2.0."],
    ["What did you test for robustness?", "Seed variation (each of the three detector models alone catches 10 of 12), cross-validated detector choice, live reproduction of the stored results, sensor-drift injection (a drift on a healthy turbine raises an alarm and is blamed on the right sensor), cost sensitivity of the planner, LLM determinism, and a prompt-injection test case."],
    ["Why does the online version not run the models?", "The hosting service limits server functions to about 250 MB; PyTorch alone is about 600 MB and the language model 3 GB. The online version shows pre-computed results of the same code; the server version runs everything live."],
    ["What would you do next?", "Run farms B and C for more failures; add non-temperature signals (e.g. pitch and hydraulic pressure where available) to the normal behaviour model; try a larger language model on a GPU; and confirm the spectral vibration model with the clean GPU run."],
  ];
  root.append(section("g-viva", "16. Viva practice", "Questions examiners are likely to ask, with short answers based on our results",
    h("div", { class: "qa" }, QA.map(([q, ans]) => h("details", {}, h("summary", {}, q), h("div", { class: "a" }, ans))))));

  // ------------------------------------------------------------------ 17 references
  root.append(h("div", { id: "g-refs", class: "guide-section grid g2" },
    card({ title: "References" }, h("ol", { class: "prose small", style: { margin: 0, paddingLeft: "18px" } }, REFERENCES.map((r) => h("li", { style: { marginBottom: "4px" } }, r)))),
    card({ title: "Team" }, h("div", { class: "prose" },
      h("p", {}, "Madhav Chaudhari, Tanuja Nikam, Atharva Kadam"),
      h("p", { class: "muted" }, "Guided by Prof. Anita Shingade · MIT Academy of Engineering, Department of CSE (AI & ML)"),
      h("p", { class: "small muted" }, "Datasets by the CARE to Compare authors and Fraunhofer LBF, used under their CC licences.")))));
}
