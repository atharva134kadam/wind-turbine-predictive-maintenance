"""Dashboard sections that present the project along the course rubric (CO1, CO2, CO4, CO5).
The result tabs (CO3) are in app.py. Every number shown here is read from the result files or
computed live; nothing is hard-coded except descriptive text."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------- shared text
METRIC_DEFS = {
    "CARE score": "Benchmark-style score (Gück et al. 2024), our approximation: (coverage + earliness + reliability "
                  "+ 2 × accuracy) / 5. Higher is better, max 1.",
    "Coverage": "Point-wise F0.5 inside the labelled fault windows: are the fault time steps flagged (precision "
                "weighted more than recall)?",
    "Accuracy (normal events)": "Share of time steps on healthy turbines without a false flag.",
    "Earliness": "Detections in the first half of the fault window count fully, later ones less: rewards early warnings.",
    "Reliability": "Event-level F0.5: an event counts as detected when the criticality counter reaches 72 "
                   "(about 12 h of sustained anomaly).",
    "Lead time": "Hours from the first alarm to the end of the fault window (the failure).",
    "Macro-F1": "F1 score (harmonic mean of precision and recall) per fault class, averaged so every class counts "
                "equally, however many windows it has.",
    "Recall per class": "Share of a class's test windows that were classified correctly.",
    "MAE / RMSE": "Mean absolute / root-mean-square error of the predicted time to failure, in hours.",
    "Interval coverage": "Share of true failure times that fall inside the predicted 90 % interval; should be close to 0.9.",
    "Realised cost": "Cost of a maintenance policy charged against the true failure times: missed failure = corrective "
                     "repair + 14 days downtime, visit = preventive cost + lost energy, visit to a healthy turbine is wasted.",
    "Grounding (work orders)": "Share of generated lines whose words are found in the passage they cite; accepted = all "
                               "citations valid, ≥ 70 % of lines supported, no invented numbers, a safety section.",
    "Retrieval hit@k": "The knowledge-base file that matches the true failure is among the k retrieved passages.",
}


def metric_definitions(keys: list[str]):
    with st.expander("Metric definitions"):
        st.markdown("\n".join(f"- **{k}**: {METRIC_DEFS[k]}" for k in keys))


REFERENCES = [
    "Gück, C., Roelofs, C., Faulstich, S. (2024). CARE to Compare: a real-world benchmark dataset for early fault "
    "detection in wind turbine data. *Data* 9(12):138. doi:10.3390/data9120138",
    "Mostafavi, A., Friedmann, A. (2024). Wind turbine condition monitoring dataset of Fraunhofer LBF. "
    "*Scientific Data* 11:1108. doi:10.1038/s41597-024-03934-5",
    "Malhotra, P. et al. (2016). LSTM-based encoder-decoder for multi-sensor anomaly detection. arXiv:1607.00148",
    "Lundberg, S., Lee, S.-I. (2017). A unified approach to interpreting model predictions (SHAP). NeurIPS.",
    "Romano, Y., Patterson, E., Candès, E. (2019). Conformalized quantile regression. NeurIPS.",
    "Randall, R. B., Antoni, J. (2011). Rolling element bearing diagnostics: a tutorial. "
    "*Mechanical Systems and Signal Processing* 25(2):485-520.",
    "Lewis, P. et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. NeurIPS.",
    "Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115",
]


def _param_count(path: Path) -> int | None:
    try:
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        return int(sum(v.numel() for v in sd.values() if hasattr(v, "numel")))
    except Exception:
        return None


# ----------------------------------------------------------------------------- CO1
def render_problem(ctx: dict):
    st.subheader("Problem")
    st.markdown(
        "Unplanned failures of wind turbine components (gearbox, generator bearings, hydraulic pitch system, "
        "transformer) cause weeks of downtime and expensive corrective repairs with cranes. Turbines already "
        "log SCADA data every 10 minutes and test rigs/turbines record vibration, but faults are **rare and "
        "mostly unlabelled**, so fixed alarm thresholds either react too late or raise many false alarms. "
        "Operators also have to turn an alarm into a decision: what is wrong, how urgent it is, when to send "
        "a crew, and what the crew should do.")
    c1, c2 = st.columns(2)
    c1.markdown("**Intended users**\n"
                "- control-room engineers: early, explained alarms\n"
                "- maintenance planners: time to failure and a cost-optimal visit plan\n"
                "- technicians: a work order with inspection steps, actions, safety and parts")
    c2.markdown("**Objectives (each measured in the CO3 tabs)**\n"
                "1. detect faults early from SCADA with few false alarms (CARE score, lead time)\n"
                "2. identify the fault type from vibration (macro-F1)\n"
                "3. estimate remaining time to failure with an honest 90 % interval (MAE, coverage)\n"
                "4. plan maintenance at lower realised cost than standard policies\n"
                "5. generate work orders that are grounded in the maintenance manual (grounding check)")
    st.markdown("**Input → output**")
    st.dataframe(pd.DataFrame([
        ["10-min SCADA sensors of a turbine (≈50 signals)", "anomaly score, alarm, sensors that explain it"],
        ["accelerometer windows (21 channels)", "fault class (healthy, bearing inner/outer/roller, mass/aero imbalance)"],
        ["alarm history", "remaining useful life with 90 % interval"],
        ["RUL of all turbines + wind forecast + costs", "which turbine to visit on which day"],
        ["fault, sensors, RUL + maintenance manual", "work order text with citations"],
    ], columns=["input", "output"]), hide_index=True, width="stretch")

    st.subheader("Why deep learning and generative AI, and why these techniques")
    st.dataframe(pd.DataFrame([
        ["SCADA anomaly detection", "LSTM autoencoder (generative: reconstructs normal behaviour)",
         "Dense autoencoder, Isolation Forest",
         "Faults are rare, so a model that learns only normal operation and flags what it cannot reconstruct needs "
         "no fault labels; the LSTM sees 6 h of temporal context across all sensors."],
        ["Explanation", "Kernel SHAP over sensors", "raw per-sensor error",
         "Operators must see why an alarm fired; SHAP attributes the score to sensors."],
        ["Vibration diagnosis", "1D CNN on raw windows", "spectral/envelope features + random forest, "
         "convolutional autoencoder + logistic regression",
         "Convolutions learn frequency filters directly from the signal; the feature-based model is the classical "
         "condition-monitoring reference."],
        ["Remaining useful life", "alarm-gated lead time + conformal interval", "health-indicator regression (CQR)",
         "With only 12 failures a complex regressor over-fits; conformal intervals give a coverage guarantee."],
        ["Scheduling", "mixed-integer linear program (PuLP/CBC)", "run-to-failure, fixed schedules",
         "Exact optimum for crews, weather windows and failure risk."],
        ["Work orders", "retrieval + local LLM (Qwen2.5-1.5B-Instruct) + grounding check", "template only",
         "An LLM turns retrieved manual passages into readable instructions; retrieval and citation checks keep it "
         "grounded; a local open model needs no API key and keeps data on site."],
    ], columns=["module", "chosen", "compared with", "reason"]), hide_index=True, width="stretch")

    st.subheader("Where each course outcome is shown in this app")
    st.dataframe(pd.DataFrame([
        ["CO1 problem & technique selection", "this tab"],
        ["CO2 data processing & model implementation", "CO2 · Data & models"],
        ["CO3 performance analysis", "CO3 tabs: metrics, baselines, confusion matrices, coverage, costs, grounding"],
        ["CO4 effectiveness, reliability, responsible AI", "CO4 · Reliability & responsible AI (+ fault injection in the live demo)"],
        ["CO5 application & integration", "CO5 · Live demo: data → model → alarm → RUL → plan → work order"],
    ], columns=["course outcome", "where"]), hide_index=True, width="stretch")
    with st.expander("References"):
        st.markdown("\n".join(f"{i + 1}. {r}" for i, r in enumerate(REFERENCES)))


# ----------------------------------------------------------------------------- CO2
def render_data(ctx: dict):
    R, events, scores, diag, wo, setup = (ctx.get(k) for k in ("R", "events", "scores", "diag", "wo_eval", "setup"))
    st.subheader("Datasets and knowledge source")
    rows = []
    if events is not None:
        n_a = int(events.is_anomaly.sum())
        rows.append(["CARE to Compare, wind farm A (SCADA, 10-min)", "Zenodo record 15846963", "CC-BY-SA 4.0",
                     f"{len(events)} events ({n_a} faults, {len(events) - n_a} normal), "
                     f"{len(scores):,} scored prediction rows" if scores is not None else f"{len(events)} events"])
    if diag is not None:
        s = diag.get("settings", {})
        extra = f", windows train/val/test {s['train_val_test_windows']}" if "train_val_test_windows" in s else ""
        rows.append(["Fraunhofer LBF wind turbine test rig (vibration)", "Zenodo record 11820598", "CC-BY 4.0",
                     f"{len(diag['classes'])} classes, {len(diag['channels'])} accelerometer channels{extra}"])
    if wo is not None:
        kb = wo["summary"]["knowledge_base"]
        rows.append(["Maintenance knowledge base (written for this project)", "src/windpm/rag/kb/", "project files",
                     f"{len(kb['files'])} documents, {kb['chunks']} passages"])
    st.dataframe(pd.DataFrame(rows, columns=["data", "source", "licence", "size"]), hide_index=True, width="stretch")
    st.caption("Both datasets are public and anonymised (turbine IDs only, no personal data). "
               "Raw data is not stored in the repository; notebooks download it from Zenodo.")

    st.subheader("Preprocessing")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**SCADA (notebook 01)**\n"
                "- keep each event's normal-status training rows\n"
                "- interpolate short gaps (≤ 1 h), fill the rest\n"
                "- angles (pitch, wind/nacelle direction) → sin/cos, so 359° → 0° is not a jump\n"
                "- scale per turbine with its own normal mean/std (std floored for near-constant signals), clip ±10\n"
                "- 36-step windows (6 h), stride 6 for training\n"
                "- last 10 % of each turbine's normal data held out for validation and thresholds")
    c2.markdown("**Vibration (notebook 02)**\n"
                "- read .mat recordings straight from the Zenodo zips\n"
                "- 21 accelerometers at different rates → resampled to the slowest (≈2.96 kHz)\n"
                "- 2048-sample windows, 50 % overlap\n"
                "- split by **recording** (train/validation/test), never by window\n"
                "- z-score per channel with training statistics\n"
                "- spectral model: per channel 5 statistics + spectrum and envelope-spectrum band powers "
                f"({diag['n_spectral_features'] if diag and 'n_spectral_features' in diag else '≈880'} features in total)")
    c3.markdown("**Knowledge base (work orders)**\n"
                "- markdown documents split into passages of ≤ 120 words\n"
                "- TF-IDF index (1-2 word n-grams, English stop words)\n"
                "- query = fault label + top SHAP sensor names\n"
                "- top 4 passages numbered and given to the LLM")
    if setup is not None:
        with st.expander("Sample of processed SCADA data (event 0, first rows of the prediction period, scaled)"):
            p = ctx["sample_event"]()
            st.dataframe(pd.DataFrame(p.X_test[:8], columns=p.columns).round(2), width="stretch")
            st.caption(f"{p.X_train.shape[0]:,} normal training rows and {p.X_test.shape[0]:,} prediction rows "
                       f"× {p.X_test.shape[1]} features for this turbine.")

    st.subheader("System architecture")
    st.graphviz_chart("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontsize=11];
      scada [label="SCADA 10-min\\n(CARE farm A)"]; vib [label="Vibration\\n(LBF rig)"]; kb [label="Maintenance\\nknowledge base"];
      prep [label="Cleaning, sin/cos,\\nper-turbine scaling"]; lstm [label="LSTM autoencoder\\n(reconstruction error)"];
      alarm [label="Score, threshold,\\npersistence, criticality"]; shap [label="SHAP\\n(top sensors)"];
      cnn [label="1D CNN /\\nspectral + RF"]; rul [label="Alarm-gated RUL\\n+ conformal 90% PI"];
      milp [label="MILP scheduler\\n(crews, wind)"]; rag [label="TF-IDF retrieval"]; llm [label="Qwen2.5 LLM\\n+ grounding check"];
      ui [label="Streamlit dashboard", fillcolor="#fdf0d5"];
      scada -> prep -> lstm -> alarm -> rul -> milp -> ui; lstm -> shap; vib -> cnn; cnn -> rag; shap -> rag; kb -> rag;
      rul -> llm; rag -> llm -> ui; alarm -> ui; cnn -> ui }""")

    st.subheader("Models and configuration")
    lstm_p = _param_count(R / "lstm_ae_farmA.pt")
    cnn_p = _param_count(R / "cnn1d_lbf.pt")
    llm = wo["summary"]["model"] if wo is not None else None
    n_feat = len(setup.meta["columns"]) if setup is not None else None
    st.dataframe(pd.DataFrame([
        ["LSTM autoencoder", f"LSTM({n_feat or 'F'}→64) → Linear 64→16 (latent) → Linear 16→64 → LSTM(64→64) → Linear 64→{n_feat or 'F'}",
         f"{lstm_p:,}" if lstm_p else "n/a", "window 36, Adam lr 1e-3, batch 256, ≤25 epochs, early stopping (patience 4), MSE"],
        ["Anomaly scoring", "per-sensor error / 99th pct. of normal error → mean of top 3 → 6 h smoothing", "-",
         "threshold 95th pct. of normal scores, 6 consecutive points, criticality ≥ 72"],
        ["1D CNN", "4 × [Conv1d → BatchNorm → ReLU → MaxPool], 32→128 channels, first kernel 64 → global avg pool → dropout 0.3 → Linear",
         f"{cnn_p:,}" if cnn_p else "n/a", "Adam lr 1e-3, batch 128, 30 epochs (GPU) / 12 (CPU), epoch chosen on validation recordings"],
        ["Spectral + random forest", f"{diag['n_spectral_features'] if diag and 'n_spectral_features' in diag else '≈880'} "
         "hand-crafted features → 300 trees", "-", "max_features √n, min_samples_leaf 2, balanced class weights"],
        ["Alarm-gated RUL", "median alarm-to-failure lead of the other faults, LOO conformal residual quantile", "-", "α = 0.10 (90 % interval)"],
        ["MILP scheduler", "binary visit-day variables, crew limit, wind ≤ 12 m/s, must-fix if P(fail) > 0.5", "-",
         "30-day horizon, preventive €15k, failure €120k + 14 days downtime, €60/MWh"],
        ["LLM", llm["name"] if llm else "Qwen2.5-1.5B-Instruct", f"{llm['parameters']:,}" if llm else "1.5 B",
         "local, greedy decoding, ≤ 400 new tokens, one-shot prompt, 4 retrieved passages"],
    ], columns=["model", "architecture / workflow", "parameters", "key configuration"]), hide_index=True, width="stretch")
    st.caption("Frameworks: PyTorch, scikit-learn, SHAP, PuLP (CBC solver), Hugging Face transformers, Streamlit, Plotly. "
               "Training ran on Google Colab (GPU/CPU); the dashboard and LLM run on a laptop.")


# ----------------------------------------------------------------------------- CO4
def _verdict(x, good, ok):
    return "met" if x >= good else "partly met" if x >= ok else "not met"


def render_reliability(ctx: dict):
    per_event, events, diag, loo, rul_m, sens, wo = (ctx.get(k) for k in
                                                     ("per_event", "events", "diag", "loo", "rul_m", "sens", "wo_eval"))
    st.subheader("Does the system meet its objectives?")
    rows = []
    if per_event is not None:
        a, n = per_event[per_event.is_anomaly], per_event[~per_event.is_anomaly]
        share = a.detected.mean()
        rows.append(["1 early fault detection", f"{int(a.detected.sum())}/{len(a)} faults detected, "
                     f"{int(n.detected.sum())}/{len(n)} false alarms, median warning {a.lead_time_h.median():.0f} h",
                     _verdict(share, 0.75, 0.4)])
    if diag is not None:
        keys = [k for k in ("cnn", "spectral", "ensemble", "ae") if k in diag]
        best = max(keys, key=lambda k: diag[k]["macro_F1"])
        worst_cls = min(diag[best]["recall_per_class"].items(), key=lambda kv: kv[1])
        rows.append(["2 fault type from vibration", f"best macro-F1 {diag[best]['macro_F1']:.2f} ({best}); weakest class "
                     f"{worst_cls[0]} (recall {worst_cls[1]:.2f})", _verdict(diag[best]["macro_F1"], 0.85, 0.6)])
    if rul_m is not None and rul_m.shape[1] > 1:
        col = rul_m.columns[-1]
        cov = float(rul_m.loc["PI_coverage", col])
        rows.append(["3 time to failure with honest interval", f"MAE {float(rul_m.loc['MAE_h', col]):.0f} h, "
                     f"90 % interval covers {cov:.0%} of failures (target 90 %)", _verdict(cov, 0.85, 0.5)])
    if sens is not None:
        base = sens[(sens.parameter == "failure cost (EUR)") & (sens.value == 120000)]
        if len(base):
            sv = float(base["MILP_saving_vs_best_alternative_%"].iloc[0])
            rows.append(["4 cheaper maintenance", f"optimised plan {sv:.0f} % cheaper than the best standard policy "
                         "(realistic fleet, base costs)", _verdict(sv, 10, 1)])
    if wo is not None:
        s = wo["summary"]
        rows.append(["5 grounded work orders", f"{s['accepted_rate']:.0%} of generated texts pass the grounding check; "
                     "the rest fall back to the manual passages; injection blocked: "
                     f"{not s.get('injection_followed')}", _verdict(s["accepted_rate"], 0.8, 0.2)])
    st.dataframe(pd.DataFrame(rows, columns=["objective", "measured result", "verdict"]), hide_index=True, width="stretch")
    st.caption("Verdict rule (fixed thresholds per objective): detection ≥ 75 % / ≥ 40 % of faults; macro-F1 ≥ 0.85 / "
               "≥ 0.6; interval coverage ≥ 85 % / ≥ 50 %; cost saving ≥ 10 % / ≥ 1 %; accepted work orders ≥ 80 % / ≥ 20 %.")

    st.subheader("Failure cases")
    c1, c2 = st.columns(2)
    if per_event is not None and events is not None:
        pe = per_event.merge(events[["event_id", "description"]], on="event_id", how="left")
        c1.markdown("**Missed faults (no alarm before failure)**")
        c1.dataframe(pe[pe.is_anomaly & ~pe.detected][["event_id", "description", "max_criticality"]],
                     hide_index=True, width="stretch")
        c1.markdown("**False alarms (alarm on a healthy turbine)**")
        c1.dataframe(pe[~pe.is_anomaly & pe.detected][["event_id", "max_criticality"]], hide_index=True, width="stretch")
    if diag is not None:
        best = max([k for k in ("cnn", "spectral", "ensemble", "ae") if k in diag], key=lambda k: diag[k]["macro_F1"])
        cm, cls = np.array(diag[best]["confusion_matrix"]), diag["classes"]
        off = [(cm[i, j], cls[i], cls[j]) for i in range(len(cls)) for j in range(len(cls)) if i != j and cm[i, j] > 0]
        conf = pd.DataFrame(sorted(off, reverse=True)[:5], columns=["windows", "true class", "predicted as"])
        c2.markdown(f"**Most common diagnosis errors ({best})**")
        c2.dataframe(conf, hide_index=True, width="stretch")
    if loo is not None and len(loo):
        out = loo[(loo.true_lead_h < loo.pred_lo) | (loo.true_lead_h > loo.pred_hi)]
        c2.markdown("**RUL: failures outside the 90 % interval**")
        c2.dataframe(out[["event_id", "true_lead_h", "pred_lo", "pred_med", "pred_hi"]].round(0), hide_index=True,
                     width="stretch")
    if wo is not None:
        probs = pd.Series([p.split(" (")[0].split(":")[0] for c in wo["cases"] for p in c["check"]["problems"]])
        if len(probs):
            st.markdown("**Work orders: why generated texts were rejected**")
            st.dataframe(probs.str.replace(r"only \d+% of", "too few", regex=True).value_counts()
                         .rename_axis("reason").reset_index(name="cases"), hide_index=True, width="stretch")

    st.subheader("Robustness and consistency checks")
    checks = ["**Run-to-run variation**: retraining changes the number of detected faults (LSTM autoencoder 5 of 12 on "
              "Colab vs 6 in a local retrain; dense autoencoder 8 vs 6), so differences of one or two events between "
              "models are within noise.",
              "**Live reproduction**: the live demo re-runs the trained LSTM on the raw data; its alarms are identical to "
              "the notebook's saved output (tested in tests/test_live.py).",
              "**Fault injection** (live demo): add a synthetic drift to any sensor of a healthy turbine and check "
              "whether and when the system raises an alarm and blames the right sensor."]
    if sens is not None:
        checks.append("**Cost assumptions**: the scheduling result was recomputed with failure cost €60k–240k, "
                      "preventive cost €7.5k–30k and 1–3 crews (CO3 · Maintenance scheduling). The advantage of the "
                      "optimised plan shrinks to zero at extreme costs.")
    if wo is not None:
        s = wo["summary"]
        checks.append(f"**LLM consistency**: greedy decoding, same input twice gives identical text: {s.get('deterministic')}. "
                      f"Prompt comparison: zero-shot vs one-shot on the same {s['cases']} cases (CO3 · Work orders).")
    st.markdown("\n".join(f"- {c}" for c in checks))

    st.subheader("Responsible AI: risks and mitigations")
    missed, falses = "some faults raise no alarm in time", "healthy turbines can be alarmed"
    if per_event is not None:
        a, n = per_event[per_event.is_anomaly], per_event[~per_event.is_anomaly]
        missed = f"{int((~a.detected).sum())} of {len(a)} faults raised no alarm in time"
        falses = f"{int(n.detected.sum())} of {len(n)} healthy turbines alarmed"
    st.dataframe(pd.DataFrame([
        ["Safety (missed fault)", missed,
         "decision support only; routine inspections stay in place; uncertainty shown as RUL intervals"],
        ["Safety (false alarm)", falses, "alarm needs ~12 h of sustained anomaly; "
         "SHAP sensors let an engineer verify before dispatch"],
        ["Hallucination", "LLM invents steps, numbers or safety advice", "facts written by code; every line must "
         "cite a passage; automatic grounding check; rejected text replaced by the manual passages; abstain when "
         "nothing is retrieved"],
        ["Prompt injection", "instructions hidden in data fields (e.g. sensor names)", "suspicious input removed "
         "before the prompt; system prompt treats data as data; grounding check as second barrier; tested"],
        ["Bias / generalisation", "one wind farm (A), one test rig, 12 failures", "per-turbine scaling; results "
         "reported per event; other farms/turbine types need re-validation before use"],
        ["Privacy", "operational data of a wind farm", "public anonymised datasets; LLM runs locally, no data "
         "leaves the machine; no personal data processed"],
        ["Licensing / copyright", "datasets and model weights", "CARE CC-BY-SA 4.0, LBF CC-BY 4.0 (cited); "
         "Qwen2.5-1.5B-Instruct Apache-2.0; knowledge base written for this project"],
        ["Transparency", "black-box models", "SHAP for alarms and vibration channels; citations in work orders; "
         "all metrics and failure cases shown"],
    ], columns=["risk", "where it arises", "mitigation in this project"]), hide_index=True, width="stretch")


# ----------------------------------------------------------------------------- CO5
def render_live(ctx: dict):
    from windpm.dashboard import live
    setup, events, alarms = ctx.get("setup"), ctx.get("events"), ctx.get("alarms")
    st.markdown("Runs the trained models **live** on raw SCADA data: data preparation → LSTM autoencoder → "
                "anomaly score and alarm → explanation → remaining useful life → maintenance plan (MILP) → work order "
                "(retrieval + LLM). Move the time slider to see what the system knew at that moment.")
    if setup is None:
        st.warning(f"Live demo needs the CARE farm A data and the trained model: {ctx.get('setup_error')}. "
                   "Download the data with notebook 01 (or `python -c \"from windpm.data.care import download_care; "
                   "download_care('data/raw/care', farms=('A',))\"`) and put lstm_ae_farmA.pt in the reports folder.")
        return
    lab = {r.event_id: f"event {r.event_id} · {'FAULT: ' + str(r.description) if r.is_anomaly else 'healthy turbine'}"
           for r in events.itertuples()}
    c1, c2 = st.columns([2, 3])
    e = c1.selectbox("Turbine event (input data)", list(lab), format_func=lab.get, key="live_event")
    inj = c2.toggle("Simulate a sensor fault (robustness test)", key="live_inject")
    fault = None
    if inj:
        cols = setup.meta["columns"]
        k1, k2, k3 = c2.columns(3)
        col = k1.selectbox("sensor", cols, index=cols.index("sensor_14_avg") if "sensor_14_avg" in cols else 0,
                           format_func=lambda c: setup.farm.describe(c)[:60], key="live_col")
        mag = k2.slider("drift (std)", 1.0, 10.0, 6.0, 0.5, key="live_mag")
        start = k3.slider("starts at", 0.1, 0.9, 0.5, 0.05, format="%.2f", key="live_start")
        fault = (col, float(mag), float(start))
    if st.button("Run pipeline", type="primary", key="live_run"):
        st.session_state["live"] = ctx["score_event"](e, fault)
    res = st.session_state.get("live")
    if res is None or res.event_id != e:
        st.info("Choose an event and press **Run pipeline**.")
        return
    if res.injected:
        st.caption(f"Injected: {res.injected}")
    sc = res.scores
    i = st.slider("Decision time (row of the prediction period)", 0, len(sc) - 1, len(sc) - 1, key="live_t")
    import time
    timings = dict(res.timings)
    leads = alarms[alarms.event_id != e].lead_h.dropna().to_numpy()
    t0 = time.time()
    d = live.decision_at(res, i, leads)
    timings["4 alarm + RUL"] = time.time() - t0
    ev = events[events.event_id == e].iloc[0]
    m = st.columns(5)
    m[0].metric("Time", str(d["time"])[:16])
    m[1].metric("Anomaly score / threshold", f"{d['score']:.2f} / {d['threshold']:.2f}")
    m[2].metric("Criticality (alarm at 72)", d["criticality"])
    m[3].metric("Alarm", "YES" if d["alarm"] else "no", help=f"first alarm {d['alarm_time']}" if d["alarm"] else None)
    m[4].metric("RUL (90 % interval)", "n/a (no alarm)" if not d["rul"] else
                f"{d['rul'][1]:.0f} h [{d['rul'][0]:.0f}, {d['rul'][2]:.0f}]")
    if ev.is_anomaly and not res.injected:
        true_h = (pd.Timestamp(ev.event_end) - d["time"]).total_seconds() / 3600
        st.caption(f"Ground truth (not used by the model): failure at {ev.event_end}, {true_h:.0f} h after this time.")
    fig = go.Figure()
    fig.add_scatter(x=sc.time, y=sc.score, name="anomaly score", line=dict(width=1, color="#9db4d6"))
    fig.add_scatter(x=sc.time[: i + 1], y=sc.score[: i + 1], name="known at decision time", line=dict(width=1.5))
    fig.add_hline(y=d["threshold"], line_dash="dash", line_color="red", annotation_text="threshold")
    fig.add_vline(x=d["time"], line_color="black")
    if d["alarm"]:
        fig.add_vline(x=d["alarm_time"], line_color="red", line_dash="dot")
    fig.update_yaxes(type="log", title="score"); fig.update_layout(height=320, margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")
    a, b = st.columns(2)
    a.markdown("**Sensors with the largest normalised reconstruction error now**")
    a.dataframe(pd.DataFrame([(setup.farm.describe(c), round(z, 2)) for c, z in d["top_sensors"]],
                             columns=["sensor", "error / normal level"]), hide_index=True, width="stretch")
    plan = None
    if d["rul"]:
        t0 = time.time()
        plan = live.plan_visit(d["rul"])
        timings["5 maintenance plan (MILP)"] = time.time() - t0
        b.markdown("**Maintenance plan (MILP, synthetic 30-day wind forecast)**")
        b.write(f"Visit on **day {plan['day']}** · probability of failure within 30 days {plan['p_fail_in_horizon']:.0%}"
                f" · expected cost €{plan['expected_cost']:,.0f}" if plan["day"] is not None else
                "No visit planned in the 30-day horizon.")
    else:
        b.markdown("**Maintenance plan**")
        b.write("No alarm yet → no visit needed.")

    st.markdown("**Work order**")
    sensors = [setup.farm.describe(c) for c, _ in d["top_sensors"]]
    if not d["alarm"]:
        st.write("No alarm, so no work order.")
    else:
        from windpm.rag.assistant import work_order
        retr = ctx["retriever"]()
        use_llm = ctx["llm_available"] and st.toggle("Write with the local LLM (≈15-30 s; first use also loads the "
                                                     "model, ≈1 min)", key="live_llm")
        if use_llm:
            t0 = time.time()
            o = ctx["llm_work_order"](f"E{e}", sensors, d["rul"])
            timings["6 work order (retrieval + LLM)"] = time.time() - t0
            st.text(o["work_order"])
            st.caption(f"Grounding check: {'passed' if o['check']['accepted'] else 'rejected: ' + '; '.join(o['check']['problems'])}")
        else:
            t0 = time.time()
            st.text(work_order(f"E{e}", None, sensors, d["rul"], retr))
            timings["6 work order (retrieval + template)"] = time.time() - t0
            if not ctx["llm_available"]:
                st.caption("LLM not available here (needs `transformers` and the downloaded Qwen model); template shown.")
    st.markdown("**Execution time per step (efficiency)**")
    st.dataframe(pd.DataFrame({"seconds": {k: round(v, 3) for k, v in sorted(timings.items())}}), width="stretch")
    st.caption("Model sizes: LSTM autoencoder and CNN are small (see CO2); the LLM has 1.5 B parameters (~3 GB). "
               "Everything runs on a laptop without a cloud API.")
