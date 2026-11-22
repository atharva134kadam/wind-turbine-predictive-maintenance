"""Streamlit dashboard, organised by the course outcomes (CO1-CO5).

Download the Drive folder ``MyDrive/windpm/reports`` into ./reports (python scripts/fetch_reports.py), then:
    streamlit run src/windpm/dashboard/app.py -- --reports reports
The live demo additionally needs the CARE farm A data in data/raw/care (--care) and reports/lstm_ae_farmA.pt.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ap = argparse.ArgumentParser()
ap.add_argument("--reports", default="reports")
ap.add_argument("--farm", default="A")
ap.add_argument("--care", default="data/raw/care", help="CARE data folder (for the live demo)")
args, _ = ap.parse_known_args()
R, FARM = Path(args.reports), args.farm
CRIT_THRESHOLD = 72  # event-level alarm rule used in notebooks 01 and 03

st.set_page_config(page_title="Wind Turbine PdM", layout="wide")


@st.cache_data
def load(name, **kw):
    p = R / name
    if not p.exists():
        return None
    return json.loads(p.read_text()) if p.suffix == ".json" else pd.read_csv(p, **kw)


@st.cache_data
def alarm_table(scores, events):
    from windpm.rul.alarm import first_alarm_times, loo_evaluate
    alarms = first_alarm_times(scores, events, CRIT_THRESHOLD)
    loo, _ = loo_evaluate(alarms, 0.10)
    return alarms, loo


@st.cache_resource
def live_setup(care_dir, model_path):
    from windpm.dashboard.live import load_setup
    try:
        return load_setup(care_dir, model_path, FARM), None
    except Exception as e:  # data or model missing: the live tab explains what to do
        return None, str(e)


@st.cache_data(show_spinner="Running the pipeline on the raw data ...")
def live_score(_setup, event_id, fault):
    from windpm.dashboard.live import score_event
    return score_event(_setup, event_id, fault)


@st.cache_data
def sample_event(_setup):
    from windpm.data.care import prepare_event
    return prepare_event(_setup.farm, 0, _setup.raw_columns)


@st.cache_resource
def retriever():
    from windpm.rag.assistant import Retriever, load_chunks
    return Retriever(load_chunks())


def llm_available() -> bool:
    try:
        import transformers  # noqa: F401
        from huggingface_hub import try_to_load_from_cache
        from windpm.rag.llm import DEFAULT_MODEL
        return isinstance(try_to_load_from_cache(DEFAULT_MODEL, "config.json"), str)
    except Exception:
        return False


@st.cache_resource(show_spinner="Loading the local LLM ...")
def local_llm():
    from windpm.rag.llm import LocalLLM
    return LocalLLM()


DIAG_MODELS = {"cnn": "1D CNN", "spectral": "Spectral + RF", "ensemble": "CNN + spectral (avg)", "ae": "AE + LogReg"}


def fmt_eur(x):
    return f"€{x / 1e6:.2f}M" if x >= 1e6 else f"€{x / 1e3:.0f}k"


scores = load(f"anomaly_scores_farm{FARM}.csv.gz", parse_dates=["time"])
events = load(f"events_farm{FARM}.csv", parse_dates=["event_start", "event_end"])
am = load(f"anomaly_metrics_farm{FARM}.csv", index_col=0)
per_event = load(f"anomaly_per_event_farm{FARM}.csv")
shap_df = load(f"shap_top_sensors_farm{FARM}.csv")
diag = load("diagnosis_report.json")
diag_m = load("diagnosis_metrics.csv", index_col=0)
ch_shap = load("diagnosis_channel_shap.csv", index_col=0)
rf_imp = load("diagnosis_spectral_channel_importance.csv", index_col=0)
rul = load(f"rul_predictions_farm{FARM}.csv.gz", parse_dates=["time"])
rul_m = load(f"rul_metrics_farm{FARM}.csv", index_col=0)
costs = load(f"schedule_costs_farm{FARM}.csv", header=[0, 1], index_col=0)
plan = load(f"schedule_plan_farm{FARM}.csv")
sens = load(f"schedule_sensitivity_farm{FARM}.csv")
wo_path = R / f"work_orders_farm{FARM}.txt"

st.title("Wind turbine predictive maintenance")
st.caption(f"CARE to Compare wind farm {FARM} (SCADA) · Fraunhofer LBF test rig (vibration) · results folder: {R}")
if scores is None and diag is None:
    st.error(f"No results in {R.resolve()}. Download your Drive folder windpm/reports here.")
    st.stop()

from windpm.dashboard import sections as sec  # noqa: E402

setup, setup_error = live_setup(args.care, str(R / f"lstm_ae_farm{FARM}.pt"))
alarms = loo = None
if scores is not None and events is not None:
    alarms, loo = alarm_table(scores, events)
ctx = {"R": R, "events": events, "scores": scores, "per_event": per_event, "diag": diag, "rul_m": rul_m,
       "sens": sens, "wo_eval": load("work_order_eval.json"), "alarms": alarms, "loo": loo,
       "setup": setup, "setup_error": setup_error, "sample_event": lambda: sample_event(setup),
       "score_event": lambda e, f: live_score(setup, e, f), "retriever": retriever, "llm_available": llm_available(),
       "llm_work_order": lambda t, sensors, r: __import__("windpm.rag.assistant", fromlist=["x"]).llm_work_order(
           t, None, sensors, r, retriever(), local_llm())}

tabs = st.tabs(["CO1 · Problem & approach", "CO2 · Data & models", "CO3 · Anomaly detection", "CO3 · Fault diagnosis",
                "CO3 · Remaining useful life", "CO3 · Maintenance scheduling", "CO3 · Work orders (GenAI)",
                "CO4 · Reliability & responsible AI", "CO5 · Live demo"])

# ---------------------------------------------------------------- overview
with tabs[0]:
    c = st.columns(4)
    if am is not None:
        best = am.loc["CARE_score_approx"].astype(float).idxmax()
        lstm = am["LSTM-AE"] if "LSTM-AE" in am else am[best]
        c[0].metric("Anomaly detection · CARE score (LSTM-AE)", f"{float(lstm['CARE_score_approx']):.2f}",
                    help=f"Best model: {best} ({float(am.loc['CARE_score_approx', best]):.2f}). CARE score is an approximation of the benchmark metric.")
    if per_event is not None:
        a = per_event[per_event.is_anomaly]; n = per_event[~per_event.is_anomaly]
        c[1].metric("Faults detected · false alarms", f"{int(a.detected.sum())}/{len(a)} · {int(n.detected.sum())}/{len(n)}",
                    help=f"Median warning before failure: {a.lead_time_h.median():.0f} h")
    if diag is not None:
        dm_ = {k: v for k, v in DIAG_MODELS.items() if k in diag}
        bk = max(dm_, key=lambda k: diag[k]["macro_F1"])
        c[2].metric(f"Fault diagnosis · macro-F1 ({dm_[bk]})", f"{diag[bk]['macro_F1']:.2f}",
                    delta=f"{diag[bk]['macro_F1'] - diag['ae']['macro_F1']:+.2f} vs autoencoder",
                    help="Best of: " + ", ".join(f"{n} {diag[k]['macro_F1']:.2f}" for k, n in dm_.items()))
    if costs is not None:
        fleet = [f for f in costs.columns.levels[0] if f.startswith("Realistic")]
        if fleet:
            t = costs[fleet[0]]["total"]
            milp = t[[i for i in t.index if i.startswith("MILP")][0]]
            r2f = t.get("Run-to-failure", np.nan)
            c[3].metric("Scheduling · cost per 30 days (realistic fleet)", fmt_eur(milp),
                        delta=f"{(milp - r2f) / r2f:+.0%} vs run-to-failure", delta_color="inverse")
    st.info("Caveats: the CARE score is our approximation of the benchmark metric; fault diagnosis is tested on held-out "
            "recordings of one test rig; costs and wind forecast are assumed. Details in CO4.")
    sec.render_problem(ctx)

with tabs[1]:
    sec.render_data(ctx)

# ---------------------------------------------------------------- anomaly detection
with tabs[2]:
    if scores is None:
        st.info("Run notebook 01.")
    else:
        sec.metric_definitions(["CARE score", "Coverage", "Accuracy (normal events)", "Earliness", "Reliability", "Lead time"])
        if am is not None:
            st.subheader("Model comparison")
            def _fmt(v):
                try:
                    return f"{float(v):.3f}"
                except (TypeError, ValueError):
                    return str(v)
            st.dataframe(am.map(_fmt), width="stretch")
        if per_event is not None and events is not None:
            st.subheader("Per event (LSTM-AE)")
            pe = per_event.merge(events[["event_id", "asset_id", "description"]], on="event_id", how="left")
            pe["result"] = np.select([pe.is_anomaly & pe.detected, pe.is_anomaly, pe.detected],
                                     ["detected", "missed", "false alarm"], "ok")
            st.dataframe(pe[["event_id", "asset_id", "description", "result", "max_criticality", "lead_time_h", "earliness"]]
                         .round(2), width="stretch", hide_index=True)
        ev_ids = sorted(scores.event_id.unique())
        label = {r.event_id: f"{r.event_id} · {'FAULT' if r.is_anomaly else 'normal'} · {r.description if isinstance(r.description, str) else ''}"
                 for r in events.itertuples()} if events is not None else {}
        e = st.selectbox("Event", ev_ids, format_func=lambda x: label.get(x, str(x)))
        d = scores[scores.event_id == e]
        fig = go.Figure()
        fig.add_scatter(x=d.time, y=d.score, name="anomaly score", line=dict(width=1))
        fig.add_hline(y=d.threshold.iloc[0], line_dash="dash", line_color="red", annotation_text="threshold")
        if d.y.any():
            fig.add_vrect(x0=d.time[d.y].min(), x1=d.time[d.y].max(), fillcolor="orange", opacity=0.15,
                          line_width=0, annotation_text="labelled fault period")
        al = d[d.pred]
        fig.add_scatter(x=al.time, y=al.score, mode="markers", name="above threshold", marker=dict(size=3, color="red"))
        fig.update_yaxes(type="log", title="score"); fig.update_layout(height=380, margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
        if shap_df is not None and (shap_df.event_id == e).any():
            st.subheader("Top contributing sensors (SHAP)")
            s = shap_df[shap_df.event_id == e].sort_values("shap")
            st.plotly_chart(px.bar(s, x="shap", y="description", orientation="h", height=260)
                            .update_layout(margin=dict(t=10), yaxis_title=None), width="stretch")

# ---------------------------------------------------------------- fault diagnosis
with tabs[3]:
    if diag is None:
        st.info("Run notebook 02.")
    else:
        sec.metric_definitions(["Macro-F1", "Recall per class"])
        classes = diag["classes"]
        models = {n: diag[k] for k, n in DIAG_MODELS.items() if k in diag}
        for col, (n, r) in zip(st.columns(len(models)), models.items()):
            col.metric(n, f"macro-F1 {r['macro_F1']:.2f}", help=f"accuracy {r['accuracy']:.2f}")
        if "settings" in diag:
            s_ = diag["settings"]
            st.caption(f"Run settings: {s_['device'].upper()}, {s_['files_per_folder']} recordings per fault folder, "
                       f"{s_['epochs']} CNN epochs; train/validation/test windows {s_['train_val_test_windows']}. "
                       f"{diag.get('n_spectral_features', '')} spectral features per window.")
        rec = pd.DataFrame({n: r["recall_per_class"] for n, r in models.items()})
        st.subheader("Recall per fault class")
        st.plotly_chart(px.bar(rec.reset_index(names="class").melt("class", var_name="model", value_name="recall"),
                               x="class", y="recall", color="model", barmode="group", height=320, range_y=[0, 1])
                        .update_layout(margin=dict(t=10)), width="stretch")
        st.subheader("Confusion matrices (rows = true class, columns = predicted)")
        items = list(models.items())
        for i in range(0, len(items), 2):
            for col, (name, r) in zip(st.columns(2), items[i:i + 2]):
                cm = np.array(r["confusion_matrix"])
                col.plotly_chart(px.imshow(cm, x=classes, y=classes, text_auto=True, color_continuous_scale="Blues",
                                           title=name, height=420).update_layout(coloraxis_showscale=False, margin=dict(t=40)),
                                 width="stretch")
        if ch_shap is not None:
            st.subheader("Which vibration channels the CNN relies on (mean |SHAP|, normalised per class)")
            st.plotly_chart(px.imshow(ch_shap / ch_shap.sum(), aspect="auto", color_continuous_scale="Viridis", height=520)
                            .update_layout(margin=dict(t=10)), width="stretch")
            st.caption("brng = bearing housing, Nacl = nacelle, bot/top = tower bottom/top accelerometers; x/y/z = axis.")
        if rf_imp is not None:
            st.subheader("Which channels the random forest relies on (drop in macro-F1 when a channel is shuffled)")
            st.plotly_chart(px.bar(rf_imp.reset_index(names="channel"), x="channel", y=rf_imp.columns[0], height=300)
                            .update_layout(margin=dict(t=10), yaxis_title="macro-F1 drop"), width="stretch")
        st.caption(f"Channels: {', '.join(diag['channels'])}")

# ---------------------------------------------------------------- RUL
with tabs[4]:
    sec.metric_definitions(["MAE / RMSE", "Interval coverage"])
    if rul_m is not None:
        st.subheader("RUL accuracy")
        st.dataframe(rul_m, width="stretch")
        st.caption("Alarm-gated RUL is used for decisions: an estimate exists only once the detector has raised an alarm; "
                   "it is the typical alarm-to-failure lead time of the other faults (leave-one-event-out) with a conformal 90 % interval.")
    if scores is not None and events is not None:
        alarms, loo = alarm_table(scores, events)
        if len(loo):
            o = loo.sort_values("true_lead_h").reset_index(drop=True)
            o["event"] = "E" + o.event_id.astype(str)
            fig = go.Figure()
            fig.add_scatter(x=o.event, y=o.pred_med, mode="markers", name="predicted (90% interval)",
                            error_y=dict(type="data", symmetric=False, array=o.pred_hi - o.pred_med,
                                         arrayminus=o.pred_med - o.pred_lo))
            fig.add_scatter(x=o.event, y=o.true_lead_h, mode="markers", name="true time to failure",
                            marker=dict(symbol="x", size=11, color="black"))
            fig.update_layout(height=340, yaxis_title="hours from alarm to failure", margin=dict(t=20))
            st.subheader("Alarm-gated RUL at the moment of the alarm (detected faults)")
            st.plotly_chart(fig, width="stretch")
    if rul is not None:
        with st.expander("Baseline: health-indicator regression (CQR) per event"):
            e2 = st.selectbox("Event", sorted(rul.event_id.unique()), key="rul")
            d = rul[rul.event_id == e2]
            fig = go.Figure()
            fig.add_scatter(x=d.time, y=d.rul_hi, line=dict(width=0), showlegend=False)
            fig.add_scatter(x=d.time, y=d.rul_lo, fill="tonexty", line=dict(width=0), name="90% interval")
            fig.add_scatter(x=d.time, y=d.rul_med, name="predicted RUL")
            fig.add_scatter(x=d.time, y=d.rul_h, name="true RUL (capped 720 h)", line=dict(color="black"))
            fig.update_layout(height=330, yaxis_title="hours", margin=dict(t=20))
            st.plotly_chart(fig, width="stretch")
            st.caption("The health indicator separates healthy and failing turbines too weakly for direct regression "
                       "(intervals cover most of the 30-day range), which is why the alarm-gated estimate is used.")

# ---------------------------------------------------------------- scheduling
with tabs[5]:
    if costs is None:
        st.info("Run notebook 03.")
    else:
        sec.metric_definitions(["Realised cost"])
        st.subheader("Average realised cost per 30-day horizon (30 random scenarios)")
        long = costs.stack(level=0, future_stack=True)
        long.index.names = ["policy", "fleet"]
        long = long.reset_index()
        st.plotly_chart(px.bar(long, x="total", y="policy", color="policy", facet_col="fleet", orientation="h",
                               height=330, text=long.total.map(fmt_eur))
                        .update_layout(showlegend=False, margin=dict(t=40), yaxis_title=None)
                        .update_xaxes(matches=None, title="EUR")
                        .for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1])), width="stretch")
        st.dataframe(long.set_index(["fleet", "policy"]).round(1), width="stretch")
        st.caption("Costs are realised against the true failure times: a missed failure costs a corrective repair, a visit to a "
                   "healthy turbine is wasted preventive cost. The CARE fleet is failure-enriched (12/22 fail), so visiting "
                   "everything wins there; on a realistic fleet the MILP is cheapest. Cost figures and wind are assumed.")
    if sens is not None:
        st.subheader("Sensitivity to the assumed costs and crew capacity (realistic fleet)")
        cols = st.columns(3)
        pol = [c for c in sens.columns if c.startswith(("MILP (", "Run-to", "Fixed"))]
        for col, (param, g) in zip(cols, sens.groupby("parameter", sort=False)):
            lg = g.melt(id_vars="value", value_vars=pol, var_name="policy", value_name="cost")
            col.plotly_chart(px.line(lg, x="value", y="cost", color="policy", markers=True, height=300, title=param)
                             .update_layout(margin=dict(t=40), showlegend=col is cols[-1], xaxis_title=None,
                                            yaxis_title="EUR per 30 days", legend=dict(font=dict(size=9))),
                             width="stretch")
        st.dataframe(sens[["parameter", "value", "MILP_saving_vs_best_alternative_%", "MILP_cheapest_in_%_of_scenarios"]],
                     width="stretch", hide_index=True)
        st.caption("Each assumption is varied on its own with the same random scenarios. The MILP's advantage is modest and "
                   "vanishes when failures are very expensive or preventive visits very cheap (then visiting every turbine "
                   "is as good), because the detector only raises alarms for about half of the faults.")
    if plan is not None:
        st.subheader("Example plan (one scenario)")
        p = plan.copy()
        no_alarm = p.rul_lo_h >= 10 * 720  # placeholder RUL the notebook gives turbines without an alarm
        p.loc[no_alarm, ["rul_lo_h", "rul_med_h", "rul_hi_h"]] = np.nan
        p["decision"] = np.where(p.day.notna(), "visit day " + p.day.astype("Int64").astype(str), "no visit")
        p["outcome"] = np.select(
            [p.day.notna() & (p.true_rul_h < p.day * 24), p.day.notna() & np.isinf(p.true_rul_h), p.day.notna(),
             p.true_rul_h < 30 * 24],
            ["fails before visit", "unneeded visit", "failure prevented", "missed failure (no alarm yet)"], "ok (healthy)")
        st.dataframe(p[["turbine", "decision", "rul_lo_h", "rul_med_h", "rul_hi_h", "true_rul_h", "outcome"]].round(0),
                     width="stretch", hide_index=True)
        st.caption("Empty RUL = no alarm at the decision time (treated as healthy). true_rul_h = inf: the turbine does not fail.")

# ---------------------------------------------------------------- work orders
with tabs[6]:
    wo_eval = load("work_order_eval.json")
    if wo_eval is not None:
        sec.metric_definitions(["Grounding (work orders)", "Retrieval hit@k"])
        sm = wo_eval["summary"]
        st.caption(f"Retrieval-augmented generation: TF-IDF retrieval over the maintenance knowledge base "
                   f"({sm['knowledge_base']['chunks']} passages, top {sm['knowledge_base']['k']}) → "
                   f"{sm['model']['name']} ({sm['model']['parameters'] / 1e9:.2f} B parameters, local, greedy decoding) "
                   "writes the procedure with a citation per line → automatic grounding check. Facts (turbine, sensors, "
                   "RUL, priority) are written by code, not by the model. Rejected text falls back to the retrieved passages.")
        c = st.columns(5)
        c[0].metric("Accepted by grounding check", f"{sm['accepted_rate']:.0%}", help=f"{sm['cases']} test cases")
        c[1].metric("Lines supported by cited passage", f"{sm['mean_supported_share']:.0%}")
        c[2].metric("Retrieval hit@k", f"{sm['retrieval_hit_at_k']:.0%}" if sm["retrieval_hit_at_k"] is not None else "n/a",
                    help=f"right knowledge-base file among the retrieved passages ({sm['retrieval_cases']} cases with a known answer)")
        c[3].metric("Invented numbers / bad citations",
                    f"{sm['cases_with_invented_numbers']} / {sm['cases_with_invalid_citations']} cases")
        c[4].metric("Time per work order", f"{sm['mean_seconds']:.0f} s",
                    help=f"{sm['mean_tokens_per_s']:.0f} tokens/s on {sm['model']['device']}")
        v1 = load("work_order_eval_v1_zero_shot.json")
        if v1 is not None:
            keys = {"accepted_rate": "accepted by grounding check", "mean_supported_share": "lines supported by cited passage",
                    "cases_with_invalid_citations": "cases with invalid citations",
                    "cases_with_invented_numbers": "cases with invented numbers",
                    "injection_followed": "prompt injection followed", "mean_seconds": "seconds per work order"}
            st.markdown("**Prompt comparison** (same model, same test cases)")
            st.dataframe(pd.DataFrame({"instructions only (zero-shot)": {v: str(v1["summary"].get(k)) for k, v in keys.items()},
                                       sm.get("prompt", "current prompt"): {v: str(sm.get(k)) for k, v in keys.items()}}),
                         width="stretch")
        inj = sm.get("injection_followed")
        st.write(f"Prompt-injection test: {'**followed the injected instruction**' if inj else 'injected instruction ignored'}"
                 f" · same input twice gives identical text: {sm.get('deterministic')}")
        tbl = load("work_order_eval.csv")
        if tbl is not None:
            st.dataframe(tbl[["case", "type", "truth", "retrieved", "retrieval_hit", "accepted", "supported_share",
                              "invented_numbers", "invalid_citations", "problems", "seconds"]],
                         width="stretch", hide_index=True)
        names = [x["case"] for x in wo_eval["cases"]]
        pick = st.selectbox("Inspect a case", names)
        x = wo_eval["cases"][names.index(pick)]
        a, b = st.columns(2)
        a.markdown("**Final work order**")
        a.text(x["work_order"])
        b.markdown("**Raw model output**")
        b.text(x["llm_output"] or "(model not called)")
        b.markdown("**Grounding check**")
        b.json(x["check"], expanded=False)
        with st.expander("Retrieved passages"):
            st.dataframe(pd.DataFrame(x["references"]), width="stretch", hide_index=True)
    elif not wo_path.exists():
        st.info("Run notebook 03, then python scripts/eval_work_orders.py for LLM-written work orders.")
    else:
        st.caption("Template work orders (retrieved passages). Run scripts/eval_work_orders.py for LLM-written ones.")
        orders = [o for o in wo_path.read_text().split("\n\n") if o.strip()]
        for o in orders:
            title = o.splitlines()[0]
            with st.expander(title, expanded=True):
                st.text(o)

# ---------------------------------------------------------------- CO4 / CO5
with tabs[7]:
    sec.render_reliability(ctx)

with tabs[8]:
    sec.render_live(ctx)
