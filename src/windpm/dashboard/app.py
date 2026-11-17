"""Streamlit dashboard over the notebook outputs.

Run locally after copying the Drive folder ``MyDrive/windpm/reports`` into ./reports:
    streamlit run src/windpm/dashboard/app.py -- --reports reports
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ap = argparse.ArgumentParser()
ap.add_argument("--reports", default="reports")
ap.add_argument("--farm", default="A")
args, _ = ap.parse_known_args()
R, FARM = Path(args.reports), args.farm


def load(name, **kw):
    p = R / name
    return pd.read_csv(p, **kw) if p.exists() else None


st.set_page_config(page_title="Wind Turbine PdM", layout="wide")
st.title("Wind turbine predictive maintenance")

scores = load(f"anomaly_scores_farm{FARM}.csv.gz", parse_dates=["time"])
events = load(f"events_farm{FARM}.csv")
rul = load(f"rul_predictions_farm{FARM}.csv.gz", parse_dates=["time"])
shap_df = load(f"shap_top_sensors_farm{FARM}.csv")
if scores is None:
    st.error(f"No results in {R.resolve()}. Run notebook 01 and copy the reports folder here.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(["Anomaly detection", "Fault diagnosis", "RUL & schedule", "Work orders"])

with tab1:
    m = load(f"anomaly_metrics_farm{FARM}.csv", index_col=0)
    if m is not None:
        st.subheader("Model comparison"); st.dataframe(m)
    ev_ids = sorted(scores.event_id.unique())
    label = {r.event_id: f"{r.event_id} · {'ANOMALY' if r.is_anomaly else 'normal'} · {str(r.description)[:60]}"
             for r in events.itertuples()} if events is not None else {}
    e = st.selectbox("Event / turbine", ev_ids, format_func=lambda x: label.get(x, str(x)))
    d = scores[scores.event_id == e]
    fig = go.Figure()
    fig.add_scatter(x=d.time, y=d.score, name="anomaly score", line=dict(width=1))
    fig.add_hline(y=d.threshold.iloc[0], line_dash="dash", line_color="red", annotation_text="threshold")
    if d.y.any():
        fig.add_vrect(x0=d.time[d.y].min(), x1=d.time[d.y].max(), fillcolor="orange", opacity=0.15, line_width=0)
    alarms = d[d.pred]
    fig.add_scatter(x=alarms.time, y=alarms.score, mode="markers", name="alarm", marker=dict(size=4, color="red"))
    fig.update_yaxes(type="log"); fig.update_layout(height=380, margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    if shap_df is not None and (shap_df.event_id == e).any():
        st.subheader("Top contributing sensors (SHAP)")
        st.bar_chart(shap_df[shap_df.event_id == e].set_index("description")["shap"])

with tab2:
    dm = load("diagnosis_metrics.csv", index_col=0)
    if dm is None:
        st.info("Run notebook 02 for fault-diagnosis results.")
    else:
        st.dataframe(dm)
        rep = json.loads((R / "diagnosis_report.json").read_text())
        st.caption(f"Classes: {', '.join(rep['classes'])} · channels: {', '.join(rep['channels'])}")
        img = R / "figures" / "diagnosis_confusion.png"
        if img.exists():
            st.image(str(img))

with tab3:
    rm = load(f"rul_metrics_farm{FARM}.csv", index_col=0)
    if rm is not None:
        st.dataframe(rm)
    if rul is not None:
        e2 = st.selectbox("Event", sorted(rul.event_id.unique()), key="rul")
        d = rul[rul.event_id == e2]
        fig = go.Figure()
        fig.add_scatter(x=d.time, y=d.rul_hi, line=dict(width=0), showlegend=False)
        fig.add_scatter(x=d.time, y=d.rul_lo, fill="tonexty", line=dict(width=0), name="90% interval")
        fig.add_scatter(x=d.time, y=d.rul_med, name="predicted RUL")
        fig.add_scatter(x=d.time, y=d.rul_h, name="true RUL", line=dict(color="black"))
        fig.update_layout(height=350, yaxis_title="hours", margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    plan, cost = load(f"schedule_plan_farm{FARM}.csv"), load(f"schedule_costs_farm{FARM}.csv", index_col=0)
    if plan is not None:
        c1.subheader("Maintenance plan (MILP)"); c1.dataframe(plan)
    if cost is not None:
        c2.subheader("Expected cost (EUR)"); c2.bar_chart(cost.iloc[:, 0])

with tab4:
    wo = R / f"work_orders_farm{FARM}.txt"
    st.text(wo.read_text() if wo.exists() else "Run notebook 03 to generate work orders.")
