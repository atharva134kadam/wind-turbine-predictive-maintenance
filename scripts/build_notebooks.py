"""Generate the Colab notebooks in notebooks/. Run: python scripts/build_notebooks.py"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/atharva134kadam/wind-turbine-predictive-maintenance.git"

SETUP = f'''# --- Setup: works in Google Colab (Runtime > Change runtime type > GPU) and locally ---
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive, userdata
    drive.mount("/content/drive")
    if not os.path.exists("/content/repo"):
        url = "{REPO}"
        try:  # private repo: token from the Colab secret GITHUB_TOKEN (key icon in the left bar) ...
            token = userdata.get("GITHUB_TOKEN")
        except Exception:
            from getpass import getpass  # ... or paste it when asked (leave empty if the repo is public)
            token = getpass("Paste your GitHub token (github_pat_...) and press Enter: ").strip()
        if token:
            url = url.replace("https://", "https://" + token + "@")
        r = subprocess.run(["git", "clone", "-q", url, "/content/repo"], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("Could not download the code from GitHub. Check that the token is correct, "
                               "not expired, and has read access to this repo.\\n" + r.stderr.replace(token or "#", "***"))
    else:
        subprocess.run(["git", "-C", "/content/repo", "pull", "-q"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "/content/repo", "pulp", "shap", "h5py"], check=True)
    sys.path.insert(0, "/content/repo/src")
    DATA = "/content/data"                              # fast local disk (re-downloaded per session)
    OUT = "/content/drive/MyDrive/windpm/reports"       # results persist in your Drive
else:
    DATA = os.environ.get("WINDPM_DATA", "../data/raw")
    OUT = os.environ.get("WINDPM_OUT", "../reports")
FAST = os.environ.get("WINDPM_FAST") == "1"            # tiny settings for smoke tests
os.makedirs(f"{{OUT}}/figures", exist_ok=True)
print("DATA =", DATA, "| OUT =", OUT)'''


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata = {"accelerator": "GPU", "colab": {"provenance": []},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"}}
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c.strip("\n")) for c in cells]
    return n


NB1 = [
    """md:# 01 · SCADA anomaly detection with an LSTM autoencoder (CARE to Compare)

Trains one LSTM autoencoder on normal-operation SCADA data of all turbines in a wind farm
(each turbine scaled with its own normal statistics), scores the prediction period of every
event by reconstruction error, applies a percentile threshold + persistence rule, and
evaluates with CARE-style metrics. Baselines: dense autoencoder, Isolation Forest.
SHAP then ranks the sensors behind each detected anomaly.

**Run:** Runtime → Change runtime type → GPU, then Runtime → Run all. First run downloads ~5.5 GB.""",
    SETUP,
    '''import json, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from sklearn.ensemble import IsolationForest
from windpm.data.care import CareFarm, download_care, prepare_event, sliding_windows, common_columns
from windpm.anomaly.lstm_ae import (LSTMAutoencoder, DenseAutoencoder, train_autoencoder,
                                    score_series, save, device)
from windpm.anomaly import evaluate as ev
from windpm.explain.shap_explain import anomaly_shap
print("device:", device())

FARM = "A"              # A (86 sensors), B, or C (largest)
WINDOW = 72             # 12 h of 10-min data
STRIDE = 12             # training window stride (2 h)
MAX_WIN_PER_EVENT = 3000
EPOCHS = 2 if FAST else 30
PERCENTILE = 99.5       # threshold = this percentile of validation (normal) scores
PERSIST = 6             # alarm only after 6 consecutive exceedances (1 h)
CRIT_THRESHOLD = 10 if FAST else 72   # CARE criticality threshold (event-level detection)
SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)''',
    "md:## 1. Data",
    '''root = download_care(f"{DATA}/care")
farm = CareFarm(root, FARM)
print(len(farm.event_ids), "events in farm", FARM)
farm.events''',
    '''cols = common_columns(farm, farm.event_ids)
print(len(cols), "sensor features used")
events = {}
for e in farm.event_ids:
    p = events[e] = prepare_event(farm, e, cols)
    print(f"event {e:3d}  {'ANOMALY' if p.is_anomaly else 'normal '}  train {p.X_train.shape}  test {p.X_test.shape}")
split = lambda p: int(len(p.X_train) * 0.9)   # last 10% of each turbine's normal history = validation''',
    "md:## 2. Train models",
    '''rng = np.random.default_rng(SEED)
W_tr = np.concatenate([sliding_windows(p.X_train[:split(p)], WINDOW, STRIDE, MAX_WIN_PER_EVENT, rng) for p in events.values()])
W_va = np.concatenate([sliding_windows(p.X_train[split(p):], WINDOW, STRIDE, MAX_WIN_PER_EVENT // 5, rng) for p in events.values()])
print("train windows", W_tr.shape, "val windows", W_va.shape)

F = len(cols)
init = dict(n_features=F, hidden=128, latent=32)
lstm = LSTMAutoencoder(**init)
t0 = time.time()
hist = train_autoencoder(lstm, W_tr, W_va, epochs=EPOCHS, lr=1e-3, batch_size=256, patience=5)
print(f"LSTM-AE trained in {time.time()-t0:.0f}s")
save(lstm, f"{OUT}/lstm_ae_farm{FARM}.pt", init=init, columns=cols, window=WINDOW)
plt.plot(hist["train"], label="train"); plt.plot(hist["val"], label="val"); plt.yscale("log"); plt.legend(); plt.title("LSTM-AE loss"); plt.show()''',
    '''# Baselines
rows_tr = np.concatenate([p.X_train[:split(p)] for p in events.values()])
rows_va = np.concatenate([p.X_train[split(p):] for p in events.values()])
dense = DenseAutoencoder(F, 64, 16)
train_autoencoder(dense, rows_tr, rows_va, epochs=EPOCHS, batch_size=1024, verbose=False)
sub = rng.choice(len(rows_tr), min(100_000, len(rows_tr)), replace=False)
iso = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1).fit(rows_tr[sub])
print("baselines trained")''',
    "md:## 3. Evaluate",
    '''scorers = {
    "LSTM-AE": lambda X: score_series(lstm, X, WINDOW),
    "Dense-AE": lambda X: score_series(dense, X, WINDOW),
    "IsolationForest": lambda X: -iso.decision_function(X),
}
summary, per_event, scores = {}, {}, {}
for name, f in scorers.items():
    val = np.concatenate([f(p.X_train[split(p):])[WINDOW:] for p in events.values()])
    thr = ev.threshold_from_normal(val, PERCENTILE)
    res, rows = [], []
    for e, p in events.items():
        s = f(p.X_test)
        pred = ev.persistence(s > thr, PERSIST)
        res.append(ev.evaluate_event(e, p.is_anomaly, p.time, pred, p.y_test, p.normal_test,
                                     p.event_start, p.event_end, CRIT_THRESHOLD))
        rows.append(pd.DataFrame({"event_id": e, "time": p.time, "score": s, "threshold": thr, "pred": pred,
                                  "y": p.y_test, "normal": p.normal_test, "is_anomaly": p.is_anomaly}))
    summary[name] = ev.summarize(res)
    per_event[name] = pd.DataFrame([r.__dict__ for r in res])
    scores[name] = pd.concat(rows)
results = pd.DataFrame(summary)
results''',
    '''results.to_csv(f"{OUT}/anomaly_metrics_farm{FARM}.csv")
per_event["LSTM-AE"].to_csv(f"{OUT}/anomaly_per_event_farm{FARM}.csv", index=False)
scores["LSTM-AE"].to_csv(f"{OUT}/anomaly_scores_farm{FARM}.csv.gz", index=False)
meta = pd.DataFrame([{"event_id": e, "is_anomaly": p.is_anomaly, "event_start": p.event_start,
                      "event_end": p.event_end, "asset_id": farm.event_row(e).get("asset_id"),
                      "description": farm.event_row(e).get("description")} for e, p in events.items()])
meta.to_csv(f"{OUT}/events_farm{FARM}.csv", index=False)
per_event["LSTM-AE"]''',
    '''# Anomaly score vs threshold for anomaly events (shaded = labelled anomaly window)
S = scores["LSTM-AE"]
an_ids = [e for e, p in events.items() if p.is_anomaly][:6]
fig, axes = plt.subplots(len(an_ids), 1, figsize=(12, 2.6 * len(an_ids)), squeeze=False)
for ax, e in zip(axes[:, 0], an_ids):
    d = S[S.event_id == e]
    ax.plot(d.time, d.score, lw=0.7, label="reconstruction error")
    ax.axhline(d.threshold.iloc[0], color="r", ls="--", lw=1, label="threshold")
    ax.fill_between(d.time, 0, d.score.max(), where=d.y, color="orange", alpha=0.2, label="anomaly window")
    ax.set_yscale("log"); ax.set_title(f"Event {e}: {str(farm.event_row(e).get('description',''))[:80]}", fontsize=9)
axes[0, 0].legend(fontsize=8); plt.tight_layout()
plt.savefig(f"{OUT}/figures/anomaly_scores_farm{FARM}.png", dpi=150); plt.show()''',
    "md:## 4. SHAP: which sensors drive each detected anomaly",
    '''rows = []
for e, p in events.items():
    if not p.is_anomaly:
        continue
    d = scores["LSTM-AE"][scores["LSTM-AE"].event_id == e].reset_index(drop=True)
    cand = d.index[d.y & (d.index >= WINDOW - 1)]
    if len(cand) == 0:
        continue
    top = d.loc[cand].nlargest(3, "score").index           # 3 most anomalous timestamps in the event window
    W = np.stack([p.X_test[i - WINDOW + 1:i + 1] for i in top])
    sv = anomaly_shap(lstm, W, nsamples=2 * F + 200).mean(0)
    for rank, j in enumerate(np.argsort(-sv)[:5]):
        rows.append({"event_id": e, "rank": rank + 1, "sensor": cols[j], "description": farm.describe(cols[j]),
                     "shap": float(sv[j]), "event_description": farm.event_row(e).get("description")})
    print(f"event {e}: top sensors", [cols[j] for j in np.argsort(-sv)[:5]])
shap_df = pd.DataFrame(rows)
shap_df.to_csv(f"{OUT}/shap_top_sensors_farm{FARM}.csv", index=False)
shap_df''',
    '''if len(shap_df):
    agg = shap_df.groupby("description")["shap"].sum().sort_values().tail(15)
    agg.plot.barh(figsize=(8, 5), title=f"Farm {FARM}: sensors most often driving anomalies (sum of SHAP)")
    plt.tight_layout(); plt.savefig(f"{OUT}/figures/shap_summary_farm{FARM}.png", dpi=150); plt.show()
print(json.dumps(summary["LSTM-AE"], indent=2, default=str))''',
]

NB2 = [
    """md:# 02 · Vibration fault diagnosis: 1D CNN vs. autoencoder (Fraunhofer LBF)

Downloads a subset of the LBF dataset (Healthy, Imbalance_High, Aerodynamic_15_Degrees,
Bearing; ~10 GB), cuts recordings into overlapping windows, splits **by recording**
(no window from a test file is seen in training), and compares a supervised 1D CNN with an
unsupervised convolutional autoencoder + logistic regression on its latent features.

**Run:** GPU runtime, then Run all. Check the output of the *inspect* cell: if the
auto-detected channels look wrong, set `CHANNELS` to the right variable names and re-run.""",
    SETUP,
    '''import json, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from windpm.data.lbf import download_lbf, list_recordings, inspect_mat, load_mat, build_dataset, file_split, DEFAULT_ZIPS
from windpm.diagnosis import models as dm
from windpm.explain.shap_explain import cnn_channel_shap
from windpm.anomaly.lstm_ae import device
print("device:", device())

ZIPS = DEFAULT_ZIPS      # add "Imbalance_Low.zip", "Aerodynamic_5_Degrees.zip", ... if time allows
WINDOW = 512 if FAST else 2048
OVERLAP = 0.5
MAX_WIN_PER_FILE = 40 if FAST else 300
DECIMATE = 1             # set e.g. 4 if the sampling rate is very high and windows cover too little time
CHANNELS = None          # None = auto-detect; or a list of names printed by the inspect cell
EPOCHS = 2 if FAST else 30
SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)''',
    "md:## 1. Data",
    '''lbf_root = download_lbf(f"{DATA}/lbf", ZIPS)
recs = list_recordings(lbf_root)
print(pd.Series([lab for _, lab in recs]).value_counts())
inspect_mat(recs[0][0])
sig, ch = load_mat(recs[0][0], CHANNELS)
print("auto-selected channels:", ch, "| samples per recording:", sig.shape[1])''',
    '''X, y, groups, classes, ch_names = build_dataset(lbf_root, WINDOW, OVERLAP, MAX_WIN_PER_FILE, DECIMATE, CHANNELS, SEED)
tr, te = file_split(groups, y, test_frac=0.25, seed=SEED)
Xtr, Xte = dm.normalize_windows(X[tr], X[te])
ytr, yte = y[tr], y[te]
print("classes:", classes, "| train", Xtr.shape, "test", Xte.shape)
del X''',
    "md:## 2. 1D CNN",
    '''t0 = time.time()
cnn = dm.train_classifier(dm.CNN1D(Xtr.shape[1], len(classes)), Xtr, ytr, Xte, yte, epochs=EPOCHS, lr=1e-3)
print(f"trained in {time.time()-t0:.0f}s")
cnn_rep = dm.classification_report_dict(yte, dm.predict(cnn, Xte), classes)
torch.save(cnn.state_dict(), f"{OUT}/cnn1d_lbf.pt")
cnn_rep''',
    "md:## 3. Autoencoder + classifier",
    '''ae = dm.train_conv_ae(dm.ConvAutoencoder(Xtr.shape[1], 32, 32), Xtr, epochs=max(1, EPOCHS // 2))
Ztr, Zte = dm.encode(ae, Xtr), dm.encode(ae, Xte)
mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-8
clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit((Ztr - mu) / sd, ytr)
ae_rep = dm.classification_report_dict(yte, clf.predict((Zte - mu) / sd), classes)
ae_rep''',
    "md:## 4. Comparison",
    '''comp = pd.DataFrame({
    "1D CNN": {"accuracy": cnn_rep["accuracy"], "macro_F1": cnn_rep["macro_F1"], **{f"recall_{k}": v for k, v in cnn_rep["recall_per_class"].items()}},
    "AE + LogReg": {"accuracy": ae_rep["accuracy"], "macro_F1": ae_rep["macro_F1"], **{f"recall_{k}": v for k, v in ae_rep["recall_per_class"].items()}},
}).round(3)
comp.to_csv(f"{OUT}/diagnosis_metrics.csv")
json.dump({"classes": classes, "channels": ch_names, "cnn": cnn_rep, "ae": ae_rep}, open(f"{OUT}/diagnosis_report.json", "w"), indent=2)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (name, rep) in zip(axes, [("1D CNN", cnn_rep), ("AE + LogReg", ae_rep)]):
    ConfusionMatrixDisplay(np.array(rep["confusion_matrix"]), display_labels=classes).plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title(f"{name} (macro-F1 {rep['macro_F1']:.2f})")
plt.tight_layout(); plt.savefig(f"{OUT}/figures/diagnosis_confusion.png", dpi=150); plt.show()
comp''',
    "md:## 5. SHAP: which vibration channels matter per fault class",
    '''rng = np.random.default_rng(SEED)
bg = Xtr[rng.choice(len(Xtr), min(100, len(Xtr)), replace=False)]
ex = Xte[rng.choice(len(Xte), min(60, len(Xte)), replace=False)]
imp = cnn_channel_shap(cnn, bg, ex, ch_names)
imp.columns = classes
imp.to_csv(f"{OUT}/diagnosis_channel_shap.csv")
(imp / imp.sum()).plot.bar(figsize=(10, 4), title="Relative channel importance per class (mean |SHAP|)")
plt.tight_layout(); plt.savefig(f"{OUT}/figures/diagnosis_channel_shap.png", dpi=150); plt.show()''',
]

NB3 = [
    """md:# 03 · RUL with conformal intervals, maintenance scheduling, maintenance assistant

Uses the outputs of notebook 01 (saved in your Drive). Run 01 first.

1. Health indicator = smoothed anomaly score / threshold.
2. RUL (hours to fault, capped at 30 days) predicted with quantile gradient boosting +
   conformalized quantile regression → 90% interval. Evaluated with grouped cross-validation
   (test events never seen in training).
3. MILP scheduler picks maintenance days from the RUL intervals and a wind forecast;
   compared with run-to-failure and fixed-day maintenance.
4. Retrieval-augmented work orders from the knowledge base + SHAP sensors.""",
    SETUP,
    '''import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from windpm.rul.cqr import CQR, health_indicator, hi_features, rul_targets, rul_metrics
from windpm.scheduling.milp import schedule, baseline_costs, Costs
from windpm.rag.assistant import Retriever, load_chunks, work_order

FARM = "A"
CAP_H = 720          # RUL capped at 30 days
ALPHA = 0.10         # 90% prediction interval
SEED = 42
S = pd.read_csv(f"{OUT}/anomaly_scores_farm{FARM}.csv.gz", parse_dates=["time"])
meta = pd.read_csv(f"{OUT}/events_farm{FARM}.csv", parse_dates=["event_start", "event_end"])
print(S.shape, meta.is_anomaly.value_counts().to_dict())''',
    "md:## 1. Health indicator and RUL dataset",
    '''parts = []
for _, m in meta.iterrows():
    d = S[S.event_id == m.event_id].sort_values("time")
    hi = health_indicator(d.score.to_numpy(), d.threshold.iloc[0])
    f = hi_features(hi)
    f["rul_h"] = rul_targets(d.time.to_numpy(), m.event_end if m.is_anomaly else None, CAP_H)
    f["event_id"] = m.event_id; f["time"] = d.time.to_numpy(); f["is_anomaly"] = m.is_anomaly
    parts.append(f)
D = pd.concat(parts).dropna(subset=["rul_h"]).reset_index(drop=True)
FEATS = [c for c in D.columns if c not in ("rul_h", "event_id", "time", "is_anomaly")]
print(D.shape, "rows from", D.event_id.nunique(), "events")''',
    '''# Grouped CV: every event is predicted by a model that never saw it
preds = np.zeros((len(D), 3))
gkf = GroupKFold(n_splits=min(5, D.event_id.nunique()))
for k, (tr, te) in enumerate(gkf.split(D, groups=D.event_id)):
    ev_tr = D.event_id.iloc[tr].unique()
    rng = np.random.default_rng(SEED + k)
    cal_ev = rng.choice(ev_tr, max(1, len(ev_tr) // 4), replace=False)
    fit_m = ~D.event_id.iloc[tr].isin(cal_ev).to_numpy()
    tr_fit, tr_cal = tr[fit_m], tr[~fit_m]
    m = CQR(alpha=ALPHA, cap_h=CAP_H).fit(D.loc[tr_fit, FEATS], D.rul_h.iloc[tr_fit], D.loc[tr_cal, FEATS], D.rul_h.iloc[tr_cal])
    preds[te] = np.column_stack(m.predict(D.loc[te, FEATS]))
D[["rul_lo", "rul_med", "rul_hi"]] = preds
an = D[D.is_anomaly]
rul_res = pd.DataFrame({"all events": rul_metrics(D.rul_h.values, *preds.T),
                        "anomaly events": rul_metrics(an.rul_h.values, an.rul_lo.values, an.rul_med.values, an.rul_hi.values)}).round(3)
rul_res.to_csv(f"{OUT}/rul_metrics_farm{FARM}.csv"); D.to_csv(f"{OUT}/rul_predictions_farm{FARM}.csv.gz", index=False)
rul_res''',
    '''ids = an.event_id.unique()[:4]
fig, axes = plt.subplots(len(ids), 1, figsize=(11, 2.6 * len(ids)), squeeze=False)
for ax, e in zip(axes[:, 0], ids):
    d = D[D.event_id == e]
    ax.plot(d.time, d.rul_h, "k", lw=1, label="true RUL")
    ax.plot(d.time, d.rul_med, lw=1, label="median")
    ax.fill_between(d.time, d.rul_lo, d.rul_hi, alpha=0.3, label="90% PI")
    ax.set_ylabel("hours"); ax.set_title(f"Event {e}", fontsize=9)
axes[0, 0].legend(fontsize=8); plt.tight_layout()
plt.savefig(f"{OUT}/figures/rul_farm{FARM}.png", dpi=150); plt.show()''',
    "md:## 2. Maintenance scheduling (MILP)",
    '''# Snapshot: for each event take the RUL interval at a random point in its prediction period
rng = np.random.default_rng(SEED)
snap = D.groupby("event_id").sample(1, random_state=SEED).reset_index(drop=True)
turbines = pd.DataFrame({"turbine": "E" + snap.event_id.astype(str), "rul_lo_h": snap.rul_lo,
                         "rul_med_h": snap.rul_med, "rul_hi_h": snap.rul_hi, "true_rul_h": snap.rul_h})
wind = np.clip(rng.weibull(2.0, 30) * 8.5, 0, 25)   # synthetic 30-day wind forecast (Weibull k=2, ~7.5 m/s mean)
costs = Costs()
plan, opt_cost = schedule(turbines, wind, costs, crews_per_day=2)
cmp = pd.Series({"MILP (predictive)": opt_cost,
                 "Run-to-failure": baseline_costs(turbines, wind, costs, None),
                 "Fixed: start day 15": baseline_costs(turbines, wind, costs, 15, crews_per_day=2),
                 "Fixed: start day 0": baseline_costs(turbines, wind, costs, 0, crews_per_day=2)}).round(0)
cmp.to_csv(f"{OUT}/schedule_costs_farm{FARM}.csv"); plan.to_csv(f"{OUT}/schedule_plan_farm{FARM}.csv", index=False)
print("Expected cost (EUR):"); print(cmp)
plan''',
    "md:## 3. Maintenance assistant (retrieval-augmented work orders)",
    '''retriever = Retriever(load_chunks())
try:
    shap_df = pd.read_csv(f"{OUT}/shap_top_sensors_farm{FARM}.csv")
except FileNotFoundError:
    shap_df = pd.DataFrame(columns=["event_id", "description"])
orders = []
for _, r in plan.head(5).iterrows():
    e = int(r.turbine[1:])
    sensors = shap_df[shap_df.event_id == e].sort_values("rank")["description"].head(3).tolist()
    t = turbines[turbines.turbine == r.turbine].iloc[0]
    wo = work_order(r.turbine, None, sensors, (t.rul_lo_h, t.rul_med_h, t.rul_hi_h), retriever)
    orders.append(wo); print(wo, "\\n" + "-" * 80)
open(f"{OUT}/work_orders_farm{FARM}.txt", "w").write("\\n\\n".join(orders))''',
]


def main():
    out = ROOT / "notebooks"
    for name, cells in [("01_care_anomaly_detection", NB1), ("02_lbf_fault_diagnosis", NB2), ("03_rul_scheduling_assistant", NB3)]:
        nbf.write(nb(cells), out / f"{name}.ipynb")
        print("wrote", out / f"{name}.ipynb")


if __name__ == "__main__":
    main()
