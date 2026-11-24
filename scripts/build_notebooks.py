"""Generate the Colab notebooks in notebooks/. Run: python scripts/build_notebooks.py"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/atharva134kadam/wind-turbine-predictive-maintenance.git"

SETUP = f'''# --- Setup: works in Google Colab, Kaggle (Settings > Internet ON, Accelerator GPU) and locally ---
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
IN_KAGGLE = os.path.exists("/kaggle/working")
DRIVE_OK = False
if IN_COLAB:
    from google.colab import drive
    try:
        drive.mount("/content/drive")
        DRIVE_OK = True
    except Exception as e:
        print("WARNING: Google Drive did not connect (", e, ")\\n"
              "Results will be saved in /content/reports and are LOST when the runtime stops.\\n"
              "Fix: Runtime > Disconnect and delete runtime, Run all again, and in the popup choose\\n"
              "your account and tick ALL permissions. Or download /content/reports at the end.")
if IN_COLAB or IN_KAGGLE:
    BASE = "/content" if IN_COLAB else "/kaggle"
    REPO_DIR = f"{{BASE}}/repo" if IN_COLAB else "/kaggle/working/repo"
    if not os.path.exists(REPO_DIR):
        url = "{REPO}"
        try:  # private repo: token from the GITHUB_TOKEN secret (Colab: key icon; Kaggle: Add-ons > Secrets) ...
            if IN_COLAB:
                from google.colab import userdata
                token = userdata.get("GITHUB_TOKEN")
            else:
                from kaggle_secrets import UserSecretsClient
                token = UserSecretsClient().get_secret("GITHUB_TOKEN")
        except Exception:
            from getpass import getpass  # ... or paste it when asked (leave empty if the repo is public)
            token = getpass("Paste your GitHub token (github_pat_...) and press Enter: ").strip()
        if token:
            url = url.replace("https://", "https://" + token + "@")
        r = subprocess.run(["git", "clone", "-q", url, REPO_DIR], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("Could not download the code from GitHub. Check that the token is correct, "
                               "not expired, and has read access to this repo.\\n" + r.stderr.replace(token or "#", "***"))
    else:
        subprocess.run(["git", "-C", REPO_DIR, "pull", "-q"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", REPO_DIR, "pulp>=2.7,<4", "shap", "h5py"], check=True)
    sys.path.insert(0, f"{{REPO_DIR}}/src")
    DATA = "/content/data" if IN_COLAB else "/kaggle/tmp/data"   # fast local disk (re-downloaded per session)
    if DRIVE_OK:
        OUT = "/content/drive/MyDrive/windpm/reports"            # Drive = results persist
    else:                                                        # Kaggle: Output tab / Colab: download at the end
        OUT = "/content/reports" if IN_COLAB else "/kaggle/working/reports"
else:
    DATA = os.environ.get("WINDPM_DATA", "../data/raw")
    OUT = os.environ.get("WINDPM_OUT", "../reports")
FAST = os.environ.get("WINDPM_FAST") == "1"            # tiny settings for smoke tests
os.makedirs(f"{{OUT}}/figures", exist_ok=True)
print("DATA =", DATA, "| OUT =", OUT)'''


SAVE = """# --- Save results: if Google Drive did not connect, download them now as a zip (before the runtime stops)
if (IN_COLAB or IN_KAGGLE) and not DRIVE_OK:
    import shutil
    zip_path = shutil.make_archive("/content/windpm_reports" if IN_COLAB else "/kaggle/working/windpm_reports", "zip", OUT)
    if IN_COLAB:
        from google.colab import files
        files.download(zip_path)
    print("Results zipped to", zip_path, "- on your computer run: python scripts/fetch_reports.py <path to the zip>")
else:
    print("Results saved in", OUT)"""


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata = {"accelerator": "GPU", "colab": {"provenance": []},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"}}
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c.strip("\n")) for c in cells]
    return n


NB1 = [
    """md:# 01 · SCADA fault detection: normal behaviour model vs autoencoders (CARE to Compare)

Learns normal operation from the SCADA data of all turbines in a wind farm (each turbine scaled with
its own normal statistics) and scores the prediction period of every case:

* **Normal behaviour model (deployed):** a GRU predicts every temperature from the operating conditions
  only (wind, power, speed, load currents, ambient temperature, pitch) over the last 6 hours; 3 seeds
  averaged. A component running hotter than its operating conditions explain gives a large residual.
* LSTM autoencoder, dense autoencoder and Isolation Forest as comparison detectors.

All use the same alarm logic (per-sensor normalisation, top-3, threshold, persistence, criticality)
and CARE-style metrics. The deployed detector was chosen with cross-validation over cases
(`scripts/detection_study.py`). The sensors behind each alarm are ranked afterwards.

**Run:** Runtime → Change runtime type → GPU, then Runtime → Run all. Downloads only the chosen wind farm (~160 MB for farm A).""",
    SETUP,
    '''import json, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from sklearn.ensemble import IsolationForest
from windpm.data.care import CareFarm, download_care, prepare_event, sliding_windows, common_columns
from windpm.anomaly.lstm_ae import (LSTMAutoencoder, DenseAutoencoder, train_autoencoder,
                                    score_series, save, device)
from windpm.anomaly.pipeline import run_events, train_part, val_part
from windpm.explain.shap_explain import anomaly_shap
print("device:", device())

FARM = "A"              # A (~50 sensor features after angle encoding), B, or C (largest)
WINDOW = 36             # 6 h of 10-min data
STRIDE = 6              # training window stride (1 h)
MAX_WIN_PER_EVENT = 1500
EPOCHS = 2 if FAST else 25
# Scoring settings (tuned on Farm A, see src/windpm/anomaly/pipeline.py)
PERCENTILE = 95         # per-turbine threshold = 95th percentile of its normal (validation) scores
PERSIST = 6             # alarm only after 6 consecutive exceedances (1 h)
SMOOTH = 36             # 6 h rolling mean of the score
TOP_K = 3               # score = mean of the 3 worst sensors (each relative to its normal error level)
CRIT_THRESHOLD = 10 if FAST else 72   # CARE criticality threshold (event-level detection)
SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)''',
    "md:## 1. Data",
    '''root = download_care(f"{DATA}/care", farms=(FARM,))   # pulls only this farm's files (~160 MB for A)
farm = CareFarm(root, FARM)
print(len(farm.event_ids), "events in farm", FARM)
farm.events''',
    '''raw_cols = common_columns(farm, farm.event_ids)
events = {}
for e in farm.event_ids:
    p = events[e] = prepare_event(farm, e, raw_cols)
    print(f"event {e:3d}  {'ANOMALY' if p.is_anomaly else 'normal '}  train {p.X_train.shape}  test {p.X_test.shape}")
cols = p.columns
F = len(cols)
print(F, "model features (angles encoded as sin/cos, counters dropped)")''',
    "md:## 2. Train models",
    '''rng = np.random.default_rng(SEED)
W_tr = np.concatenate([sliding_windows(train_part(p), WINDOW, STRIDE, MAX_WIN_PER_EVENT, rng) for p in events.values()])
W_va = np.concatenate([sliding_windows(val_part(p), WINDOW, STRIDE, MAX_WIN_PER_EVENT // 5, rng) for p in events.values()])
print("train windows", W_tr.shape, "val windows", W_va.shape)

init = dict(n_features=F, hidden=64, latent=16)
lstm = LSTMAutoencoder(**init)
t0 = time.time()
hist = train_autoencoder(lstm, W_tr, W_va, epochs=EPOCHS, lr=1e-3, batch_size=256, patience=4)
print(f"LSTM-AE trained in {time.time()-t0:.0f}s")
save(lstm, f"{OUT}/lstm_ae_farm{FARM}.pt", init=init, columns=cols, window=WINDOW)
plt.plot(hist["train"], label="train"); plt.plot(hist["val"], label="val"); plt.yscale("log"); plt.legend(); plt.title("LSTM-AE loss"); plt.show()''',
    '''# Baselines
rows_tr = np.concatenate([train_part(p) for p in events.values()])
rows_va = np.concatenate([val_part(p) for p in events.values()])
dense = DenseAutoencoder(F, 64, 16)
train_autoencoder(dense, rows_tr, rows_va, epochs=max(2, EPOCHS // 2), batch_size=2048, verbose=False)
sub = rng.choice(len(rows_tr), min(100_000, len(rows_tr)), replace=False)
iso = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1).fit(rows_tr[sub])
print("baselines trained")''',
    '''# Deployed detector: normal behaviour model (temperatures from operating conditions), ensemble of 3 seeds
from windpm.anomaly.nbm import train_ensemble, top_contributors
t0 = time.time()
nbm = train_ensemble(events, cols, farm.describe, seeds=(0, 1) if FAST else (0, 1, 2), window=WINDOW,
                     epochs=2 if FAST else 25)
nbm.save(f"{OUT}/nbm_farm{FARM}.pt")
print(f"NBM ensemble trained in {time.time() - t0:.0f}s")''',
    "md:## 3. Evaluate",
    '''DEPLOYED = "NBM"
feature_scorers = {   # each returns an error per sensor (NBM: per temperature; Isolation Forest: one column)
    "NBM": nbm.errors,
    "LSTM-AE": lambda X: score_series(lstm, X, WINDOW, per_feature=True),
    "Dense-AE": lambda X: score_series(dense, X, 1, per_feature=True),
    "IsolationForest": lambda X: (-iso.decision_function(X) + 1)[:, None],
}
summary, per_event, scores, refs = {}, {}, {}, {}
for name, f in feature_scorers.items():
    summary[name], per_event[name], scores[name], refs[name] = run_events(
        events, f, warmup=WINDOW, percentile=PERCENTILE, persist=PERSIST, smooth=SMOOTH,
        top_k=TOP_K, crit_threshold=CRIT_THRESHOLD)
results = pd.DataFrame(summary)
results''',
    '''results.to_csv(f"{OUT}/anomaly_metrics_farm{FARM}.csv")
per_event[DEPLOYED].to_csv(f"{OUT}/anomaly_per_event_farm{FARM}.csv", index=False)
scores[DEPLOYED].to_csv(f"{OUT}/anomaly_scores_farm{FARM}.csv.gz", index=False)
per_event["LSTM-AE"].to_csv(f"{OUT}/anomaly_per_event_lstm_farm{FARM}.csv", index=False)      # comparison
scores["LSTM-AE"].to_csv(f"{OUT}/anomaly_scores_lstm_farm{FARM}.csv.gz", index=False)
meta = pd.DataFrame([{"event_id": e, "is_anomaly": p.is_anomaly, "event_start": p.event_start,
                      "event_end": p.event_end, "asset_id": farm.event_row(e).get("asset_id"),
                      "description": farm.event_row(e).get("description")} for e, p in events.items()])
meta.to_csv(f"{OUT}/events_farm{FARM}.csv", index=False)
per_event[DEPLOYED].merge(meta[["event_id", "description"]], on="event_id")''',
    '''# Anomaly score vs threshold for anomaly events (shaded = labelled anomaly window)
S = scores[DEPLOYED]
an_ids = [e for e, p in events.items() if p.is_anomaly][:6]
fig, axes = plt.subplots(len(an_ids), 1, figsize=(12, 2.6 * len(an_ids)), squeeze=False)
for ax, e in zip(axes[:, 0], an_ids):
    d = S[S.event_id == e]
    ax.plot(d.time, d.score, lw=0.7, label="anomaly score")
    ax.axhline(d.threshold.iloc[0], color="r", ls="--", lw=1, label="threshold")
    ax.fill_between(d.time, 0, d.score.max(), where=d.y, color="orange", alpha=0.2, label="anomaly window")
    ax.set_title(f"Event {e}: {str(farm.event_row(e).get('description',''))[:80]}", fontsize=9)
axes[0, 0].legend(fontsize=8); plt.tight_layout()
plt.savefig(f"{OUT}/figures/anomaly_scores_farm{FARM}.png", dpi=150); plt.show()''',
    "md:## 4. Which sensors drive each anomaly",
    '''# Deployed detector: the score is the mean of the 3 largest normalised residuals, so each temperature's
# normalised residual is its direct contribution (averaged over the 3 most anomalous moments of the fault window)
rows = []
tcols = nbm.target_columns
for e, p in events.items():
    if not p.is_anomaly:
        continue
    d = scores[DEPLOYED][scores[DEPLOYED].event_id == e].reset_index(drop=True)
    cand = d.index[d.y & (d.index >= WINDOW - 1)]
    if len(cand) == 0:
        continue
    top = d.loc[cand].nlargest(3, "score").index.to_numpy()
    Z = nbm.errors(p.X_test) / refs[DEPLOYED][e]
    for rank, (j, v) in enumerate(top_contributors(Z, top, 5)):
        rows.append({"event_id": e, "rank": rank + 1, "sensor": tcols[j], "description": farm.describe(tcols[j]),
                     "shap": v, "event_description": farm.event_row(e).get("description"), "method": "NBM normalised residual"})
    print(f"event {e} ({farm.event_row(e).get('description')}): top", [r["description"] for r in rows[-5:][:3]])
shap_df = pd.DataFrame(rows)
shap_df.to_csv(f"{OUT}/shap_top_sensors_farm{FARM}.csv", index=False)
shap_df''',
    '''# Comparison: Kernel SHAP for the LSTM autoencoder (sensors as players)
rows = []
for e, p in events.items():
    if not p.is_anomaly:
        continue
    d = scores["LSTM-AE"][scores["LSTM-AE"].event_id == e].reset_index(drop=True)
    cand = d.index[d.y & (d.index >= WINDOW - 1)]
    if len(cand) == 0:
        continue
    top = d.loc[cand].nlargest(3, "score").index           # 3 most anomalous timestamps in the event window
    W = np.stack([p.X_test[i - WINDOW + 1:i + 1] for i in top])
    sv = anomaly_shap(lstm, W, nsamples=2 * F + 200, ref=refs["LSTM-AE"][e], top_k=TOP_K).mean(0)
    for rank, j in enumerate(np.argsort(-sv)[:5]):
        rows.append({"event_id": e, "rank": rank + 1, "sensor": cols[j], "description": farm.describe(cols[j]),
                     "shap": float(sv[j]), "event_description": farm.event_row(e).get("description")})
    print(f"event {e} ({farm.event_row(e).get('description')}): top sensors", [farm.describe(cols[j]) for j in np.argsort(-sv)[:3]])
pd.DataFrame(rows).to_csv(f"{OUT}/shap_top_sensors_lstm_farm{FARM}.csv", index=False)''',
    '''if len(shap_df):
    agg = shap_df.groupby("description")["shap"].sum().sort_values().tail(15)
    agg.plot.barh(figsize=(8, 5), title=f"Farm {FARM}: temperatures most often driving alarms (sum of contributions)")
    plt.tight_layout(); plt.savefig(f"{OUT}/figures/shap_summary_farm{FARM}.png", dpi=150); plt.show()
print(json.dumps(summary[DEPLOYED], indent=2, default=str))''',
    SAVE,
]

NB2 = [
    """md:# 02 · Vibration fault diagnosis: 1D CNN vs. spectral features vs. autoencoder (Fraunhofer LBF)

Downloads a subset of the LBF dataset (Healthy, Imbalance_High, Aerodynamic_15_Degrees,
Bearing; 6 recordings per fault folder, ~4.5 GB, read straight out of the Zenodo zips), cuts recordings into overlapping windows, splits **by recording**
(no window from a test file is seen in training), and compares
* a supervised **1D CNN** on the raw windows,
* **spectral features + random forest** (time-domain statistics, band powers of the spectrum and of the
  envelope spectrum per channel: the classical condition-monitoring approach),
* their **average** (CNN and random-forest probabilities averaged; fixed in advance, not tuned),
* an unsupervised convolutional **autoencoder + logistic regression** on its latent features.

**Run:** GPU runtime, then Run all. Check the output of the *inspect* cell: if the
channels look wrong, set `CHANNELS` to the right variable names and re-run.""",
    SETUP,
    '''import json, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from windpm.data.lbf import download_lbf, list_recordings, inspect_mat, load_mat, build_dataset, file_split, DEFAULT_ZIPS
from windpm.diagnosis import models as dm
from windpm.diagnosis.spectral import spectral_features, train_spectral_rf, predict_proba_full, channel_importance
from windpm.explain.shap_explain import cnn_channel_shap
from windpm.anomaly.lstm_ae import device
print("device:", device())

ZIPS = DEFAULT_ZIPS      # add "Imbalance_Low.zip", "Aerodynamic_5_Degrees.zip", ... if time allows
ON_CPU = device().type == "cpu"   # no GPU (e.g. Colab GPU quota used up): smaller settings, ~40 min total
if ON_CPU and not FAST:
    print("No GPU: using CPU-friendly settings (fewer windows and epochs).")
FILES_PER_FOLDER = 2 if FAST else (5 if ON_CPU else 6)  # recordings per fault folder (each is 90-220 MB); None = all (~10 GB)
WINDOW = 512 if FAST else 2048
OVERLAP = 0.5
MAX_WIN_PER_FILE = 40 if FAST else (120 if ON_CPU else 300)
DECIMATE = 1             # set e.g. 4 if the sampling rate is very high and windows cover too little time
# Vibration channels in the LBF .mat files (seen with inspect_mat). They are logged at different rates:
# tower bot_*/top_* ~3 kHz, nacelle Nacl_* 12.5x and bearing brng_* 25x faster. All are resampled to the
# tower rate. tach (rotor speed), anemometers and temperatures are left out so the model cannot
# recognise a fault from the operating condition instead of the vibration. None = auto-detect.
CHANNELS = [f"{s}_{a}" for s in ("brng_f", "brng_r", "Nacl", "bot_f", "bot_r", "top_l", "top_r") for a in "xyz"]
EPOCHS = 2 if FAST else (12 if ON_CPU else 30)
SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)''',
    "md:## 1. Data",
    '''t0 = time.time()
lbf_root = download_lbf(f"{DATA}/lbf", ZIPS, FILES_PER_FOLDER)
print(f"download took {(time.time() - t0) / 60:.1f} min")
recs = list_recordings(lbf_root)
print(pd.Series([lab for _, lab in recs]).value_counts())
inspect_mat(recs[0][0])
sig, ch = load_mat(recs[0][0], CHANNELS)
print("channels:", ch, "| samples per recording:", sig.shape[1])''',
    '''X, y, groups, classes, ch_names = build_dataset(lbf_root, WINDOW, OVERLAP, MAX_WIN_PER_FILE, DECIMATE, CHANNELS, SEED)
tr, te = file_split(groups, y, test_frac=0.25, seed=SEED)
fi, va = file_split(groups[tr], y[tr], test_frac=0.2, seed=SEED + 1)   # validation recordings for epoch selection
va, tr = tr[va], tr[fi]
Xtr, Xva, Xte = dm.normalize_windows(X[tr], X[va], X[te])
ytr, yva, yte = y[tr], y[va], y[te]
print("classes:", classes, "| train", Xtr.shape, "val", Xva.shape, "test", Xte.shape)
print("test recordings per class:", pd.Series(y[te]).map(dict(enumerate(classes))).groupby(groups[te]).first().value_counts().to_dict())
del X''',
    "md:## 2. 1D CNN",
    '''t0 = time.time()
cnn = dm.train_classifier(dm.CNN1D(Xtr.shape[1], len(classes)), Xtr, ytr, Xva, yva, epochs=EPOCHS, lr=1e-3)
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
    "md:## 4. Spectral features + random forest, and CNN + spectral average",
    '''t0 = time.time()
Ftr, feat_names = spectral_features(Xtr, ch_names)
Fva, _ = spectral_features(Xva, ch_names)
Fte, _ = spectral_features(Xte, ch_names)
print(f"{Ftr.shape[1]} features per window ({len(feat_names) // len(ch_names)} per channel), computed in {time.time() - t0:.0f}s")
t0 = time.time()
rf = train_spectral_rf(Ftr, ytr, Fva, yva, seed=SEED)
print(f"random forest trained in {time.time() - t0:.0f}s")
P_rf = predict_proba_full(rf, Fte, len(classes))
spec_rep = dm.classification_report_dict(yte, P_rf.argmax(1), classes)
ens_rep = dm.classification_report_dict(yte, ((dm.predict_proba(cnn, Xte) + P_rf) / 2).argmax(1), classes)
print("spectral + RF macro-F1", round(spec_rep["macro_F1"], 3), "| CNN + spectral average macro-F1", round(ens_rep["macro_F1"], 3))
spec_rep''',
    "md:## 5. Comparison",
    '''reps = {"1D CNN": cnn_rep, "Spectral + RF": spec_rep, "CNN + spectral (avg)": ens_rep, "AE + LogReg": ae_rep}
comp = pd.DataFrame({name: {"accuracy": r["accuracy"], "macro_F1": r["macro_F1"],
                            **{f"recall_{k}": v for k, v in r["recall_per_class"].items()}}
                     for name, r in reps.items()}).round(3)
comp.to_csv(f"{OUT}/diagnosis_metrics.csv")
json.dump({"classes": classes, "channels": ch_names, "cnn": cnn_rep, "spectral": spec_rep, "ensemble": ens_rep,
           "ae": ae_rep, "n_spectral_features": int(Ftr.shape[1]),
           "settings": {"files_per_folder": FILES_PER_FOLDER, "window": WINDOW, "max_windows_per_file": MAX_WIN_PER_FILE,
                        "epochs": EPOCHS, "device": device().type,
                        "train_val_test_windows": [int(len(ytr)), int(len(yva)), int(len(yte))]}},
          open(f"{OUT}/diagnosis_report.json", "w"), indent=2)
fig, axes = plt.subplots(2, 2, figsize=(13, 11))
for ax, (name, r) in zip(axes.ravel(), reps.items()):
    ConfusionMatrixDisplay(np.array(r["confusion_matrix"]), display_labels=classes).plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title(f"{name} (macro-F1 {r['macro_F1']:.2f})")
plt.tight_layout(); plt.savefig(f"{OUT}/figures/diagnosis_confusion.png", dpi=150); plt.show()
comp''',
    "md:## 6. Which vibration channels matter: SHAP for the CNN, permutation importance for the random forest",
    '''rng = np.random.default_rng(SEED)
bg = Xtr[rng.choice(len(Xtr), min(100, len(Xtr)), replace=False)]
ex = Xte[rng.choice(len(Xte), min(60, len(Xte)), replace=False)]
imp = cnn_channel_shap(cnn, bg, ex, ch_names)
imp.columns = classes
imp.to_csv(f"{OUT}/diagnosis_channel_shap.csv")
(imp / imp.sum()).plot.bar(figsize=(10, 4), title="Relative channel importance per class (mean |SHAP|)")
plt.tight_layout(); plt.savefig(f"{OUT}/figures/diagnosis_channel_shap.png", dpi=150); plt.show()''',
    '''rf_imp = channel_importance(rf, Fte, yte, feat_names, seed=SEED)   # drop in test macro-F1 when a channel is shuffled
rf_imp.to_csv(f"{OUT}/diagnosis_spectral_channel_importance.csv")
rf_imp.plot.bar(figsize=(10, 3.5), title="Random forest: drop in macro-F1 when a channel's features are shuffled")
plt.tight_layout(); plt.savefig(f"{OUT}/figures/diagnosis_spectral_channel_importance.png", dpi=150); plt.show()''',
    SAVE,
]

NB3 = [
    """md:# 03 · RUL, maintenance scheduling, maintenance assistant

Uses the outputs of notebook 01 (saved in your Drive). Run 01 first.

1. **Baseline: health-indicator regression.** Smoothed anomaly score → RUL with quantile
   gradient boosting + conformalized quantile regression (90% interval), grouped CV by event.
2. **Alarm-gated RUL (used for decisions).** A turbine gets an RUL estimate only after the
   detector's event-level alarm fires; RUL = typical alarm-to-failure lead time (from other
   faults, leave-one-event-out) minus time since the alarm, with a conformal 90% interval.
3. **MILP scheduling, judged on what actually happened.** At random decision times the MILP
   plans visits from the alarm-gated RUL; plans are scored with the *true* failure times
   (missed failure = corrective cost, visit to a healthy turbine = wasted preventive cost)
   and compared with run-to-failure and fixed-schedule maintenance.
4. Retrieval-augmented work orders for the turbines the plan visits.""",
    SETUP,
    '''import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from windpm.rul.cqr import CQR, health_indicator, hi_features, rul_targets, rul_metrics
from windpm.rul.alarm import AlarmRUL, first_alarm_times, loo_evaluate
from windpm.scheduling.milp import Costs
from windpm.scheduling.simulate import run_scenarios, summarize, sensitivity
from windpm.rag.assistant import Retriever, load_chunks, work_order

FARM = "A"
CAP_H = 720          # RUL capped at 30 days
ALPHA = 0.10         # 90% prediction interval
CRIT_THRESHOLD = 72  # same event-level alarm rule as notebook 01
HORIZON = 30         # planning horizon (days)
N_SCENARIOS = 30     # random decision times for the scheduling comparison
SEED = 42
S = pd.read_csv(f"{OUT}/anomaly_scores_farm{FARM}.csv.gz", parse_dates=["time"])
meta = pd.read_csv(f"{OUT}/events_farm{FARM}.csv", parse_dates=["event_start", "event_end"])
print(S.shape, meta.is_anomaly.value_counts().to_dict())''',
    "md:## 1. Baseline: RUL by health-indicator regression (CQR)",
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
preds = np.zeros((len(D), 3))
for k, (tr, te) in enumerate(GroupKFold(n_splits=min(5, D.event_id.nunique())).split(D, groups=D.event_id)):
    ev_tr = D.event_id.iloc[tr].unique()
    cal_ev = np.random.default_rng(SEED + k).choice(ev_tr, max(1, len(ev_tr) // 4), replace=False)
    fit_m = ~D.event_id.iloc[tr].isin(cal_ev).to_numpy()
    m = CQR(alpha=ALPHA, cap_h=CAP_H).fit(D.loc[tr[fit_m], FEATS], D.rul_h.iloc[tr[fit_m]],
                                          D.loc[tr[~fit_m], FEATS], D.rul_h.iloc[tr[~fit_m]])
    preds[te] = np.column_stack(m.predict(D.loc[te, FEATS]))
D[["rul_lo", "rul_med", "rul_hi"]] = preds
an = D[D.is_anomaly]
hi_sep = D.groupby("is_anomaly")["hi"].mean().rename({False: "normal events", True: "anomaly events"})
print("Mean health indicator:", hi_sep.round(2).to_dict())
print("-> if these are similar, the indicator cannot separate failing from healthy turbines")
cqr_res = pd.DataFrame({"all events": rul_metrics(D.rul_h.values, *preds.T),
                        "anomaly events": rul_metrics(an.rul_h.values, an.rul_lo.values, an.rul_med.values, an.rul_hi.values)}).round(3)
D.to_csv(f"{OUT}/rul_predictions_farm{FARM}.csv.gz", index=False)
cqr_res''',
    "md:## 2. Alarm-gated RUL (conformal, leave-one-event-out)",
    '''alarms = first_alarm_times(S, meta, CRIT_THRESHOLD)
loo, alarm_res = loo_evaluate(alarms, ALPHA)
print("Event-level alarms:", alarms.assign(alarmed=alarms.alarm_time.notna()).groupby("is_anomaly").alarmed.agg(["sum", "count"]).to_dict("index"))
rul_table = pd.concat({"HI regression (CQR), anomaly events": cqr_res["anomaly events"],
                       "Alarm-gated (conformal), detected faults": pd.Series(alarm_res)}, axis=1)
rul_table.to_csv(f"{OUT}/rul_metrics_farm{FARM}.csv")
display(loo.round(1))
rul_table''',
    '''if len(loo):
    o = loo.sort_values("true_lead_h").reset_index(drop=True)
    x = np.arange(len(o))
    plt.figure(figsize=(8, 3.5))
    plt.errorbar(x, o.pred_med, yerr=[o.pred_med - o.pred_lo, o.pred_hi - o.pred_med], fmt="o", capsize=4, label="predicted (90% interval)")
    plt.scatter(x, o.true_lead_h, color="k", marker="x", zorder=3, label="true time to failure")
    plt.xticks(x, [f"E{e}" for e in o.event_id]); plt.ylabel("hours from alarm to failure"); plt.legend(fontsize=8)
    plt.title("Alarm-gated RUL at the moment of the alarm (leave-one-event-out)")
    plt.tight_layout(); plt.savefig(f"{OUT}/figures/rul_farm{FARM}.png", dpi=150); plt.show()''',
    "md:## 3. Maintenance scheduling, scored on what actually happened",
    '''costs = Costs()
spans = S.groupby("event_id").time.agg(["min", "max"])
# fleet_failing=None: all 22 CARE turbines (12 failing, benchmark is failure-enriched)
# fleet_failing=(1, 2): realistic fleet = all healthy turbines + 1-2 randomly chosen failing ones
run = lambda fleet: run_scenarios(alarms, spans, costs, fleet, N_SCENARIOS, HORIZON, seed=SEED)
res_bench, example = run(None)
res_real, _ = run((1, 2))
sched_bench, sched_real = summarize(res_bench), summarize(res_real)
sched = pd.concat({"CARE benchmark fleet (12/22 failing)": sched_bench,
                   "Realistic fleet (1-2 failing + 10 healthy)": sched_real}, axis=1)
sched.to_csv(f"{OUT}/schedule_costs_farm{FARM}.csv")
if example is not None:
    example[0].assign(true_rul_h=lambda d: d.turbine.map(example[1]).round(0)).to_csv(f"{OUT}/schedule_plan_farm{FARM}.csv", index=False)
print(f"Average realised cost per 30-day horizon over {N_SCENARIOS} scenarios (EUR) and counts per scenario:")
sched''',
    '''sched.xs("total", axis=1, level=1).plot.barh(figsize=(8, 3.5), title="Average realised cost per 30-day horizon (EUR)")
plt.tight_layout(); plt.savefig(f"{OUT}/figures/schedule_costs_farm{FARM}.png", dpi=150); plt.show()
example[0] if example is not None else "no example plan with visits"''',
    """md:### Sensitivity to the assumed costs and crew capacity (realistic fleet)
The euro figures are assumptions, so each one is varied on its own (same random scenarios for every setting).""",
    '''sens = sensitivity(alarms, spans, costs, (1, 2), N_SCENARIOS, SEED)
sens.to_csv(f"{OUT}/schedule_sensitivity_farm{FARM}.csv", index=False)
sens''',
    "md:## 4. Maintenance assistant (retrieval-augmented work orders)",
    '''retriever = Retriever(load_chunks())
try:
    shap_df = pd.read_csv(f"{OUT}/shap_top_sensors_farm{FARM}.csv")
except FileNotFoundError:
    shap_df = pd.DataFrame(columns=["event_id", "rank", "description"])
plan_ex = example[0] if example is not None else pd.DataFrame(columns=["turbine", "day"])
visits = plan_ex[plan_ex.day.notna()]
if visits.empty:
    print("The example plan schedules no visits (no active alarms at that decision time).")
orders = []
for _, r in visits.iterrows():
    e = int(r.turbine[1:])
    sensors = shap_df[shap_df.event_id == e].sort_values("rank")["description"].head(3).tolist()
    wo = work_order(r.turbine, None, sensors, (r.rul_lo_h, r.rul_med_h, r.rul_hi_h), retriever)
    orders.append(wo); print(wo, "\\n" + "-" * 80)
open(f"{OUT}/work_orders_farm{FARM}.txt", "w").write("\\n\\n".join(orders) or "No visits scheduled in the example scenario.")''',    """md:## 5. LLM-written work orders and their evaluation (generative AI)

A local open-weight model (**Qwen2.5-1.5B-Instruct**, Apache-2.0, ~3 GB download, no API key) writes the
procedure part of each work order from the retrieved passages and must cite a passage on every line.
The facts (turbine, sensors, RUL, priority) are filled in by code, not by the model. An automatic
**grounding check** accepts the text only if every citation exists, most lines are supported by the
cited passage and no number appears that is not in the references or inputs; otherwise the
retrieved passages are shown instead.

Test suite: every SCADA fault and false alarm, each vibration fault class, and edge cases (no
information, a fault the knowledge base does not cover, a prompt-injection attempt, imminent failure).
Time: ~2-5 min on GPU, ~30-40 min on CPU. Set `RUN_LLM = False` to skip. Measured on a laptop (1.5B, Apple GPU): ~14 s per work order.""",
    '''RUN_LLM = True
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"   # on a GPU you can try "Qwen/Qwen2.5-7B-Instruct" (also Apache-2.0; the 3B model has a research-only licence)
if RUN_LLM:
    from windpm.rag.evaluate import run as eval_work_orders
    wo_summary = eval_work_orders(OUT, FARM, LLM_MODEL)      # writes work_order_eval.json/.csv and work_orders_llm_farm{FARM}.txt
    print(open(f"{OUT}/work_orders_llm_farm{FARM}.txt").read()[:3000])''',
    SAVE,
]


def main():
    out = ROOT / "notebooks"
    for name, cells in [("01_care_anomaly_detection", NB1), ("02_lbf_fault_diagnosis", NB2), ("03_rul_scheduling_assistant", NB3)]:
        nbf.write(nb(cells), out / f"{name}.ipynb")
        print("wrote", out / f"{name}.ipynb")


if __name__ == "__main__":
    main()
