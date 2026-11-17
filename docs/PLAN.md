# Project Plan

Goal: build a working, reproducible implementation of every module described in the paper,
and produce the actual numbers that Section VIII (Results & Evaluation) currently only describes.

## Phase 0 — Setup (Week 1)
- [ ] Repo, environment, `requirements.txt`, config system (`configs/default.yaml`)
- [ ] Download **CARE to Compare** (Zenodo, Gück et al. 2024) and **Fraunhofer LBF** (Mostafavi & Friedmann 2024)
- [ ] EDA notebooks: sensor list, sampling rate, missing values, fault event labels, class balance

## Phase 1 — Data pipeline (Weeks 2–3) · `src/windpm/data/`
- [ ] SCADA loader per wind farm (A/B/C); use the dataset's normal-status flag to select training rows
- [ ] Cleaning: drop curtailment/stops, interpolate short gaps, clip outliers; min–max / z-score fit on train only
- [ ] Sliding windows for LSTM (e.g. 144 steps = 24 h at 10-min resolution)
- [ ] Vibration: resample, overlapping fixed-size windows (e.g. 2048 samples, 50% overlap), optional FFT/envelope features
- [ ] Train/val/test split **by event / by turbine** to avoid leakage

## Phase 2 — Anomaly detection (Weeks 3–5) · `src/windpm/anomaly/`
- [ ] LSTM autoencoder trained on normal SCADA only
- [ ] Per-timestep reconstruction error → anomaly score
- [ ] Threshold: high percentile of validation error + **persistence rule** (alarm only if N consecutive windows exceed it)
- [ ] Baselines: dense autoencoder, Isolation Forest
- [ ] Metrics: precision, recall, F1, false-alarm rate, warning lead time, **CARE score**

## Phase 3 — Fault diagnosis (Weeks 5–7) · `src/windpm/diagnosis/`
- [ ] 1D CNN classifier on raw vibration windows (healthy / bearing / imbalance / … per LBF labels)
- [ ] Autoencoder (unsupervised) + classifier head on latent features for comparison
- [ ] Metrics: accuracy, macro-F1, class-wise recall, confusion matrix

## Phase 4 — Explainability (Week 7) · `src/windpm/explain/`
- [ ] SHAP (KernelExplainer / DeepExplainer) on anomaly score → top contributing SCADA sensors per event
- [ ] SHAP / gradient attribution on CNN → which frequency bands drive each fault class
- [ ] Sanity check: do top sensors match the fault component in CARE event descriptions?

## Phase 5 — RUL prediction (Weeks 8–9) · `src/windpm/rul/`
- [ ] Health indicator = smoothed anomaly score trend, normalised to [0, 1]
- [ ] Define RUL label = time until fault event start (CARE events give onset times)
- [ ] LSTM quantile regressor (q = 0.05, 0.5, 0.95) + **conformal calibration** (CQR, Romano et al.) → 90% PI
- [ ] Metrics: MAE, RMSE, PI coverage (target ≈ 90%), mean PI width

## Phase 6 — Maintenance scheduling (Week 10) · `src/windpm/scheduling/`
- [ ] MILP with PuLP/OR-Tools: decide maintenance day per turbine over a horizon
- [ ] Cost = repair cost + energy lost (from wind forecast × power curve) + P(failure before slot) × failure cost
- [ ] Constraints: crew capacity, weather windows, RUL lower bound
- [ ] Compare against fixed-interval and run-to-failure policies (total cost, downtime)

## Phase 7 — RAG maintenance assistant (Weeks 10–11) · `src/windpm/rag/`
- [ ] Corpus: public turbine maintenance manuals / standards notes + generated fault reports
- [ ] Chunk → embed (sentence-transformers) → vector store (FAISS/Chroma)
- [ ] LLM generates structured work order (fault, evidence/SHAP sensors, RUL, steps, parts, safety)
- [ ] Evaluate: retrieval hit-rate on a small Q&A set, manual review of 20 work orders

## Phase 8 — Dashboard & integration (Week 12) · `src/windpm/dashboard/`
- [ ] Streamlit app: turbine selector, anomaly score plot + threshold, SHAP bar chart, fault class, RUL with PI, schedule table, assistant chat
- [ ] Single `make pipeline` / CLI entry that runs data → models → reports

## Phase 9 — Paper update (Weeks 13–14)
- [ ] Fill Section VIII with real tables/figures (metrics from `reports/`)
- [ ] Fix reference numbering: in-text citations are off by one vs. the reference list (e.g. Chen et al. LSTM-AE is cited as [5] but listed as [4]; there is no [18] in the list)
- [ ] Fix guide's email domain typo in the author block
- [ ] Add hyperparameter table + reproducibility section

## Division of work (suggested)
| Member | Ownership |
|---|---|
| Madhav | Data pipeline + anomaly detection + SHAP |
| Tanuja | Fault diagnosis (AE vs 1D CNN) + RUL/CQR |
| Atharva | Scheduler (MILP) + RAG assistant + dashboard + repo/CI |

## Risks
- CARE is large → start with one wind farm, scale later.
- LBF faults are lab-induced; state this limitation in the paper.
- RUL labels are sparse (few failure events) → keep RUL claims modest, report coverage honestly.
