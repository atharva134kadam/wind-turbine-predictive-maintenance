# Wind Turbine Predictive Maintenance (Deep Learning)

End-to-end predictive maintenance pipeline for wind turbines, implementing the paper
*"Anomaly Detection for Wind Turbine Predictive Maintenance Using Deep Learning"*
(MIT Academy of Engineering, Dept. of CSE-AIML).

| Module | Method | Data |
|---|---|---|
| Anomaly detection | LSTM autoencoder, reconstruction error + persistence threshold | CARE to Compare (SCADA) |
| Fault diagnosis | Autoencoder vs 1D CNN | Fraunhofer LBF (vibration) |
| Explainability | SHAP | both |
| RUL prediction | Health indicator + LSTM conformalized quantile regression (90% PI) | SCADA anomaly-score trends |
| Maintenance scheduling | Cost-based MILP (repair cost, energy loss, failure probability) | RUL output + wind forecast |
| Maintenance assistant | RAG over technical manuals → work orders | manuals / fault docs |
| Dashboard | Streamlit | all outputs |

See [docs/PLAN.md](docs/PLAN.md) for the full project plan and milestones.

## Setup

Python 3.11 is recommended (PyTorch wheels may lag on newer Python versions).

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Download datasets as described in [data/README.md](data/README.md).

## Layout

```
configs/            YAML configs (paths, hyperparameters)
data/raw|processed  datasets (git-ignored)
src/windpm/
  data/             loaders + preprocessing (SCADA filtering/normalisation, vibration windowing)
  anomaly/          LSTM autoencoder, thresholding
  diagnosis/        autoencoder + 1D CNN fault classifiers
  explain/          SHAP analysis
  rul/              health indicator, LSTM-CQR
  scheduling/       MILP maintenance scheduler
  rag/              retrieval-augmented maintenance assistant
  dashboard/        Streamlit app
notebooks/          EDA and experiments
tests/              unit tests
models/ reports/    trained weights, figures, metrics (git-ignored)
```

## Authors
Madhav Chaudhari, Tanuja Nikam, Atharva Kadam — guided by Prof. Anita Shingade.
