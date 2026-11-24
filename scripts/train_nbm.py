"""Train the deployed fault detector (normal behaviour model ensemble) and write its results.

Same as the NBM part of notebook 01, for running on a laptop with the CARE farm A data in data/raw/care:
    python scripts/train_nbm.py            # ~5 min
Writes to ./reports: nbm_farmA.pt, anomaly_scores_farmA.csv.gz, anomaly_per_event_farmA.csv,
shap_top_sensors_farmA.csv (top contributing temperatures), and adds an "NBM" column to
anomaly_metrics_farmA.csv. The LSTM autoencoder's results are kept as *_lstm_farmA.* for comparison.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
WINDOW, PERCENTILE, PERSIST, SMOOTH, TOP_K, CRIT = 36, 95, 6, 36, 3, 72


def main():
    from windpm.anomaly.nbm import top_contributors, train_ensemble
    from windpm.anomaly.pipeline import run_events
    from windpm.app.live import load_setup
    from windpm.data.care import prepare_event
    t0 = time.time()
    s = load_setup(ROOT / "data/raw/care", R / "lstm_ae_farmA.pt")
    events = {int(e): prepare_event(s.farm, int(e), s.raw_columns) for e in s.farm.event_ids}
    cols = s.meta["columns"]
    ens = train_ensemble(events, cols, s.farm.describe, seeds=(0, 1, 2), window=WINDOW)
    ens.save(R / "nbm_farmA.pt")
    print(f"trained and saved ({time.time() - t0:.0f}s)")

    summ, per_event, scores, refs = run_events(events, ens.errors, warmup=WINDOW, percentile=PERCENTILE,
                                               persist=PERSIST, smooth=SMOOTH, top_k=TOP_K, crit_threshold=CRIT)
    print({k: summ[k] for k in ("CARE_score_approx", "events_detected", "median_lead_time_h")})

    for name in ("anomaly_scores_farmA.csv.gz", "anomaly_per_event_farmA.csv", "shap_top_sensors_farmA.csv"):
        backup = R / name.replace("_farmA", "_lstm_farmA")
        if (R / name).exists() and not backup.exists():        # keep the LSTM autoencoder results once
            shutil.copy(R / name, backup)
    scores.to_csv(R / "anomaly_scores_farmA.csv.gz", index=False)
    per_event.to_csv(R / "anomaly_per_event_farmA.csv", index=False)

    am = pd.read_csv(R / "anomaly_metrics_farmA.csv", index_col=0)
    am = am.drop(columns=[c for c in am.columns if c == "NBM"])
    am.insert(0, "NBM", pd.Series(summ))
    am.to_csv(R / "anomaly_metrics_farmA.csv")

    rows = []                                                  # explanation per recorded failure
    tcols = ens.target_columns
    for e, p in events.items():
        if not p.is_anomaly:
            continue
        d = scores[scores.event_id == e].reset_index(drop=True)
        cand = d.index[d.y & (d.index >= WINDOW - 1)]
        if len(cand) == 0:
            continue
        top = d.loc[cand].nlargest(3, "score").index.to_numpy()   # 3 most anomalous moments in the fault window
        Z = ens.errors(p.X_test) / refs[e]
        for rank, (j, v) in enumerate(top_contributors(Z, top, 5)):
            rows.append({"event_id": e, "rank": rank + 1, "sensor": tcols[j], "description": s.farm.describe(tcols[j]),
                         "shap": v, "event_description": s.farm.event_row(e).get("description"),
                         "method": "NBM normalised residual"})
    pd.DataFrame(rows).to_csv(R / "shap_top_sensors_farmA.csv", index=False)
    print(f"results written to {R} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
