"""Live demo reproduces notebook 01 (runs only where the CARE data and trained model are present)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CARE, MODEL, SCORES = ROOT / "data/raw/care", ROOT / "reports/lstm_ae_farmA.pt", ROOT / "reports/anomaly_scores_farmA.csv.gz"


@pytest.mark.skipif(not (CARE.exists() and MODEL.exists() and SCORES.exists()), reason="needs CARE data + trained model")
def test_live_scoring_matches_notebook_and_detects_injected_fault():
    from windpm.dashboard.live import decision_at, load_setup, plan_visit, score_event
    setup = load_setup(CARE, MODEL)
    saved = pd.read_csv(SCORES, parse_dates=["time"])
    for e in (0, 3):
        r = score_event(setup, e)
        old = saved[saved.event_id == e]
        assert (r.scores.pred.values == old.pred.values).all()          # identical alarm decisions
        assert np.abs(r.scores.score.values - old.score.values).max() < 1e-2
    healthy = decision_at(score_event(setup, 3), -1 % len(old), np.array([100.0, 200.0, 300.0]))
    assert not healthy["alarm"]
    r = score_event(setup, 3, ("sensor_14_avg", 6.0, 0.5))                 # drift on generator bearing temperature
    d = decision_at(r, len(r.scores) - 1, np.array([100.0, 200.0, 300.0]))
    assert d["alarm"] and d["top_sensors"][0][0] == "sensor_14_avg" and d["rul"] is not None
    assert plan_visit(d["rul"])["day"] is not None
