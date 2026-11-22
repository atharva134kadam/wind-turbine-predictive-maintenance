"""Web app API (FastAPI). Runs where the model outputs are present in ./reports."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
pytestmark = pytest.mark.skipif(not (REPORTS / "anomaly_scores_farmA.csv.gz").exists(), reason="needs model outputs in ./reports")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from windpm.app.server import create_app
    return TestClient(create_app(str(REPORTS), str(ROOT / "data/raw/care")))


def test_pages_and_static(client):
    assert client.get("/").status_code == 200
    for f in ("css/app.css", "js/app.js", "js/pages/turbine.js", "vendor/echarts.min.js"):
        assert client.get(f"/static/{f}").status_code == 200


def test_fleet_planner_and_assurance_views(client):
    f = client.get("/api/fleet?p=0.7").json()
    k = f["kpis"]
    assert k["monitored"] == len(f["turbines"]) == k["alarm"] + k["watch"] + k["normal"] + k["failed"]
    for t in f["turbines"]:
        assert (t["rul"] is not None) == (t["status"] == "alarm")
        assert t["visit_day"] is None or t["status"] == "alarm"
    assert client.get("/api/fleet?p=1.5").status_code == 422
    p = client.get("/api/planner?p=0.7").json()
    assert len(p["plan"]["wind"]) == 30 and {v["id"] for v in p["plan"]["visits"]} <= {t["id"] for t in p["turbines"] if t["rul"]}
    v = client.get("/api/validation").json()
    assert v["per_event"] and v["detection"]["models"]
    tr = client.get("/api/trust").json()
    assert all(o["status"] in ("met", "partial", "not met") for o in tr["objectives"])
    assert client.get("/api/about").status_code == 200 and client.get("/api/diagnostics").status_code == 200


@pytest.mark.skipif(not (ROOT / "data/raw/care").exists(), reason="needs CARE data for live inference")
def test_turbine_live_and_work_order(client):
    d = client.get("/api/turbines/0").json()
    n = len(d["time"])
    assert n == len(d["score"]) == len(d["criticality"]) == len(d["top_idx"]) and d["alarm_index"] is not None
    sim = client.get("/api/turbines/3?sensor=sensor_14_avg&magnitude=6&start=0.5").json()
    assert sim["injected"] and sim["alarm_index"] is not None
    assert client.get("/api/turbines/3?sensor=sensor_14_avg&magnitude=99").status_code == 422
    assert client.get("/api/turbines/9999").status_code == 404
    wo = client.post("/api/turbines/0/work-order", json={"index": n - 1}).json()
    assert wo["mode"] == "template" and wo["references"] and wo["priority"].startswith(("URGENT", "HIGH", "PLANNED"))
    plan = client.get("/api/plan?lo=10&md=100&hi=300").json()
    assert plan["day"] is not None and 0 <= plan["p_fail"] <= 1
