"""Online (static) version: browser planner == Python MILP for one turbine; exported site is complete."""
import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PLAN_JS = ROOT / "src/windpm/app/static/js/plan.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_browser_plan_matches_milp(tmp_path):
    from windpm.app.service import Service
    from windpm.scheduling.milp import Costs
    svc = Service.__new__(Service)                       # plan_one needs no loaded data
    rng = np.random.default_rng(0)
    cases = []
    for _ in range(120):
        md, q = float(rng.uniform(0, 900)), float(rng.uniform(0, 600))
        lo, hi = max(0.0, md - q), md + q
        r = Service.plan_one(svc, lo, md, hi)
        cases.append({"in": [lo, md, hi], "out": [r["day"], r["expected_cost"], r["p_fail"]]})
    cfg = {"wind": Service.wind_forecast().tolist(), "costs": asdict(Costs()), "wind_limit": 12.0, "must_fix_prob": 0.5}
    (tmp_path / "cases.json").write_text(json.dumps({"cfg": cfg, "cases": cases}))
    script = tmp_path / "check.mjs"
    script.write_text(f"""import {{ planOne }} from {json.dumps(PLAN_JS.as_uri())};
import fs from "fs";
const d = JSON.parse(fs.readFileSync({json.dumps(str(tmp_path / "cases.json"))}));
console.log(JSON.stringify(d.cases.map((c) => {{ const r = planOne(...c.in, d.cfg); return [r.day, r.expected_cost, r.p_fail]; }})));""")
    got = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    for c, g in zip(cases, got):
        assert g[0] == c["out"][0] and abs(g[1] - c["out"][1]) <= 2 and abs(g[2] - c["out"][2]) <= 0.0011


@pytest.mark.skipif(not (ROOT / "site/index.html").exists(), reason="site not built (scripts/export_site.py)")
def test_exported_site_is_complete():
    site = ROOT / "site"
    assert "window.WINDPM_STATIC = true" in (site / "index.html").read_text()
    for f in ("meta", "diagnostics", "validation", "trust", "about", "plan_config"):
        json.loads((site / f"data/{f}.json").read_text())
    for k in range(0, 101, 5):
        assert (site / f"data/fleet/p{k}.json").exists() and (site / f"data/planner/p{k}.json").exists()
    events = json.loads((site / "data/fleet/p0.json").read_text())["turbines"]
    for t in events:
        assert (site / f"data/turbines/{t['id']}.json").exists() and (site / f"data/workorders/{t['id']}.json").exists()
    assert (site / "static/js/plan.js").read_text() == PLAN_JS.read_text()     # site is up to date with the source
