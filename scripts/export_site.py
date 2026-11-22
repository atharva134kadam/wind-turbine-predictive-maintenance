"""Build the online (static) version of WindPM into ./site for Vercel or any static host.

Runs the same service code as the server (python -m windpm.app) and writes every response the web app
needs as JSON under site/data: fleet and planner views at replay positions 0, 5, ..., 100 %, the live-
inference result of every turbine, work orders at each turbine's alarm (from the manual and, where the
evaluation generated one, from the local LLM), validation, trust and about data. The single-turbine plan
is computed in the browser (static/js/plan.js).

    python scripts/export_site.py [--reports reports] [--care data/raw/care] [--out site]
Needs the model outputs in ./reports and the CARE data (for the per-turbine inference).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src/windpm/app/static"


def dump(path: Path, obj) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(obj, separators=(",", ":"), allow_nan=False)
    path.write_text(txt)
    return len(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default=str(ROOT / "reports"))
    ap.add_argument("--care", default=str(ROOT / "data/raw/care"))
    ap.add_argument("--out", default=str(ROOT / "site"))
    a = ap.parse_args()
    from windpm.app.service import HORIZON, Service, clean
    from windpm.rag.assistant import _priority
    from windpm.scheduling.milp import Costs

    t0 = time.time()
    svc = Service(a.reports, a.care)
    if svc.setup() is None:
        raise SystemExit(f"CARE data / model not available: {svc._setup_error}")
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(STATIC, out / "static")
    html = (STATIC / "index.html").read_text()
    marker = '<script type="module" src="/static/js/app.js"></script>'
    assert marker in html
    (out / "index.html").write_text(html.replace(marker, "<script>window.WINDPM_STATIC = true;</script>\n  " + marker))
    D = out / "data"
    size = 0

    wo_eval = svc._json("work_order_eval.json")
    meta = svc.meta()
    meta.update({"live_inference": False, "static": True, "llm_available": wo_eval is not None})
    size += dump(D / "meta.json", meta)
    for name in ("diagnostics", "validation", "trust", "about"):
        size += dump(D / f"{name}.json", getattr(svc, name)())
    size += dump(D / "plan_config.json", clean({"wind": Service.wind_forecast(), "costs": asdict(Costs()),
                                                "wind_limit": 12.0, "must_fix_prob": 0.5, "horizon": HORIZON}))
    for k in range(0, 101, 5):
        size += dump(D / f"fleet/p{k}.json", svc.fleet(k / 100))
        size += dump(D / f"planner/p{k}.json", svc.planner(k / 100))
    print(f"fleet + planner views written ({time.time() - t0:.0f}s)")

    llm_cases = {c["case"]: c for c in wo_eval["cases"]} if wo_eval else {}
    model = wo_eval["summary"]["model"]["name"] if wo_eval else None
    for e in svc.events.event_id:
        e = int(e)
        d = svc.turbine(e)
        size += dump(D / f"turbines/{e}.json", d)
        w = {"time": None, "template": None, "llm": None}
        if d["alarm_index"] is not None:
            i = d["alarm_index"]
            w["time"] = d["time"][i]
            w["template"] = svc.work_order(e, i)
            c = llm_cases.get(f"E{e}")
            if c:
                rul = tuple(c["rul"]) if c["rul"] else None
                w["llm"] = clean({"mode": "llm", "model": model, "text": c["work_order"].replace("bullets", "lines"),
                                  "raw": c["llm_output"], "references": c["references"], "stats": c["stats"],
                                  "check": {**c["check"], "problems": [p.replace("bullets", "lines") for p in c["check"]["problems"]]},
                                  "priority": _priority(rul), "rul": rul, "sensors": c["sensors"],
                                  "seconds": (c["stats"] or {}).get("seconds") or 0.0})
        size += dump(D / f"workorders/{e}.json", w)
    print(f"{len(svc.events)} turbines written; site data {size / 1e6:.1f} MB in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
