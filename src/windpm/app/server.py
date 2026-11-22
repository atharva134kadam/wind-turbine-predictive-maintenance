"""FastAPI server: JSON API + the single-page web app (src/windpm/app/static)."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from windpm.app.service import Service

STATIC = Path(__file__).parent / "static"


class Injection(BaseModel):
    sensor: str
    magnitude: float = 6.0
    start: float = 0.5


class WorkOrderRequest(BaseModel):
    index: int
    use_llm: bool = False
    inject: Injection | None = None


def _inj(sensor: str | None, magnitude: float, start: float):
    if not sensor:
        return None
    if not (0.5 <= abs(magnitude) <= 20 and 0.0 <= start <= 0.95):
        raise HTTPException(422, "magnitude must be 0.5-20 std and start 0-0.95")
    return (sensor, round(float(magnitude), 2), round(float(start), 3))


def create_app(reports: str = "reports", care: str = "data/raw/care", farm: str = "A") -> FastAPI:
    svc = Service(reports, care, farm)
    app = FastAPI(title="WindPM", version="1.0", docs_url="/api/docs", redoc_url=None)
    app.state.svc = svc

    @app.get("/api/meta")
    def meta():
        return svc.meta()

    @app.get("/api/fleet")
    def fleet(p: float = Query(0.7, ge=0, le=1)):
        return svc.fleet(p)

    @app.get("/api/turbines/{e}")
    def turbine(e: int, sensor: str | None = None, magnitude: float = 6.0, start: float = 0.5):
        try:
            return svc.turbine(e, _inj(sensor, magnitude, start))
        except KeyError:
            raise HTTPException(404, f"unknown turbine case {e}")
        except (RuntimeError, ValueError) as ex:
            raise HTTPException(503, str(ex))

    @app.post("/api/turbines/{e}/work-order")
    def work_order(e: int, req: WorkOrderRequest):
        inj = _inj(req.inject.sensor, req.inject.magnitude, req.inject.start) if req.inject else None
        try:
            return svc.work_order(e, req.index, inj, req.use_llm)
        except KeyError:
            raise HTTPException(404, f"unknown turbine case {e}")
        except RuntimeError as ex:
            raise HTTPException(503, str(ex))

    @app.get("/api/plan")
    def plan(lo: float = Query(..., ge=0), md: float = Query(..., ge=0), hi: float = Query(..., ge=0)):
        return svc.plan_one(lo, md, hi)

    @app.get("/api/planner")
    def planner(p: float = Query(0.7, ge=0, le=1)):
        return svc.planner(p)

    @app.get("/api/diagnostics")
    def diagnostics():
        return svc.diagnostics()

    @app.get("/api/validation")
    def validation():
        return svc.validation()

    @app.get("/api/trust")
    def trust():
        return svc.trust()

    @app.get("/api/about")
    def about():
        return svc.about()

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    return app
