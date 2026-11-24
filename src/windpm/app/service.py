"""Application service: everything the web app shows, computed from the model outputs and the live pipeline.

Kept free of HTTP so it can be tested directly (tests/test_app.py). All return values are plain
JSON-serialisable Python (see ``clean``).
"""
from __future__ import annotations

import json
import math
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from windpm.anomaly.evaluate import criticality
from windpm.rul.alarm import AlarmRUL, first_alarm_times, loo_evaluate

CRIT = 72                 # CARE criticality threshold (≈12 h of sustained anomaly)
HORIZON = 30              # planning horizon (days)
WIND_SEED = 7             # synthetic wind forecast used for planning
LICENCES = {"care": "CC-BY-SA 4.0", "lbf": "CC-BY 4.0", "llm": "Apache-2.0"}


def clean(o):
    """numpy / pandas / NaN -> JSON-safe Python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v) for v in o.tolist()]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else round(f, 4)
    if isinstance(o, (pd.Timestamp, np.datetime64)):
        return None if pd.isna(o) else pd.Timestamp(o).isoformat()
    if o is pd.NaT:
        return None
    return o


def _num(v):
    """CSV cells from mixed-type tables: numbers as float, other text unchanged."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


class Service:
    def __init__(self, reports: str | Path = "reports", care: str | Path = "data/raw/care", farm: str = "A"):
        self.R, self.care, self.farm_id = Path(reports), Path(care), farm
        R, F = self.R, farm
        self.scores = self._csv(f"anomaly_scores_farm{F}.csv.gz", parse_dates=["time"])
        self.events = self._csv(f"events_farm{F}.csv", parse_dates=["event_start", "event_end"])
        if self.scores is None or self.events is None:
            raise FileNotFoundError(f"anomaly results for farm {F} not found in {R.resolve()} "
                                    "(run notebook 01 or python scripts/fetch_reports.py)")
        self.scores = self.scores.sort_values(["event_id", "time"]).reset_index(drop=True)
        self.alarms = first_alarm_times(self.scores, self.events, CRIT)
        self.loo, self.loo_metrics = loo_evaluate(self.alarms, 0.10)
        self._crit = {e: criticality(d["pred"].to_numpy(bool), d["normal"].to_numpy(bool))
                      for e, d in self.scores.groupby("event_id")}
        self._setup, self._setup_error, self._llm, self._retriever = None, None, None, None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ helpers
    def _csv(self, name, **kw):
        p = self.R / name
        return pd.read_csv(p, **kw) if p.exists() else None

    def _json(self, name):
        p = self.R / name
        return json.loads(p.read_text()) if p.exists() else None

    def _other_leads(self, e: int) -> np.ndarray:
        return self.alarms[self.alarms.event_id != e].lead_h.dropna().to_numpy()

    def rul_model(self, e: int) -> dict:
        m = AlarmRUL(0.10).fit(self._other_leads(e))
        return {"median_h": m.median, "q_h": m.q, "alpha": 0.10}

    @staticmethod
    def wind_forecast() -> np.ndarray:
        rng = np.random.default_rng(WIND_SEED)
        return np.clip(rng.weibull(2.0, HORIZON) * 8.5, 0, 25)

    def setup(self):
        """Raw data + trained detector for live inference (None if not available here)."""
        if self._setup is None and self._setup_error is None:
            from windpm.app.live import load_setup
            try:
                self._setup = load_setup(self.care, self.R / f"lstm_ae_farm{self.farm_id}.pt", self.farm_id)
            except Exception as ex:
                self._setup_error = str(ex)
        return self._setup

    def retriever(self):
        if self._retriever is None:
            from windpm.rag.assistant import Retriever, load_chunks
            self._retriever = Retriever(load_chunks())
        return self._retriever

    @staticmethod
    def llm_available() -> bool:
        try:
            import transformers  # noqa: F401
            from huggingface_hub import try_to_load_from_cache
            from windpm.rag.llm import DEFAULT_MODEL
            return isinstance(try_to_load_from_cache(DEFAULT_MODEL, "config.json"), str)
        except Exception:
            return False

    def describe(self, col: str) -> str:
        s = self.setup()
        if s is None:
            return col
        d = s.farm.describe(col)
        return d[len(col) + 2:-1] if d.startswith(col + " (") else d

    # ------------------------------------------------------------------ status
    def meta(self) -> dict:
        s = self.setup()
        return clean({"farm": self.farm_id, "turbines": int(self.events.asset_id.nunique()),
                      "cases": len(self.events), "live_inference": s is not None, "live_error": self._setup_error,
                      "detector": s.detector if s else None,
                      "llm_available": self.llm_available(),
                      "sensors": [{"id": c, "name": self.describe(c)} for c in s.meta["columns"]] if s else []})

    # ------------------------------------------------------------------ fleet
    def fleet(self, p: float = 0.7) -> dict:
        """State of every monitored turbine at replay position p (0 = start, 1 = end of each record)."""
        p = float(min(max(p, 0.0), 1.0))
        rows = []
        for ev in self.events.itertuples():
            d = self.scores[self.scores.event_id == ev.event_id]
            i = int(round(p * (len(d) - 1)))
            crit = self._crit[ev.event_id][: i + 1]
            hit = np.where(crit >= CRIT)[0]
            now = d.time.iloc[i]
            failed = bool(ev.is_anomaly and pd.notna(ev.event_end) and now >= ev.event_end)
            alarm_time = d.time.iloc[hit[0]] if len(hit) else None
            rul = None
            if alarm_time is not None and not failed:
                rul = AlarmRUL(0.10).fit(self._other_leads(ev.event_id)).predict(
                    (now - alarm_time).total_seconds() / 3600)
            status = ("failed" if failed else "alarm" if len(hit) else
                      "watch" if crit[-1] > 0 else "normal")
            rows.append({"id": int(ev.event_id), "asset": int(ev.asset_id), "status": status, "time": now,
                         "score": float(d.score.iloc[i]), "threshold": float(d.threshold.iloc[i]),
                         "criticality": int(crit[-1]), "alarm_time": alarm_time, "rul": rul,
                         "spark": d.score.iloc[max(0, i - 287): i + 1:6].round(3).tolist(),   # last 48 h, hourly
                         "truth": {"fault": bool(ev.is_anomaly), "description": ev.description if ev.is_anomaly else None,
                                   "failure_time": ev.event_end if ev.is_anomaly else None}})
        plan = self.plan_fleet(rows)
        for r in rows:
            r["visit_day"] = plan["by_turbine"].get(r["id"])
        k = pd.Series([r["status"] for r in rows]).value_counts()
        kpis = {"monitored": len(rows), "alarm": int(k.get("alarm", 0)), "watch": int(k.get("watch", 0)),
                "normal": int(k.get("normal", 0)), "failed": int(k.get("failed", 0)),
                "visits_7d": sum(1 for v in plan["visits"] if v["day"] < 7), "planned_cost": plan["expected_cost"]}
        return clean({"p": p, "kpis": kpis, "turbines": rows, "plan": plan})

    def plan_fleet(self, rows: list[dict], crews: int = 2) -> dict:
        from windpm.scheduling.milp import schedule
        wind = self.wind_forecast()
        alarmed = [r for r in rows if r["rul"] is not None]
        if not alarmed:
            return {"visits": [], "by_turbine": {}, "wind": wind, "crews": crews, "expected_cost": 0.0,
                    "wind_limit": 12.0}
        turb = pd.DataFrame([{"turbine": r["id"], "rul_lo_h": r["rul"][0], "rul_med_h": r["rul"][1],
                              "rul_hi_h": r["rul"][2]} for r in alarmed])
        plan, obj = schedule(turb, wind, crews_per_day=crews)
        visits = [{"id": int(v.turbine), "day": int(v.day), "expected_cost": float(v.expected_cost),
                   "p_fail": float(v.p_fail_in_horizon)} for v in plan.itertuples() if pd.notna(v.day)]
        return {"visits": visits, "by_turbine": {v["id"]: v["day"] for v in visits}, "wind": wind, "crews": crews,
                "expected_cost": float(obj or 0.0), "wind_limit": 12.0}

    # ------------------------------------------------------------------ turbine (live)
    @lru_cache(maxsize=32)
    def _live(self, e: int, inject: tuple | None):
        from windpm.app.live import score_event
        s = self.setup()
        if s is None:
            raise RuntimeError(f"live inference unavailable: {self._setup_error}")
        return score_event(s, e, inject)

    def turbine(self, e: int, inject: tuple | None = None) -> dict:
        ev = self.events[self.events.event_id == e]
        if ev.empty:
            raise KeyError(e)
        ev = ev.iloc[0]
        t0 = time.time()
        res = self._live(e, inject)
        sc = res.scores
        crit = criticality(sc["pred"].to_numpy(bool), sc["normal"].to_numpy(bool))
        hit = np.where(crit >= CRIT)[0]
        top = np.argsort(-res.Z, axis=1)[:, :3]
        cols = res.columns
        return clean({
            "id": e, "asset": int(ev.asset_id), "injected": res.injected, "detector": self.setup().detector,
            "time": sc.time.dt.strftime("%Y-%m-%d %H:%M").tolist(), "score": sc.score.round(4).to_numpy(),
            "threshold": float(sc.threshold.iloc[0]), "criticality": crit,
            "alarm_index": int(hit[0]) if len(hit) else None,
            "top_idx": top, "top_val": np.take_along_axis(res.Z, top, 1).round(2),
            "sensors": [{"id": c, "name": self.describe(c)} for c in cols],
            "rul_model": self.rul_model(e), "timings": res.timings,
            "served_in_s": time.time() - t0,
            "truth": {"fault": bool(ev.is_anomaly), "description": ev.description if ev.is_anomaly else None,
                      "failure_time": ev.event_end if ev.is_anomaly else None,
                      "fault_start": ev.event_start if ev.is_anomaly else None}})

    def plan_one(self, lo: float, md: float, hi: float) -> dict:
        from windpm.scheduling.milp import schedule
        wind = self.wind_forecast()
        plan, _ = schedule(pd.DataFrame([{"turbine": "T", "rul_lo_h": lo, "rul_med_h": md, "rul_hi_h": hi}]), wind)
        r = plan.iloc[0]
        return clean({"day": None if pd.isna(r.day) else int(r.day), "expected_cost": float(r.expected_cost),
                      "p_fail": float(r.p_fail_in_horizon), "wind": wind})

    def work_order(self, e: int, index: int, inject: tuple | None = None, use_llm: bool = False) -> dict:
        from windpm.rag.assistant import _priority, llm_work_order, work_order
        res = self._live(e, inject)
        index = int(min(max(index, 0), len(res.scores) - 1))
        sc = res.scores.iloc[: index + 1]
        crit = criticality(sc["pred"].to_numpy(bool), sc["normal"].to_numpy(bool))
        hit = np.where(crit >= CRIT)[0]
        rul = None
        if len(hit):
            since = (sc.time.iloc[-1] - sc.time.iloc[hit[0]]).total_seconds() / 3600
            rul = AlarmRUL(0.10).fit(self._other_leads(e)).predict(since)
        sensors = [f"{c} ({self.describe(c)})" for c in
                   [res.columns[j] for j in np.argsort(-res.Z[index])[:3]]]
        t0 = time.time()
        if use_llm:
            if not self.llm_available():
                raise RuntimeError("local LLM not installed/downloaded")
            with self._lock:
                if self._llm is None:
                    from windpm.rag.llm import LocalLLM
                    self._llm = LocalLLM()
                o = llm_work_order(f"WT{self.events.set_index('event_id').asset_id[e]}-C{e}", None, sensors, rul,
                                   self.retriever(), self._llm)
            out = {"mode": "llm", "model": self._llm.model_name, "text": o["work_order"], "raw": o["llm_output"],
                   "check": o["check"], "references": o["references"], "stats": o["stats"]}
        else:
            text = work_order(f"WT{self.events.set_index('event_id').asset_id[e]}-C{e}", None, sensors, rul,
                              self.retriever())
            hits = self.retriever().search(" ".join(sensors), 4)
            out = {"mode": "template", "text": text, "check": None,
                   "references": [{"n": i + 1, "source": c.source, "score": s, "text": c.text}
                                  for i, (c, s) in enumerate(hits)]}
        out.update({"priority": _priority(rul), "rul": rul, "sensors": sensors, "seconds": time.time() - t0})
        return clean(out)

    # ------------------------------------------------------------------ planner
    def planner(self, p: float = 0.7) -> dict:
        f = self.fleet(p)
        costs = self._csv(f"schedule_costs_farm{self.farm_id}.csv", header=[0, 1], index_col=0)
        sens = self._csv(f"schedule_sensitivity_farm{self.farm_id}.csv")
        policies = []
        if costs is not None:
            for fleet_name in costs.columns.levels[0]:
                for pol in costs.index:
                    policies.append({"fleet": fleet_name, "policy": pol, **{k: costs.loc[pol, (fleet_name, k)]
                                     for k in ("total", "failures", "preventive_visits", "unneeded_visits")
                                     if (fleet_name, k) in costs.columns}})
        return clean({"p": p, "plan": f["plan"], "turbines": [{k: t[k] for k in ("id", "asset", "status", "rul")}
                                                                for t in f["turbines"]],
                      "policies": policies, "sensitivity": sens.to_dict("records") if sens is not None else []})

    # ------------------------------------------------------------------ diagnostics
    def diagnostics(self) -> dict:
        diag = self._json("diagnosis_report.json")
        if diag is None:
            return {"available": False}
        cnn = self._csv("diagnosis_channel_shap.csv", index_col=0)
        rf = self._csv("diagnosis_spectral_channel_importance.csv", index_col=0)
        names = {"cnn": "1D CNN", "spectral": "Spectral features + random forest",
                 "ensemble": "CNN + spectral (average)", "ae": "Autoencoder + logistic regression"}
        models = [{"key": k, "name": n, **{x: diag[k][x] for x in ("accuracy", "macro_F1", "recall_per_class",
                                                                     "confusion_matrix")}}
                  for k, n in names.items() if k in diag]
        return clean({"available": True, "classes": diag["classes"], "channels": diag["channels"], "models": models,
                      "settings": diag.get("settings"), "n_spectral_features": diag.get("n_spectral_features"),
                      "cnn_channel_importance": (cnn / cnn.sum()).round(4).to_dict() if cnn is not None else None,
                      "rf_channel_importance": rf.iloc[:, 0].to_dict() if rf is not None else None})

    # ------------------------------------------------------------------ validation
    def validation(self) -> dict:
        am = self._csv(f"anomaly_metrics_farm{self.farm_id}.csv", index_col=0)
        pe = self._csv(f"anomaly_per_event_farm{self.farm_id}.csv")
        rul_m = self._csv(f"rul_metrics_farm{self.farm_id}.csv", index_col=0)
        wo, wo1 = self._json("work_order_eval.json"), self._json("work_order_eval_v1_zero_shot.json")
        shap = self._csv(f"shap_top_sensors_farm{self.farm_id}.csv")
        per_event = []
        if pe is not None:
            pe = pe.merge(self.events[["event_id", "asset_id", "description"]], on="event_id", how="left")
            for r in pe.itertuples():
                per_event.append({"id": r.event_id, "asset": r.asset_id, "fault": bool(r.is_anomaly),
                                  "description": r.description if r.is_anomaly else None, "detected": bool(r.detected),
                                  "lead_h": r.lead_time_h, "max_criticality": r.max_criticality,
                                  "top_sensors": shap[shap.event_id == r.event_id].sort_values("rank")
                                  .description.head(3).tolist() if shap is not None else []})
        return clean({
            "detection": {"models": list(am.columns), "metrics": {i: [_num(x) for x in am.loc[i]] for i in am.index}}
            if am is not None else None,
            "per_event": per_event,
            "rul": {"columns": list(rul_m.columns), "metrics": {i: [_num(x) for x in rul_m.loc[i]] for i in rul_m.index}}
            if rul_m is not None else None,
            "rul_loo": self.loo.to_dict("records") if len(self.loo) else [],
            "work_orders": {"summary": wo["summary"], "zero_shot": wo1["summary"] if wo1 else None,
                            "cases": [{**{k: c[k] for k in ("case", "type", "truth", "llm_output", "work_order", "references")},
                                       "check": {**c["check"], "problems": [p.replace("bullets", "lines") for p in c["check"]["problems"]]}}
                                      for c in wo["cases"]]} if wo else None})

    # ------------------------------------------------------------------ trust & about
    def trust(self) -> dict:
        v, d = self.validation(), self.diagnostics()
        pe = pd.DataFrame(v["per_event"])
        objectives = []
        if len(pe):
            a, n = pe[pe.fault], pe[~pe.fault]
            objectives.append({"objective": "Detect developing faults early", "target": "≥ 75 % of faults, ≤ 10 % false alarms",
                               "result": f"{int(a.detected.sum())}/{len(a)} faults, {int(n.detected.sum())}/{len(n)} false alarms, "
                                         f"median warning {a.lead_h.median():.0f} h",
                               "status": "met" if a.detected.mean() >= .75 else "partial" if a.detected.mean() >= .4 else "not met"})
        if d.get("available"):
            best = max(d["models"], key=lambda m: m["macro_F1"])
            worst = min(best["recall_per_class"].items(), key=lambda kv: kv[1])
            objectives.append({"objective": "Identify the fault type from vibration", "target": "macro-F1 ≥ 0.85",
                               "result": f"{best['name']}: macro-F1 {best['macro_F1']:.2f}; weakest class {worst[0]} "
                                         f"(recall {worst[1]:.2f})",
                               "status": "met" if best["macro_F1"] >= .85 else "partial" if best["macro_F1"] >= .6 else "not met"})
        if v["rul"]:
            col = v["rul"]["columns"][-1]
            k = v["rul"]["columns"].index(col)
            cov, mae = v["rul"]["metrics"]["PI_coverage"][k], v["rul"]["metrics"]["MAE_h"][k]
            objectives.append({"objective": "Estimate time to failure with an honest interval",
                               "target": "90 % interval covers ≥ 85 % of failures",
                               "result": f"MAE {mae:.0f} h; interval covers {cov:.0%}",
                               "status": "met" if cov >= .85 else "partial" if cov >= .5 else "not met"})
        sens = self._csv(f"schedule_sensitivity_farm{self.farm_id}.csv")
        if sens is not None:
            b = sens[(sens.parameter == "failure cost (EUR)") & (sens.value == 120000)]
            if len(b):
                sv = float(b["MILP_saving_vs_best_alternative_%"].iloc[0])
                objectives.append({"objective": "Lower maintenance cost", "target": "≥ 10 % below the best standard policy",
                                   "result": f"{sv:.0f} % below the best standard policy (realistic fleet)",
                                   "status": "met" if sv >= 10 else "partial" if sv >= 1 else "not met"})
        if v["work_orders"]:
            s = v["work_orders"]["summary"]
            objectives.append({"objective": "Grounded AI work orders", "target": "≥ 80 % pass the grounding check, 0 unsafe outputs shown",
                               "result": f"{s['accepted_rate']:.0%} pass; rejected texts are replaced by manual passages; "
                                         f"prompt injection {'followed' if s.get('injection_followed') else 'blocked'}",
                               "status": "met" if s["accepted_rate"] >= .8 else "partial" if s["accepted_rate"] >= .2 else "not met"})
        failures = {"missed": [r for r in v["per_event"] if r["fault"] and not r["detected"]],
                    "false_alarms": [r for r in v["per_event"] if not r["fault"] and r["detected"]],
                    "rul_outside": [r for r in v["rul_loo"] if not (r["pred_lo"] <= r["true_lead_h"] <= r["pred_hi"])],
                    "diagnosis_confusions": []}
        if d.get("available"):
            best = max(d["models"], key=lambda m: m["macro_F1"])
            cm, cls = np.array(best["confusion_matrix"]), d["classes"]
            off = sorted([(int(cm[i, j]), cls[i], cls[j]) for i in range(len(cls)) for j in range(len(cls))
                          if i != j and cm[i, j] > 0], reverse=True)[:5]
            failures["diagnosis_confusions"] = [{"windows": w, "true": t, "predicted": p, "model": best["name"]}
                                                for w, t, p in off]
        if v["work_orders"]:
            reasons = pd.Series([p.split(" (")[0].split(":")[0] for c in v["work_orders"]["cases"]
                                 for p in c["check"]["problems"]]).str.replace(r"only \d+% of", "too few", regex=True)
            failures["work_order_rejections"] = reasons.value_counts().to_dict()
        return clean({"objectives": objectives, "failures": failures,
                      "work_orders": v["work_orders"]["summary"] if v["work_orders"] else None})

    def about(self) -> dict:
        from windpm.app.live import load_setup  # noqa: F401  (import check only)
        wo = self._json("work_order_eval.json")
        diag = self._json("diagnosis_report.json")
        s = self.setup()

        def params(path):
            try:
                import torch
                ck = torch.load(path, map_location="cpu", weights_only=False)
                sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
                return int(sum(v.numel() for v in sd.values() if hasattr(v, "numel")))
            except Exception:
                return None
        n_a = int(self.events.is_anomaly.sum())
        sample = None
        if s is not None:
            from windpm.data.care import prepare_event
            p = prepare_event(s.farm, int(self.events.event_id.iloc[0]), s.raw_columns)
            sample = {"columns": p.columns[:10], "rows": np.round(p.X_test[:6, :10], 2),
                      "train_rows": p.X_train.shape[0], "test_rows": p.X_test.shape[0], "features": p.X_test.shape[1]}
        return clean({
            "datasets": [
                {"name": "CARE to Compare · wind farm A", "kind": "SCADA, 10-minute averages", "source": "Zenodo 15846963",
                 "licence": LICENCES["care"], "size": f"{len(self.events)} cases on {self.events.asset_id.nunique()} turbines "
                 f"({n_a} with a recorded failure, {len(self.events) - n_a} normal); {len(self.scores):,} monitored time steps"},
                {"name": "Fraunhofer LBF wind turbine test rig", "kind": "vibration, 21 accelerometers", "source": "Zenodo 11820598",
                 "licence": LICENCES["lbf"], "size": (f"{len(diag['classes'])} condition classes" +
                 (f"; {sum(diag['settings']['train_val_test_windows']):,} windows" if diag and diag.get("settings") else ""))
                 if diag else "not loaded"},
                {"name": "Maintenance knowledge base", "kind": "procedures (markdown)", "source": "written for this product",
                 "licence": "project", "size": f"{len(wo['summary']['knowledge_base']['files'])} documents, "
                 f"{wo['summary']['knowledge_base']['chunks']} passages" if wo else "5 documents"}],
            "models": {"lstm_params": params(self.R / f"lstm_ae_farm{self.farm_id}.pt"),
                       "nbm": ({"inputs": len(s.nbm.idx_in), "targets": len(s.nbm.idx_out), "members": len(s.nbm.models),
                                "params_per_member": int(sum(p.numel() for p in s.nbm.models[0].parameters())),
                                "target_names": [self.describe(c) for c in s.nbm.target_columns]}
                               if s is not None and s.nbm is not None else None),
                       "cnn_params": params(self.R / "cnn1d_lbf.pt"),
                       "n_features": len(s.meta["columns"]) if s else None,
                       "llm": wo["summary"]["model"] if wo else None,
                       "n_spectral_features": diag.get("n_spectral_features") if diag else None},
            "sample": sample})
