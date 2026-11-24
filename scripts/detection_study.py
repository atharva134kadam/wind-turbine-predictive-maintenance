"""Fault-detection study on CARE wind farm A: which detector and scoring settings catch more failures
without more false alarms, judged on cases that were NOT used to choose the settings.

Step 1 (``--compute``): per-sensor reconstruction errors of every detector on every case, cached in
    data/processed/detection_errors_farmA.npz
    * lstm      : the trained LSTM autoencoder from notebook 01 (reports/lstm_ae_farmA.pt)
    * dense_s<k>: dense autoencoders trained here with seeds k (same settings as notebook 01)
Step 2 (default): evaluate detector x scoring settings with repeated, stratified 3-fold cross-validation
    over cases: settings are chosen on 2/3 of the cases (best CARE score) and scored on the other 1/3.

    python scripts/detection_study.py --compute     # ~10-20 min on a laptop
    python scripts/detection_study.py               # ~1 min
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/processed/detection_errors_farmA.npz"
CACHE_NBM = ROOT / "data/processed/detection_errors_nbm_farmA.npz"
WINDOW = 36


def load_events():
    from windpm.app.live import load_setup
    from windpm.data.care import prepare_event
    s = load_setup(ROOT / "data/raw/care", ROOT / "reports/lstm_ae_farmA.pt")
    return s, {int(e): prepare_event(s.farm, int(e), s.raw_columns) for e in s.farm.event_ids}


def compute(seeds=(0, 1, 2)):
    import torch
    from windpm.anomaly.lstm_ae import DenseAutoencoder, score_series, train_autoencoder
    from windpm.anomaly.pipeline import train_part, val_part
    t0 = time.time()
    setup, events = load_events()
    F = len(setup.meta["columns"])
    out = {}
    for e, p in events.items():                                   # trained LSTM from notebook 01
        out[f"lstm|{e}|val"] = score_series(setup.model, val_part(p), WINDOW, per_feature=True)[WINDOW:]
        out[f"lstm|{e}|test"] = score_series(setup.model, p.X_test, WINDOW, per_feature=True)
    print(f"lstm errors done ({time.time() - t0:.0f}s)")
    rows_tr = np.concatenate([train_part(p) for p in events.values()])
    rows_va = np.concatenate([val_part(p) for p in events.values()])
    for sd in seeds:                                              # dense AEs, notebook-01 settings
        torch.manual_seed(sd); np.random.seed(sd)
        m = DenseAutoencoder(F, 64, 16)
        train_autoencoder(m, rows_tr, rows_va, epochs=12, batch_size=2048, verbose=False)
        for e, p in events.items():
            out[f"dense_s{sd}|{e}|val"] = score_series(m, val_part(p), 1, per_feature=True)[WINDOW:]
            out[f"dense_s{sd}|{e}|test"] = score_series(m, p.X_test, 1, per_feature=True)
        print(f"dense seed {sd} done ({time.time() - t0:.0f}s)")
    meta = {"events": {e: {"is_anomaly": bool(p.is_anomaly), "event_start": str(p.event_start), "event_end": str(p.event_end)}
                       for e, p in events.items()}, "columns": setup.meta["columns"]}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **{k.replace("|", "__"): v.astype(np.float32) for k, v in out.items()},
                        __meta__=np.array(json.dumps(meta)))
    print(f"cached {len(out)} arrays in {CACHE} ({time.time() - t0:.0f}s)")


def compute_nbm(seeds=(0, 1, 2)):
    """Normal behaviour models (temperatures from operating conditions), same windows as the LSTM."""
    import torch
    from windpm.anomaly.nbm import NBM, residuals, split_columns, train_nbm, windows
    from windpm.anomaly.pipeline import train_part, val_part
    t0 = time.time()
    setup, events = load_events()
    idx_in, idx_out = split_columns(setup.meta["columns"], setup.farm.describe)
    rng = np.random.default_rng(42)
    tr = [windows(train_part(p), WINDOW, idx_in, idx_out, stride=6, max_n=1500, rng=rng) for p in events.values()]
    va = [windows(val_part(p), WINDOW, idx_in, idx_out, stride=6, max_n=300, rng=rng) for p in events.values()]
    Xtr, Ytr = np.concatenate([a for a, _ in tr]), np.concatenate([b for _, b in tr])
    Xva, Yva = np.concatenate([a for a, _ in va]), np.concatenate([b for _, b in va])
    print(f"NBM: {len(idx_in)} inputs -> {len(idx_out)} temperatures; train {Xtr.shape}, val {Xva.shape}")
    out = {}
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        m = train_nbm(NBM(len(idx_in), len(idx_out)), Xtr, Ytr, Xva, Yva, verbose=False)
        for e, p in events.items():
            out[f"nbm_s{sd}|{e}|val"] = residuals(m, val_part(p), WINDOW, idx_in, idx_out)[WINDOW:]
            out[f"nbm_s{sd}|{e}|test"] = residuals(m, p.X_test, WINDOW, idx_in, idx_out)
        print(f"nbm seed {sd} done ({time.time() - t0:.0f}s)")
    np.savez_compressed(CACHE_NBM, **{k.replace("|", "__"): v.astype(np.float32) for k, v in out.items()},
                        __targets__=np.array(json.dumps([setup.meta["columns"][i] for i in idx_out])))
    print(f"cached in {CACHE_NBM}")


# ---------------------------------------------------------------------------------- step 2
def load_cache():
    err, meta = {}, None
    for path in (CACHE, CACHE_NBM):
        if not path.exists():
            continue
        z = np.load(path, allow_pickle=False)
        for k in z.files:
            if k == "__meta__":
                meta = json.loads(str(z[k])); continue
            if k.startswith("__"):
                continue
            det, e, part = k.split("__")
            err.setdefault(det, {}).setdefault(int(e), {})[part] = z[k]
    return err, meta


def combined(err, parts):
    """Detector errors for a list of members. Each member's per-sensor error is divided by its own
    normal level (99th pct on validation data); seeds of the same family are averaged, different
    families (autoencoder: all sensors, NBM: temperatures) are placed side by side."""
    fams = {}
    for d in parts:
        fams.setdefault(d.split("_s")[0], []).append(d)
    out = {}
    for e in err[parts[0]]:
        V, T = [], []
        for members in fams.values():
            vs, ts = [], []
            for d in members:
                ref = np.percentile(err[d][e]["val"], 99, axis=0) + 1e-6
                vs.append(err[d][e]["val"] / ref); ts.append(err[d][e]["test"] / ref)
            V.append(np.mean(vs, 0)); T.append(np.mean(ts, 0))
        out[e] = (np.concatenate(V, 1), np.concatenate(T, 1))
    return out


def evaluate_all(errs, events, cfg):
    """EventResult per case for one detector + scoring setting (same code path as notebook 01)."""
    from windpm.anomaly import evaluate as ev
    from windpm.anomaly.pipeline import aggregate
    res = {}
    for e, p in events.items():
        Ev, Et = errs[e]
        ref = np.percentile(Ev, 99, axis=0) + 1e-6
        sv, s = aggregate(Ev, ref, cfg["top_k"], cfg["smooth"]), aggregate(Et, ref, cfg["top_k"], cfg["smooth"])
        thr = ev.threshold_from_normal(sv, cfg["percentile"])
        pred = ev.persistence(s > thr, cfg["persist"])
        res[e] = ev.evaluate_event(e, p.is_anomaly, p.time, pred, p.y_test, p.normal_test, p.event_start, p.event_end, 72)
    return res


def summary(results, ids):
    from windpm.anomaly import evaluate as ev
    r = [results[e] for e in ids]
    s = ev.summarize(r)
    a = [x for x in r if x.is_anomaly]; n = [x for x in r if not x.is_anomaly]
    return {"care": s["CARE_score_approx"], "det": sum(x.detected for x in a), "n_fault": len(a),
            "fa": sum(x.detected for x in n), "n_normal": len(n)}


def study(repeats=10, folds=3):
    from windpm.data.care import prepare_event  # noqa: F401  (events re-prepared for labels/time)
    err, meta = load_cache()
    _, events = load_events()
    dense = sorted(d for d in err if d.startswith("dense"))
    nbm = sorted(d for d in err if d.startswith("nbm"))
    detectors = {"lstm": ["lstm"], "dense (1 seed)": dense[:1], f"dense ({len(dense)} seeds)": dense,
                 "lstm + dense": ["lstm"] + dense}
    if nbm:
        detectors.update({f"nbm ({len(nbm)} seeds)": nbm, "lstm + nbm": ["lstm"] + nbm,
                          "lstm + dense + nbm": ["lstm"] + dense + nbm})
    grid = [dict(top_k=k, smooth=s, percentile=q, persist=r) for k, s, q, r in
            itertools.product([1, 3, 5], [18, 36, 72], [95, 99], [3, 6])]
    base = dict(top_k=3, smooth=36, percentile=95, persist=6)       # notebook-01 setting
    t0 = time.time()
    table = {}                                                       # (detector, cfg index) -> results per case
    for name, parts in detectors.items():
        errs = combined(err, parts)
        for i, cfg in enumerate(grid):
            table[(name, i)] = evaluate_all(errs, events, cfg)
    print(f"evaluated {len(table)} detector x setting combinations ({time.time() - t0:.0f}s)")
    ids = sorted(events)
    lab = np.array([events[e].is_anomaly for e in ids])
    bi = grid.index(base)

    rows = []
    for name in detectors:                                           # fixed notebook setting, all cases
        rows.append({"method": f"{name} · notebook setting", **summary(table[(name, bi)], ids)})
    print(pd.DataFrame(rows).to_string(index=False))

    # cross-validated: choose the setting (and optionally detector) on train folds, score held-out fold
    rng = np.random.default_rng(0)
    choices = {"lstm · tuned": [("lstm", i) for i in range(len(grid))],
               "dense ensemble · tuned": [(f"dense ({len(dense)} seeds)", i) for i in range(len(grid))],
               "lstm + dense · tuned": [("lstm + dense", i) for i in range(len(grid))],
               **({"nbm · tuned": [(f"nbm ({len(nbm)} seeds)", i) for i in range(len(grid))],
                   "lstm + nbm · tuned": [("lstm + nbm", i) for i in range(len(grid))],
                   "lstm + dense + nbm · tuned": [("lstm + dense + nbm", i) for i in range(len(grid))]} if nbm else {}),
               "any detector · tuned": list(table)}
    for name in detectors:
        choices[f"{name} · notebook setting"] = [(name, bi)]
    cv = {k: {"det": 0, "fa": 0, "care": []} for k in choices}
    picked = {k: [] for k in choices}
    for rep in range(repeats):
        f_idx = np.zeros(len(ids), int)
        for c in (True, False):                                      # stratified folds
            pos = np.where(lab == c)[0]; rng.shuffle(pos)
            f_idx[pos] = np.arange(len(pos)) % folds
        for f in range(folds):
            tr = [ids[j] for j in range(len(ids)) if f_idx[j] != f]
            te = [ids[j] for j in range(len(ids)) if f_idx[j] == f]
            for k, cands in choices.items():
                best = max(cands, key=lambda c: summary(table[c], tr)["care"])
                picked[k].append(best)
                s = summary(table[best], te)
                cv[k]["det"] += s["det"]; cv[k]["fa"] += s["fa"]; cv[k]["care"].append(s["care"])
    nf, nn = int(lab.sum()) * repeats, int((~lab).sum()) * repeats
    out = pd.DataFrame([{"method": k, "held-out CARE (mean)": round(float(np.mean(v["care"])), 3),
                         "failures detected (held-out)": f"{v['det'] / repeats:.1f} / {nf // repeats}",
                         "false alarms (held-out)": f"{v['fa'] / repeats:.1f} / {nn // repeats}"}
                        for k, v in cv.items()]).sort_values("held-out CARE (mean)", ascending=False)
    print(f"\nCross-validated ({repeats} x {folds}-fold, stratified over cases):")
    print(out.to_string(index=False))
    for k in ("any detector · tuned", "lstm + dense · tuned"):
        top = pd.Series([f"{d} {grid[i]}" for d, i in picked[k]]).value_counts().head(3)
        print(f"\nmost often chosen for '{k}':\n{top.to_string()}")
    return table, grid, detectors


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--compute-nbm", action="store_true")
    ap.add_argument("--repeats", type=int, default=10)
    a = ap.parse_args()
    if a.compute:
        compute()
    elif a.compute_nbm:
        compute_nbm()
    else:
        study(a.repeats)
