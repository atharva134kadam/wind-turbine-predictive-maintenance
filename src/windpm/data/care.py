"""CARE to Compare SCADA dataset (Gück et al., 2024).

Layout after extracting CARE_To_Compare.zip:

    CARE_To_Compare/
        Wind Farm A/
            datasets/<event_id>.csv
            event_info.csv
            feature_description.csv
        Wind Farm B/ ...
        Wind Farm C/ ...

Each ``datasets/<event_id>.csv`` holds one event: a ``train`` part (history, mostly
normal) and a ``prediction`` part (the evaluation period that may contain an
anomaly leading up to a fault). ``event_info.csv`` says whether the event is an
``anomaly`` or ``normal`` event and gives ``event_start`` / ``event_end``.
"""
from __future__ import annotations

import http.client
import io
import time
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

CARE_URL = "https://zenodo.org/records/15846963/files/CARE_To_Compare.zip?download=1"
META_COLS = {"time_stamp", "asset_id", "id", "train_test", "status_type_id"}
# status 0 = normal operation, 2 = idling (also normal behaviour) per the CARE paper.
DEFAULT_NORMAL_STATUS = (0, 2)


class _HttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (lets zipfile read single members)."""

    def __init__(self, url: str):
        head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"))
        self.url, self.size, self.pos = head.url, int(head.headers["Content-Length"]), 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for attempt in range(8):  # Zenodo connections sometimes drop mid-transfer: retry, keep partial data
            try:
                data = urllib.request.urlopen(req, timeout=60).read()
            except http.client.IncompleteRead as e:
                data = e.partial
            except (OSError, http.client.HTTPException):
                if attempt == 7:
                    raise
                time.sleep(2 ** min(attempt, 5))
                continue
            if data:
                break
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def download_care(dest: str | Path, farms=("A", "B", "C")) -> Path:
    """Fetch only the requested wind farms from the CARE zip on Zenodo (farm A is ~160 MB
    instead of the full 5.5 GB). Returns the CARE root folder. Skips files already present."""
    dest = Path(dest)
    root = _find_root(dest)
    if root is not None and all((root / f"Wind Farm {f}" / "event_info.csv").exists() for f in farms):
        return root
    dest.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(io.BufferedReader(_HttpFile(CARE_URL), buffer_size=1 << 20))
    members = [m for m in z.infolist() if not m.is_dir()
               and any(f"Wind Farm {f}/" in m.filename for f in farms)]
    print(f"Downloading {len(members)} files ({sum(m.compress_size for m in members) / 1e6:.0f} MB) ...")
    for m in members:
        out = dest / m.filename
        if out.exists() and out.stat().st_size == m.file_size:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with z.open(m) as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 22)
    root = _find_root(dest)
    if root is None:
        raise FileNotFoundError(f"Could not find the CARE farms under {dest}")
    return root


def _find_root(dest: Path) -> Path | None:
    if not dest.exists():
        return None
    for p in [dest, *dest.glob("*"), *dest.glob("*/*")]:
        if (p / "Wind Farm A").is_dir():
            return p
    return None


def _sep(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        head = f.readline()
    return ";" if head.count(";") > head.count(",") else ","


def read_csv(path: str | Path, **kw) -> pd.DataFrame:
    path = Path(path)
    return pd.read_csv(path, sep=_sep(path), **kw)


@dataclass
class CareFarm:
    root: Path
    farm: str = "A"
    normal_status: tuple = DEFAULT_NORMAL_STATUS
    ignore_test_status: bool | None = None   # default: True for farm A (its status codes come from the
                                             # failure logbook and mark the anomaly window itself)
    events: pd.DataFrame = field(init=False)
    features: pd.DataFrame = field(init=False)

    def __post_init__(self):
        self.dir = Path(self.root) / f"Wind Farm {self.farm}"
        if self.ignore_test_status is None:
            self.ignore_test_status = self.farm.upper() == "A"
        ev = read_csv(self.dir / "event_info.csv")
        ev.columns = [c.strip() for c in ev.columns]
        ev = ev.rename(columns={"asset": "asset_id", "event_description": "description"})
        for c in ("event_start", "event_end"):
            if c in ev:
                ev[c] = pd.to_datetime(ev[c], errors="coerce")
        self.events = ev
        fd = self.dir / "feature_description.csv"
        self.features = read_csv(fd, encoding="latin-1") if fd.exists() else pd.DataFrame()

    @property
    def event_ids(self) -> list[int]:
        return sorted(int(p.stem) for p in (self.dir / "datasets").glob("*.csv"))

    def event_row(self, event_id: int) -> pd.Series:
        return self.events.loc[self.events["event_id"] == event_id].iloc[0]

    def is_anomaly(self, event_id: int) -> bool:
        return str(self.event_row(event_id)["event_label"]).strip().lower() == "anomaly"

    def load_event(self, event_id: int) -> pd.DataFrame:
        df = read_csv(self.dir / "datasets" / f"{event_id}.csv")
        df["time_stamp"] = pd.to_datetime(df["time_stamp"], errors="coerce")
        return df.sort_values("time_stamp").reset_index(drop=True)

    def _info(self, col: str) -> pd.Series | None:
        f = self.features
        if f.empty or "sensor_name" not in f:
            return None
        base = col.rsplit("_", 1)[0] if col.rsplit("_", 1)[-1] in {"avg", "min", "max", "std", "sin", "cos"} else col
        if base.rsplit("_", 1)[-1] in {"avg", "min", "max", "std"}:
            base = base.rsplit("_", 1)[0]
        hit = f[f["sensor_name"].astype(str) == base]
        return None if hit.empty else hit.iloc[0]

    def _flag(self, col: str, name: str) -> bool:
        i = self._info(col)
        return i is not None and str(i.get(name, "False")).strip().lower() == "true"

    def is_angle(self, col: str) -> bool:
        return self._flag(col, "is_angle")

    def is_counter(self, col: str) -> bool:
        return self._flag(col, "is_counter")

    def feature_columns(self, df: pd.DataFrame, only_avg: bool = True) -> list[str]:
        cols = [c for c in df.columns if c not in META_COLS and pd.api.types.is_numeric_dtype(df[c])]
        if only_avg:
            avg = [c for c in cols if c.endswith("_avg")]
            cols = avg or cols
        return [c for c in cols if not self.is_counter(c)]

    def describe(self, col: str) -> str:
        """Human-readable name of a sensor column, if feature_description.csv has it."""
        i = self._info(col)
        return col if i is None or "description" not in i else f"{col} ({i['description']})"


@dataclass
class PreparedEvent:
    event_id: int
    is_anomaly: bool
    time: np.ndarray          # timestamps of the prediction part
    X_train: np.ndarray       # scaled normal training rows (T_train, F)
    X_test: np.ndarray        # scaled prediction rows (T_test, F)
    normal_test: np.ndarray   # bool, status counts as normal operation for evaluation (T_test,)
    y_test: np.ndarray        # bool, ground-truth anomaly label per timestamp (T_test,)
    event_start: pd.Timestamp | None
    event_end: pd.Timestamp | None
    columns: list[str]


def prepare_event(farm: CareFarm, event_id: int, columns: list[str] | None = None,
                  clip: float = 10.0, min_std_frac: float = 0.01) -> PreparedEvent:
    """Clean + scale one event. The scaler is fit on that turbine's normal training rows,
    so one shared model can be trained across turbines of the same farm.

    * angle sensors (pitch, wind/nacelle direction) become sin/cos pairs, so 359 deg -> 0 deg is not a jump
    * the std used for scaling is floored at ``min_std_frac`` of the feature's typical magnitude, so
      near-constant signals (grid frequency ~50 Hz, phase voltages) cannot dominate the error
    """
    df = farm.load_event(event_id)
    raw = columns or farm.feature_columns(df)
    df[raw] = df[raw].astype("float32")
    df[raw] = df[raw].interpolate(limit=6, limit_direction="both").ffill().bfill().fillna(0.0)
    cols = []
    for c in raw:
        if farm.is_angle(c):
            r = np.deg2rad(df[c].to_numpy())
            df[c + "_sin"], df[c + "_cos"] = np.sin(r).astype("float32"), np.cos(r).astype("float32")
            cols += [c + "_sin", c + "_cos"]
        else:
            cols.append(c)

    is_train = df["train_test"].astype(str).str.lower().eq("train")
    status_ok = df["status_type_id"].isin(farm.normal_status)
    train = df[is_train & status_ok]
    test = df[~is_train]

    mu = train[cols].mean()
    sd = train[cols].std().fillna(0.0)
    floor = (train[cols].abs().quantile(0.5).clip(lower=1e-3) * min_std_frac)
    sd = np.maximum(sd, floor).replace(0, 1.0)
    scale = lambda d: np.clip(((d[cols] - mu) / sd).to_numpy(np.float32), -clip, clip)

    row = farm.event_row(event_id)
    anomaly = str(row["event_label"]).strip().lower() == "anomaly"
    t = test["time_stamp"].to_numpy()
    y = np.zeros(len(test), dtype=bool)
    if anomaly and pd.notna(row.get("event_start")) and pd.notna(row.get("event_end")):
        y = (t >= np.datetime64(row["event_start"])) & (t <= np.datetime64(row["event_end"]))
    normal = (np.ones(len(test), bool) if farm.ignore_test_status
              else test["status_type_id"].isin(farm.normal_status).to_numpy())

    return PreparedEvent(
        event_id=event_id, is_anomaly=anomaly, time=t,
        X_train=scale(train), X_test=scale(test), normal_test=normal,
        y_test=y, event_start=row.get("event_start"), event_end=row.get("event_end"),
        columns=cols,
    )


def common_columns(farm: CareFarm, event_ids: list[int]) -> list[str]:
    cols = None
    for e in event_ids:
        c = farm.feature_columns(read_csv(farm.dir / "datasets" / f"{e}.csv", nrows=50))
        cols = c if cols is None else [x for x in cols if x in set(c)]
    return cols or []


def sliding_windows(X: np.ndarray, window: int, stride: int = 1, max_windows: int | None = None,
                    rng: np.random.Generator | None = None) -> np.ndarray:
    """(T, F) -> (N, window, F). Optionally random-subsample to ``max_windows`` to bound memory."""
    if len(X) < window:
        return np.empty((0, window, X.shape[1]), dtype=X.dtype)
    v = np.lib.stride_tricks.sliding_window_view(X, window, axis=0)[::stride]  # (N, F, w)
    if max_windows and len(v) > max_windows:
        idx = np.sort((rng or np.random.default_rng(0)).choice(len(v), max_windows, replace=False))
        v = v[idx]
    return np.ascontiguousarray(v.transpose(0, 2, 1))
