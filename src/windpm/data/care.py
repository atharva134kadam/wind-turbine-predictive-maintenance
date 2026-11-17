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

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

CARE_URL = "https://zenodo.org/records/15846963/files/CARE_To_Compare.zip?download=1"
META_COLS = {"time_stamp", "asset_id", "id", "train_test", "status_type_id"}
# status 0 = normal operation, 2 = idling (also normal behaviour) per the CARE paper.
DEFAULT_NORMAL_STATUS = (0, 2)


def download_care(dest: str | Path) -> Path:
    """Download and extract the CARE zip into ``dest``; return the CARE root folder."""
    dest = Path(dest)
    root = _find_root(dest)
    if root is not None:
        return root
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / "CARE_To_Compare.zip"
    if not zpath.exists():
        print(f"Downloading CARE (~5.5 GB) to {zpath} ...")
        urlretrieve(CARE_URL, zpath)
    print("Extracting ...")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest)
    root = _find_root(dest)
    if root is None:
        raise FileNotFoundError(f"Could not find 'Wind Farm A' under {dest} after extracting")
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
    events: pd.DataFrame = field(init=False)
    features: pd.DataFrame = field(init=False)

    def __post_init__(self):
        self.dir = Path(self.root) / f"Wind Farm {self.farm}"
        self.events = read_csv(self.dir / "event_info.csv")
        self.events.columns = [c.strip() for c in self.events.columns]
        for c in ("event_start", "event_end"):
            if c in self.events:
                self.events[c] = pd.to_datetime(self.events[c], errors="coerce")
        fd = self.dir / "feature_description.csv"
        self.features = read_csv(fd) if fd.exists() else pd.DataFrame()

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

    def feature_columns(self, df: pd.DataFrame, only_avg: bool = True) -> list[str]:
        cols = [c for c in df.columns if c not in META_COLS and pd.api.types.is_numeric_dtype(df[c])]
        if only_avg:
            avg = [c for c in cols if c.endswith("_avg")]
            cols = avg or cols
        return cols

    def describe(self, col: str) -> str:
        """Human-readable name of a sensor column, if feature_description.csv has it."""
        f = self.features
        if f.empty:
            return col
        base = col.rsplit("_", 1)[0] if col.rsplit("_", 1)[-1] in {"avg", "min", "max", "std"} else col
        name_col = next((c for c in f.columns if "name" in c.lower()), f.columns[0])
        desc_col = next((c for c in f.columns if "desc" in c.lower()), None)
        hit = f[f[name_col].astype(str) == base]
        if hit.empty or desc_col is None:
            return col
        return f"{col} ({hit.iloc[0][desc_col]})"


@dataclass
class PreparedEvent:
    event_id: int
    is_anomaly: bool
    time: np.ndarray          # timestamps of the prediction part
    X_train: np.ndarray       # scaled normal training rows (T_train, F)
    X_test: np.ndarray        # scaled prediction rows (T_test, F)
    normal_test: np.ndarray   # bool, status says normal operation (T_test,)
    y_test: np.ndarray        # bool, ground-truth anomaly label per timestamp (T_test,)
    event_start: pd.Timestamp | None
    event_end: pd.Timestamp | None
    columns: list[str]


def prepare_event(farm: CareFarm, event_id: int, columns: list[str] | None = None,
                  clip: float = 10.0) -> PreparedEvent:
    """Clean + scale one event. The scaler is fit on that turbine's normal training rows,
    so one shared model can be trained across turbines of the same farm."""
    df = farm.load_event(event_id)
    cols = columns or farm.feature_columns(df)
    df[cols] = df[cols].astype("float32")
    df[cols] = df[cols].interpolate(limit=6, limit_direction="both").ffill().bfill().fillna(0.0)

    is_train = df["train_test"].astype(str).str.lower().eq("train")
    status_ok = df["status_type_id"].isin(farm.normal_status)
    train = df[is_train & status_ok]
    test = df[~is_train]

    mu = train[cols].mean()
    sd = train[cols].std().replace(0, 1.0).fillna(1.0)
    scale = lambda d: np.clip(((d[cols] - mu) / sd).to_numpy(np.float32), -clip, clip)

    row = farm.event_row(event_id)
    anomaly = str(row["event_label"]).strip().lower() == "anomaly"
    t = test["time_stamp"].to_numpy()
    y = np.zeros(len(test), dtype=bool)
    if anomaly and pd.notna(row.get("event_start")) and pd.notna(row.get("event_end")):
        y = (t >= np.datetime64(row["event_start"])) & (t <= np.datetime64(row["event_end"]))

    return PreparedEvent(
        event_id=event_id, is_anomaly=anomaly, time=t,
        X_train=scale(train), X_test=scale(test),
        normal_test=test["status_type_id"].isin(farm.normal_status).to_numpy(),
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
