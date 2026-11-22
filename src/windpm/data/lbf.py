"""Fraunhofer LBF wind turbine vibration dataset (Mostafavi & Friedmann, 2024).

Zenodo record 11820598. Each zip holds a folder of ``.mat`` recordings, e.g.

    Healthy/Healthy_2023_11_03_100653.mat
    Bearing/InnerRace/InnerRace_2023_12_11_142945.mat
    Imbalance_High/...

The variable names inside the .mat files are not documented on Zenodo, so
``inspect_mat`` prints them and ``load_mat`` collects every long numeric 1-D
signal as a channel. Pick the channels you want with ``channels=``.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

LBF_URL = "https://zenodo.org/records/11820598/files/{name}?download=1"
LBF_ZIPS = {
    "Healthy.zip": "2.5 GB",
    "Imbalance_High.zip": "2.7 GB",
    "Imbalance_Mid.zip": "2.7 GB",
    "Imbalance_Low.zip": "2.1 GB",
    "Aerodynamic_15_Degrees.zip": "1.5 GB",
    "Aerodynamic_12_Degrees.zip": "1.8 GB",
    "Aerodynamic_5_Degrees.zip": "1.8 GB",
    "Bearing.zip": "3.5 GB",
}
# Minimal set for the deadline: one file per fault family (~10 GB total).
DEFAULT_ZIPS = ["Healthy.zip", "Imbalance_High.zip", "Aerodynamic_15_Degrees.zip", "Bearing.zip"]


def download_lbf(dest: str | Path, zips=DEFAULT_ZIPS, max_files_per_folder: int | None = None) -> Path:
    """Fetch LBF recordings from Zenodo without downloading whole zips.

    Members are read straight out of the remote zip with HTTP range requests and saved
    under ``dest/<zip name>/...`` (so the class can be read from the path). With
    ``max_files_per_folder`` only that many recordings per fault folder are fetched,
    evenly spread over the recording dates. Files the labeller skips are not downloaded.
    Files already present are kept."""
    import io
    import shutil
    from windpm.data.care import _HttpFile
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name in zips:
        base = dest / name.removesuffix(".zip")
        z = zipfile.ZipFile(io.BufferedReader(_HttpFile(LBF_URL.format(name=name)), buffer_size=4 << 20))
        folders: dict[str, list] = {}
        for m in z.infolist():
            if m.filename.endswith(".mat") and label_from_path(base.name + "/" + m.filename) is not None:
                folders.setdefault(m.filename.rsplit("/", 1)[0], []).append(m)
        todo = []
        for ms in folders.values():
            ms = sorted(ms, key=lambda m: m.filename)
            if max_files_per_folder and len(ms) > max_files_per_folder:
                idx = np.linspace(0, len(ms) - 1, max_files_per_folder).round().astype(int)
                ms = [ms[i] for i in idx]
            todo += ms
        print(f"{name}: {len(todo)} recordings ({sum(m.compress_size for m in todo) / 1e9:.2f} GB)")
        for m in todo:
            out = base / m.filename
            if out.exists() and out.stat().st_size == m.file_size:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".part")
            with z.open(m) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 4 << 20)
            tmp.rename(out)
    return dest


def label_from_path(path: str | Path) -> str | None:
    """Map a recording path to a fault class. Returns None for files to skip."""
    parts = [p.lower() for p in Path(path).parts]
    name = Path(path).stem.lower()
    if any(p.startswith("healthy") for p in parts):
        return "healthy"
    if any(p.startswith("aerodynamic") for p in parts):
        return "aero_imbalance"
    if name.startswith("innerrace_massimbalance"):
        return None  # combined fault; excluded by default
    if any(p.startswith("imbalance") for p in parts) or name.startswith("massimbalance"):
        return "mass_imbalance"
    if name.startswith("innerrace"):
        return "bearing_inner"
    if name.startswith("outterrace") or name.startswith("outerrace"):
        return "bearing_outer"
    if name.startswith("rollerelement"):
        return "bearing_roller"
    return None


def _flatten(obj, prefix="", out=None):
    """Recursively collect numeric arrays from scipy/h5py mat structures."""
    out = {} if out is None else out
    try:
        import h5py
        if isinstance(obj, (h5py.File, h5py.Group)):
            for k in obj.keys():
                _flatten(obj[k], f"{prefix}{k}.", out)
            return out
        if isinstance(obj, h5py.Dataset):
            arr = obj[()]
            if np.issubdtype(np.asarray(arr).dtype, np.number):
                out[prefix.rstrip(".")] = np.asarray(arr)
            return out
    except ImportError:
        pass
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not k.startswith("__"):
                _flatten(v, f"{prefix}{k}.", out)
    elif isinstance(obj, np.ndarray) and obj.dtype.names:
        for n in obj.dtype.names:
            v = obj[n]
            v = v.item() if v.size == 1 else v
            _flatten(v, f"{prefix}{n}.", out)
    elif isinstance(obj, np.ndarray) and obj.dtype == object:
        for i, v in enumerate(obj.flat):
            _flatten(v, f"{prefix}{i}.", out)
    elif isinstance(obj, np.ndarray) and np.issubdtype(obj.dtype, np.number):
        out[prefix.rstrip(".")] = obj
    return out


def _read_mat(path: Path) -> dict[str, np.ndarray]:
    try:
        from scipy.io import loadmat
        return _flatten(loadmat(path, squeeze_me=True, struct_as_record=True))
    except (NotImplementedError, ValueError):
        import h5py  # MATLAB v7.3 files are HDF5
        with h5py.File(path, "r") as f:
            return _flatten(f)


def inspect_mat(path: str | Path) -> None:
    """Print every numeric variable in a .mat file with shape and dtype."""
    for k, v in _read_mat(Path(path)).items():
        print(f"{k:50s} shape={v.shape} dtype={v.dtype}")


def load_mat(path: str | Path, channels: list[str] | None = None,
             min_len: int = 10_000) -> tuple[np.ndarray, list[str]]:
    """Return (signals[C, T], channel_names). Without ``channels`` every 1-D numeric
    signal of the most common long length is used (assumed to be the sensor channels).
    Named ``channels`` with different sampling rates are resampled (anti-aliased) to the
    length of the shortest one."""
    vars_ = {k: np.squeeze(v) for k, v in _read_mat(Path(path)).items()}
    sigs = {}
    for k, v in vars_.items():
        if v.ndim == 1 and v.size >= min_len:
            sigs[k] = v
        elif v.ndim == 2 and min(v.shape) <= 64 and max(v.shape) >= min_len:
            m = v if v.shape[0] <= v.shape[1] else v.T
            for i, row in enumerate(m):
                sigs[f"{k}[{i}]"] = row
    if channels:
        missing = [c for c in channels if c not in sigs]
        if missing:
            raise KeyError(f"{missing} not in {path}; available: {list(sigs)}")
        names = list(channels)
    else:
        lengths = [len(v) for v in sigs.values()]
        if not lengths:
            raise ValueError(f"No long numeric signals in {path}")
        common = max(set(lengths), key=lengths.count)
        names = [k for k, v in sigs.items() if len(v) == common]
    T = min(len(sigs[n]) for n in names)
    out = []
    for n in names:  # sensors are logged at different rates: resample all to the slowest selected one
        v = sigs[n]
        if len(v) != T:
            from fractions import Fraction
            from scipy.signal import resample_poly
            r = Fraction(T, len(v)).limit_denominator(1000)
            with np.errstate(invalid="ignore", over="ignore"):   # corrupt samples stay NaN and are dropped per window
                v = resample_poly(v.astype(np.float64), r.numerator, r.denominator)
        out.append(v[:T].astype(np.float32))
    return np.stack(out), names


def list_recordings(root: str | Path) -> list[tuple[Path, str]]:
    out = []
    for p in sorted(Path(root).rglob("*.mat")):
        lab = label_from_path(p.relative_to(root))
        if lab is not None:
            out.append((p, lab))
    return out


def window_signal(sig: np.ndarray, window: int, overlap: float = 0.5,
                  max_windows: int | None = None, decimate: int = 1,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    """(C, T) -> (N, C, window) with overlapping windows; optional decimation and cap."""
    if decimate > 1:
        from scipy.signal import decimate as _dec
        sig = _dec(sig, decimate, axis=1, zero_phase=True).astype(np.float32)
    step = max(1, int(window * (1 - overlap)))
    starts = np.arange(0, sig.shape[1] - window + 1, step)
    if max_windows and len(starts) > max_windows:
        rng = rng or np.random.default_rng(0)
        starts = np.sort(rng.choice(starts, max_windows, replace=False))
    return np.stack([sig[:, s:s + window] for s in starts]) if len(starts) else np.empty((0, sig.shape[0], window), np.float32)


def drop_corrupt_windows(w: np.ndarray, max_abs: float = 1e6) -> tuple[np.ndarray, int]:
    """Remove windows with NaN/inf or physically impossible values (sensor dropouts or logging
    errors in some recordings; one LBF inner-race file has them). Returns (clean windows, number dropped)."""
    if len(w) == 0:
        return w, 0
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(w).all(axis=(1, 2)) & (np.nan_to_num(np.abs(w), nan=np.inf).max(axis=(1, 2)) < max_abs)
    return w[ok], int((~ok).sum())


def build_dataset(root: str | Path, window: int = 2048, overlap: float = 0.5,
                  max_windows_per_file: int = 300, decimate: int = 1,
                  channels: list[str] | None = None, seed: int = 0):
    """Load all recordings -> X (N, C, window), y (N,), groups (N,) = file index,
    classes, channel names. Use ``groups`` to split by recording (no leakage)."""
    rng = np.random.default_rng(seed)
    recs = list_recordings(root)
    if not recs:
        raise FileNotFoundError(f"No labelled .mat files under {root}")
    classes = sorted({lab for _, lab in recs})
    X, y, g, names = [], [], [], None
    for i, (p, lab) in enumerate(recs):
        sig, ch = load_mat(p, channels)
        if names is None:
            names = ch
        elif ch != names:
            keep = [c for c in names if c in ch]
            if keep != names:
                raise ValueError(f"Channel mismatch in {p}: {ch} vs {names}. Pass channels=")
        w = window_signal(sig, window, overlap, max_windows_per_file, decimate, rng)
        w, n_bad = drop_corrupt_windows(w)
        X.append(w); y += [classes.index(lab)] * len(w); g += [i] * len(w)
        note = f"  ({n_bad} corrupt windows dropped)" if n_bad else ""
        print(f"[{i+1}/{len(recs)}] {p.name:45s} {lab:15s} {len(w)} windows{note}")
    return np.concatenate(X), np.array(y), np.array(g), classes, names


def file_split(groups: np.ndarray, y: np.ndarray, test_frac: float = 0.25, seed: int = 0):
    """Split recordings (not windows) into train/test, stratified per class."""
    rng = np.random.default_rng(seed)
    test_files = []
    for c in np.unique(y):
        files = np.unique(groups[y == c])
        rng.shuffle(files)
        n = max(1, int(round(len(files) * test_frac))) if len(files) > 1 else 0
        test_files += list(files[:n])
    test = np.isin(groups, test_files)
    return np.where(~test)[0], np.where(test)[0]
