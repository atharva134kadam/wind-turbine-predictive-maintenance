"""Normal behaviour model (NBM): predict every temperature from the operating conditions only.

An autoencoder reconstructs each sensor from all others, so a slow drift shared by related temperatures
(e.g. gearbox bearing and gearbox oil) can be "explained away". The NBM sees only what drives the
temperatures (wind, power, speed, load currents, ambient temperature, pitch) over the last 6 hours and
predicts the temperatures now; a component that runs hotter than its operating conditions explain
gives a large residual. This is the standard industrial approach for SCADA temperature monitoring.

The residuals (one per temperature sensor) feed the same scoring/alarm pipeline as the autoencoder.
"""
from __future__ import annotations

import re

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from windpm.anomaly.lstm_ae import device

# operating conditions (inputs). Load currents drive transformer/converter heating, so they are inputs.
INPUT_PATTERNS = [r"^wind_speed_", r"^power_", r"^reactive_power_", r"^sensor_0_", r"^sensor_5_", r"^sensor_18_",
                  r"^sensor_52_", r"^sensor_2[345]_", r"^sensor_31_"]


def split_columns(columns: list[str], describe=None) -> tuple[list[int], list[int]]:
    """Indices of (inputs, temperature targets). Targets = sensors described as temperatures,
    except ambient temperature, which is an input."""
    inp = [i for i, c in enumerate(columns) if any(re.match(p, c) for p in INPUT_PATTERNS)]
    tgt = []
    for i, c in enumerate(columns):
        if i in inp:
            continue
        d = (describe(c) if describe else c).lower()
        if "temperature" in d:
            tgt.append(i)
    return inp, tgt


class NBM(nn.Module):
    """GRU over the last ``window`` steps of operating conditions -> temperatures at the last step."""

    def __init__(self, n_in: int, n_out: int, hidden: int = 64):
        super().__init__()
        self.rnn = nn.GRU(n_in, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out))

    def forward(self, x):            # (B, T, n_in)
        _, h = self.rnn(x)
        return self.head(h[-1])


def windows(X: np.ndarray, window: int, idx_in, idx_out, stride: int = 1, max_n: int | None = None, rng=None):
    """(T, F) -> inputs (N, window, n_in), targets (N, n_out) at the last step of each window."""
    Xp = np.concatenate([np.repeat(X[:1], window - 1, axis=0), X])
    starts = np.arange(0, len(X), stride)
    if max_n and len(starts) > max_n:
        starts = np.sort((rng or np.random.default_rng(0)).choice(starts, max_n, replace=False))
    xi = np.stack([Xp[s:s + window][:, idx_in] for s in starts]).astype(np.float32)
    yo = X[starts][:, idx_out].astype(np.float32)
    return xi, yo


def train_nbm(model, Xtr, Ytr, Xva, Yva, epochs: int = 25, lr: float = 1e-3, batch: int = 256,
              patience: int = 4, verbose: bool = True):
    dev = device(); model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr)), batch_size=batch, shuffle=True)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step()
        v = float(((predict(model, Xva) - Yva) ** 2).mean())
        if verbose:
            print(f"NBM epoch {ep + 1:3d}  val mse {v:.4f}")
        if v < best - 1e-5:
            best, bad, best_state = v, 0, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, X: np.ndarray, batch: int = 2048) -> np.ndarray:
    dev = device(); model.eval().to(dev)
    return np.concatenate([model(torch.from_numpy(X[i:i + batch]).to(dev)).cpu().numpy() for i in range(0, len(X), batch)])


def residuals(model, X: np.ndarray, window: int, idx_in, idx_out) -> np.ndarray:
    """Squared residual per temperature sensor for every time step of a (T, F) series."""
    xi, yo = windows(X, window, idx_in, idx_out)
    return (predict(model, xi) - yo) ** 2


class NBMEnsemble:
    """Several NBMs trained with different seeds; the residuals are averaged (less run-to-run noise)."""

    def __init__(self, models: list, idx_in: list[int], idx_out: list[int], columns: list[str], window: int = 36,
                 hidden: int = 64):
        self.models, self.idx_in, self.idx_out = models, list(idx_in), list(idx_out)
        self.columns, self.window, self.hidden = list(columns), window, hidden

    @property
    def target_columns(self) -> list[str]:
        return [self.columns[i] for i in self.idx_out]

    def errors(self, X: np.ndarray) -> np.ndarray:
        """(T, F) prepared data -> (T, n_targets) mean squared residual per temperature sensor."""
        return np.mean([residuals(m, X, self.window, self.idx_in, self.idx_out) for m in self.models], axis=0)

    def save(self, path) -> None:
        torch.save({"state_dicts": [{k: v.cpu() for k, v in m.state_dict().items()} for m in self.models],
                    "idx_in": self.idx_in, "idx_out": self.idx_out, "columns": self.columns,
                    "window": self.window, "hidden": self.hidden}, path)

    @classmethod
    def load(cls, path) -> "NBMEnsemble":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        models = []
        for sd in ck["state_dicts"]:
            m = NBM(len(ck["idx_in"]), len(ck["idx_out"]), ck["hidden"])
            m.load_state_dict(sd); m.eval()
            models.append(m)
        return cls(models, ck["idx_in"], ck["idx_out"], ck["columns"], ck["window"], ck["hidden"])


def train_ensemble(events: dict, columns: list[str], describe=None, seeds=(0, 1, 2), window: int = 36,
                   stride: int = 6, max_per_event: int = 1500, epochs: int = 25, verbose: bool = True) -> NBMEnsemble:
    """Train one NBM per seed on the normal training windows of all cases (same split as the autoencoder:
    the last 10 % of each case's normal data is the validation set for early stopping)."""
    from windpm.anomaly.pipeline import train_part, val_part
    idx_in, idx_out = split_columns(columns, describe)
    rng = np.random.default_rng(42)
    tr = [windows(train_part(p), window, idx_in, idx_out, stride, max_per_event, rng) for p in events.values()]
    va = [windows(val_part(p), window, idx_in, idx_out, stride, max_per_event // 5, rng) for p in events.values()]
    Xtr, Ytr = np.concatenate([a for a, _ in tr]), np.concatenate([b for _, b in tr])
    Xva, Yva = np.concatenate([a for a, _ in va]), np.concatenate([b for _, b in va])
    if verbose:
        print(f"NBM: {len(idx_in)} operating-condition inputs -> {len(idx_out)} temperatures; "
              f"train windows {len(Xtr)}, validation windows {len(Xva)}")
    models = []
    for s in seeds:
        torch.manual_seed(s); np.random.seed(s)
        models.append(train_nbm(NBM(len(idx_in), len(idx_out)), Xtr, Ytr, Xva, Yva, epochs=epochs, verbose=False).cpu().eval())
        if verbose:
            print(f"  seed {s} trained")
    return NBMEnsemble(models, idx_in, idx_out, columns, window)


def top_contributors(Z: np.ndarray, idx: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
    """Explanation: the anomaly score is the mean of the 3 largest normalised residuals, so each
    sensor's normalised residual is its direct contribution. Averaged over the time steps ``idx``."""
    m = Z[idx].mean(0)
    order = np.argsort(-m)[:k]
    return [(int(j), float(m[j])) for j in order]
