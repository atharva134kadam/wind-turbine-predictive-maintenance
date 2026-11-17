"""LSTM autoencoder for SCADA anomaly detection (reconstruction error)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class LSTMAutoencoder(nn.Module):
    """Encoder LSTM -> latent vector -> repeated -> decoder LSTM -> per-step reconstruction."""

    def __init__(self, n_features: int, hidden: int = 64, latent: int = 16, layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.enc = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.dec = nn.LSTM(hidden, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0)
        self.out = nn.Linear(hidden, n_features)

    def forward(self, x):  # x: (B, T, F)
        _, (h, _) = self.enc(x)
        z = self.to_latent(h[-1])
        rep = self.from_latent(z).unsqueeze(1).repeat(1, x.size(1), 1)
        y, _ = self.dec(rep)
        return self.out(y)


class DenseAutoencoder(nn.Module):
    """Baseline: per-timestep dense autoencoder (no temporal context)."""

    def __init__(self, n_features: int, hidden: int = 64, latent: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(), nn.Linear(hidden, latent), nn.ReLU(),
            nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, n_features))

    def forward(self, x):
        return self.net(x)


def train_autoencoder(model: nn.Module, X_train: np.ndarray, X_val: np.ndarray | None = None,
                      epochs: int = 20, lr: float = 1e-3, batch_size: int = 256,
                      patience: int = 5, verbose: bool = True) -> dict:
    dev = device()
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    tl = DataLoader(TensorDataset(torch.from_numpy(X_train)), batch_size=batch_size, shuffle=True, drop_last=False)
    hist = {"train": [], "val": []}
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for (xb,) in tl:
            xb = xb.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(xb)
        hist["train"].append(tot / len(X_train))
        if X_val is not None and len(X_val):
            v = float(reconstruction_error(model, X_val, batch_size).mean())
            hist["val"].append(v)
            if v < best - 1e-6:
                best, bad = v, 0
                best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
        if verbose:
            print(f"epoch {ep+1:3d}  train {hist['train'][-1]:.4f}" + (f"  val {hist['val'][-1]:.4f}" if hist["val"] else ""))
        if bad >= patience:
            if verbose:
                print("early stop")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist


@torch.no_grad()
def reconstruction_error(model: nn.Module, X: np.ndarray, batch_size: int = 512,
                         per_feature: bool = False, last_step: bool = False) -> np.ndarray:
    """MSE per sample. ``last_step`` scores only the final timestep of each window
    (so window i scores the timestamp it ends at). ``per_feature`` keeps the F axis."""
    dev = device()
    model.eval().to(dev)
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(dev)
        err = (model(xb) - xb) ** 2
        if err.dim() == 3:
            err = err[:, -1] if last_step else err.mean(1)
        out.append((err if per_feature else err.mean(-1)).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)


def score_series(model: nn.Module, X: np.ndarray, window: int, per_feature: bool = False,
                 chunk: int = 2048) -> np.ndarray:
    """Anomaly score for every timestamp of a (T, F) series. The first ``window-1``
    timestamps use a left-padded window (repeat of first row)."""
    if isinstance(model, DenseAutoencoder):
        return reconstruction_error(model, X, per_feature=per_feature)
    Xp = np.concatenate([np.repeat(X[:1], window - 1, axis=0), X])
    view = np.lib.stride_tricks.sliding_window_view(Xp, window, axis=0)  # (T, F, w), no copy
    out = []
    for i in range(0, len(view), chunk):
        W = np.ascontiguousarray(view[i:i + chunk].transpose(0, 2, 1))
        out.append(reconstruction_error(model, W, per_feature=per_feature, last_step=True))
    return np.concatenate(out) if out else np.empty(0)


def save(model: nn.Module, path: str, **meta):
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load(path: str, cls=LSTMAutoencoder):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = cls(**ck["meta"]["init"])
    m.load_state_dict(ck["state_dict"])
    return m, ck["meta"]
