"""Vibration fault diagnosis: 1D CNN classifier vs. autoencoder features + classifier."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from windpm.anomaly.lstm_ae import device


class CNN1D(nn.Module):
    def __init__(self, in_ch: int, n_classes: int, width: int = 32):
        super().__init__()
        def block(i, o, k, s=1):
            return nn.Sequential(nn.Conv1d(i, o, k, s, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))
        self.features = nn.Sequential(
            block(in_ch, width, 64, 4),       # wide first kernel acts like a learned filter bank
            block(width, width * 2, 9),
            block(width * 2, width * 4, 9),
            block(width * 4, width * 4, 9),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(width * 4, n_classes))

    def forward(self, x):  # (B, C, T)
        return self.head(self.features(x))


class ConvAutoencoder(nn.Module):
    """1D conv autoencoder; the bottleneck is used as an unsupervised feature vector."""

    def __init__(self, in_ch: int, width: int = 32, latent: int = 32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(in_ch, width, 9, 4, padding=4), nn.ReLU(),
            nn.Conv1d(width, width, 9, 4, padding=4), nn.ReLU(),
            nn.Conv1d(width, width, 9, 4, padding=4), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.to_latent = nn.Linear(width, latent)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(width, width, 8, 4, padding=2), nn.ReLU(),
            nn.ConvTranspose1d(width, width, 8, 4, padding=2), nn.ReLU(),
            nn.ConvTranspose1d(width, in_ch, 8, 4, padding=2))

    def encode(self, x):
        return self.to_latent(self.pool(self.enc(x)).squeeze(-1))

    def forward(self, x):
        y = self.dec(self.enc(x))
        return y[..., : x.shape[-1]]


def normalize_windows(X_train: np.ndarray, *others: np.ndarray):
    """Per-channel z-score using training statistics."""
    for x in (X_train, *others):
        if not np.isfinite(x).all():
            raise ValueError("windows contain NaN/inf; build_dataset drops corrupt windows, rebuild the dataset")
    mu = X_train.mean(axis=(0, 2), keepdims=True, dtype=np.float64)
    sd = X_train.std(axis=(0, 2), keepdims=True, dtype=np.float64) + 1e-8
    return [((x - mu) / sd).astype(np.float32) for x in (X_train, *others)]


def _loader(X, y=None, bs=128, shuffle=False):
    t = [torch.from_numpy(X)] + ([torch.from_numpy(y).long()] if y is not None else [])
    return DataLoader(TensorDataset(*t), batch_size=bs, shuffle=shuffle)


def train_classifier(model, X_tr, y_tr, X_val=None, y_val=None, epochs=30, lr=1e-3, bs=128, verbose=True):
    dev = device(); model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    counts = np.bincount(y_tr, minlength=int(y_tr.max()) + 1)
    w = torch.tensor(len(y_tr) / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        for xb, yb in _loader(X_tr, y_tr, bs, True):
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step()
        sched.step()
        if X_val is not None:
            acc = (predict(model, X_val) == y_val).mean()
            if acc > best:
                best, best_state = acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if verbose:
                print(f"epoch {ep+1:3d}  loss {loss.item():.4f}  val_acc {acc:.3f}")
    if best_state:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_proba(model, X, bs=256):
    dev = device(); model.eval().to(dev)
    return np.concatenate([torch.softmax(model(xb.to(dev)), -1).cpu().numpy() for (xb,) in _loader(X, bs=bs)])


def predict(model, X, bs=256):
    return predict_proba(model, X, bs).argmax(1)


def train_conv_ae(model, X_tr, epochs=20, lr=1e-3, bs=128, verbose=True):
    dev = device(); model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        model.train(); tot = 0.0
        for (xb,) in _loader(X_tr, bs=bs, shuffle=True):
            xb = xb.to(dev); opt.zero_grad()
            loss = ((model(xb) - xb) ** 2).mean(); loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        if verbose:
            print(f"AE epoch {ep+1:3d}  recon {tot/len(X_tr):.4f}")
    return model


@torch.no_grad()
def encode(model, X, bs=256):
    dev = device(); model.eval().to(dev)
    return np.concatenate([model.encode(xb.to(dev)).cpu().numpy() for (xb,) in _loader(X, bs=bs)])


def classification_report_dict(y_true, y_pred, classes):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_F1": float(f1_score(y_true, y_pred, average="macro", labels=range(len(classes)), zero_division=0)),
        "recall_per_class": dict(zip(classes, recall_score(y_true, y_pred, average=None, labels=range(len(classes)), zero_division=0).round(3).tolist())),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(classes))).tolist(),
    }
