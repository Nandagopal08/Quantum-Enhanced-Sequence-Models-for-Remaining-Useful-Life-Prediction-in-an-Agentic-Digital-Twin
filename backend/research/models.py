"""Additional comparison models with the same input (B, T, F) windows as the quantum sequence models.

* :class:`TorchRNN` – a standard ``torch.nn.LSTM`` / ``torch.nn.GRU`` (all gates fully classical, no bottleneck),
  last hidden state → linear head. This is the "normal LSTM" of the ablation study.
* Ridge regression and random forest on the flattened window (window × sensors features) — classical non-sequential
  baselines trained on exactly the same windows.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

TORCH_RNNS = ("lstm", "gru")
FLAT_MODELS = ("ridge", "random_forest")


class TorchRNN(nn.Module):
    def __init__(self, kind: str, n_features: int, hidden: int, layers: int = 1, n_out: int = 1):
        super().__init__()
        cls = {"lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.kind, self.hidden, self.layers = kind, hidden, layers
        self.rnn = cls(n_features, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):                       # (B, T, F) → (B,)
        h, _ = self.rnn(x)
        return self.head(h[:, -1]).squeeze(-1)

    def blocks(self) -> list:             # no circuit / twin blocks (the shared training loop asks for them)
        return []

    def describe(self) -> dict:
        return {"model": self.kind, "arch": self.kind, "quantum": False, "quantum_params": 0,
                "trainable_params": int(sum(p.numel() for p in self.parameters() if p.requires_grad)),
                "hidden": self.hidden, "rnn_layers": self.layers}


def build_torch_rnn(kind: str, n_features: int, hidden: int, layers: int, seed: int) -> TorchRNN:
    torch.manual_seed(seed)
    return TorchRNN(kind, n_features, hidden, layers).double()


def flat(X: np.ndarray) -> np.ndarray:
    return X.reshape(len(X), -1)


def fit_flat_model(kind: str, Xtr, ytr, Xva, yva, seed: int):
    """Returns (fitted model, chosen hyper-parameters, validation RMSE). Hyper-parameters are selected on the
    validation windows only."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge

    best = None
    if kind == "ridge":
        grid = [{"alpha": a} for a in (0.1, 1.0, 10.0, 100.0)]
        make = lambda g: Ridge(alpha=g["alpha"])                                   # noqa: E731
    elif kind == "random_forest":
        grid = [{"min_samples_leaf": m} for m in (1, 5, 20)]
        make = lambda g: RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1,  # noqa: E731
                                               max_features=0.33, **g)
    else:
        raise ValueError(kind)
    for g in grid:
        m = make(g).fit(flat(Xtr), ytr)
        rmse = float(np.sqrt(np.mean((m.predict(flat(Xva)) - yva) ** 2)))
        if best is None or rmse < best[2]:
            best = (m, g, rmse)
    return best
