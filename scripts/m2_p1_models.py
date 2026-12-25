# -*- coding: utf-8 -*-
"""P1-A pilot model adapters.

These adapters reuse the P0 serialization base but expose small hyperparameter
grids. They intentionally do not save model weights: P1-A outputs metrics,
hyperparameter freeze decisions and runtime measurements only.
"""
import os

import numpy as np

from m2_models import SEED, RrBLUP, RKHS, RF, LightGBMModel, DNNGP, MeNet


class P1RrBLUP(RrBLUP):
    name = "rrblup"

    def __init__(self, hp=None):
        self.hp = hp or {}


class P1RKHS(RKHS):
    name = "rkhs"

    def __init__(self, hp=None):
        self.hp = hp or {"alpha": 1.0, "gamma": None}

    def fit(self, X, y):
        from sklearn.kernel_ridge import KernelRidge
        z = self._std_y(y)
        self.Xr = np.asarray(X, dtype=np.float32)
        gamma = self.hp.get("gamma", None)
        if gamma == "auto_p":
            gamma = 1.0 / max(self.Xr.shape[1], 1)
        alpha = float(self.hp.get("alpha", 1.0))
        self.model = KernelRidge(kernel="rbf", alpha=alpha, gamma=gamma)
        self.model.fit(self.Xr, z)
        self.params_ = {"alpha": alpha, "gamma": gamma, "kernel": "rbf"}


class P1RF(RF):
    name = "rf"

    def __init__(self, hp=None):
        self.hp = hp or {"n_estimators": 300, "max_features": "sqrt",
                         "min_samples_leaf": 1, "n_jobs": 4}

    def fit(self, X, y):
        from sklearn.ensemble import RandomForestRegressor
        z = self._std_y(y)
        self.model = RandomForestRegressor(
            n_estimators=int(self.hp.get("n_estimators", 300)),
            max_features=self.hp.get("max_features", "sqrt"),
            min_samples_leaf=int(self.hp.get("min_samples_leaf", 1)),
            n_jobs=int(self.hp.get("n_jobs", 4)),
            random_state=SEED)
        self.model.fit(X, z)
        self.params_ = dict(self.hp)


class P1LightGBM(LightGBMModel):
    name = "lightgbm"

    def __init__(self, hp=None):
        self.hp = hp or {"n_estimators": 400, "learning_rate": 0.05,
                         "num_leaves": 31, "n_jobs": 4}

    def fit(self, X, y):
        import lightgbm as lgb
        z = self._std_y(y)
        self.model = lgb.LGBMRegressor(
            n_estimators=int(self.hp.get("n_estimators", 400)),
            learning_rate=float(self.hp.get("learning_rate", 0.05)),
            num_leaves=int(self.hp.get("num_leaves", 31)),
            n_jobs=int(self.hp.get("n_jobs", 4)),
            random_state=SEED,
            verbose=-1)
        self.model.fit(X, z)
        self.params_ = dict(self.hp)


class P1DNNGP(DNNGP):
    name = "dnngp"

    def __init__(self, hp=None):
        self.hp = hp or {"epochs": 30, "lr": 0.001, "dropout": 0.3}

    def fit(self, X, y):
        import torch
        import torch.nn as nn
        torch.manual_seed(SEED)
        z = self._std_y(y)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dev = dev
        Xs = np.asarray(X, dtype=np.float32)
        n, m = Xs.shape
        pad = (-m) % 8
        Xr = np.pad(Xs, ((0, 0), (0, pad))) if pad else Xs
        Xr = Xr.reshape(n, 1, m + pad)
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 8, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(16, 32, 8, stride=2, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(64), nn.Flatten(),
            nn.Linear(32 * 64, 128), nn.ReLU(),
            nn.Dropout(float(self.hp.get("dropout", 0.3))),
            nn.Linear(128, 1)).to(dev)
        opt = torch.optim.Adam(self.net.parameters(),
                               lr=float(self.hp.get("lr", 0.001)))
        lossf = nn.MSELoss()
        Xt = torch.tensor(Xr)
        yt = torch.tensor(z, dtype=torch.float32)
        self.net.train()
        for _ in range(int(self.hp.get("epochs", 30))):
            opt.zero_grad()
            out = self.net(Xt.to(dev)).squeeze(-1).cpu()
            loss = lossf(out, yt)
            loss.backward()
            opt.step()
        self.params_ = dict(self.hp)
        self.params_["arch"] = "1dcnn-16-32-128"


class P1MLP(MeNet):
    """Two-layer perceptron. **NOT MeNet.**

    Historically registered under the key `menet` and named `P1MeNet`, which is
    why p2f rows carry `model_variant=menet_minimal_single_env`. The official
    MeNet (src/MENET, VE + RepGeno + fusion, two-stage) lives in
    `scripts/m2_p1b_menet_adapter.py`. Naming rules: docs/terminology.md.
    """
    name = "menet"

    def __init__(self, hp=None):
        self.hp = hp or {"epochs": 30, "lr": 0.001, "dropout": 0.3}

    def fit(self, X, y):
        import torch
        import torch.nn as nn
        torch.manual_seed(SEED)
        z = self._std_y(y)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dev = dev
        Xs = np.asarray(X, dtype=np.float32)
        n, m = Xs.shape
        dropout = float(self.hp.get("dropout", 0.3))
        self.embed = nn.Sequential(nn.Linear(m, 256), nn.ReLU(),
                                   nn.Linear(256, 64)).to(dev)
        self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(),
                                  nn.Dropout(dropout),
                                  nn.Linear(64, 1)).to(dev)
        opt = torch.optim.Adam(list(self.embed.parameters())
                               + list(self.head.parameters()),
                               lr=float(self.hp.get("lr", 0.001)))
        lossf = nn.MSELoss()
        Xt = torch.tensor(Xs)
        yt = torch.tensor(z, dtype=torch.float32)
        self.embed.train()
        self.head.train()
        for _ in range(int(self.hp.get("epochs", 30))):
            opt.zero_grad()
            emb = self.embed(Xt.to(dev))
            out = self.head(emb).squeeze(-1).cpu()
            loss = lossf(out, yt)
            loss.backward()
            opt.step()
        self.params_ = dict(self.hp)
        self.params_["mode"] = "P1-A minimal single-env adapter"
        self.params_["official_repo_gate"] = "src/MENET P1-B before P2"


_REGISTRY = {
    "rrblup": P1RrBLUP,
    "rkhs": P1RKHS,
    "rf": P1RF,
    "lightgbm": P1LightGBM,
    "dnngp": P1DNNGP,
    "menet": P1MLP,          # key kept for reproducibility; the model is an MLP
}


def get_model(name, hp=None, dl=False):
    if name in ("dnngp", "menet") and not dl:
        raise NotImplementedError("DL models require dl=True")
    return _REGISTRY[name](hp=hp)


# Backwards-compatible alias: old scripts import P1MeNet. It is the MLP, not MeNet.
P1MeNet = P1MLP
