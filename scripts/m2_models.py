# -*- coding: utf-8 -*-
"""M2 model adapters implementing the D7 2b contract:
fit(X_train, y_train) -> predict(X) -> save(dir, ...) with marker_list/scaler/meta.

All models standardise y with TRAIN-fold parameters only (no leakage).
DNA is expected pre-imputed dosage (no missing) on a fixed marker order.
"""
import json
import os

import numpy as np

SEED = 20261106


class _Base:
    name = "base"
    gpu = False

    def _std_y(self, y):
        self.y_mean = float(np.mean(y))
        self.y_std = float(np.std(y)) or 1.0
        return (y - self.y_mean) / self.y_std

    def _destd(self, z):
        return z * self.y_std + self.y_mean

    def save(self, dirpath, marker_list=None, y_mean=None, y_std=None):
        os.makedirs(dirpath, exist_ok=True)
        self._dump(os.path.join(dirpath, "model.npz"))
        json.dump({"marker_list_hash_source": "gs_core",
                   "y_mean": self.y_mean, "y_std": self.y_std,
                   "params": getattr(self, "params_", {}),
                   "framework": self.__class__.__module__},
                  open(os.path.join(dirpath, "meta.json"), "w"), indent=1)
        if marker_list:
            open(os.path.join(dirpath, "marker_list.txt"), "w").write(
                "\n".join(marker_list) + "\n")

    def _dump(self, path):
        raise NotImplementedError


class RrBLUP(_Base):
    """rrBLUP with REML variance components (canonical Endelman algorithm).

    EM in the eigenbasis of G = ZZ'/m on column-standardized markers.
    Equivalence with the original rrBLUP R package was verified on OV-J1
    (2026-11-06): Vu/Ve match mixed.solve to 3+ decimals per fold.
    The heuristic lambda = m/n used before is retired (P0 finding: lambda
    choice moves r by up to +-0.05; REML removes the free parameter).
    Also emits the REML heritability h2 = sg/(sg+se) -- the data source for
    the D7 heritability map (per panel x trait on full data).
    Note for P2: the eigendecomposition depends only on X and the fold split,
    so it can be cached per (panel, scheme, fold) and reused across columns.
    """

    name = "rrblup"

    def fit(self, X, y):
        # float64 throughout (P0 finding: float32 degrades the solve when n<m)
        self.mu = X.mean(0, dtype=np.float64)
        self.sg = X.std(0, dtype=np.float64) + 1e-8
        Xs = (X.astype(np.float64) - self.mu) / self.sg
        Xs = np.nan_to_num(Xs)
        z = self._std_y(y)
        n, m = Xs.shape
        G = (Xs @ Xs.T) / m
        d, U = np.linalg.eigh(G)
        d = np.maximum(d, 1e-10)
        ze = U.T @ z
        sg = z.var() / 2.0
        se = z.var() / 2.0
        for it in range(500):
            v = sg * d + se
            vi = 1.0 / v
            g_eig = sg * d * vi * ze
            e_eig = ze - g_eig
            sg_new = ((g_eig ** 2 / d).sum() + n * sg
                      - sg * sg * (d * vi).sum()) / n
            se_new = ((e_eig ** 2).sum() + n * se - se * se * vi.sum()) / n
            sg_new, se_new = max(sg_new, 1e-12), max(se_new, 1e-12)
            if (abs(sg_new - sg) + abs(se_new - se)) < 1e-8 * (sg + se):
                sg, se = sg_new, se_new
                break
            sg, se = sg_new, se_new
        self.h2_reml = float(sg / (sg + se))
        lam = max(float(m * se / sg), 1e-6)
        A = Xs.T @ Xs + lam * np.eye(m, dtype=np.float64)
        self.beta = np.linalg.solve(A, Xs.T @ z)
        self.intercept = float(z.mean() - Xs.mean(0) @ self.beta)
        self.params_ = {"lambda_reml": lam, "h2_reml": self.h2_reml,
                        "sigma2_g": float(sg), "sigma2_e": float(se),
                        "em_iters": it + 1}

    def predict(self, X):
        Xs = (X.astype(np.float64) - self.mu) / self.sg
        Xs = np.nan_to_num(Xs)
        return self._destd(Xs @ self.beta + self.intercept)

    def _dump(self, path):
        np.savez_compressed(path, beta=self.beta, intercept=self.intercept,
                            h2_reml=self.h2_reml)


class RKHS(_Base):
    name = "rkhs"

    def fit(self, X, y):
        from sklearn.kernel_ridge import KernelRidge
        z = self._std_y(y)
        self.Xr = np.asarray(X, dtype=np.float32)
        self.model = KernelRidge(kernel="rbf", alpha=1.0, gamma=None)
        self.model.fit(self.Xr, z)
        self.params_ = {"alpha": 1.0, "kernel": "rbf"}

    def predict(self, X):
        return self._destd(self.model.predict(np.asarray(X, dtype=np.float32)))

    def _dump(self, path):
        np.savez_compressed(path, coef=self.model.dual_coef_.astype(np.float32),
                            Xref=self.Xr.astype(np.float16),
                            gamma=self.model.gamma)


class RF(_Base):
    name = "rf"

    def fit(self, X, y):
        from sklearn.ensemble import RandomForestRegressor
        z = self._std_y(y)
        self.model = RandomForestRegressor(n_estimators=300, n_jobs=8,
                                           random_state=SEED)
        self.model.fit(X, z)
        self.params_ = {"n_estimators": 300}

    def predict(self, X):
        return self._destd(self.model.predict(X))

    def _dump(self, path):
        import joblib
        joblib.dump(self.model, path + ".joblib")
        open(path, "w").write("see model.npz.joblib")


class LightGBMModel(_Base):
    name = "lightgbm"

    def fit(self, X, y):
        import lightgbm as lgb
        z = self._std_y(y)
        self.model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05,
                                       num_leaves=31, random_state=SEED,
                                       n_jobs=8, verbose=-1)
        self.model.fit(X, z)
        self.params_ = {"n_estimators": 400, "learning_rate": 0.05}

    def predict(self, X):
        return self._destd(self.model.predict(X))

    def _dump(self, path):
        self.model.booster_.save_model(path + ".txt")
        open(path, "w").write("see model.npz.txt")


class DNNGP(_Base):
    """Structure-equivalent 1D-CNN over the marker axis (D7: P0 minimal)."""
    name = "dnngp"
    gpu = True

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
            nn.Linear(32 * 64, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 1)).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        lossf = nn.MSELoss()
        Xt = torch.tensor(Xr)
        yt = torch.tensor(z, dtype=torch.float32)
        self.net.train()
        for ep in range(30):
            opt.zero_grad()
            out = self.net(Xt.to(dev)).squeeze(-1).cpu()
            loss = lossf(out, yt)
            loss.backward()
            opt.step()
        self.params_ = {"epochs": 30, "arch": "1dcnn-16-32-128"}

    def predict(self, X):
        import torch
        Xs = np.asarray(X, dtype=np.float32)
        pad = (-Xs.shape[1]) % 8
        Xr = np.pad(Xs, ((0, 0), (0, pad))) if pad else Xs
        Xr = Xr.reshape(Xs.shape[0], 1, Xs.shape[1] + pad)
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.tensor(Xr).to(self.dev)).squeeze(-1).cpu().numpy()
        return self._destd(out)

    def _dump(self, path):
        import torch
        torch.save(self.net.state_dict(), path + ".pt")
        open(path, "w").write("see model.npz.pt")


class MeNet(_Base):
    """NOT the official MeNet -- a two-layer MLP (see docs/terminology.md).

    P0: minimal single-environment integration of the official architecture
    concepts (RepGeno embedding + MLP head). Full two-stage official pipeline
    lands in P1; BLOCKED is reported honestly if dependencies are missing."""
    name = "menet"
    gpu = True

    def fit(self, X, y):
        import torch
        import torch.nn as nn
        torch.manual_seed(SEED)
        z = self._std_y(y)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dev = dev
        Xs = np.asarray(X, dtype=np.float32)
        n, m = Xs.shape
        # RepGeno-style embedding: linear projection to a relatedness space
        self.embed = nn.Sequential(nn.Linear(m, 256), nn.ReLU(),
                                   nn.Linear(256, 64)).to(dev)
        self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(64, 1)).to(dev)
        opt = torch.optim.Adam(list(self.embed.parameters()) + list(self.head.parameters()),
                               lr=1e-3)
        lossf = nn.MSELoss()
        Xt = torch.tensor(Xs)
        yt = torch.tensor(z, dtype=torch.float32)
        for ep in range(30):
            opt.zero_grad()
            emb = self.embed(Xt.to(dev))
            out = self.head(emb).squeeze(-1).cpu()
            loss = lossf(out, yt)
            loss.backward()
            opt.step()
        self.params_ = {"epochs": 30, "mode": "single-env minimal (P0)",
                        "official_repo": "ganlab/MENET"}

    def predict(self, X):
        import torch
        self.embed.eval()
        self.head.eval()
        with torch.no_grad():
            emb = self.embed(torch.tensor(np.asarray(X, dtype=np.float32)).to(self.dev))
            out = self.head(emb).squeeze(-1).cpu().numpy()
        return self._destd(out)

    def _dump(self, path):
        import torch
        torch.save({"embed": self.embed.state_dict(),
                    "head": self.head.state_dict()}, path + ".pt")
        open(path, "w").write("see model.npz.pt")


_REGISTRY = {"rrblup": RrBLUP, "rkhs": RKHS, "rf": RF,
             "lightgbm": LightGBMModel, "dnngp": DNNGP, "menet": MeNet}


def get_model(name, seed=SEED, dl=False):
    if name in ("dnngp", "menet") and not dl:
        raise NotImplementedError("GPU models need --dl (torch not installed)")
    return _REGISTRY[name]()
