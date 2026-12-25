# -*- coding: utf-8 -*-
"""M2 P2 scalable solvers: RR-BLUP and RKHS.

Why this module exists
----------------------
The P0/P1-A RR-BLUP used a *primal* (marker-effect) solve:

    beta = (Xs'Xs + lam * I_p)^{-1} Xs'z

which is fine when p is a few thousand, but WheatGS has panels with
p = 269,247 (SC224), 42,469 (EU_TG344), 21,987 (GABI_35K).  A p x p
factorisation there is not "slow", it is impossible (269k^2 float64 ~ 580 GB).

This module estimates RR-BLUP in *dual* form (n x n) and still recovers the
marker effects for publication:

    alpha = (G + lam_d * I_n)^{-1} z ,   G = Xs Xs' / p ,  lam_d = se/sg
    beta  = Xs' alpha / p

so that the deployed artefact stays the portable marker-effect model
(prediction = Xs_new @ beta + intercept), while the estimator never builds a
p x p matrix.

Solver ladder (D7 section 11, P2 gate)
--------------------------------------
RR-BLUP
  n <= exact_n        exact eigendecomposition of G (cached per tr_idx hash)
  n >  exact_n        REML h2 from a deterministic training subsample, then
                      conjugate gradient on (G + lam I) with implicit G

RKHS
  n <= exact_n        exact KernelRidge (RBF)
  n >  exact_n        Nystroem RBF feature map + Ridge

All marker operations are chunked over the marker axis so that wide panels
never materialise a full n x p float64 matrix.
"""
import numpy as np

BLOCK = 4096          # marker-axis chunk size
EXACT_N = 3000        # exact path threshold, above this use CG / Nystroem
REML_SUB_N = 2000     # subsample size for REML when n > EXACT_N


def _chunks(total, size):
    for a in range(0, int(total), int(size)):
        yield a, min(a + int(size), int(total))


def marker_stats(X, block=BLOCK):
    """Per-marker mean / sd, computed chunkwise (never a full float64 copy)."""
    p = X.shape[1]
    mu = np.empty(p, dtype=np.float64)
    sd = np.empty(p, dtype=np.float64)
    for a, b in _chunks(p, block):
        Xb = np.asarray(X[:, a:b], dtype=np.float64)
        mu[a:b] = Xb.mean(0)
        sd[a:b] = Xb.std(0) + 1e-8
    return mu, sd


def standardize(X, mu, sd, block=BLOCK, dtype=np.float32):
    """Chunked column standardisation into a compact n x p matrix."""
    p = X.shape[1]
    out = np.empty((X.shape[0], p), dtype=dtype)
    for a, b in _chunks(p, block):
        Z = (np.asarray(X[:, a:b], dtype=np.float64) - mu[a:b]) / sd[a:b]
        out[:, a:b] = Z.astype(dtype, copy=False)
    return out


def gram(Xs, block=BLOCK):
    """G = Xs Xs' / p, accumulated over marker chunks (n x n only)."""
    p = Xs.shape[1]
    G = np.zeros((Xs.shape[0], Xs.shape[0]), dtype=np.float64)
    for a, b in _chunks(p, block):
        Z = np.asarray(Xs[:, a:b], dtype=np.float64)
        G += Z @ Z.T
    G /= float(p)
    return G


def marker_effects(Xs, alpha, block=BLOCK):
    """beta = Xs' alpha / p, chunked over markers."""
    p = Xs.shape[1]
    beta = np.empty(p, dtype=np.float64)
    a32 = np.asarray(alpha, dtype=np.float32)
    for a, b in _chunks(p, block):
        beta[a:b] = np.asarray(Xs[:, a:b], dtype=np.float32).T @ a32
    beta /= float(p)
    return beta


def reml_em(d, ze, n, iters=500, tol=1e-8):
    """REML-EM variance components in the eigenbasis of G (Endelman scheme).

    Identical update rules to the one validated against rrBLUP::mixed.solve in
    P0 (Vu/Ve match to 3+ decimals), kept here so P2 does not depend on the
    legacy primal implementation.
    """
    var = float(np.var(ze))
    sg = max(var / 2.0, 1e-12)
    se = max(var / 2.0, 1e-12)
    for it in range(int(iters)):
        v = sg * d + se
        vi = 1.0 / v
        g_eig = sg * d * vi * ze
        e_eig = ze - g_eig
        sg_new = ((g_eig ** 2 / d).sum() + n * sg - sg * sg * (d * vi).sum()) / n
        se_new = ((e_eig ** 2).sum() + n * se - se * se * vi.sum()) / n
        sg_new, se_new = max(sg_new, 1e-12), max(se_new, 1e-12)
        if (abs(sg_new - sg) + abs(se_new - se)) < tol * (sg + se):
            sg, se = sg_new, se_new
            break
        sg, se = sg_new, se_new
    return float(sg), float(se), it + 1


def deterministic_subsample(n, target, seed=20261106):
    """Reproducible subsample indices (sorted, evenly spaced with jitter)."""
    if n <= target:
        return np.arange(n)
    rng = np.random.RandomState(seed)
    idx = rng.choice(n, size=int(target), replace=False)
    return np.sort(idx)


def estimate_h2(X, y, exact_n=EXACT_N, sub_n=REML_SUB_N, seed=20261106):
    """REML heritability from (a subsample of) the training rows."""
    n = X.shape[0]
    idx = deterministic_subsample(n, sub_n, seed=seed) if n > exact_n else np.arange(n)
    mu, sd = marker_stats(X[idx])
    Xs = standardize(X[idx], mu, sd)
    G = gram(Xs)
    d, U = np.linalg.eigh(G)
    d = np.maximum(d, 1e-10)
    z = np.asarray(y[idx], dtype=np.float64)
    z = (z - z.mean()) / (z.std() or 1.0)
    ze = U.T @ z
    sg, se, iters = reml_em(d, ze, len(idx))
    return {"h2": float(sg / (sg + se)), "sigma2_g": sg, "sigma2_e": se,
            "n_reml": int(len(idx)), "em_iters": int(iters),
            "n_eig": int(len(d))}


def cg_dual(Xs, z, lam, max_iter=300, tol=1e-4):
    """Conjugate gradient on (G + lam I) alpha = z with implicit G."""
    n = Xs.shape[0]
    p = Xs.shape[1]
    z = np.asarray(z, dtype=np.float64)

    def mv(v):
        t = Xs.T @ np.asarray(v, dtype=np.float32)
        return (Xs @ t).astype(np.float64) / float(p) + lam * v

    alpha = np.zeros(n, dtype=np.float64)
    r = z - mv(alpha)
    d = r.copy()
    rs = float(r @ r)
    rs0 = rs if rs > 0 else 1.0
    for it in range(int(max_iter)):
        Ad = mv(d)
        denom = float(d @ Ad)
        if denom <= 0 or not np.isfinite(denom):
            break
        step = rs / denom
        alpha += step * d
        r -= step * Ad
        rs_new = float(r @ r)
        if rs_new / rs0 < tol * tol:
            break
        d = r + (rs_new / rs) * d
        rs = rs_new
    return alpha, it + 1, float(np.sqrt(rs / rs0))


class RRBLUPFast:
    """RR-BLUP with dual-form estimation, marker-effect deployment artefact.

    Display name: RR-BLUP (ridge-regression BLUP). Internal key stays
    ``rrblup``. Mathematically identical to the primal solve; the difference is
    numerical strategy, not the estimator.
    """

    name = "rrblup"

    def __init__(self, hp=None, exact_n=EXACT_N):
        self.hp = hp or {}
        self.exact_n = int(exact_n)

    def fit(self, X, y):
        n, p = X.shape
        y = np.asarray(y, dtype=np.float64)
        self.y_mean = float(y.mean())
        self.y_std = float(y.std()) or 1.0
        z = (y - self.y_mean) / self.y_std
        self.mu, self.sd = marker_stats(X)
        Xs = standardize(X, self.mu, self.sd)
        self.n_markers = int(p)

        if n <= self.exact_n:
            G = gram(Xs)
            d, U = np.linalg.eigh(G)
            d = np.maximum(d, 1e-10)
            ze = U.T @ z
            sg, se, iters = reml_em(d, ze, n)
            lam_d = max(se / sg, 1e-8)
            alpha = U @ (ze / (d + lam_d))
            path, cg_iter, cg_res = "exact_dual", 0, 0.0
        else:
            est = estimate_h2(X, y, exact_n=self.exact_n)
            sg, se = est["sigma2_g"], est["sigma2_e"]
            iters = est["em_iters"]
            lam_d = max(se / sg, 1e-8)
            alpha, cg_iter, cg_res = cg_dual(Xs, z, lam_d)
            path = "cg_dual"

        self.beta = marker_effects(Xs, alpha)
        self.intercept = float(z.mean() - Xs.mean(0) @ self.beta)
        self.alpha = alpha
        self.h2_reml = float(sg / (sg + se))
        self.params_ = {"lambda_dual": lam_d, "lambda_primal": float(p * lam_d),
                        "h2_reml": self.h2_reml,
                        "sigma2_g": float(sg), "sigma2_e": float(se),
                        "em_iters": int(iters), "solver_path": path,
                        "cg_iters": int(cg_iter), "cg_rel_res": float(cg_res),
                        "n_train": int(n), "n_markers": int(p)}

    def predict(self, X):
        Xc = np.asarray(X, dtype=np.float64)
        out = np.zeros(Xc.shape[0], dtype=np.float64)
        for a, b in _chunks(Xc.shape[1], BLOCK):
            Z = (Xc[:, a:b] - self.mu[a:b]) / self.sd[a:b]
            out += Z @ self.beta[a:b]
        out += self.intercept
        return out * self.y_std + self.y_mean

    def _dump(self, path):
        np.savez_compressed(path, beta=self.beta, intercept=self.intercept,
                            h2_reml=self.h2_reml)


class RKHSFast:
    """RKHS regression: exact KernelRidge below the threshold, Nystroem above."""

    name = "rkhs"

    def __init__(self, hp=None, exact_n=EXACT_N, n_components=1024):
        self.hp = hp or {"alpha": 0.1, "gamma": "auto_p"}
        self.exact_n = int(exact_n)
        self.n_components = int(n_components)

    def fit(self, X, y):
        from sklearn.kernel_ridge import KernelRidge
        from sklearn.kernel_approximation import Nystroem
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline

        y = np.asarray(y, dtype=np.float64)
        self.y_mean = float(y.mean())
        self.y_std = float(y.std()) or 1.0
        z = (y - self.y_mean) / self.y_std
        Xf = np.asarray(X, dtype=np.float32)
        n, p = Xf.shape
        gamma = self.hp.get("gamma", "auto_p")
        if gamma in (None, "auto_p"):
            gamma = 1.0 / max(p, 1)
        elif isinstance(gamma, str) and gamma.startswith("mult_p:"):
            # explicit bandwidth scaling: gamma = c / n_markers. Needed because
            # the frozen "auto_p" pins gamma to 1/p, which varies 9x between a
            # 9,969-marker and an 88,323-marker panel.
            gamma = float(gamma.split(":", 1)[1]) / max(p, 1)
        alpha = float(self.hp.get("alpha", 0.1))
        if n <= self.exact_n:
            model = KernelRidge(kernel="rbf", alpha=alpha, gamma=gamma)
            path = "exact_kernel_ridge"
        else:
            comp = min(self.n_components, n - 1)
            model = make_pipeline(
                Nystroem(kernel="rbf", gamma=gamma, n_components=comp,
                         random_state=20261106),
                Ridge(alpha=alpha))
            path = "nystroem_ridge"
        model.fit(Xf, z)
        self.model = model
        self.params_ = {"alpha": alpha, "gamma": gamma, "kernel": "rbf",
                        "solver_path": path, "n_components": (
                            self.n_components if n > self.exact_n else 0),
                        "n_train": int(n)}

    def predict(self, X):
        return self._destd(self.model.predict(np.asarray(X, dtype=np.float32)))

    def _destd(self, z):
        return z * self.y_std + self.y_mean
