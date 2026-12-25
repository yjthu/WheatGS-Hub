# -*- coding: utf-8 -*-
"""Training module for the PyTorch DNNGP: preprocessing, optimiser, LR schedule.

Everything estimated from data is fitted on the rows handed in, which the caller
guarantees are training rows only:

  * column-mean imputation (a dead marker takes 1.0, the library convention),
  * PCA to `n_components`, fitted here and applied to the test block,
  * standardisation of y (fit on train, applied to test).

The three training-time rules below were read off the Keras source and then checked
numerically by `scripts/probe_keras_train.py`; each one was wrong in the first
version of this file:

  * **Optimiser.** Keras's Adam (TF 2.6 / `keras.optimizers.Adam`) is the TF1-style
    update: m and v are updated FIRST, then
    `w -= lr*sqrt(1-beta2**t)/(1-beta1**t) * m/(sqrt(v)+eps)`.
    torch's Adam bias-corrects m and v separately and puts eps under the corrected
    root, which is a different number whenever eps is comparable to sqrt(v) — the
    probe measures a 0.066 absolute gap on a 5-step trajectory. `KerasAdam` below
    implements the Keras form, so there is no "close enough" left in the optimiser.
  * **LR schedule.** `ReduceLROnPlateau` reduces when `wait >= patience` (not `>`),
    and the monitored value is the epoch's **training-mode, sample-weighted** loss —
    Keras averages each batch's loss weighted by that batch's size, computed with
    dropout active and batch-normalisation statistics. Scoring the model in
    inference mode at epoch end, as the first version did, monitors a different
    quantity and also delays every reduction by one epoch.
  * **Default hyper-parameters.** `config_dnngp.py`: lr 0.1, batch 64, 100 epochs,
    patience 25, dropout1 0.5, dropout2 0.5. (`EarlyStopping` is built in
    `dnngp.pyx` but never reaches `fit`, so it never fires; we do not use one.)
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import dnngp_torch as D

# config_dnngp.py defaults, kept in one place
DEFAULTS = dict(lr=0.1, batch_size=64, epoch=100, patience=25,
                dropout1=0.5, dropout2=0.5, dense_dropout=0.3,
                factor=0.1, min_delta=1e-4, min_lr=1e-5)


def set_memory_cap(fraction=0.15):
    """Never take more than `fraction` of the GPU, which is shared with other users.

    0.15 of a 40 GB card is 6 GB; two workers stay under 12 GB and leave the rest of
    the card to whoever else is on it.
    """
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(fraction), 0)
        # TF32 would make the numbers depend on the card; see dnngp_torch.configure_backend
        D.configure_backend(False)


class KerasAdam:
    """`keras.optimizers.Adam` (TF1-style update) in explicit PyTorch.

    Not `torch.optim.Adam`: at the same epsilon the two differ by
    `eps*(1 - 1/sqrt(1-beta2**t))` inside the denominator, which is 1e-7 against a
    typical sqrt(v) of 1e-2 on the first step but dominates for gradients near zero.
    The probe puts the gap at 0.066 absolute over five steps on a 4-parameter toy.

    State is kept in the parameter dtype. Note that the authors' optimiser computes
    in float32 even when the variables are float64 (measured: the m slot reads
    0.03000000715255737 for a gradient of 0.3), so a float64 trajectory can only
    agree to ~1e-7 no matter how exact this side is.
    """

    def __init__(self, params, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-7):
        self.params = [p for p in params if p.requires_grad]
        self.lr = float(lr)
        self.b1, self.b2, self.eps = float(beta1), float(beta2), float(eps)
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.b1, self.b2
        # alpha carries the bias correction, as Keras does; m and v stay uncorrected
        alpha = self.lr * math.sqrt(1.0 - b2 ** self.t) / (1.0 - b1 ** self.t)
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            if g is None:
                continue
            m.mul_(b1).add_(g, alpha=1.0 - b1)          # m_t: post-update
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)   # v_t: post-update
            p.add_(m / (v.sqrt() + self.eps), alpha=-alpha)

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None if set_to_none else torch.zeros_like(p)

    def state_dict(self):
        return dict(lr=self.lr, b1=self.b1, b2=self.b2, eps=self.eps, t=self.t,
                    m=[x.clone() for x in self.m], v=[x.clone() for x in self.v])


class Plateau:
    """Keras `ReduceLROnPlateau(monitor='loss', mode='auto', cooldown=0)`.

    `monitor='loss'` with `mode='auto'` resolves to min mode, and Keras 2.15's test is
    `np.less(current, best - min_delta)`; it reduces when `wait >= patience` and then
    sets `wait = 0`. With a constant loss and patience=2 that is epoch 3, 5, 7 ... —
    `probe_keras_train.py` reports exactly that trace.
    """

    def __init__(self, factor=0.1, patience=10, min_delta=1e-4, min_lr=0.0):
        self.factor, self.patience = float(factor), int(patience)
        self.min_delta, self.min_lr = float(min_delta), float(min_lr)
        self.best, self.wait, self.n_drops = math.inf, 0, 0

    def step(self, loss, lr):
        """Returns the learning rate to use for the NEXT epoch, or None.

        Mirrors Keras exactly, including the case where the rate is already at
        `min_lr`: Keras only resets `wait` when it actually reduces, so a rate pinned
        at the floor keeps `wait` growing instead of dropping forever.
        """
        if loss < self.best - self.min_delta:
            self.best, self.wait = loss, 0
            return None
        self.wait += 1
        if self.wait >= self.patience:
            if lr > self.min_lr:
                self.n_drops += 1
                self.wait = 0
                return max(lr * self.factor, self.min_lr)
        return None


# ------------------------------------------------------------------ preprocessing
def impute_train(Xtr):
    Z = np.where(Xtr < 0, np.nan, Xtr)
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(Z, axis=0)
    mu = np.where(np.isfinite(mu), mu, 1.0)
    return mu.astype(np.float32)


def apply_impute(X, mu):
    Z = np.where(X < 0, np.nan, X)
    idx = np.where(~np.isfinite(Z))
    Z[idx] = np.take(mu, idx[1])
    return Z.astype(np.float32)


def pca_fit(X, n_comp, seed=0):
    """Exact PCA via SVD, identical to the evaluation pipeline (`prep_fold`)."""
    n, m = X.shape
    k = int(min(n_comp, n - 1, m))
    mu = X.mean(axis=0)
    Xc = np.asarray(X - mu, dtype=np.float32)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return dict(mean=mu.astype(np.float32), components=Vt[:k].astype(np.float32), k=k,
                explained=float((S[:k] ** 2).sum() / max((S ** 2).sum(), 1e-12)))


def pca_transform(X, p):
    return ((X - p["mean"]) @ p["components"].T).astype(np.float32)


# --------------------------------------------------------------------- training
def fit(Xtr, ytr, hp, seed=123, device=None, track=False, shuffle=True,
        dtype=torch.float32, net=None):
    """One fit. Returns (net, info). Xtr/ytr must already be the training block.

    `hp` falls back to `DEFAULTS` for every key it does not carry. `shuffle=False`
    and `net=` exist only so the acceptance harness can put both frameworks through
    the same batches from the same starting weights; the production path passes
    neither.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    h = dict(DEFAULTS)
    h.update({k: v for k, v in hp.items() if v is not None})
    if net is None:
        net = D.build(Xtr.shape[1], h, seed=seed)
    net = net.to(device=device, dtype=dtype)
    opt = KerasAdam(net.parameters(), lr=float(h["lr"]), eps=D.ADAM_EPS)
    sched = Plateau(factor=h["factor"], patience=h["patience"],
                    min_delta=h["min_delta"], min_lr=h["min_lr"])
    bs = int(h["batch_size"])
    Xt = torch.tensor(Xtr, dtype=dtype, device=device)
    yt = torch.tensor(np.asarray(ytr, dtype=np.float64), dtype=dtype, device=device)
    n = Xt.shape[0]
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    hist = []
    t0 = time.time()
    for ep in range(int(h["epoch"])):
        net.train()
        order = (torch.randperm(n, generator=gen) if shuffle
                 else torch.arange(n))
        lr_used = opt.lr
        tot, seen = 0.0, 0
        for i in range(0, n, bs):
            idx = order[i:i + bs].to(device)
            if idx.numel() == 0:
                continue
            opt.zero_grad()
            pred = net(Xt[idx])
            loss = F.mse_loss(pred, yt[idx], reduction="mean") + net.l2_penalty()
            loss.backward()
            opt.step()
            # Keras averages each batch's total loss weighted by that batch's size,
            # evaluated with the weights of that step (so the penalty moves too)
            tot += float(loss.detach()) * idx.numel()
            seen += idx.numel()
        epoch_loss = tot / max(seen, 1)
        new_lr = sched.step(epoch_loss, opt.lr)
        if new_lr is not None:
            opt.lr = new_lr
        if track:
            hist.append(dict(epoch=ep, loss=epoch_loss, lr=lr_used,
                             lr_after=opt.lr))
    return net, dict(epochs=int(h["epoch"]), lr_final=float(opt.lr),
                     lr_drops=int(sched.n_drops),
                     train_loss=hist[-1]["loss"] if hist else float("nan"),
                     seconds=round(time.time() - t0, 2), history=hist,
                     device=device, dtype=str(dtype),
                     params=int(sum(p.numel() for p in net.parameters())),
                     hp=h)


def predict(net, X, device=None, batch=4096):
    device = device or next(net.parameters()).device
    dt = next(net.parameters()).dtype
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.tensor(X[i:i + batch], dtype=dt, device=device)
            out.append(net(xb).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def fit_predict(Xtr_raw, ytr, Xte_raw, hp, seed=123, pca=95, device=None,
                track=False, shuffle=True, dtype=torch.float32):
    """Full fold pipeline. `Xtr_raw/Xte_raw` may contain -1 (no call).

    Returns (pred_on_test, info, net, artefacts). `ytr` must be the training
    targets; the test targets are never touched here.
    """
    mu = impute_train(Xtr_raw)
    Xtr = apply_impute(Xtr_raw, mu)
    Xte = apply_impute(Xte_raw, mu)
    p = pca_fit(Xtr, pca)
    Ptr, Pte = pca_transform(Xtr, p), pca_transform(Xte, p)
    ym, ys = float(np.mean(ytr)), float(np.std(ytr) or 1.0)
    net, info = fit(Ptr, (np.asarray(ytr) - ym) / ys, hp, seed=seed, device=device,
                    track=track, shuffle=shuffle, dtype=dtype)
    # the affine back-transform is done in float64: the network output is float32 and
    # the scaling constants are stored as float64, so doing `raw*ys+ym` in float32
    # costs ~3e-8 relative -- which is exactly how much the serving entry disagreed
    # with this function before both sides were put in the same dtype
    pred = predict(net, Pte, device=device).astype(np.float64) * ys + ym
    info.update(pca=dict(n_components=p["k"], explained=p["explained"]),
                y_mean=ym, y_std=ys, n_train=int(len(Xtr)), n_test=int(len(Xte)))
    return pred, info, net, dict(mu=mu, pca=p, ym=ym, ys=ys)
