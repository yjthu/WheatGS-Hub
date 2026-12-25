# -*- coding: utf-8 -*-
"""A standalone PyTorch implementation of the authors' DNNGP.

Reference: `DNNGP-Pack/dnngp.pyx` from AIBreeding/DNNGP v1.0.0 (the newest release
that ships importable source; v3.2 is a PySide6 GUI requiring GLIBC 2.36 and ships
no source). Every architectural choice below is taken from that file, including the
four that are easy to get wrong:

  1. `Conv1D(64, 4, padding='same')` — TF splits the padding of an even kernel
     asymmetrically: left 1, right 2 for stride 1. PyTorch's `padding=` only takes a
     symmetric value, so the pad is applied explicitly.
  2. The order is `conv(+relu) -> Dropout -> BatchNorm`, i.e. BN sits AFTER the
     activation, not before it.
  3. Keras `Flatten` on (batch, time, channel) unrolls time-major, so the tensor is
     permuted before flattening; otherwise every Dense weight lands on the wrong
     feature.
  4. `Dense(3)` is LINEAR — there is no activation between Dense(3) and Dense(1).

Three more that only matter once you train, all fixed below and all measured rather
than assumed (`scripts/probe_keras_train.py` prints the evidence):

  5. Keras BatchNormalization tracks the **biased** (population) variance in
     `moving_variance`, and normalises with the biased variance too. PyTorch's
     `BatchNorm1d` normalises with the biased one but updates `running_var` with the
     **Bessel-corrected** one, so the two drift apart by n/(n-1) per update. Keras's
     `momentum=0.99` is a KEEP factor; PyTorch's `momentum` is the weight of the new
     batch. Both differences are gone in `KerasBatchNorm1d` below.
  6. Keras `l2(lam)` adds `lam * sum(w**2)` to the loss (no 0.5 factor). Adam's
     `weight_decay` would add `0.5*wd*||w||**2` and skip the biases, so the penalty is
     computed explicitly.
  7. The authors' `config_dnngp.py` defaults are dropout1=0.5, dropout2=0.5 (not 0.3),
     and `EarlyStopping` is constructed but never passed to `fit`, so it never runs.

This module is used by both the acceptance harness and the production evaluation
entry, so there is exactly one implementation to audit.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# from dnngp.pyx, in order
L2_KERNEL = (0.01, 0.001, 0.001)
L2_BIAS = (0.1, 0.00001, 0.0001)
DROPOUT = (0.5, 0.5)          # config_dnngp.py defaults for dropout1, dropout2
DENSE_DROPOUT = 0.3
BN_EPS = 1e-3                 # Keras BatchNormalization default
BN_MOMENTUM = 0.99            # KEEP factor, as in Keras (not the new-batch weight)
ADAM_EPS = 1e-7               # Keras Adam default (PyTorch defaults to 1e-8)


def configure_backend(allow_tf32=False):
    """Pin the arithmetic class, because TF32 changes what "the same number" means.

    On an A100, `torch.backends.cudnn.allow_tf32` defaults to True, which runs
    convolutions with a 10-bit mantissa. Against the authors' TF-CPU float32
    reference that showed up as a 2e-2 relative error in every gradient (and a
    single optimiser step differing by 1.8*lr), i.e. the comparison would have been
    measuring the hardware mode rather than the implementation. Off by default; the
    acceptance harness and the training module both call this.
    """
    if torch.cuda.is_available():
        torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def truncated_normal_(t, mean=0.0, std=0.05, cutoff=2.0):
    """Keras TruncatedNormal: normal draws outside +/- 2 sd are redrawn, not clamped."""
    with torch.no_grad():
        tmp = torch.empty_like(t).normal_(mean, std)
        bad = (tmp < mean - cutoff * std) | (tmp > mean + cutoff * std)
        n_bad = int(bad.sum())
        guard = 0
        while n_bad and guard < 1000:
            tmp[bad] = torch.empty(n_bad, dtype=t.dtype, device=t.device).normal_(mean, std)
            bad = (tmp < mean - cutoff * std) | (tmp > mean + cutoff * std)
            n_bad = int(bad.sum())
            guard += 1
        t.copy_(tmp)
    return t


class KerasBatchNorm1d(nn.Module):
    """Keras `BatchNormalization(axis=-1)` for a (N, C, L) tensor.

    Two things differ from `nn.BatchNorm1d` and both were measured, not assumed:

      * the normalisation and the moving variance both use the **biased** variance;
        torch uses the biased one to normalise but the Bessel-corrected one for
        `running_var`, so its running estimate runs ahead by n/(n-1) every update;
      * `momentum` here is the KEEP factor (Keras semantics), not the new-batch weight.

    `scripts/probe_keras_train.py --stage bn` recovers the coefficient from Keras
    itself: for 48 elements, moving_var goes from 1 to 2.909166623993466, and
    (2.909166623993466 - 0.99)/0.01/var_biased = 1.0000000 while the same expression
    with var_unbiased gives 0.9791666.
    """

    def __init__(self, n_features, eps=BN_EPS, momentum=BN_MOMENTUM):
        super().__init__()
        self.n_features = int(n_features)
        self.eps = float(eps)
        self.momentum = float(momentum)      # KEEP factor
        self.weight = nn.Parameter(torch.ones(self.n_features))
        self.bias = nn.Parameter(torch.zeros(self.n_features))
        self.register_buffer("running_mean", torch.zeros(self.n_features))
        self.register_buffer("running_var", torch.ones(self.n_features))

    def forward(self, x):
        if self.training:
            # Moments are accumulated in float64 and cast back. In float32 the
            # activation means are O(1) while the variances are O(1e-4), so a
            # single-pass E[x^2]-E[x]^2 reduction cancels catastrophically: on CUDA
            # that showed up as a 2e-2 relative error in every gradient (CPU happened
            # to use a stable path, which is why it looked fine there). Keras'
            # `tf.nn.moments` is two-pass and does not lose those digits.
            xd = x.double() if x.dtype in (torch.float32, torch.float16) else x
            m = xd.mean(dim=(0, 2))
            v = xd.var(dim=(0, 2), unbiased=False)
            m = m.to(x.dtype)
            v = v.to(x.dtype)
            with torch.no_grad():
                keep = self.momentum
                self.running_mean.mul_(keep).add_(m.detach(), alpha=1.0 - keep)
                self.running_var.mul_(keep).add_(v.detach(), alpha=1.0 - keep)
        else:
            m, v = self.running_mean, self.running_var
        shape = (1, self.n_features, 1)
        return ((x - m.view(shape)) / torch.sqrt(v.view(shape) + self.eps)
                * self.weight.view(shape) + self.bias.view(shape))


class DNNGPNet(nn.Module):
    """Layer-for-layer transcription of `dnngp.pyx:dnngp_model`."""

    def __init__(self, n_features, dropout1=DROPOUT[0], dropout2=DROPOUT[1],
                 dense_dropout=DENSE_DROPOUT, bn_eps=BN_EPS,
                 bn_momentum=BN_MOMENTUM, init=True):
        super().__init__()
        self.n_features = int(n_features)
        self.dropout1 = float(dropout1)
        self.dropout2 = float(dropout2)
        self.dense_dropout = float(dense_dropout)
        self.conv1 = nn.Conv1d(1, 64, 4, bias=True)
        self.bn1 = KerasBatchNorm1d(64, eps=bn_eps, momentum=bn_momentum)
        self.conv2 = nn.Conv1d(64, 64, 4, bias=True)
        self.bn2 = KerasBatchNorm1d(64, eps=bn_eps, momentum=bn_momentum)
        self.conv3 = nn.Conv1d(64, 64, 4, bias=True)
        self.bn3 = KerasBatchNorm1d(64, eps=bn_eps, momentum=bn_momentum)
        # Dense(3) takes the flattened (time, channel) block
        self.fc3 = nn.Linear(64 * self.n_features, 3, bias=True)
        self.fc1 = nn.Linear(3, 1, bias=True)
        if init:
            self.reset_parameters()

    def reset_parameters(self):
        """Match Keras: conv kernels TruncatedNormal(stddev=0.05), biases zero,
        Dense kernels glorot_uniform (Keras default, the authors do not override)."""
        for c in (self.conv1, self.conv2, self.conv3):
            truncated_normal_(c.weight, 0.0, 0.05)
            nn.init.zeros_(c.bias)
        for d in (self.fc3, self.fc1):
            nn.init.xavier_uniform_(d.weight)      # == glorot_uniform
            nn.init.zeros_(d.bias)

    def forward(self, x):
        """x: (batch, features) -> (batch,) prediction."""
        x = x.unsqueeze(1)                          # (n, 1, features)
        x = F.relu(self.conv1(F.pad(x, (1, 2))))
        x = F.dropout(x, self.dropout1, self.training)
        x = self.bn1(x)
        x = F.relu(self.conv2(F.pad(x, (1, 2))))
        x = F.dropout(x, self.dropout2, self.training)
        x = self.bn2(x)
        x = F.relu(self.conv3(F.pad(x, (1, 2))))
        x = self.bn3(x)
        x = x.permute(0, 2, 1).flatten(1)           # time-major, as Keras Flatten
        x = self.fc3(x)                             # linear on purpose
        x = F.dropout(x, self.dense_dropout, self.training)
        return self.fc1(x).squeeze(-1)

    def l2_penalty(self):
        """`sum(lam_k * ||W_k||^2 + lam_b * ||b_k||^2)` exactly as Keras l2()."""
        total = 0.0
        for c, lk, lb in zip((self.conv1, self.conv2, self.conv3), L2_KERNEL, L2_BIAS):
            total = total + lk * (c.weight ** 2).sum() + lb * (c.bias ** 2).sum()
        return total


def build(n_features, hp, seed=123):
    torch.manual_seed(seed)
    return DNNGPNet(n_features,
                    dropout1=hp.get("dropout1", DROPOUT[0]),
                    dropout2=hp.get("dropout2", DROPOUT[1]),
                    dense_dropout=hp.get("dense_dropout", DENSE_DROPOUT))


# --------------------------------------------------------------------- transfer
def load_keras_weights(net, npz_path):
    """Load a Keras weight export (see `export_keras_weights`).

    Conv kernel (k, in, out) -> (out, in, k); Dense (in, out) -> (out, in).
    """
    z = np.load(npz_path)
    w = {k[2:]: z[k] for k in z.files if k.startswith("w_")}
    dt = next(net.parameters()).dtype
    sd = {}
    with torch.no_grad():
        for i, c in enumerate((net.conv1, net.conv2, net.conv3)):
            sd["conv%d.weight" % (i + 1)] = torch.tensor(
                w["conv%d_kernel" % i].transpose(2, 1, 0), dtype=dt)
            sd["conv%d.bias" % (i + 1)] = torch.tensor(w["conv%d_bias" % i], dtype=dt)
            bn = "bn%d" % (i + 1)
            sd[bn + ".weight"] = torch.tensor(w["bn%d_gamma" % i], dtype=dt)
            sd[bn + ".bias"] = torch.tensor(w["bn%d_beta" % i], dtype=dt)
            sd[bn + ".running_mean"] = torch.tensor(w["bn%d_mean" % i], dtype=dt)
            sd[bn + ".running_var"] = torch.tensor(w["bn%d_var" % i], dtype=dt)
        # Keras names the 3-unit layer dense0 and the output layer dense1
        sd["fc3.weight"] = torch.tensor(w["dense0_kernel"].T, dtype=dt)
        sd["fc3.bias"] = torch.tensor(w["dense0_bias"], dtype=dt)
        sd["fc1.weight"] = torch.tensor(w["dense1_kernel"].T, dtype=dt)
        sd["fc1.bias"] = torch.tensor(w["dense1_bias"], dtype=dt)
        net.load_state_dict(sd, strict=True)
    return net


def export_keras_weights(net, path):
    """Inverse of `load_keras_weights`, so a PyTorch fit can be scored by Keras."""
    d = {}
    for i, c in enumerate((net.conv1, net.conv2, net.conv3)):
        d["conv%d_kernel" % i] = c.weight.detach().cpu().numpy().transpose(2, 1, 0)
        d["conv%d_bias" % i] = c.bias.detach().cpu().numpy()
        bn = (net.bn1, net.bn2, net.bn3)[i]
        d["bn%d_gamma" % i] = bn.weight.detach().cpu().numpy()
        d["bn%d_beta" % i] = bn.bias.detach().cpu().numpy()
        d["bn%d_mean" % i] = bn.running_mean.detach().cpu().numpy()
        d["bn%d_var" % i] = bn.running_var.detach().cpu().numpy()
    d["dense0_kernel"] = net.fc3.weight.detach().cpu().numpy().T
    d["dense0_bias"] = net.fc3.bias.detach().cpu().numpy()
    d["dense1_kernel"] = net.fc1.weight.detach().cpu().numpy().T
    d["dense1_bias"] = net.fc1.bias.detach().cpu().numpy()
    np.savez(path, **{"w_" + k: v for k, v in d.items()})
    return path
