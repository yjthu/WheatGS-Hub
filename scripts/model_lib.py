# -*- coding: utf-8 -*-
"""Portable artifacts for the pre-built model library.

One artifact = one (panel, trait, model). Every artifact is written in a format
that `load_artifact` can read back **without the training code**:

    rrblup    npz  (mu, sd, beta, intercept, y_mean, y_std)      -> numpy maths
    rkhs      npz + joblib (sklearn KernelRidge/Nystroem pipeline)  -> needs sklearn
    rf        joblib (sklearn RandomForestRegressor)              -> needs sklearn
    lightgbm  txt  (official LightGBM text model)                 -> needs lightgbm only
    MLP       npz  (four weight matrices)                          -> numpy maths
    dnngp     pt + spec.json (state_dict + layer spec)             -> needs torch
    dnngp v2  pt + preprocess.npz + model_card.json (authors' net) -> needs torch
              the PCA basis and the impute vector ship with the weights, because
              both are fitted inside the training rows

`meta.json` next to each artifact records format / dtype / library versions /
marker hash, so a loader can refuse rather than guess. No pickle in release.

    from model_lib import export_artifact, load_artifact
    meta = export_artifact(mdl, "rrblup", "release/panel/trait/rrblup")
    pred = load_artifact(meta, "release/panel/trait/rrblup").predict(X)
"""
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------- io
def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def _lib_versions():
    v = {"python": sys.version.split()[0], "numpy": np.__version__}
    for mod in ("sklearn", "lightgbm", "torch"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            v[mod] = None
    return v


# ---------------------------------------------------------------- predictors
class _StdPred:
    """Base: model predicts standardised y; undo with y_mean/y_std."""

    def __init__(self, y_mean, y_std):
        self.y_mean = float(y_mean)
        self.y_std = float(y_std) or 1.0

    def predict_raw(self, X):
        raise NotImplementedError

    def predict(self, X):
        return np.asarray(self.predict_raw(X), dtype=np.float64) * self.y_std + self.y_mean


class LinearPred(_StdPred):
    """rrBLUP: (X - mu)/sd @ beta + intercept, then unstandardise."""

    def __init__(self, d):
        super().__init__(d["y_mean"], d["y_std"])
        self.mu = d["mu"].astype(np.float64)
        self.sd = d["sd"].astype(np.float64)
        self.beta = d["beta"].astype(np.float64)
        self.intercept = float(d["intercept"])

    def predict_raw(self, X):
        Xc = np.asarray(X, dtype=np.float64)
        out = np.zeros(Xc.shape[0], dtype=np.float64)
        block = 8192
        for a in range(0, Xc.shape[1], block):
            b = min(a + block, Xc.shape[1])
            out += ((Xc[:, a:b] - self.mu[a:b]) / self.sd[a:b]) @ self.beta[a:b]
        return out + self.intercept


class MLPPred(_StdPred):
    """Two-layer MLP (p2f's `menet`), forward pass in numpy -- no torch needed.

    Weights may be stored as float16 (half the bytes); they are widened to
    float32 on load so the arithmetic never runs in half precision.
    """

    def __init__(self, d):
        super().__init__(d["y_mean"], d["y_std"])
        f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)   # noqa: E731
        self.W1, self.b1 = f32(d["W1"]), f32(d["b1"])
        self.W2, self.b2 = f32(d["W2"]), f32(d["b2"])
        self.W3, self.b3 = f32(d["W3"]), f32(d["b3"])
        self.W4, self.b4 = f32(d["W4"]), f32(d["b4"])

    def predict_raw(self, X):
        h = np.asarray(X, dtype=np.float32) @ self.W1.T + self.b1
        h = np.maximum(h, 0)
        h = h @ self.W2.T + self.b2          # embed output (64)
        h = h @ self.W3.T + self.b3
        h = np.maximum(h, 0)
        return (h @ self.W4.T + self.b4).ravel()


class JoblibPred(_StdPred):
    def __init__(self, model, y_mean, y_std):
        super().__init__(y_mean, y_std)
        self.model = model

    def predict_raw(self, X):
        return self.model.predict(np.asarray(X, dtype=np.float32))


class LGBPred(_StdPred):
    def __init__(self, booster, y_mean, y_std):
        super().__init__(y_mean, y_std)
        self.booster = booster

    def predict_raw(self, X):
        import lightgbm as lgb
        return self.booster.predict(np.asarray(X, dtype=np.float32),
                                    num_threads=4) if hasattr(self.booster, "predict") \
            else lgb.Booster.predict(self.booster, np.asarray(X, dtype=np.float32))


class TorchPred(_StdPred):
    """Rebuild a torch Sequential from a recorded layer spec, then load weights."""

    def __init__(self, spec, state_path, y_mean, y_std):
        import torch
        super().__init__(y_mean, y_std)
        self.spec = spec
        self.net = _build_torch_net(spec)
        sd = torch.load(state_path, map_location="cpu", weights_only=True)
        # weights may be stored as float16 (half the bytes); widen on load so the
        # network itself always runs in float32
        sd = {k: (v.float() if torch.is_tensor(v) else v) for k, v in sd.items()}
        self.net.load_state_dict(sd)
        self.net.eval()

    def predict_raw(self, X):
        import torch
        m = self.spec["n_markers"]
        pad = (-m) % self.spec.get("pad_to", 1) if self.spec.get("pad_to") else 0
        X = np.asarray(X, dtype=np.float32)
        if pad:
            X = np.pad(X, ((0, 0), (0, pad)))
        Xt = torch.tensor(X.reshape(X.shape[0], 1, X.shape[1]), dtype=torch.float32)
        with torch.no_grad():
            return self.net(Xt).reshape(-1).numpy()


class DNNGPPred(_StdPred):
    """The authors' DNNGP: impute, project on the saved PCA, run the conv net.

    The PCA basis and the imputation vector are payload, not configuration: they
    were fitted on the training rows, so a weights-only artifact would answer a
    different question than the one it was evaluated on.
    """

    def __init__(self, card, pre, weights_path):
        import torch
        import dnngp_torch as D
        super().__init__(float(pre["y_mean"]), float(pre["y_std"]))
        self.mu = np.asarray(pre["impute_mu"], dtype=np.float32)
        self.pmean = np.asarray(pre["pca_mean"], dtype=np.float32)
        self.pcomp = np.asarray(pre["pca_components"], dtype=np.float32)
        hp = card.get("hp", {}) or {}
        self.net = D.DNNGPNet(int(self.pcomp.shape[0]),
                              dropout1=float(hp.get("dropout1", D.DROPOUT[0])),
                              dropout2=float(hp.get("dropout2", D.DROPOUT[1])),
                              dense_dropout=float(hp.get("dense_dropout",
                                                         D.DENSE_DROPOUT)))
        self.net.load_state_dict(torch.load(weights_path, map_location="cpu",
                                            weights_only=True))
        D.configure_backend(False)
        self.net.eval()

    def predict_raw(self, X):
        import torch
        Z = np.array(X, dtype=np.float32, copy=True)
        if Z.ndim != 2 or Z.shape[1] != self.mu.size:
            raise ValueError("artifact expects %d markers, input has %s"
                             % (self.mu.size, getattr(X, "shape", "?")))
        bad = ~np.isfinite(Z)
        if bad.any():
            Z[bad] = np.take(self.mu, np.where(bad)[1])
        P = ((Z - self.pmean) @ self.pcomp.T).astype(np.float32)
        with torch.no_grad():
            return self.net(torch.tensor(P)).numpy().reshape(-1)


def _build_torch_net(spec):
    import torch.nn as nn
    layers = []
    for l in spec["layers"]:
        k = l["type"]
        if k == "conv1d":
            layers.append(nn.Conv1d(l["in"], l["out"], l["kernel"],
                                    stride=l.get("stride", 1), padding=l.get("padding", 0)))
        elif k == "relu":
            layers.append(nn.ReLU())
        elif k == "pool64":
            layers.append(nn.AdaptiveAvgPool1d(64))
        elif k == "flatten":
            layers.append(nn.Flatten())
        elif k == "linear":
            layers.append(nn.Linear(l["in"], l["out"]))
        elif k == "dropout":
            layers.append(nn.Dropout(l.get("p", 0.0)))
        else:
            raise ValueError("unknown layer spec %r" % k)
    return nn.Sequential(*layers)


# ------------------------------------------------------------------- export
def export_artifact(model, name, out_dir, dtype="float32", marker_sha256=None,
                    extra=None):
    os.makedirs(out_dir, exist_ok=True)
    meta = dict(model=name, dir=out_dir, format=None, files=[], dtype=dtype,
                lib_versions=_lib_versions(), marker_sha256=marker_sha256)
    meta.update(extra or {})

    if name == "rrblup":
        path = os.path.join(out_dir, "artifact.npz")
        np.savez_compressed(
            path,
            mu=np.asarray(model.mu, dtype=np.float64),
            sd=np.asarray(model.sd, dtype=np.float64),
            beta=np.asarray(model.beta, dtype=np.float64),
            intercept=np.float64(model.intercept),
            y_mean=np.float64(model.y_mean),
            y_std=np.float64(model.y_std))
        meta["format"] = "npz:blup"

    elif name == "rkhs":
        import joblib
        path = os.path.join(out_dir, "model.joblib")
        joblib.dump(model.model, path, compress=3)
        p2 = os.path.join(out_dir, "y.npz")
        np.savez_compressed(p2, y_mean=model.y_mean, y_std=model.y_std)
        meta["format"] = "joblib+kernel"
        meta["files"] = [os.path.basename(p2)]

    elif name == "rf":
        import joblib
        path = os.path.join(out_dir, "model.joblib")
        joblib.dump(model.model, path, compress=3)
        p2 = os.path.join(out_dir, "y.npz")
        np.savez_compressed(p2, y_mean=model.y_mean, y_std=model.y_std)
        meta["format"] = "joblib+forest"
        meta["files"] = [os.path.basename(p2)]

    elif name == "lightgbm":
        path = os.path.join(out_dir, "model.txt")
        model.model.booster_.save_model(path)
        p2 = os.path.join(out_dir, "y.npz")
        np.savez_compressed(p2, y_mean=model.y_mean, y_std=model.y_std)
        meta["format"] = "lgbm_txt"
        meta["files"] = [os.path.basename(p2)]

    elif name == "menet":
        # p2f calls the two-layer MLP "menet"; the artifact is numpy-only
        emb, head = model.embed, model.head
        path = os.path.join(out_dir, "artifact.npz")
        np.savez_compressed(
            path,
            W1=emb[0].weight.detach().cpu().numpy().astype(np.float32),
            b1=emb[0].bias.detach().cpu().numpy().astype(np.float32),
            W2=emb[2].weight.detach().cpu().numpy().astype(np.float32),
            b2=emb[2].bias.detach().cpu().numpy().astype(np.float32),
            W3=head[0].weight.detach().cpu().numpy().astype(np.float32),
            b3=head[0].bias.detach().cpu().numpy().astype(np.float32),
            W4=head[3].weight.detach().cpu().numpy().astype(np.float32),
            b4=head[3].bias.detach().cpu().numpy().astype(np.float32),
            y_mean=np.float64(model.y_mean), y_std=np.float64(model.y_std))
        meta["format"] = "npz:mlp"

    elif name == "dnngp":
        raise ValueError("DNNGP is exported by export_dnngp_reference(), not export_artifact()")

    # meta.json records hashes of the PAYLOAD files only. It cannot hash itself,
    # and re-exporting into a non-empty directory would otherwise pick up the
    # previous meta.json and store a hash that is invalid the moment the new
    # meta.json is written (found by verify_model_library on the 2026-11-13
    # rebuild: 310 artifacts reported bad_files=meta.json).
    files = sorted(f for f in os.listdir(out_dir) if f != "meta.json")
    meta["bytes"] = sum(os.path.getsize(os.path.join(out_dir, f)) for f in files)
    meta["files"] = files
    meta["sha256"] = {f: sha256_of(os.path.join(out_dir, f)) for f in files}
    _write_json(os.path.join(out_dir, "meta.json"), meta)
    return meta


# --------------------------------------------------------------------- load
def export_dnngp_reference(out_dir, net, fill, pca, y_mean, y_std, markers,
                           extra=None):
    """Export the authors' DNNGP (PyTorch port) as a self-contained artifact.

    Files: weights.pt, preprocess.npz (impute_mu, pca_mean, pca_components,
    y_mean, y_std, pca_k), markers.txt, model_card.json and meta.json.
    `meta["dir"]` and `extra["path"]` are relative to the library root.
    """
    import torch
    os.makedirs(out_dir, exist_ok=True)
    extra = dict(extra or {})
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()},
               os.path.join(out_dir, "weights.pt"))
    np.savez_compressed(os.path.join(out_dir, "preprocess.npz"),
                        impute_mu=np.asarray(fill, dtype=np.float32),
                        pca_mean=np.asarray(pca["mean"], dtype=np.float32),
                        pca_components=np.asarray(pca["components"], dtype=np.float32),
                        y_mean=np.float64(y_mean), y_std=np.float64(y_std),
                        pca_k=np.int64(pca["k"]))
    with open(os.path.join(out_dir, "markers.txt"), "w", encoding="utf-8",
              newline="\n") as fh:
        fh.write("\n".join(markers) + "\n")
    h = hashlib.sha256()
    for x in markers:
        h.update(str(x).encode("utf-8"))
        h.update(b"\n")
    card = dict(n_markers=len(markers), markers_sha256=h.hexdigest(),
                pca_k=int(pca["k"]), pca_explained=float(pca["explained"]),
                y_space="standardised with (y_mean, y_std) from the training rows")
    card.update(extra)
    with open(os.path.join(out_dir, "model_card.json"), "w", encoding="utf-8") as fh:
        json.dump(card, fh, ensure_ascii=False, indent=1)
    payload = sorted(f for f in os.listdir(out_dir) if f != "meta.json")
    meta = dict(extra)
    meta.update(model="dnngp", format="torch_dnngp_v1", files=payload,
                dtype="float32", lib_versions=_lib_versions(),
                bytes=int(sum(os.path.getsize(os.path.join(out_dir, f))
                              for f in payload)),
                sha256={f: sha256_of(os.path.join(out_dir, f)) for f in payload},
                dir=os.path.relpath(out_dir, os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.abspath(out_dir))))))
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    return meta


def load_artifact(meta, out_dir=None):
    d = out_dir or meta["dir"]
    fmt = meta["format"]

    if fmt == "npz:blup":
        with np.load(os.path.join(d, "artifact.npz")) as z:
            return LinearPred({k: z[k] for k in z.files})
    if fmt == "npz:mlp":
        with np.load(os.path.join(d, "artifact.npz")) as z:
            return MLPPred({k: z[k] for k in z.files})
    if fmt in ("joblib+kernel", "joblib+forest"):
        import joblib
        model = joblib.load(os.path.join(d, "model.joblib"))
        with np.load(os.path.join(d, "y.npz")) as z:
            return JoblibPred(model, float(z["y_mean"]), float(z["y_std"]))
    if fmt == "lgbm_txt":
        import lightgbm as lgb
        booster = lgb.Booster(model_file=os.path.join(d, "model.txt"))
        with np.load(os.path.join(d, "y.npz")) as z:
            return LGBPred(booster, float(z["y_mean"]), float(z["y_std"]))
    if fmt == "torch_state":
        spec = json.load(open(os.path.join(d, "spec.json"), encoding="utf-8"))
        with np.load(os.path.join(d, "y.npz")) as z:
            return TorchPred(spec, os.path.join(d, "weights.pt"),
                             float(z["y_mean"]), float(z["y_std"]))
    if fmt == "torch_dnngp_v1":
        card = json.load(open(os.path.join(d, "model_card.json"), encoding="utf-8"))
        with np.load(os.path.join(d, "preprocess.npz")) as z:
            pre = {k: z[k] for k in z.files}
        return DNNGPPred(card, pre, os.path.join(d, "weights.pt"))
    raise ValueError("unknown artifact format %r" % fmt)
