"""
convex_dbnn.py: Convex-T DBNN, a difference-boosting Bayesian network whose weights are found in one convex
fit instead of incremental boosting.

Model (histogram DBNN on feature pairs):
    log P(k | x) = log pi_k + beta * sum_p log P(c_p | k) + sum_p theta_k(p, c_p) - log Z
  p      unordered feature pair (i < l); c_p the 2-D bin cell of x in that pair
  P(c|k) Laplace-smoothed counts on the training objects, (n_kc + alpha) / (n_k + alpha C), C = bins^2
  theta  log of the DBNN weight ("modified prior") of each pair cell and class
  beta   one global scale on the summed log-likelihoods: correlated pairs count the same evidence many
         times, and beta takes that out (on SDSS colours it comes out at 0.04 to 0.3)

theta and beta are fitted together by maximum likelihood with an L2 penalty on theta (L-BFGS). The penalty
is chosen on a validation part of the training set. While fitting, each training object is scored with its
own count left out of P(c|k) (leave-one-out), so the weights cannot learn the object's own count. A feature
that is missing (NaN or the placeholder, default -99999) leaves out every pair that uses it: factor 1.

Only cells that training objects occupy get a weight; the counts are kept sparse, so memory grows with
objects x pairs, not with bins^2.

Library:
    from convex_dbnn import ConvexDBNN
    m = ConvexDBNN(bins=128).fit(X_train, y_train)          # X: DataFrame or array, y: any labels
    m.predict(X), m.predict_proba(X); m.save("model.npz"); ConvexDBNN.load("model.npz")
    m.adaptive_fit(X_pool, y_pool, rounds=50)                  # adaptive selection, see the method

Command line:
    python convex_dbnn.py train    --csv data.csv --target class [--bins 128] --model m.npz
    python convex_dbnn.py adaptive --csv data.csv --target class --model m.npz [--rounds 50]
    python convex_dbnn.py predict  --csv new.csv --model m.npz --out predictions.csv
    python convex_dbnn.py evaluate --csv test.csv --target class --model m.npz
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd

__version__ = "2026.12.24.2"

try:
    import torch
except ImportError:          # pragma: no cover
    torch = None

MISSING = -99999.0


def _device(name="auto"):
    if name == "auto":
        return "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
    return name


class ConvexDBNN:
    def __init__(self, bins=128, alpha=1.0, lambdas=(1e-5, 1e-4, 1e-3, 1e-2), lam=None, scale=True,
                 class_weight=None, prior="data", val_fraction=0.2, iters=300, missing_value=MISSING,
                 device="auto", dtype="float64", seed=0, verbose=True):
        self.bins, self.alpha = int(bins), float(alpha)
        self.lambdas, self.lam = tuple(lambdas), lam
        self.scale, self.class_weight, self.prior = scale, class_weight, prior
        self.val_fraction, self.iters = val_fraction, iters
        self.missing_value, self.seed, self.verbose = missing_value, seed, verbose
        self.device = _device(device)
        self.dtype = dtype
        self.fitted = False

    # ------------------------------------------------------------------ data handling
    def _log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    def _matrix(self, X):
        if isinstance(X, pd.DataFrame):
            if getattr(self, "features", None) is not None:
                missing = [f for f in self.features if f not in X.columns]
                if missing:
                    raise ValueError(f"columns missing from the data: {missing}")
                X = X[self.features]
            X = X.apply(pd.to_numeric, errors="coerce").values
        X = np.asarray(X, dtype=np.float64)
        bad = ~np.isfinite(X) | (X == self.missing_value)
        return X, bad

    def _set_bins(self, X, bad):
        Xm = np.where(bad, np.nan, X)
        self.lo = np.nanmin(Xm, 0)
        self.hi = np.nanmax(Xm, 0)
        self.hi = np.where(self.hi > self.lo, self.hi, self.lo + 1.0)
        self.lo = np.nan_to_num(self.lo); self.hi = np.nan_to_num(self.hi, nan=1.0)

    def _keys(self, X, bad):
        """[n, P] int64 key p*C + cell, -1 where a pair has a missing feature."""
        nb = self.bins
        b = np.floor((X - self.lo) / (self.hi - self.lo) * nb)
        b = np.clip(np.nan_to_num(b), 0, nb - 1).astype(np.int64)
        I, L = self.pairs[:, 0], self.pairs[:, 1]
        k = np.arange(len(self.pairs))[None, :] * self.C + b[:, I] * nb + b[:, L]
        k[bad[:, I] | bad[:, L]] = -1
        return k

    def _encode(self, y):
        y = np.asarray(y)
        idx = {c: i for i, c in enumerate(self.classes_)}
        try:
            return np.array([idx[v] for v in y], dtype=np.int64)
        except KeyError as e:
            raise ValueError(f"label {e} was not in the training labels {list(self.classes_)}")

    # ------------------------------------------------------------------ counting
    def _count(self, keys, y):
        K = len(self.classes_)
        valid = keys >= 0
        rows = np.broadcast_to(y[:, None], keys.shape)[valid]
        kv = keys[valid]
        uniq, inv = np.unique(kv, return_inverse=True)
        cnt = np.zeros((len(uniq), K))
        np.add.at(cnt, (inv, rows), 1.0)
        # objects of each class with both features present, per pair (per-pair normaliser)
        P = len(self.pairs)
        pk = np.zeros((P, K))
        np.add.at(pk, ((kv // self.C), rows), 1.0)
        return uniq, cnt, pk

    def _lookup(self, keys, ukeys):
        """Position of each key in ukeys, -1 if absent or missing (on the model's device)."""
        kT = torch.as_tensor(keys, device=self.device)
        uT = torch.as_tensor(ukeys, device=self.device)
        if len(uT) == 0:
            return torch.full_like(kT, -1).cpu().numpy()
        pos = torch.searchsorted(uT, kT).clamp_(max=len(uT) - 1)
        hit = (kT >= 0) & (uT[pos] == kT)
        return torch.where(hit, pos, torch.full_like(pos, -1)).cpu().numpy()

    def _evidence(self, keys, ukeys, cnt, pk, y=None, loo=False, chunk=40000):
        """sum over present pairs of log P(c_p | k), [n, K]; with loo the object's own count is removed.
        Computed on the model's device (GPU when there is one), in chunks of objects."""
        dev, dt = self.device, getattr(torch, self.dtype)
        cntT, pkT = torch.as_tensor(cnt, dtype=dt, device=dev), torch.as_tensor(pk, dtype=dt, device=dev)
        cntT = torch.vstack([cntT, torch.zeros(1, cntT.shape[1], dtype=dt, device=dev)])     # row for "absent"
        out = []
        for s in range(0, len(keys), chunk):
            kc = keys[s:s + chunk]
            pos = torch.as_tensor(self._lookup(kc, ukeys), device=dev)
            kT = torch.as_tensor(kc, device=dev)
            valid = kT >= 0
            p_of = torch.where(valid, kT // self.C, torch.zeros_like(kT))
            n_pk = pkT[p_of]                                                         # [n, P, K]
            c = cntT[torch.where(pos >= 0, pos, torch.full_like(pos, len(cntT) - 1))]  # [n, P, K]
            if loo:
                yT = torch.as_tensor(y[s:s + chunk], device=dev)
                own = torch.nn.functional.one_hot(yT, cntT.shape[1]).to(dt)[:, None, :] * valid[..., None]
                c = c - own
                n_pk = n_pk - own
            ev = torch.log(c + self.alpha) - torch.log(n_pk.clamp_min(0) + self.alpha * self.C)
            out.append((ev * valid[..., None]).sum(1).cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, len(self.classes_)))

    # ------------------------------------------------------------------ fitting
    def _torch(self, a):
        return torch.as_tensor(a, dtype=getattr(torch, self.dtype), device=self.device)

    def _fit_weights(self, ev, pos, y, logprior, lam, cw):
        """L-BFGS on theta [U, K] (and log beta). pos: [n, P] index into theta, -1 = no weight."""
        U, K = self.n_cells, len(self.classes_)
        dev = self.device
        th = torch.zeros(U + 1, K, dtype=getattr(torch, self.dtype), device=dev, requires_grad=True)
        lb = torch.zeros((), dtype=th.dtype, device=dev, requires_grad=bool(self.scale))
        posT = torch.as_tensor(np.where(pos >= 0, pos, U), device=dev)
        evT, lpT = self._torch(ev), self._torch(logprior)
        yT = torch.as_tensor(y, device=dev)
        wT = self._torch(cw) if cw is not None else None
        mask = torch.ones(U + 1, 1, dtype=th.dtype, device=dev); mask[U] = 0     # dummy row stays 0
        params = [th, lb] if self.scale else [th]
        opt = torch.optim.LBFGS(params, lr=1, max_iter=self.iters, history_size=20,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)

        def closure():
            opt.zero_grad()
            t = th * mask
            logits = torch.exp(lb) * evT + lpT + t[posT].sum(1)
            loss = torch.nn.functional.cross_entropy(logits, yT, weight=wT) + 0.5 * lam * (t ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        return (th * mask).detach()[:U].cpu().numpy(), float(torch.exp(lb).detach())

    def _class_weights(self, y):
        if self.class_weight != "balanced":
            return None
        K = len(self.classes_)
        n = np.bincount(y, minlength=K).astype(float)
        return np.where(n > 0, len(y) / (K * np.maximum(n, 1)), 0.0)

    def _logprior(self, y):
        K = len(self.classes_)
        if getattr(self, "fixed_logprior", None) is not None:
            return self.fixed_logprior
        if self.prior == "uniform":
            return np.full(K, -np.log(K))
        n = np.bincount(y, minlength=K).astype(float) + 1e-9
        return np.log(n / n.sum())

    def _logits(self, ev, pos, theta, beta, logprior):
        dev, dt = self.device, getattr(torch, self.dtype)
        t = torch.as_tensor(np.vstack([theta, np.zeros((1, theta.shape[1]))]), dtype=dt, device=dev)
        pT = torch.as_tensor(np.where(pos >= 0, pos, len(theta)), device=dev)
        z = t[pT].sum(1) + torch.as_tensor(beta * ev + logprior, dtype=dt, device=dev)
        return z.cpu().numpy().astype(np.float64)

    @staticmethod
    def _softmax(z):
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def _loss(self, logits, y, cw=None):
        p = self._softmax(logits)[np.arange(len(y)), y]
        l = -np.log(np.clip(p, 1e-12, None))
        if cw is not None:
            w = cw[y]
            return float((l * w).sum() / w.sum())
        return float(l.mean())

    def fit(self, X, y, X_bins=None, feature_names=None):
        """Fit on (X, y). X_bins (optional, e.g. all objects of a survey) fixes the bin ranges; by default
        they come from X."""
        if torch is None:
            raise ImportError("convex_dbnn needs PyTorch")
        t0 = time.time()
        if isinstance(X, pd.DataFrame):
            self.features = list(X.columns)
        else:
            self.features = list(feature_names) if feature_names is not None else [f"f{i}" for i in range(np.shape(X)[1])]
        if not getattr(self, "labels_locked", False):
            self.classes_ = np.array(sorted(pd.unique(np.asarray(y)), key=lambda v: (str(type(v)), v)), dtype=object)
        Xa, bad = self._matrix(X)
        if X_bins is not None:
            self._set_bins(*self._matrix(X_bins))
        elif not getattr(self, "bins_locked", False):
            self._set_bins(Xa, bad)
        F = Xa.shape[1]
        self.pairs = np.array(list(itertools.combinations(range(F), 2)), dtype=np.int64)
        self.C = self.bins * self.bins
        yi = self._encode(y)
        keys = self._keys(Xa, bad)
        rng = np.random.default_rng(self.seed)

        # penalty: chosen on a validation part (counts from the rest), unless given
        lam = self.lam
        if lam is None and len(self.lambdas) > 1:
            vi, fi = [], []
            for k in range(len(self.classes_)):
                ix = rng.permutation(np.flatnonzero(yi == k))
                nv = int(round(len(ix) * self.val_fraction)) if len(ix) >= 5 else 0
                vi.append(ix[:nv]); fi.append(ix[nv:])
            vi, fi = np.concatenate(vi), np.concatenate(fi)
            uk, cnt, pk = self._count(keys[fi], yi[fi])
            self.n_cells = len(uk)
            lp = self._logprior(yi[fi]); cw = self._class_weights(yi[fi])
            ev_f = self._evidence(keys[fi], uk, cnt, pk, yi[fi], loo=True)
            ev_v = self._evidence(keys[vi], uk, cnt, pk)
            pos_f, pos_v = self._lookup(keys[fi], uk), self._lookup(keys[vi], uk)
            scores = {}
            for l in self.lambdas:
                th, b = self._fit_weights(ev_f, pos_f, yi[fi], lp, l, cw)
                scores[l] = self._loss(self._logits(ev_v, pos_v, th, b, lp), yi[vi], cw)
            lam = min(scores, key=scores.get)
            self.validation_loss = {str(k): round(v, 5) for k, v in scores.items()}
        lam = lam if lam is not None else self.lambdas[0]
        self.ukeys, self.counts, self.pair_class_n = self._count(keys, yi)
        self.n_cells = len(self.ukeys)
        self.logprior = self._logprior(yi)
        cw = self._class_weights(yi)
        ev = self._evidence(keys, self.ukeys, self.counts, self.pair_class_n, yi, loo=True)
        pos = self._lookup(keys, self.ukeys)
        self.theta, self.beta = self._fit_weights(ev, pos, yi, self.logprior, lam, cw)
        self.lam_used, self.n_train, self.fitted = lam, len(yi), True
        self.fit_seconds = round(time.time() - t0, 2)
        self._log(f"Convex-T DBNN: {len(yi):,} objects, {F} features, {len(self.pairs)} pairs, {self.bins} bins, "
                  f"{self.n_cells:,} occupied cells; lambda {lam:g}, scale {self.beta:.4f}, {self.fit_seconds} s")
        return self

    # ------------------------------------------------------------------ prediction
    def predict_proba(self, X, batch=100000):
        if not self.fitted:
            raise RuntimeError("fit or load a model first")
        Xa, bad = self._matrix(X)
        out = []
        for s in range(0, len(Xa), batch):
            keys = self._keys(Xa[s:s + batch], bad[s:s + batch])
            ev = self._evidence(keys, self.ukeys, self.counts, self.pair_class_n)
            pos = self._lookup(keys, self.ukeys)
            out.append(self._softmax(self._logits(ev, pos, self.theta, self.beta, self.logprior)))
        return np.vstack(out) if out else np.zeros((0, len(self.classes_)))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y, dtype=object)))

    # ------------------------------------------------------------------ adaptive selection
    def adaptive_fit(self, X, y, rounds=50, start_per_class=10, add_per_class=50, holdout=0.0, patience=8,
                     lambda_every=5, random_share=0.5, callback=None):
        """Adaptive training-set selection from ALL the data. Each round is tested on the remaining data
        (the objects not in the training set; the counts come from the training set, so they are never
        scored with their own count), which decides the best round and when to stop. A stratified `holdout`
        share can be set aside as an external check instead (default 0: none). Each round fits
        on the training set (counts from it only, so pool objects are never scored with their own count),
        then adds, per class, the `add_per_class` misclassified pool objects with the lowest probability for
        their true class. Returns the history; the model is refitted on the best round's training set.

        Two things keep the training set usable as counting data: the class prior is taken from the whole
        pool (whose labels are known), not from the selected objects; and each round adds, besides misclassified
        objects (shared over the classes in proportion to their errors), a `random_share` of randomly drawn
        pool objects, so the likelihood counts do not come from hard cases alone."""
        Xdf = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y = np.asarray(y, dtype=object)
        rng = np.random.default_rng(self.seed)
        classes = np.array(sorted(pd.unique(y), key=lambda v: (str(type(v)), v)), dtype=object)
        hold, pool = [], []
        for c in classes:
            ix = rng.permutation(np.flatnonzero(y == c))
            nh = int(round(len(ix) * holdout)) if len(ix) >= 10 else 0
            hold.append(ix[:nh]); pool.append(ix[nh:])
        hold, pool = np.concatenate(hold), np.concatenate(pool)
        train = np.concatenate([rng.permutation(pool[y[pool] == c])[:start_per_class] for c in classes])
        Xall, badall = self._matrix(Xdf)
        self._set_bins(Xall, badall); self.bins_locked = True
        self.classes_, self.labels_locked = classes, True
        if self.prior != "uniform":
            n = np.array([np.sum(y[pool] == c) for c in classes], dtype=float)
            self.fixed_logprior = np.log(n / n.sum())
        budget = add_per_class * len(classes)
        hist, best, wait = [], (-1, None), 0
        verbose = self.verbose
        fixed_lam = self.lam
        for r in range(1, rounds + 1):
            self.verbose = False
            # the penalty is chosen again every `lambda_every` rounds and kept in between
            self.lam = fixed_lam if fixed_lam is not None else (None if (r - 1) % lambda_every == 0 else self.lam_used)
            self.fit(Xdf.iloc[train], y[train])
            self.verbose = verbose
            acc_h = self.score(Xdf.iloc[hold], y[hold]) if len(hold) else float("nan")
            rest = np.setdiff1d(pool, train)
            pr = self.predict_proba(Xdf.iloc[rest]) if len(rest) else np.zeros((0, len(classes)))
            yi = self._encode(y[rest])
            pred = pr.argmax(1)
            acc_r = float(np.mean(pred == yi)) if len(rest) else float("nan")
            hist.append({"round": r, "training": len(train), "holdout_accuracy": round(acc_h, 4),
                         "pool_accuracy": round(acc_r, 4), "scale": round(self.beta, 4), "lambda": self.lam_used})
            self._log(f"round {r:3d}: training {len(train):6,}  remaining data {acc_r:.4f}"
                      + (f"  held-out {acc_h:.4f}" if len(hold) else ""))
            if callback:
                callback(hist[-1])
            crit = acc_h if len(hold) else acc_r
            if crit > best[0] + 1e-6:
                best, wait = (crit, train.copy()), 0
            else:
                wait += 1
                if wait >= patience:
                    self._log(f"no gain on the {'held-out part' if len(hold) else 'remaining data'} for "
                              f"{patience} rounds: stopping")
                    break
            wrong = np.flatnonzero(pred != yi)
            if len(wrong) == 0:
                break
            n_wrong = int(round(budget * (1 - random_share)))
            pick_w = rng.choice(wrong, min(n_wrong, len(wrong)), replace=False)
            others = np.setdiff1d(np.arange(len(rest)), pick_w)
            pick_r = rng.choice(others, min(budget - len(pick_w), len(others)), replace=False)
            train = np.concatenate([train, rest[pick_w], rest[pick_r]])
        self.verbose = False
        self.lam = fixed_lam
        self.fit(Xdf.iloc[best[1]], y[best[1]])
        self.verbose = verbose
        self.adaptive_history, self.best_training_rows, self.holdout_rows = hist, np.sort(best[1]), np.sort(hold)
        self.bins_locked = self.labels_locked = False
        self.fixed_logprior = None
        self._log(f"best: {len(best[1]):,} training objects, accuracy {best[0]:.4f} on the "
                  f"{'held-out part' if len(hold) else 'remaining data'}")
        return hist

    # ------------------------------------------------------------------ persistence
    def save(self, path):
        meta = {"version": __version__, "bins": self.bins, "alpha": self.alpha, "beta": self.beta,
                "lam": self.lam_used, "features": self.features, "classes": [str(c) for c in self.classes_],
                "class_types": [type(c).__name__ for c in self.classes_], "missing_value": self.missing_value,
                "prior": self.prior, "class_weight": self.class_weight, "n_train": self.n_train}
        np.savez_compressed(path, ukeys=self.ukeys, counts=self.counts, pair_class_n=self.pair_class_n,
                            theta=self.theta, logprior=self.logprior, lo=self.lo, hi=self.hi, pairs=self.pairs,
                            meta=np.array(json.dumps(meta)))
        with open(os.path.splitext(path)[0] + "_labels.json", "w") as f:
            json.dump({"labels": meta["classes"], "codes": list(range(len(meta["classes"])))}, f, indent=1)
        return path

    @classmethod
    def load(cls, path, device="auto"):
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        m = cls(bins=meta["bins"], alpha=meta["alpha"], missing_value=meta["missing_value"],
                prior=meta["prior"], class_weight=meta["class_weight"], device=device, verbose=False)
        conv = {"int": int, "int64": int, "float": float, "float64": float}
        m.classes_ = np.array([conv.get(t, str)(c) if t in conv else c
                               for c, t in zip(meta["classes"], meta["class_types"])], dtype=object)
        for k in ["ukeys", "counts", "pair_class_n", "theta", "logprior", "lo", "hi", "pairs"]:
            setattr(m, k, d[k])
        m.features, m.beta, m.lam_used, m.n_train = meta["features"], meta["beta"], meta["lam"], meta["n_train"]
        m.C, m.n_cells, m.fitted = m.bins * m.bins, len(m.ukeys), True
        return m


# ---------------------------------------------------------------------- command line
def _read(csv, target=None, features=None):
    df = pd.read_csv(csv)
    if features:
        F = features.split(",")
    else:
        F = [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c])]
    return df, F


def main(argv=None):
    ap = argparse.ArgumentParser(description="Convex-T DBNN: DBNN weights from one convex fit")
    ap.add_argument("mode", choices=["train", "adaptive", "predict", "evaluate"])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--target", default=None)
    ap.add_argument("--features", default=None, help="comma-separated; default: every numeric column but the target")
    ap.add_argument("--model", default="convex_dbnn_model.npz")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bins", type=int, default=128)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--lambdas", type=float, nargs="+", default=[1e-5, 1e-4, 1e-3, 1e-2])
    ap.add_argument("--no-scale", action="store_true", help="fix the global scale at 1")
    ap.add_argument("--balanced", action="store_true", help="weight classes equally in the fit")
    ap.add_argument("--uniform-prior", action="store_true")
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--start-per-class", type=int, default=10)
    ap.add_argument("--add-per-class", type=int, default=50)
    ap.add_argument("--holdout", type=float, default=0.0, help="external check share (default 0: test on the "
                                                                "remaining data)")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    if a.mode in ("train", "adaptive", "evaluate") and not a.target:
        ap.error(f"{a.mode} needs --target")
    if a.mode in ("train", "adaptive"):
        df, F = _read(a.csv, a.target, a.features)
        m = ConvexDBNN(bins=a.bins, alpha=a.alpha, lambdas=a.lambdas, scale=not a.no_scale,
                       class_weight="balanced" if a.balanced else None,
                       prior="uniform" if a.uniform_prior else "data", device=a.device, dtype=a.dtype, seed=a.seed)
        if a.mode == "train":
            m.fit(df[F], df[a.target].values)
        else:
            hist = m.adaptive_fit(df[F], df[a.target].values, rounds=a.rounds, start_per_class=a.start_per_class,
                                  add_per_class=a.add_per_class, holdout=a.holdout, patience=a.patience)
            base = os.path.splitext(a.model)[0]
            pd.DataFrame(hist).to_csv(base + "_rounds.csv", index=False)
            np.savetxt(base + "_training_rows.txt", m.best_training_rows, fmt="%d")
            np.savetxt(base + "_holdout_rows.txt", m.holdout_rows, fmt="%d")
        m.save(a.model)
        print(f"saved {a.model}")
    else:
        m = ConvexDBNN.load(a.model, device=a.device)
        df = pd.read_csv(a.csv)
        pr = m.predict_proba(df)
        out = pd.DataFrame(pr, columns=[f"P_{c}" for c in m.classes_])
        out.insert(0, "predicted", m.classes_[pr.argmax(1)])
        if a.mode == "evaluate":
            y = df[a.target].values
            acc = float(np.mean(out["predicted"].values == np.asarray(y, dtype=object)))
            print(f"accuracy {acc:.4f} on {len(df):,} objects")
            print(pd.crosstab(pd.Series(y, name="true"), pd.Series(out["predicted"].values, name="predicted")))
        if a.out:
            pd.concat([df, out], axis=1).to_csv(a.out, index=False)
            print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
