"""
ctdbnn_visuals.py: animated and round-by-round visualisations for adaptive CT-DBNN (adaptive_ctdbnn.py)

Two parts:

1. Orthogonalisation in the complex plane (animated HTML pages, slider and Play)
   EpochRecorder watches every training epoch (ct_dbnn's epoch_observer hook) and every adaptive round,
   and stores, for a fixed sample of objects, the class probabilities the model gives them at that moment.
   complex_space_animation() places each object in the complex plane at

        z(x) = sum_k P(k|x) exp(i theta_k),   theta_k = 2 pi (k-1) / K

   (the first-harmonic, DFT phases that CT-DBNN imposes on the classes): an object certain of class k sits at
   the corner exp(i theta_k), an undecided one near the centre. A second panel uses the log-evidence
   z_E(x) = sum_k log P(k|x) exp(i theta_k), which for imposed class vectors is the first harmonic of the
   object's complex evidence state; its distance from the centre grows as boosting sharpens the evidence.
   Watching the epochs (inside a round) or the rounds, the classes pull apart into clusters around their
   corners. Beside it: each class's distribution of P(true class), the feature-by-feature correlation of
   the pair evidence (0 = orthogonal / conditionally independent), the overlap of the class vectors
   (identity = orthogonal) and the accuracy, interference and orthogonality curves.

   Probabilities are honest: objects counted in the likelihoods are scored with their own counts left out
   (leave-one-out), held-out objects as they are.

2. Round-by-round analysis, ported from adaptive_dbnn.py (IDBNN) and adapted to CT-DBNN
   AdaptiveRoundVisualizer: performance evolution, sample selection, feature distributions of the training
   set, 3-D training networks (PNG and interactive), feature importance (CT-DBNN's missing-feature drop on
   the held-out objects), class separation, confidence evolution, final confusion matrix and report,
   PCA / feature-space / density-controlled / network 3-D views, a 3-D animation of the rounds (HTML and
   GIF), and an index page linking everything.
"""
from __future__ import annotations

import html
import json
import os
import shutil
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd

__version__ = "2026.12.25.5"

CLASS_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
                "#5f5f5f", "#a8a8a8"]


def _color(i):
    return CLASS_COLORS[i % len(CLASS_COLORS)]


# =========================================================================================== recording
class EpochRecorder:
    """Records the model state per training epoch and per adaptive round for the animations.

    capture: 'key' keeps the epochs of the first, the best and the last round; 'all' keeps every round;
             'rounds' keeps only the round level; 'off' records nothing.
    """

    def __init__(self, max_display=900, capture="key", seed=0, max_pairs=40):
        self.max_display, self.capture, self.seed, self.max_pairs = int(max_display), capture, seed, max_pairs
        self.ready = False
        self.epoch_frames = {}        # round label -> list of epoch frames
        self.round_frames = []        # one frame per round
        self._current = None
        self._first = None
        self._best = None

    # ------------------------------------------------------------------ set-up
    def prepare(self, adaptive):
        """Choose the displayed objects and cache their normalised features. Call after the likelihoods are
        counted (and the held-out share chosen)."""
        if self.capture == "off":
            return
        m = adaptive.model
        X = np.asarray(adaptive.X_full, float)
        y = np.asarray(adaptive.y_full, float)
        hold = np.zeros(len(X), bool)
        hold[list(getattr(adaptive, "holdout_indices", []) or [])] = True
        rng = np.random.default_rng(self.seed)
        rows = []
        n_h = int(min(hold.sum(), self.max_display // 2))
        if n_h:
            rows.extend(rng.choice(np.flatnonzero(hold), n_h, replace=False))
        rest = self.max_display - n_h
        pool = np.flatnonzero(~hold)
        if len(pool) <= rest:
            rows.extend(pool)
        else:                                             # stratified by class
            for c in np.unique(y[pool]):
                idx = pool[y[pool] == c]
                k = max(1, int(round(rest * len(idx) / len(pool))))
                rows.extend(rng.choice(idx, min(k, len(idx)), replace=False))
        self.rows = np.sort(np.array(rows, int))
        self.is_holdout = hold[self.rows]
        self.codes = [float(c) for c in sorted(getattr(adaptive, "class_labels", {}) or np.unique(y))]
        lab = getattr(adaptive, "class_labels", {}) or {}
        self.class_names = [str(lab.get(c, int(c))) for c in self.codes]
        self.K = len(self.codes)
        self.T = float(X.shape[1] ** 2)          # feature pairs in the product (ordered, i = l included)
        self.y_display = y[self.rows]
        self.feature_names = [str(f) for f in getattr(adaptive, "feature_names", [])]
        self._X, self._y = X, y
        self.jitter = rng.uniform(-1, 1, len(X)).astype(np.float32)   # vertical spread for K = 2
        self._norm(m)
        self.ready = True

    def _norm(self, m):
        fn = m._normalize_features(m.preprocessor.transform_features(self._X[self.rows]))
        self._fn = fn
        self._bins = m._find_closest_bins_batch(fn)
        self._tk = m._encode_targets_to_k(m.preprocessor.transform_targets(self._y[self.rows]))

    def _probs_rows(self, m, rows, counted):
        """Honest probabilities of arbitrary rows of X_full."""
        fn = m._normalize_features(m.preprocessor.transform_features(self._X[rows]))
        b = m._find_closest_bins_batch(fn)
        tk = m._encode_targets_to_k(m.preprocessor.transform_targets(self._y[rows]))
        return self._probs(m, fn, b, tk, counted)

    def _probs(self, m, fn, b, tk, counted):
        P = np.zeros((len(fn), m.outnodes))
        if not len(fn):
            return P
        if not m._use_complex_path():
            return np.asarray(m._predict_proba_batch(fn, bins=b))
        if (~counted).any():
            P[~counted] = m._complex_eval(fn[~counted], b[~counted])[0]
        if counted.any():
            loo = str(m.config.get("train_scoring", "leave_one_out")) == "leave_one_out"
            P[counted] = (m._loo_eval(fn[counted], b[counted], tk[counted]) if loo
                          else m._complex_eval(fn[counted], b[counted])[0])
        return P

    def display_probs(self, m):
        return self._probs(m, self._fn, self._bins, self._tk, ~self.is_holdout).astype(np.float32)

    # ------------------------------------------------------------------ hooks
    def begin_round(self, label, train_idx):
        if not self.ready:
            return
        self._current = label
        self._train_idx = np.asarray(train_idx, int).copy()
        if self.capture in ("key", "all"):
            self.epoch_frames[label] = []
        if self._first is None:
            self._first = label

    def __call__(self, model, epoch, train_probs, acc, interf):
        """ct_dbnn epoch_observer."""
        if not self.ready or self._current is None or self.capture not in ("key", "all"):
            return
        snap = model.phase_history[-1] if getattr(model, "phase_history", None) else {}
        frame = {"epoch": int(epoch), "accuracy": float(acc), "interference": float(interf),
                 "orthogonality": snap.get("orthogonality"), "evidence_R": snap.get("evidence_R"),
                 "evidence_R_shared": snap.get("evidence_R_shared"),
                 "evidence_R_disjoint": snap.get("evidence_R_disjoint"),
                 "evidence_feature_matrix": _f32(snap.get("evidence_feature_matrix")),
                 "class_overlap": _f32(snap.get("class_overlap")),
                 "P": self.display_probs(model),
                 "P_train": np.asarray(train_probs, np.float32) if train_probs is not None else None}
        self.epoch_frames[self._current].append(frame)

    def end_round(self, adaptive, label, stats, is_best):
        """After a round's training: the round frame (kept weights) and the decision which epochs to keep."""
        if not self.ready:
            return
        m = adaptive.model
        P = self.display_probs(m)
        tr = self._train_idx
        Pt = self._probs_rows(m, tr, np.ones(len(tr), bool)).astype(np.float32)
        snap = getattr(m, "phase_final", None) or {}
        self.round_frames.append({
            "label": label, "stats": dict(stats or {}), "P": P, "train_idx": tr, "P_train": Pt,
            "orthogonality": snap.get("orthogonality"), "interference": snap.get("interference"),
            "evidence_R": snap.get("evidence_R"), "evidence_R_pool": snap.get("evidence_R_pool"),
            "evidence_R_shared": snap.get("evidence_R_shared"), "evidence_R_disjoint": snap.get("evidence_R_disjoint"),
            "evidence_feature_matrix": _f32(snap.get("evidence_feature_matrix")),
            "class_overlap": _f32(snap.get("class_overlap")),
            "best_epoch": (getattr(m, "training_history", {}) or {}).get("best_epoch")})
        fr = self.epoch_frames.get(label)
        if fr is not None:
            for f in fr:
                f["train_idx"] = tr
            if fr:
                fr[-1]["best_epoch"] = self.round_frames[-1]["best_epoch"]
        if is_best:
            self._best = label
        if self.capture == "key":
            keep = {self._first, self._best, label}
            for k in list(self.epoch_frames):
                if k not in keep:
                    del self.epoch_frames[k]
        self._current = None

    def available_rounds(self):
        return [k for k, v in self.epoch_frames.items() if v]

    def summary(self):
        return {"display_objects": int(len(self.rows)) if self.ready else 0,
                "rounds": len(self.round_frames), "epoch_rounds": self.available_rounds()}


def _f32(a):
    return None if a is None else np.asarray(a, np.float32)


# =========================================================================================== complex plane
def _anchors(K):
    th = 2 * np.pi * np.arange(K) / K
    return np.exp(1j * th)


def tempered(P, T):
    """Class probabilities with the evidence averaged over the T feature pairs: softmax(log P / T). The
    predicted class is unchanged; objects spread out instead of all sitting at P = 0 or 1."""
    L = np.log(np.clip(np.asarray(P, float), 1e-300, 1.0)) / max(T, 1.0)
    L -= L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


def _phasors(P, K, jitter, T=1.0):
    """(tempered posterior phasor, log-evidence phasor with log-compressed radius) as (n, 2) arrays."""
    u = _anchors(K)
    P = np.asarray(P, float)
    L = np.log(np.clip(P, 1e-300, 1.0))
    zp = tempered(P, T) @ u
    ze = L @ u
    if K == 2:                       # both on the real axis: spread vertically for visibility
        zp = zp.real + 1j * 0.3 * jitter
        ze = ze.real + 1j * 0.0
    r = np.abs(ze)
    ze = np.where(r > 0, ze / np.where(r > 0, r, 1) * np.log1p(r), 0)
    if K == 2:
        ze = ze.real + 1j * 0.3 * jitter * max(1.0, np.percentile(np.abs(ze.real), 95))
    return np.c_[zp.real, zp.imag], np.c_[ze.real, ze.imag]


def _ellipse(pts, n=48, scale=2.0):
    """2-sigma ellipse of the central 80% of a 2-D point cloud (closed path; robust to outliers)."""
    if len(pts) < 3:
        return np.full(n, np.nan), np.full(n, np.nan)
    med = np.median(pts, 0)
    d = np.linalg.norm(pts - med, axis=1)
    core = pts[d <= np.percentile(d, 80)]
    if len(core) < 3:
        core = pts
    mu = core.mean(0)
    C = np.cov(core.T) + 1e-12 * np.eye(2)
    w, V = np.linalg.eigh(C)
    t = np.linspace(0, 2 * np.pi, n)
    circ = np.c_[np.cos(t), np.sin(t)] * np.sqrt(np.maximum(w, 0)) * scale
    e = circ @ V.T + mu
    return e[:, 0], e[:, 1]


def _pick_frames(frames, max_frames, keep=()):
    n = len(frames)
    if n <= max_frames:
        return list(range(n))
    idx = set(np.linspace(0, n - 1, max_frames).round().astype(int).tolist()) | {0, n - 1} | set(keep)
    return sorted(i for i in idx if 0 <= i < n)


def plotly_js_file(output_dir):
    """plotly.min.js next to the pages (works offline, written once)."""
    path = os.path.join(output_dir, "plotly.min.js")
    if not os.path.exists(path):
        from plotly.offline import get_plotlyjs
        with open(path, "w", encoding="utf-8") as f:
            f.write(get_plotlyjs())
    return "plotly.min.js"


def write_page(fig, path, title, intro_html):
    """A page with a short explanation above the figure; plotly.js from a local file beside it."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    js = plotly_js_file(os.path.dirname(path) or ".")
    body = fig.to_html(include_plotlyjs=False, full_html=False, auto_play=False,
                       config={"displaylogo": False, "responsive": True})
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<script src="{js}"></script>
<style>body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:16px 24px;color:#191919}}
.intro{{max-width:1150px;font-size:14px;line-height:1.45;color:#333}} .intro b{{color:#191919}}</style></head>
<body><h2 style="margin:4px 0 6px">{html.escape(title)}</h2><div class="intro">{intro_html}</div>{body}</body></html>""")
    return path


COMPLEX_INTRO = """
<p><b>Each dot is one object</b>, placed in the complex plane at <i>z = &Sigma;<sub>k</sub> P&#771;(k|x)&middot;e<sup>i&theta;<sub>k</sub></sup></i>
with the class phases &theta;<sub>k</sub> = 2&pi;(k&minus;1)/K that CT-DBNN gives the classes. An object sure of class
<i>k</i> sits at that class's corner (labelled on the circle), an undecided one near the centre. P&#771; is the class
probability with the evidence averaged over the feature pairs (P&#771; &prop; P<sup>1/T</sup>, T = number of feature pairs
in the product): the predicted class is the same as with P, but objects spread out instead of all sitting at the
corners, so the clusters and their overlap can be seen. Colour = true class, &times; = predicted wrongly, ringed =
in the training set; each ellipse covers the central part of a class (2&sigma; of its central 80%).
<b>Log-evidence plane</b>: z<sub>E</sub> = &Sigma;<sub>k</sub> log P(k|x)&middot;e<sup>i&theta;<sub>k</sub></sup>, drawn
with radius log(1 + |z<sub>E</sub>|); for imposed class vectors this is the first harmonic of the object's complex
evidence, and it moves outwards as boosting sharpens the evidence.</p>
<p><b>Right</b>: each class's distribution of P(true class); the mean |correlation| between the evidence of the
feature pairs, per feature (0 = orthogonal, i.e. conditionally independent given the class, which is what the
product of pair likelihoods assumes); the overlap |&lang;u<sub>j</sub>,u<sub>k</sub>&rang;| of the class vectors
(identity = orthogonal classes; it changes only with learned class vectors); and the curves. Probabilities are
honest: objects counted in the likelihoods are scored with their own counts left out, held-out objects as they are.
Use the slider or &#9654; Play.</p>"""


def complex_space_animation(recorder, path, level="epochs", round_label=None, title=None, max_frames=40,
                            height=900):
    """Animated page of the classes separating in the complex plane, by epoch (inside one round) or by round.
    Returns the path."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    rc = recorder
    if not rc.ready:
        raise ValueError("the recorder has nothing: run adaptive learning with the recorder attached")
    K, names = rc.K, rc.class_names
    y = rc.y_display
    codes = np.asarray(rc.codes)
    yk = np.array([np.argmin(np.abs(codes - v)) for v in y])
    if level == "rounds":
        frames = rc.round_frames
        if not frames:
            raise ValueError("no rounds recorded")
        labels = [f["label"] for f in frames]
        sel = _pick_frames(frames, max_frames)
        what = "round by round"
        x_curve = np.arange(len(frames))
        hold = any(np.isfinite(f["stats"].get("holdout_accuracy", np.nan)) for f in frames)
        acc_name = "held-out accuracy" if hold else "remaining data (leave-one-out)"
        acc = [f["stats"].get("holdout_accuracy" if hold else "pool_accuracy", np.nan) for f in frames]
        acc2_name, acc2 = "training accuracy", [f["stats"].get("train_accuracy", np.nan) for f in frames]
    else:
        avail = rc.available_rounds()
        if not avail:
            raise ValueError("no epochs recorded (capture='key' or 'all' is needed)")
        round_label = round_label or (rc._best if rc._best in avail else avail[-1])
        frames = rc.epoch_frames[round_label]
        best_e = frames[-1].get("best_epoch")
        keep = [i for i, f in enumerate(frames) if f["epoch"] == best_e]
        sel = _pick_frames(frames, max_frames, keep)
        labels = [f"epoch {f['epoch']}" for f in frames]
        what = f"epoch by epoch in round {round_label}"
        x_curve = np.array([f["epoch"] for f in frames])
        acc_name, acc = "training accuracy", [f["accuracy"] for f in frames]
        acc2_name, acc2 = None, None

    title = title or f"Orthogonalisation in the complex plane, {what}"
    ortho = [f.get("orthogonality") if f.get("orthogonality") is not None else np.nan for f in frames]
    interf = [f.get("interference") if f.get("interference") is not None else np.nan for f in frames]
    evR = [f.get("evidence_R") if f.get("evidence_R") is not None else np.nan for f in frames]

    # global ranges (fixed axes, so the clusters' motion is visible)
    T = getattr(rc, "T", 1.0)
    allE = np.concatenate([_phasors(f["P"], K, rc.jitter[rc.rows], T)[1] for f in (frames[i] for i in sel)])
    Er = float(np.nanpercentile(np.abs(allE), 99)) * 1.1 + 1e-9
    feats = [n if len(n) <= 14 else n[:13] + "…" for n in rc.feature_names]
    vmax = max([float(np.nanmax(f["evidence_feature_matrix"])) for f in frames
                if f.get("evidence_feature_matrix") is not None] + [0.05])

    fig = make_subplots(rows=2, cols=3, column_widths=[0.36, 0.36, 0.28], row_heights=[0.56, 0.44],
                        horizontal_spacing=0.08, vertical_spacing=0.12,
                        subplot_titles=("Posterior plane  z = Σ P̃(k|x) e^{iθk}",
                                        "Log-evidence plane (radius log(1+|z|))",
                                        "P̃(true class), by class",
                                        f"Evidence |corr| of feature pairs (white 0, dark {vmax:.2f})",
                                        "Class-vector overlap |⟨u_j,u_k⟩|", "Curves"))
    u = _anchors(K)
    # static: unit circle, corners and labels (posterior plane); class legend; curves
    t = np.linspace(0, 2 * np.pi, 200)
    if K > 2:
        fig.add_trace(go.Scatter(x=np.cos(t), y=np.sin(t), mode="lines", line=dict(color="#d0d0d0"),
                                 hoverinfo="skip", showlegend=False), row=1, col=1)
        poly = np.r_[u, u[:1]]
        fig.add_trace(go.Scatter(x=poly.real, y=poly.imag, mode="lines", line=dict(color="#e2e2e2", dash="dot"),
                                 hoverinfo="skip", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=u.real * 1.12, y=u.imag * (1.12 if K > 2 else 0) + (0 if K > 2 else 0.5),
                             mode="text", text=[f"<b>{n}</b>" for n in names],
                             textfont=dict(color=[_color(i) for i in range(K)], size=12),
                             hoverinfo="skip", showlegend=False), row=1, col=1)
    for i, n in enumerate(names):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=n, legendgroup="cls",
                                 marker=dict(size=9, color=_color(i))), row=1, col=1)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="predicted wrongly",
                             marker=dict(size=9, symbol="x-thin-open", color="#191919", line=dict(width=2))),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="training set",
                             marker=dict(size=10, color="rgba(0,0,0,0)", line=dict(width=1.6, color="#191919"))),
                  row=1, col=1)
    for ys, nm, c, d in [(acc, acc_name, "#257de0", None), (acc2, acc2_name, "#8a8a8a", "dash"),
                         (ortho, "orthogonality Ω", "#6a4ce2", None), (interf, "interference ρ", "#ec4647", "dot"),
                         (evR, "evidence |corr|", "#00b894", None)]:
        if ys is None:
            continue
        fig.add_trace(go.Scatter(x=x_curve, y=ys, mode="lines+markers", name=nm, line=dict(color=c, dash=d),
                                 marker=dict(size=3), legendgroup="curves"), row=2, col=3)
    n_static = len(fig.data)

    def dyn(i):
        f = frames[i]
        zp, ze = _phasors(f["P"], K, rc.jitter[rc.rows], T)
        pred = np.argmax(f["P"], 1)
        ok = pred == yk
        col = [_color(k) for k in yk]
        tr = []
        # training-set objects (their own leave-one-out probabilities)
        Pt, ti = f.get("P_train"), f.get("train_idx")
        if Pt is not None and ti is not None and len(Pt) == len(ti):
            ytr = rc._y[ti]
            ytk = np.array([np.argmin(np.abs(codes - v)) for v in ytr])
            zpt, zet = _phasors(Pt, K, rc.jitter[ti], T)
        else:
            zpt = zet = np.zeros((0, 2))
            ytk = np.zeros(0, int)
        for plane, z, zt in ((1, zp, zpt), (2, ze, zet)):
            tr.append(go.Scatter(x=z[:, 0], y=z[:, 1], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=np.where(ok, 5, 8), color=col,
                                             symbol=np.where(ok, "circle", "x-thin-open"),
                                             opacity=0.55, line=dict(width=1.6, color=col))))
            tr.append(go.Scatter(x=zt[:, 0], y=zt[:, 1], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=8, color="rgba(0,0,0,0)", opacity=0.7,
                                             line=dict(width=1.1, color=[_color(k) for k in ytk]))))
            for k in range(K):
                ex, ey = _ellipse(z[yk == k])
                tr.append(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color=_color(k), width=2),
                                     showlegend=False, hoverinfo="skip"))
        # distributions of P(true class)
        ptrue = tempered(f["P"], T)[np.arange(len(yk)), yk]
        edges = np.linspace(0, 1, 21)
        mids = (edges[:-1] + edges[1:]) / 2
        for k in range(K):
            h, _ = np.histogram(ptrue[yk == k], edges)
            h = h / max(1, h.sum())
            tr.append(go.Scatter(x=mids, y=h, mode="lines", line=dict(color=_color(k), width=2, shape="spline"),
                                 showlegend=False, hoverinfo="skip"))
        M = f.get("evidence_feature_matrix")
        M = np.zeros((len(feats), len(feats))) if M is None else np.abs(np.asarray(M, float))
        tr.append(go.Heatmap(z=M, x=feats, y=feats, zmin=0, zmax=vmax, colorscale="Blues", showscale=False,
                             hovertemplate="%{y} × %{x}: %{z:.3f}<extra></extra>"))
        C = f.get("class_overlap")
        C = np.eye(K) if C is None else np.abs(C)
        C = np.asarray(C, float)
        tr.append(go.Heatmap(z=C, x=names, y=names, zmin=0, zmax=1, colorscale="Greys", showscale=False,
                             texttemplate="%{z:.2f}" if K <= 8 else None,
                             hovertemplate="%{y} · %{x}: %{z:.3f}<extra></extra>"))
        xc = x_curve[i]
        tr.append(go.Scatter(x=[xc, xc], y=[-0.02, 1.02], mode="lines", line=dict(color="#8a8a8a", dash="dot"),
                             showlegend=False, hoverinfo="skip"))
        return tr

    d0 = dyn(sel[0])                            # opens at the first epoch / round; Play runs forward
    places = []
    for plane in (1, 2):
        places += [(1, plane), (1, plane)] + [(1, plane)] * K
    places += [(1, 3)] * K + [(2, 1), (2, 2), (2, 3)]
    for trc, (r, c) in zip(d0, places):
        fig.add_trace(trc, row=r, col=c)
    idx = list(range(n_static, len(fig.data)))

    def ftitle(i):
        f = frames[i]
        if level == "rounds":
            s = f["stats"]
            h = s.get('holdout_accuracy', np.nan)
            txt = (f"held-out accuracy {h:.3f}" if np.isfinite(h) else
                   f"accuracy on the remaining data {s.get('pool_accuracy', np.nan):.3f}")
            return (f"{title}  |  {labels[i]}: {s.get('training_size', len(f.get('train_idx', [])))} training objects, "
                    + txt)
        return f"{title}  |  {labels[i]}: training accuracy {f['accuracy']:.3f}" + \
            ("  (kept epoch)" if f["epoch"] == frames[-1].get("best_epoch") else "")

    fig.frames = [go.Frame(data=dyn(i), traces=idx, name=labels[i], layout=dict(title_text=ftitle(i))) for i in sel]
    steps = [dict(method="animate", label=labels[i],
                  args=[[labels[i]], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                          transition=dict(duration=0))]) for i in sel]
    fig.update_layout(
        height=height, template="plotly_white", title_text=ftitle(sel[0]), title_font_size=14,
        margin=dict(l=50, r=20, t=120, b=95), title_y=0.985,
        legend=dict(orientation="h", x=0, y=0.955, yref="container", yanchor="top", font=dict(size=11)),
        sliders=[dict(active=0, steps=steps, x=0.1, len=0.9, y=-0.06, yanchor="top",
                      currentvalue=dict(prefix="", font=dict(size=12)))],
        updatemenus=[dict(type="buttons", x=0.0, y=-0.06, xanchor="left", yanchor="top", direction="left",
                          buttons=[dict(label="▶ Play", method="animate",
                                        args=[None, dict(frame=dict(duration=450, redraw=True), fromcurrent=True,
                                                         transition=dict(duration=0))]),
                                   dict(label="❚❚", method="animate",
                                        args=[[None], dict(mode="immediate", frame=dict(duration=0))])])])
    lim = 1.25
    fig.update_xaxes(range=[-lim, lim], row=1, col=1, zeroline=True, zerolinecolor="#eeeeee")
    fig.update_yaxes(range=[-lim, lim], row=1, col=1, scaleanchor="x", scaleratio=1, zeroline=True,
                     zerolinecolor="#eeeeee")
    Er = min(Er, float(np.nanmax(np.abs(allE))) * 1.05 + 1e-9)
    fig.update_xaxes(range=[-Er, Er], row=1, col=2, zeroline=True, zerolinecolor="#eeeeee")
    fig.update_yaxes(range=[-Er, Er], row=1, col=2, scaleanchor="x2", scaleratio=1, zeroline=True,
                     zerolinecolor="#eeeeee")
    fig.update_xaxes(title_text="P̃(true class)", range=[0, 1], row=1, col=3)
    fig.update_yaxes(title_text="share of class", row=1, col=3)
    fig.update_yaxes(autorange="reversed", row=2, col=1)
    fig.update_yaxes(autorange="reversed", row=2, col=2)
    fig.update_yaxes(range=[-0.02, 1.02], row=2, col=3)
    fig.update_xaxes(title_text="round" if level == "rounds" else "epoch", row=2, col=3)
    if level == "rounds":
        fig.update_xaxes(tickvals=list(x_curve), ticktext=labels, row=2, col=3)
    return write_page(fig, path, title, COMPLEX_INTRO)


# =========================================================================================== round analysis
def _clean_X(X, missing=-99999.0):
    """Sentinel -> NaN -> column median; then standardised (for projections)."""
    Z = np.asarray(X, float).copy()
    Z[np.isclose(Z, missing)] = np.nan
    med = np.nanmedian(Z, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    r, c = np.where(np.isnan(Z))
    Z[r, c] = med[c]
    sd = Z.std(0)
    return (Z - Z.mean(0)) / np.where(sd > 0, sd, 1.0)


def _pca(Z, k=3):
    U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    k = min(k, Z.shape[1])
    P = U[:, :k] * S[:k]
    ev = S ** 2 / max((S ** 2).sum(), 1e-12)
    if P.shape[1] < 3:
        P = np.c_[P, np.zeros((len(P), 3 - P.shape[1]))]
        ev = np.r_[ev, np.zeros(3)][:3]
    return P, ev[:3]


def _mst_edges(P):
    """Minimum spanning tree edges of a small point set (Prim, O(n^2))."""
    n = len(P)
    if n < 2:
        return []
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    in_tree = np.zeros(n, bool)
    in_tree[0] = True
    best = D[0].copy()
    parent = np.zeros(n, int)
    edges = []
    for _ in range(n - 1):
        best_masked = np.where(in_tree, np.inf, best)
        j = int(np.argmin(best_masked))
        edges.append((parent[j], j))
        in_tree[j] = True
        upd = D[j] < best
        parent[upd & ~in_tree] = j
        best = np.minimum(best, D[j])
    return edges


class AdaptiveRoundVisualizer:
    """Round-by-round analysis of adaptive CT-DBNN (ported from adaptive_dbnn.py's
    ComprehensiveAdaptiveVisualizer, AdvancedInteractiveVisualizer and AdaptiveVisualizer3D)."""

    def __init__(self, adaptive, output_dir, recorder=None, max_points=2500, seed=0):
        self.a, self.rec = adaptive, recorder
        self.out = output_dir
        self.dirs = {k: os.path.join(output_dir, k) for k in
                     ["performance", "sample_evolution", "distributions", "networks", "comparisons",
                      "interactive", "complex_space"]}
        for d in self.dirs.values():
            os.makedirs(d, exist_ok=True)
        self.max_points, self.seed = max_points, seed
        a = adaptive
        self.X = np.asarray(a.X_full, float)
        self.y = np.asarray(a.y_full, float)
        lab = getattr(a, "class_labels", {}) or {}
        self.codes = [float(c) for c in sorted(lab or np.unique(self.y))]
        self.names = [str(lab.get(c, int(c))) for c in self.codes]
        self.fnames = [str(f) for f in (getattr(a, "feature_names", None) or [f"f{i}" for i in range(self.X.shape[1])])]
        self.missing = float(a.model.config.get("missing_value_placeholder", -99999))
        self.Z = _clean_X(self.X, self.missing)
        self.history = list(getattr(a, "training_history", []) or [])
        if not self.history and getattr(a, "best_training_indices", None) is not None:
            self.history = [list(a.best_training_indices)]
        self.stats = list(getattr(a, "round_stats", []) or [])
        self.hold = np.asarray(getattr(a, "holdout_indices", []) or [], int)
        rng = np.random.default_rng(seed)
        self.view = np.arange(len(self.X)) if len(self.X) <= max_points else \
            np.sort(rng.choice(len(self.X), max_points, replace=False))
        self.written = []

    # ------------------------------------------------------------------ helpers
    def _test_rows(self):
        """The objects to test on: the remaining data (not in the final training set; scored leave-one-out,
        as they are in the likelihood counts) or, if a held-out share was set, that share."""
        if len(self.hold):
            return self.hold, "held-out objects"
        tr = set(int(i) for i in (getattr(self.a, "best_training_indices", None) or []))
        rows = np.array([i for i in range(len(self.X)) if i not in tr], int)
        return rows, "remaining objects (leave-one-out)"

    def _predict_rows(self, X, rows):
        """Predictions for rows of X_full (X may have features set missing)."""
        if len(self.hold):
            return np.asarray(self.a.model.predict(X), float)
        return np.asarray(self.a._pool_predict(X, self.y[rows]), float)

    def _k(self, v):
        return int(np.argmin(np.abs(np.asarray(self.codes) - v)))

    def _save(self, fig, sub, name, pdf=False):
        import matplotlib.pyplot as plt
        p = os.path.join(self.dirs[sub], name)
        fig.savefig(p, dpi=150, bbox_inches="tight")
        if pdf:
            fig.savefig(p.replace(".png", ".pdf"), bbox_inches="tight")
        plt.close(fig)
        self.written.append(p)
        return p

    def _html(self, fig, sub, name, title, intro=""):
        p = write_page(fig, os.path.join(self.dirs[sub], name), title, intro)
        self.written.append(p)
        return p

    def _run(self, fn, *a):
        try:
            return fn(*a)
        except Exception as e:
            print(f"   ⚠️ {fn.__name__}: {e}")

    # ------------------------------------------------------------------ all
    def create_all(self, include_3d=True, include_gif=True, include_complex=True):
        print("🎨 Round-by-round analysis (adaptive_dbnn suite)...")
        for fn in [self.performance_evolution, self.sample_selection, self.training_distributions,
                   self.feature_importance, self.class_separation, self.confidence_evolution,
                   self.final_analysis]:
            self._run(fn)
        if include_3d:
            for fn in [self.networks_3d_png, self.pca_3d, self.feature_space_3d, self.density_3d,
                       self.network_graph_3d, self.rounds_3d_animation]:
                self._run(fn)
        if include_gif:
            self._run(self.rounds_gif)
        if include_complex and self.rec is not None and self.rec.ready:
            self._run(self.complex_pages)
        idx = self.index_page()
        print(f"✅ {len(self.written)} files; index: {idx}")
        return idx

    # ------------------------------------------------------------------ 1 performance
    def performance_evolution(self):
        import matplotlib.pyplot as plt
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        if not self.stats:
            return
        r = [s["round"] for s in self.stats]
        tr = [100 * s.get("train_accuracy", np.nan) for s in self.stats]
        po = [100 * s.get("pool_accuracy", np.nan) for s in self.stats]
        ho = [100 * s.get("holdout_accuracy", np.nan) for s in self.stats]
        has_hold = np.isfinite(ho).any()
        main, main_name = (ho, "held out (never counted)") if has_hold else (po, "remaining data (leave-one-out)")
        size = [s.get("training_size", np.nan) for s in self.stats]
        imp = np.r_[0, np.diff(main)]
        cum = np.cumsum(imp)
        fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
        ax[0, 0].plot(r, tr, "o--", color="#8a8a8a", label="training set (leave-one-out)")
        ax[0, 0].plot(r, main, "s-", color=CLASS_COLORS[0], label=main_name)
        if has_hold:
            ax[0, 0].plot(r, po, "^-", color=CLASS_COLORS[1], label="remaining data (leave-one-out)")
        b = int(np.nanargmax(main))
        ax[0, 0].axvline(r[b], color=CLASS_COLORS[7], ls=":", alpha=0.8)
        ax[0, 0].set(title="Accuracy after each round", xlabel="round", ylabel="accuracy (%)")
        ax[0, 0].legend(frameon=False, fontsize=9)
        ax[0, 1].plot(r, size, "^-", color=CLASS_COLORS[2])
        ax[0, 1].set(title="Training set size", xlabel="round", ylabel="objects")
        ax[1, 0].bar(r, imp, color=np.where(imp >= 0, CLASS_COLORS[5], CLASS_COLORS[7]), alpha=0.8)
        ax[1, 0].set(title=f"Change in test accuracy per round ({main_name})", xlabel="round",
                     ylabel="percentage points")
        ax[1, 1].plot(r, cum, "o-", color=CLASS_COLORS[6])
        ax[1, 1].axhline(0, color="#999", lw=0.8)
        ax[1, 1].set(title="Cumulative change in test accuracy", xlabel="round", ylabel="percentage points")
        for a_ in ax.ravel():
            a_.grid(alpha=0.3)
            a_.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        self._save(fig, "performance", "performance_evolution.png", pdf=True)
        f = make_subplots(rows=2, cols=2, subplot_titles=("Accuracy", "Training set size", "Change per round",
                                                          "Cumulative change"))
        for ys, nm, c in [(tr, "training set", "#8a8a8a"), (main, main_name, CLASS_COLORS[0])] + \
                ([(po, "remaining data (leave-one-out)", CLASS_COLORS[1])] if has_hold else []):
            f.add_trace(go.Scatter(x=r, y=ys, name=nm, line=dict(color=c)), row=1, col=1)
        f.add_trace(go.Scatter(x=r, y=size, name="training objects", line=dict(color=CLASS_COLORS[2])), row=1, col=2)
        f.add_trace(go.Bar(x=r, y=imp, name="change", marker_color=np.where(imp >= 0, CLASS_COLORS[5],
                                                                           CLASS_COLORS[7])), row=2, col=1)
        f.add_trace(go.Scatter(x=r, y=cum, name="cumulative", line=dict(color=CLASS_COLORS[6])), row=2, col=2)
        f.update_layout(height=720, template="plotly_white", legend=dict(orientation="h", y=1.08))
        self._html(f, "interactive", "performance_evolution.html", "Performance evolution")

    # ------------------------------------------------------------------ 2 sample selection
    def sample_selection(self):
        import matplotlib.pyplot as plt
        if not self.history:
            return
        K = len(self.codes)
        rounds = np.arange(1, len(self.history) + 1)
        counts = np.array([[np.sum(self.y[np.asarray(h, int)] == c) for c in self.codes] for h in self.history])
        fig, ax = plt.subplots(1, 3, figsize=(17, 5))
        ax[0].stackplot(rounds, counts.T, labels=self.names, colors=[_color(i) for i in range(K)], alpha=0.85)
        ax[0].set(title="Training set by class", xlabel="round", ylabel="objects")
        ax[0].legend(loc="upper left", frameon=False, fontsize=8)
        prop = counts / np.maximum(counts.sum(1, keepdims=True), 1) * 100
        for i in range(min(K, 10)):
            ax[1].plot(rounds, prop[:, i], "o-", ms=3, color=_color(i), label=self.names[i])
        pool_share = np.array([np.mean(self.y == c) * 100 for c in self.codes])
        for i in range(min(K, 10)):
            ax[1].axhline(pool_share[i], color=_color(i), ls=":", lw=0.8)
        ax[1].set(title="Class share of the training set (dotted: share in the data)", xlabel="round",
                  ylabel="%", ylim=(0, 100))
        tot = counts.sum(1)
        new = np.r_[tot[0], np.diff(tot)]
        w = 0.4
        ax[2].bar(rounds - w / 2, tot, w, label="training set", color=CLASS_COLORS[0], alpha=0.8)
        ax[2].bar(rounds + w / 2, new, w, label="added in the round", color=CLASS_COLORS[1], alpha=0.8)
        ax[2].set(title="Objects per round", xlabel="round", ylabel="objects")
        ax[2].legend(frameon=False)
        for a_ in ax:
            a_.grid(alpha=0.3)
            a_.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        self._save(fig, "sample_evolution", "class_distribution_evolution.png")

    # ------------------------------------------------------------------ 3 feature distributions
    def training_distributions(self, n_features=5):
        import matplotlib.pyplot as plt
        if len(self.history) < 1:
            return
        keys = sorted({0, len(self.history) // 2, len(self.history) - 1})
        nf = min(n_features, self.X.shape[1])
        fig, axes = plt.subplots(len(keys), nf, figsize=(3.6 * nf, 2.8 * len(keys)), squeeze=False)
        for ri, k in enumerate(keys):
            h = np.asarray(self.history[k], int)
            for j in range(nf):
                ax = axes[ri, j]
                col = self.X[:, j]
                ok = ~np.isclose(col, self.missing)
                lo, hi = np.percentile(col[ok], [0.5, 99.5]) if ok.any() else (0, 1)
                edges = np.linspace(lo, hi, 21)
                for ci, c in enumerate(self.codes):
                    v = col[h][(self.y[h] == c) & ok[h]]
                    if len(v):
                        ax.hist(v, edges, alpha=0.55, density=True, color=_color(ci), label=self.names[ci])
                    allv = col[(self.y == c) & ok]
                    if len(allv):
                        hh, _ = np.histogram(allv, edges, density=True)
                        ax.step(edges[:-1], hh, where="post", color=_color(ci), lw=0.8)
                ax.set_xlabel(self.fnames[j], fontsize=8)
                if j == 0:
                    ax.set_ylabel(f"round {k + 1}\ndensity", fontsize=8)
                ax.tick_params(labelsize=7)
                ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].legend(fontsize=7, frameon=False)
        fig.suptitle("Training set (filled) against all objects (outline), first, middle and last round", y=1.0)
        fig.tight_layout()
        self._save(fig, "distributions", "feature_distribution_evolution.png")

    # ------------------------------------------------------------------ 4 feature importance
    def feature_importance(self):
        """Drop in test accuracy when one feature is treated as missing (its pairs leave the product)."""
        import matplotlib.pyplot as plt
        h, what = self._test_rows()
        if len(h) > 3000:
            h = np.sort(np.random.default_rng(self.seed).choice(h, 3000, replace=False))
        Xh, yh = self.X[h].copy(), self.y[h]
        base = float(np.mean(self._predict_rows(Xh, h) == yh))
        drops = []
        for j in range(self.X.shape[1]):
            Xd = Xh.copy()
            Xd[:, j] = self.missing
            drops.append(base - float(np.mean(self._predict_rows(Xd, h) == yh)))
        drops = np.array(drops)
        order = np.argsort(drops)[::-1]
        pd.DataFrame({"feature": [self.fnames[i] for i in order], "accuracy drop": drops[order],
                      "accuracy without it": base - drops[order]}).to_csv(
            os.path.join(self.dirs["distributions"], "feature_importance.csv"), index=False)
        fig, ax = plt.subplots(figsize=(9, 0.35 * len(order) + 1.5))
        ax.barh(range(len(order)), drops[order], color=np.where(drops[order] >= 0, CLASS_COLORS[0], CLASS_COLORS[7]))
        ax.set_yticks(range(len(order)), [self.fnames[i] for i in order], fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color="#999", lw=0.8)
        ax.set(xlabel=f"drop in accuracy on the {what} (base {base:.3f})",
               title="Feature importance: the feature treated as missing")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        self._save(fig, "distributions", "feature_importance.png")

    # ------------------------------------------------------------------ 5 class separation
    def class_separation(self):
        import matplotlib.pyplot as plt
        if not self.history:
            return
        sc = []
        for hidx in self.history:
            h = np.asarray(hidx, int)
            Zt, yt = self.Z[h], self.y[h]
            mu = Zt.mean(0)
            b = w = 0.0
            for c in np.unique(yt):
                Zc = Zt[yt == c]
                b += len(Zc) * np.sum((Zc.mean(0) - mu) ** 2)
                w += np.sum((Zc - Zc.mean(0)) ** 2)
            sc.append(b / w if w > 0 else np.nan)
        b_all = w_all = 0.0
        mu = self.Z.mean(0)
        for c in self.codes:
            Zc = self.Z[self.y == c]
            if len(Zc):
                b_all += len(Zc) * np.sum((Zc.mean(0) - mu) ** 2)
                w_all += np.sum((Zc - Zc.mean(0)) ** 2)
        fig, ax = plt.subplots(figsize=(10, 4.5))
        r = np.arange(1, len(sc) + 1)
        ax.plot(r, sc, "o-", color=CLASS_COLORS[0], label="training set")
        ax.axhline(b_all / w_all, color="#8a8a8a", ls=":", label="all objects")
        ax.set(xlabel="round", ylabel="between / within class variance",
               title="Class separation of the training set (standardised features)")
        ax.legend(frameon=False)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        self._save(fig, "comparisons", "class_separation_evolution.png")

    # ------------------------------------------------------------------ 6 confidence
    def confidence_evolution(self):
        import matplotlib.pyplot as plt
        if self.rec is None or not self.rec.round_frames:
            return
        rc = self.rec
        codes = np.asarray(rc.codes)
        yk = np.array([np.argmin(np.abs(codes - v)) for v in rc.y_display])
        h = rc.is_holdout if rc.is_holdout.any() else np.ones(len(yk), bool)
        rows = []
        for f in rc.round_frames:
            P = f["P"][h]
            rows.append({"round": f["label"], "mean P(max)": float(P.max(1).mean()),
                         "mean P(true class)": float(P[np.arange(len(P)), yk[h]].mean()),
                         "accuracy": float(np.mean(P.argmax(1) == yk[h]))})
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.dirs["performance"], "confidence_evolution.csv"), index=False)
        fig, ax = plt.subplots(figsize=(10, 4.5))
        x = np.arange(len(df))
        for c, col in zip(["mean P(max)", "mean P(true class)", "accuracy"], [0, 1, 2]):
            ax.plot(x, df[c], "o-", color=CLASS_COLORS[col], label=c)
        ax.set_xticks(x, df["round"], fontsize=8)
        ax.set(ylim=(0, 1.02), xlabel="round", ylabel="mean over objects",
               title="Prediction confidence (" + ("held-out objects" if rc.is_holdout.any()
                                                  else "displayed objects, leave-one-out") + ")")
        ax.legend(frameon=False)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        self._save(fig, "performance", "confidence_evolution.png")

    # ------------------------------------------------------------------ 7 final
    def final_analysis(self):
        import matplotlib.pyplot as plt
        from sklearn.metrics import classification_report, confusion_matrix
        h, what = self._test_rows()
        p = self._predict_rows(self.X[h], h)
        yt = self.y[h]
        cm = confusion_matrix(yt, p, labels=self.codes)
        fig, ax = plt.subplots(figsize=(1.0 * len(self.codes) + 3.5, 0.9 * len(self.codes) + 2.5))
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(self.codes)):
            for j in range(len(self.codes)):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                        color="white" if norm[i, j] > 0.6 else "#191919")
        ax.set_xticks(range(len(self.codes)), self.names, rotation=35, ha="right")
        ax.set_yticks(range(len(self.codes)), self.names)
        ax.set(xlabel="predicted", ylabel="true",
               title=f"{what[0].upper() + what[1:]}: {len(h):,}, accuracy {np.mean(p == yt):.3f}")
        fig.tight_layout()
        self._save(fig, "performance", "final_confusion_matrix.png")
        rep = classification_report(yt, p, labels=self.codes, target_names=self.names, output_dict=True,
                                    zero_division=0)
        pd.DataFrame(rep).T.to_csv(os.path.join(self.dirs["performance"], "classification_report.csv"))

    # ------------------------------------------------------------------ 8 3-D
    def _proj3(self):
        if not hasattr(self, "_P3"):
            self._P3, self._ev3 = _pca(self.Z, 3)
        return self._P3, self._ev3

    def networks_3d_png(self):
        import matplotlib.pyplot as plt
        if not self.history:
            return
        P, ev = self._proj3()
        keys = sorted({0, len(self.history) // 2, len(self.history) - 1})
        for k in keys:
            h = np.asarray(self.history[k], int)
            fig = plt.figure(figsize=(9, 7))
            ax = fig.add_subplot(111, projection="3d")
            v = self.view
            for ci, c in enumerate(self.codes):
                m_ = self.y[v] == c
                ax.scatter(*P[v][m_].T, s=3, alpha=0.08, color=_color(ci))
                mt = self.y[h] == c
                ax.scatter(*P[h][mt].T, s=26, alpha=0.9, color=_color(ci), edgecolors="#191919", linewidths=0.4,
                           label=self.names[ci])
                pts = P[h][mt]
                if 2 <= len(pts) <= 300:
                    for a_, b_ in _mst_edges(pts):
                        ax.plot(*np.c_[pts[a_], pts[b_]], color=_color(ci), alpha=0.5, lw=0.8)
            ax.set(xlabel=f"PC1 ({ev[0]:.0%})", ylabel=f"PC2 ({ev[1]:.0%})", zlabel=f"PC3 ({ev[2]:.0%})",
                   title=f"Training set, round {k + 1}: {len(h)} objects (lines: minimum spanning tree per class)")
            ax.legend(fontsize=8, frameon=False, loc="upper left")
            self._save(fig, "networks", f"3d_network_round_{k + 1}.png")

    def pca_3d(self):
        import plotly.graph_objects as go
        P, ev = self._proj3()
        h = np.asarray(self.history[-1] if self.history else [], int)
        fig = go.Figure()
        v = self.view
        for ci, c in enumerate(self.codes):
            m_ = self.y[v] == c
            fig.add_trace(go.Scatter3d(x=P[v][m_, 0], y=P[v][m_, 1], z=P[v][m_, 2], mode="markers",
                                       name=self.names[ci], marker=dict(size=2.5, color=_color(ci), opacity=0.45)))
        self._add_mst_3d(fig, P, h)
        fig.update_layout(height=760, template="plotly_white", title="PCA of the standardised features; "
                          "training set joined by its minimum spanning tree per class",
                          scene=dict(xaxis_title=f"PC1 ({ev[0]:.0%})", yaxis_title=f"PC2 ({ev[1]:.0%})",
                                     zaxis_title=f"PC3 ({ev[2]:.0%})"))
        self._html(fig, "interactive", "pca_3d.html", "PCA 3-D view")

    def _add_mst_3d(self, fig, P, h):
        import plotly.graph_objects as go
        for ci, c in enumerate(self.codes):
            pts = P[h][self.y[h] == c]
            if len(pts):
                fig.add_trace(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers",
                                           name=f"{self.names[ci]} (training)", legendgroup=f"t{ci}",
                                           marker=dict(size=5, color=_color(ci), line=dict(width=1, color="#191919"))))
            if 2 <= len(pts) <= 400:
                xs, ys, zs = [], [], []
                for a_, b_ in _mst_edges(pts):
                    xs += [pts[a_, 0], pts[b_, 0], None]
                    ys += [pts[a_, 1], pts[b_, 1], None]
                    zs += [pts[a_, 2], pts[b_, 2], None]
                fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", legendgroup=f"t{ci}", showlegend=False,
                                           line=dict(color=_color(ci), width=2), hoverinfo="skip"))

    def feature_space_3d(self, max_features=6):
        """Raw feature space, with a menu to choose the three features."""
        import plotly.graph_objects as go
        nf = self.X.shape[1]
        if nf < 3:
            return
        trip = list(combinations(range(min(nf, max_features)), 3))[:20]
        v = self.view
        Xv = self.X[v].copy()
        Xv[np.isclose(Xv, self.missing)] = np.nan
        fig = go.Figure()
        for ci, c in enumerate(self.codes):
            m_ = self.y[v] == c
            a_, b_, d_ = trip[0]
            fig.add_trace(go.Scatter3d(x=Xv[m_, a_], y=Xv[m_, b_], z=Xv[m_, d_], mode="markers", name=self.names[ci],
                                       marker=dict(size=3, color=_color(ci), opacity=0.6)))
        buttons = []
        for t in trip:
            xs = [Xv[self.y[v] == c][:, t[0]] for c in self.codes]
            ys = [Xv[self.y[v] == c][:, t[1]] for c in self.codes]
            zs = [Xv[self.y[v] == c][:, t[2]] for c in self.codes]
            lab = " / ".join(self.fnames[i] for i in t)
            buttons.append(dict(label=lab, method="update",
                                args=[{"x": xs, "y": ys, "z": zs},
                                      {"scene.xaxis.title.text": self.fnames[t[0]],
                                       "scene.yaxis.title.text": self.fnames[t[1]],
                                       "scene.zaxis.title.text": self.fnames[t[2]]}]))
        fig.update_layout(height=760, template="plotly_white", title="Feature space (choose three features)",
                          updatemenus=[dict(buttons=buttons, x=0, y=1.08, xanchor="left")],
                          scene=dict(xaxis_title=self.fnames[trip[0][0]], yaxis_title=self.fnames[trip[0][1]],
                                     zaxis_title=self.fnames[trip[0][2]]))
        self._html(fig, "interactive", "feature_3d.html", "Feature space 3-D")

    def density_3d(self, per_class=150):
        """Density-controlled view: points in crowded regions are thinned, so sparse structure stays visible."""
        import plotly.graph_objects as go
        from sklearn.neighbors import NearestNeighbors
        P, ev = self._proj3()
        rng = np.random.default_rng(self.seed)
        fig = go.Figure()
        for ci, c in enumerate(self.codes):
            idx = np.flatnonzero(self.y == c)
            if len(idx) > per_class:
                nn = NearestNeighbors(n_neighbors=min(10, len(idx))).fit(P[idx])
                d, _ = nn.kneighbors(P[idx])
                w = d.mean(1) + 1e-9
                idx = rng.choice(idx, per_class, replace=False, p=w / w.sum())
            fig.add_trace(go.Scatter3d(x=P[idx, 0], y=P[idx, 1], z=P[idx, 2], mode="markers", name=self.names[ci],
                                       marker=dict(size=4, color=_color(ci), opacity=0.85,
                                                   line=dict(width=0.5, color="#191919"))))
        fig.update_layout(height=760, template="plotly_white",
                          title=f"Density-controlled PCA view (at most {per_class} per class, sparse regions kept)",
                          scene=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3"))
        self._html(fig, "interactive", "density_3d.html", "Density-controlled 3-D")

    def network_graph_3d(self, k=4):
        """k-nearest-neighbour graph of the final training set: grey edges join objects of the same class,
        red edges different classes (where the classes touch)."""
        import plotly.graph_objects as go
        from sklearn.neighbors import NearestNeighbors
        if not self.history:
            return
        P, _ = self._proj3()
        h = np.asarray(self.history[-1], int)
        if len(h) < 3:
            return
        Ph, yh = P[h], self.y[h]
        nn = NearestNeighbors(n_neighbors=min(k + 1, len(h))).fit(self.Z[h])
        _, J = nn.kneighbors(self.Z[h])
        same, diff = ([], [], []), ([], [], [])
        for i in range(len(h)):
            for j in J[i, 1:]:
                tgt = same if yh[i] == yh[j] else diff
                for d in range(3):
                    tgt[d].extend([Ph[i, d], Ph[j, d], None])
        fig = go.Figure()
        fig.add_trace(go.Scatter3d(x=same[0], y=same[1], z=same[2], mode="lines", name="same class",
                                   line=dict(color="#c8c8c8", width=1.5), hoverinfo="skip"))
        fig.add_trace(go.Scatter3d(x=diff[0], y=diff[1], z=diff[2], mode="lines", name="different classes",
                                   line=dict(color=CLASS_COLORS[7], width=2.5), hoverinfo="skip"))
        for ci, c in enumerate(self.codes):
            m_ = yh == c
            fig.add_trace(go.Scatter3d(x=Ph[m_, 0], y=Ph[m_, 1], z=Ph[m_, 2], mode="markers", name=self.names[ci],
                                       marker=dict(size=5, color=_color(ci), line=dict(width=1, color="#191919"))))
        fig.update_layout(height=760, template="plotly_white",
                          title=f"Training set as a {k}-nearest-neighbour graph (red: neighbours of another class)",
                          scene=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3"))
        self._html(fig, "interactive", "network_graph_3d.html", "Training-set network 3-D")

    def rounds_3d_animation(self):
        """3-D PCA view with one frame per round: the training set growing (slider and Play)."""
        import plotly.graph_objects as go
        if not self.history:
            return
        P, ev = self._proj3()
        v = self.view
        fig = go.Figure()
        for ci, c in enumerate(self.codes):
            m_ = self.y[v] == c
            fig.add_trace(go.Scatter3d(x=P[v][m_, 0], y=P[v][m_, 1], z=P[v][m_, 2], mode="markers",
                                       name=self.names[ci], marker=dict(size=2, color=_color(ci), opacity=0.25)))
        n0 = len(fig.data)

        def tr(k):
            h = np.asarray(self.history[k], int)
            prev = set(self.history[k - 1]) if k else set()
            new = np.array([i for i in h if i not in prev and k > 0], int)
            return [go.Scatter3d(x=P[h, 0], y=P[h, 1], z=P[h, 2], mode="markers", name="training set",
                                 marker=dict(size=4.5, color=[_color(self._k(c)) for c in self.y[h]],
                                             line=dict(width=1, color="#191919"))),
                    go.Scatter3d(x=P[new, 0] if len(new) else [None], y=P[new, 1] if len(new) else [None],
                                 z=P[new, 2] if len(new) else [None], mode="markers", name="added in the round",
                                 marker=dict(size=8, symbol="diamond-open", color="#191919"))]
        for t in tr(0):
            fig.add_trace(t)
        labels = [f"R{k + 1}" for k in range(len(self.history))]
        fig.frames = [go.Frame(data=tr(k), traces=[n0, n0 + 1], name=labels[k]) for k in range(len(self.history))]
        fig.update_layout(height=780, template="plotly_white", title="Training set growing, round by round (PCA)",
                          scene=dict(xaxis_title=f"PC1 ({ev[0]:.0%})", yaxis_title=f"PC2 ({ev[1]:.0%})",
                                     zaxis_title=f"PC3 ({ev[2]:.0%})"),
                          sliders=[dict(active=0, x=0.1, len=0.88, steps=[
                              dict(method="animate", label=l, args=[[l], dict(mode="immediate", frame=dict(
                                  duration=0, redraw=True))]) for l in labels])],
                          updatemenus=[dict(type="buttons", x=0, y=0, direction="left", buttons=[
                              dict(label="▶ Play", method="animate",
                                   args=[None, dict(frame=dict(duration=700, redraw=True), fromcurrent=True)]),
                              dict(label="❚❚", method="animate", args=[[None], dict(mode="immediate")])])])
        self._html(fig, "interactive", "training_rounds_3d.html", "Training set by round (3-D)")

    def rounds_gif(self, max_rounds=30):
        """GIF of the rounds (matplotlib frames; Pillow writer)."""
        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation, PillowWriter
        if len(self.history) < 2:
            return
        P, ev = self._proj3()
        ks = np.unique(np.linspace(0, len(self.history) - 1, min(max_rounds, len(self.history))).astype(int))
        fig = plt.figure(figsize=(8, 6.5))
        ax = fig.add_subplot(111, projection="3d")

        def draw(k):
            ax.cla()
            h = np.asarray(self.history[k], int)
            for ci, c in enumerate(self.codes):
                m_ = self.y[self.view] == c
                ax.scatter(*P[self.view][m_].T, s=2, alpha=0.06, color=_color(ci))
                mt = self.y[h] == c
                ax.scatter(*P[h][mt].T, s=18, color=_color(ci), edgecolors="#191919", linewidths=0.3,
                           label=self.names[ci])
            ax.set_title(f"Round {k + 1}: {len(h)} training objects")
            ax.set(xlabel="PC1", ylabel="PC2", zlabel="PC3")
            ax.view_init(20, 30 + 4 * k)
            ax.legend(fontsize=7, frameon=False, loc="upper left")

        anim = FuncAnimation(fig, draw, frames=list(ks), interval=600)
        p = os.path.join(self.dirs["networks"], "adaptive_learning_evolution.gif")
        anim.save(p, writer=PillowWriter(fps=2))
        plt.close(fig)
        self.written.append(p)

    # ------------------------------------------------------------------ complex plane
    def complex_pages(self):
        rc = self.rec
        p = complex_space_animation(rc, os.path.join(self.dirs["complex_space"], "complex_space_rounds.html"),
                                    level="rounds")
        self.written.append(p)
        for lab in rc.available_rounds():
            p = complex_space_animation(rc, os.path.join(self.dirs["complex_space"],
                                                         f"complex_space_epochs_{lab}.html"),
                                        level="epochs", round_label=lab)
            self.written.append(p)

    # ------------------------------------------------------------------ index
    def index_page(self, extra_dirs=()):
        """One page linking every picture and page: here and in extra_dirs (e.g. the library's dashboards)."""
        files = list(dict.fromkeys(self.written))
        for d in extra_dirs:
            if d and os.path.isdir(d):
                for root, _, fs in os.walk(d):
                    for f in sorted(fs):
                        if f.endswith((".html", ".png", ".gif")) and not f.startswith("index"):
                            files.append(os.path.join(root, f))
        files = [f for f in dict.fromkeys(files) if os.path.exists(f) and not f.endswith("plotly.min.js")]
        groups = {}
        for f in files:
            groups.setdefault(os.path.basename(os.path.dirname(f)), []).append(f)
        name = getattr(self.a, "dataset_name", "") or ""
        parts = [f"<h1>CT-DBNN visualisations: {html.escape(str(name))}</h1>",
                 f"<p>{len(self.X):,} objects, {self.X.shape[1]} features, {len(self.codes)} classes; "
                 f"{len(self.history)} rounds; written {datetime.now():%Y-%m-%d %H:%M}. "
                 "Start with <b>complex_space</b>: the classes separating in the complex plane, by round and "
                 "epoch by epoch.</p>"]
        order = ["complex_space", "interactive", "performance", "sample_evolution", "distributions", "comparisons",
                 "networks"]
        for g in sorted(groups, key=lambda g: (order.index(g) if g in order else 99, g)):
            parts.append(f"<h2>{html.escape(g.replace('_', ' '))}</h2><div class='grid'>")
            for f in groups[g]:
                rel = os.path.relpath(f, self.out)
                nm = html.escape(os.path.basename(f))
                if f.endswith((".png", ".gif")):
                    parts.append(f"<a class='card' href='{html.escape(rel)}'><img src='{html.escape(rel)}'><span>{nm}</span></a>")
                else:
                    parts.append(f"<a class='card page' href='{html.escape(rel)}'><span>📄 {nm}</span></a>")
            parts.append("</div>")
        p = os.path.join(self.out, "index.html")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write("""<!DOCTYPE html><html><head><meta charset="utf-8"><title>CT-DBNN visualisations</title>
<style>body{font-family:system-ui,sans-serif;margin:20px 28px;color:#191919}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}
.card{display:block;border:1px solid #e2e2e2;border-radius:8px;padding:8px;text-decoration:none;color:#191919}
.card img{width:100%;height:170px;object-fit:contain;background:#fafafa}.card span{font-size:12px;display:block;margin-top:4px}
.page{display:flex;align-items:center;min-height:52px;background:#f5f8fd}</style></head><body>""" +
                     "\n".join(parts) + "</body></html>")
        return p
