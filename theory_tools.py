"""
theory_tools.py: figures for the theory part of CT_DBNN_Tutorials.ipynb.

Every figure is computed here, from formulas or from small runs of ct_dbnn.py, so the notebook's theory cells
stay short. Plotly figures with a slider or Play button are the dynamic illustrations.
"""
__version__ = "2026.12.24.4"

import contextlib
import io

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import ct_dbnn

BLUE, ORANGE, GREEN, GOLD, PINK = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
SERIES = [BLUE, ORANGE, GREEN, GOLD, PINK, "#008a17", "#8b5cf6"]


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _slider(frames, prefix, duration=500):
    steps = [dict(method="animate", label=str(f.name),
                  args=[[f.name], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                       transition=dict(duration=0))]) for f in frames]
    # buttons in one row above the plot, slider below it, legend under the slider
    return dict(
        sliders=[dict(active=0, steps=steps, currentvalue=dict(prefix=prefix), pad=dict(t=45), y=0, len=1, x=0)],
        updatemenus=[dict(type="buttons", direction="left", showactive=False, x=1, y=1.22, xanchor="right",
                          yanchor="bottom", pad=dict(r=0, t=0),
                          buttons=[dict(label="▶ Play", method="animate",
                                        args=[None, dict(frame=dict(duration=duration, redraw=True),
                                                         fromcurrent=True, transition=dict(duration=0))]),
                                   dict(label="❚❚ Pause", method="animate",
                                        args=[[None], dict(mode="immediate", frame=dict(duration=0))])])])


# ----------------------------------------------------------------------------------------------------------
# 1. Naive Bayes counts correlated evidence twice
# ----------------------------------------------------------------------------------------------------------
def naive_bayes_overcounting(mu=0.5, n_points=400, seed=0):
    """Two Gaussian classes with means (+mu, +mu) and (-mu, -mu), unit variances and correlation r between
    the two features in both classes. Along the diagonal x1 = x2 = t the exact log-odds is 4 mu t / (1 + r)
    and naive Bayes's (which multiplies the two one-feature likelihoods) is 4 mu t, whatever r: it counts
    the shared part of the evidence twice. Slider: r."""
    rs = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95]
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(2, n_points, 2))
    t = np.linspace(-3, 3, 121)
    nb = 1 / (1 + np.exp(-4 * mu * t))

    def traces(r):
        L = np.linalg.cholesky(np.array([[1, r], [r, 1]]))
        a, b = z[0] @ L.T + mu, z[1] @ L.T - mu
        exact = 1 / (1 + np.exp(-4 * mu * t / (1 + r)))
        return [go.Scatter(x=a[:, 0], y=a[:, 1], mode="markers", marker=dict(size=4, color=BLUE, opacity=0.5),
                           name="class A"),
                go.Scatter(x=b[:, 0], y=b[:, 1], mode="markers", marker=dict(size=4, color=ORANGE, opacity=0.5),
                           name="class B"),
                go.Scatter(x=t, y=t, mode="lines", line=dict(color="#555", dash="dot"), name="diagonal x1 = x2",
                           hoverinfo="skip"),
                go.Scatter(x=t, y=exact, mode="lines", line=dict(color="#222", width=3),
                           name="exact Bayes P(A | x)"),
                go.Scatter(x=t, y=nb, mode="lines", line=dict(color=PINK, width=3, dash="dash"),
                           name="naive Bayes P(A | x)")]

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=("the two features of both classes", "posterior along the diagonal"))
    tr = traces(rs[0])
    for i, g in enumerate(tr):
        fig.add_trace(g, row=1, col=1 if i < 3 else 2)
    frames = []
    for r in rs:
        tr = traces(r)
        frames.append(go.Frame(name=f"r = {r}", data=tr, traces=list(range(5)),
                               layout=dict(title=dict(text=f"within-class correlation r = {r}: naive Bayes's "
                                                           f"log-odds is ×{1 + r:.2f} the exact one"))))
    fig.frames = frames
    fig.update_xaxes(title_text="x1", range=[-4, 4], row=1, col=1)
    fig.update_yaxes(title_text="x2", range=[-4, 4], scaleanchor="x", row=1, col=1)
    fig.update_xaxes(title_text="t (the point x1 = x2 = t)", row=1, col=2)
    fig.update_yaxes(title_text="P(class A | x)", range=[0, 1], row=1, col=2)
    fig.update_layout(height=560, template="plotly_white", legend=dict(orientation="h", y=-0.42, x=0),
                      title=frames[0].layout.title.text, margin=dict(t=110, b=150),
                      **_slider(frames, "within-class correlation ", 900))
    return fig


# ----------------------------------------------------------------------------------------------------------
# 2. The likelihood tensor: one object lights one cell in every pair map
# ----------------------------------------------------------------------------------------------------------
def tensor_illustration(bins=8, obj=77):
    """Iris: the pair likelihood maps C_k(cell) of one class for all 4 x 4 feature pairs, with the cells that
    one object falls in marked. Returns (figure, model)."""
    from sklearn.datasets import load_iris
    d = load_iris()
    X, y = d.data, d.target
    names = ["sepal length", "sepal width", "petal length", "petal width"]
    with _quiet():
        m = ct_dbnn.ParallelCTDBNN({"parallel_processing": False, "resol": bins})
        m.compute_likelihoods_only(X, y, names)
    fn = m._normalize_features(m.preprocessor.transform_features(X[obj:obj + 1]))
    b = m._find_closest_bins_batch(fn)[0]
    k = int(m._encode_targets_to_k(m.preprocessor.transform_targets(y[obj:obj + 1]))[0])
    G = m.global_anti_net
    n = len(names)
    fig, axes = plt.subplots(n, n, figsize=(9.5, 9.5))
    for i in range(n):
        for l in range(n):
            ax = axes[i, l]
            C = G[i + 1, 1:bins + 1, l + 1, 1:bins + 1, k]
            C = np.where(C < 1e-3, np.nan, C)
            ax.imshow(C.T, origin="lower", cmap="Blues", vmin=0)
            ax.add_patch(plt.Rectangle((b[i] - 0.5, b[l] - 0.5), 1, 1, fill=False, ec=ORANGE, lw=2.5))
            ax.set_xticks([]); ax.set_yticks([])
            if i == n - 1:
                ax.set_xlabel(f"column l = {names[l]}", fontsize=8)
            if l == 0:
                ax.set_ylabel(f"row i = {names[i]}", fontsize=8)
            ax.set_title(f"pair ({names[i].split()[0][0]}{names[i].split()[1][0]}, "
                         f"{names[l].split()[0][0]}{names[l].split()[1][0]})", fontsize=8)
    fig.suptitle(f"Likelihood tensor L[i, b_i, l, b_l, k], class k = {d.target_names[y[obj]]}, {bins} bins per feature\n"
                 f"one map per feature pair (i, l): bin of feature i across, bin of feature l up\n"
                 f"orange: the cell flower #{obj} falls in; the diagonal maps (i = l) are naive Bayes's histograms",
                 fontsize=10)
    fig.tight_layout()
    return fig, m


# ----------------------------------------------------------------------------------------------------------
# 3. The model in ten lines of numpy
# ----------------------------------------------------------------------------------------------------------
def posterior_numpy(model, X, W=None):
    """The CT-DBNN posterior with orthogonal class vectors, written out: for every ordered feature pair (i, l)
    add log L(cell | k) + log W(cell, k), add the log prior once, normalise. Returns (n_objects, K)."""
    W = model.anti_wts if W is None else W
    fn = model._normalize_features(model.preprocessor.transform_features(X))
    b = model._find_closest_bins_batch(fn)
    mode, norm, logprior = model._likelihood_terms()
    G, n, K = model.global_anti_net, model.innodes, model.outnodes
    score = np.tile(logprior, (len(X), 1)).astype(float)
    for i in range(n):
        for l in range(n):
            cnt = G[i + 1, b[:, i] + 1, l + 1, b[:, l] + 1, 1:K + 1]
            lik = cnt / norm[i + 1, l + 1, 1:K + 1] if mode == 1 else cnt / np.maximum(
                G[i + 1, b[:, i] + 1, l + 1, b[:, l] + 1, 0:1], 1e-300)
            w = W[i + 1, b[:, i] + 1, l + 1, b[:, l] + 1, 1:K + 1]
            ok = (lik > 0) & (w > 0)
            score += np.where(ok, np.log(np.where(ok, lik, 1)) + np.log(np.where(ok, w, 1)), 0.0)
    score -= score.max(1, keepdims=True)
    P = np.exp(score)
    return P / P.sum(1, keepdims=True)


# ----------------------------------------------------------------------------------------------------------
# 4. Weights as prior shifts, epoch by epoch (two moons)
# ----------------------------------------------------------------------------------------------------------
def weights_as_priors(n=600, train=150, bins=10, noise=0.3, seed=0):
    """Two moons, two features: likelihoods from all n objects, weights trained on `train` of them. Per epoch:
    log(W_A / W_B) on the pair (x1, x2) cells (how far each cell's class prior has been shifted), and the
    posterior map that the model gives. Returns (figure, model, info)."""
    from sklearn.datasets import make_moons
    X, y = make_moons(n, noise=noise, random_state=seed)
    rng = np.random.default_rng(seed)
    tr = np.sort(rng.choice(n, train, replace=False))
    snaps = []
    with _quiet():
        m = ct_dbnn.ParallelCTDBNN({"parallel_processing": False, "resol": bins})
        m.compute_likelihoods_only(X, y, ["x1", "x2"])
        m.epoch_observer = lambda mod, ep, probs, acc, interf: snaps.append(
            (ep, mod.anti_wts.copy(), float(acc)))
        m.train(X[tr], y[tr])
    m.epoch_observer = None
    # grid in feature space, and the cell edges of the pair map
    g1 = np.linspace(X[:, 0].min() - 0.2, X[:, 0].max() + 0.2, 90)
    g2 = np.linspace(X[:, 1].min() - 0.2, X[:, 1].max() + 0.2, 70)
    GX = np.array([[a, c] for c in g2 for a in g1])
    with _quiet():
        P_final_lib = m.predict_proba(GX)
    P_final_np = posterior_numpy(m, GX)
    agree = float(np.abs(P_final_lib - P_final_np).max())
    with _quiet():
        fn = m._normalize_features(m.preprocessor.transform_features(GX))
    gb = m._find_closest_bins_batch(fn)
    kA, kB = [int(v) for v in m._encode_targets_to_k(m.preprocessor.transform_targets(np.array([0, 1])))]
    rest = np.setdiff1d(np.arange(n), tr)

    def frame(W):
        lw = np.log(W[1, gb[:, 0] + 1, 2, gb[:, 1] + 1, kA]) - np.log(W[1, gb[:, 0] + 1, 2, gb[:, 1] + 1, kB])
        P = posterior_numpy(m, GX, W)[:, kA - 1]
        return lw.reshape(len(g2), len(g1)), P.reshape(len(g2), len(g1))

    lims = max(1e-6, max(np.abs(frame(W)[0]).max() for _, W, _ in snaps))
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=("weight log-ratio log(W_A / W_B) on the (x1, x2) cells",
                                        "posterior P(A | x) and the training objects"))
    lw, P = frame(snaps[0][1])
    fig.add_trace(go.Heatmap(x=g1, y=g2, z=lw, colorscale="RdBu_r", zmin=-lims, zmax=lims,
                             colorbar=dict(x=0.44, len=0.8, title=dict(text="log W_A / W_B", side="right"))), 1, 1)
    fig.add_trace(go.Heatmap(x=g1, y=g2, z=P, colorscale=[[0, "#fde3d2"], [0.5, "#ffffff"], [1, "#d3e5fa"]],
                             zmin=0, zmax=1, showscale=False), 1, 2)
    fig.add_trace(go.Contour(x=g1, y=g2, z=P, contours=dict(start=0.5, end=0.5, coloring="none"),
                             line=dict(color="#222", width=2), showscale=False, hoverinfo="skip",
                             name="P = 0.5", showlegend=False), 1, 2)
    for cls, col, nm in [(0, BLUE, "class A (training)"), (1, ORANGE, "class B (training)")]:
        s = tr[y[tr] == cls]
        fig.add_trace(go.Scatter(x=X[s, 0], y=X[s, 1], mode="markers", name=nm,
                                 marker=dict(color=col, size=7, line=dict(color="white", width=1))), 1, 2)
    frames = []
    for ep, W, acc in snaps:
        lw, P = frame(W)
        frames.append(go.Frame(name=str(ep), data=[go.Heatmap(z=lw), go.Heatmap(z=P), go.Contour(z=P)],
                               traces=[0, 1, 2],
                               layout=dict(title=dict(text=f"epoch {ep}: training accuracy (leave-one-out) "
                                                           f"{acc:.3f}"))))
    fig.frames = frames
    for c_ in (1, 2):
        fig.update_xaxes(title_text="x1", row=1, col=c_)
        fig.update_yaxes(title_text="x2", row=1, col=c_)
    fig.update_layout(height=560, template="plotly_white",
                      title=f"epoch 0: training accuracy (leave-one-out) {snaps[0][2]:.3f}",
                      legend=dict(orientation="h", y=-0.4), margin=dict(t=110, b=150),
                      **_slider(frames, "epoch ", 600))
    info = {"epochs": len(snaps) - 1, "train": train, "objects": n, "bins": bins,
            "numpy_vs_library_max_difference": agree, "best_epoch": m.training_history.get("best_epoch"),
            "accuracy_per_epoch": [round(a, 3) for _, _, a in snaps]}
    with _quiet():
        info["remaining_accuracy"] = float((m.predict_counted(X[rest], y[rest]).astype(int) == y[rest]).mean())
    return fig, m, info


# ----------------------------------------------------------------------------------------------------------
# 5. Redundant features: what the weights correct, and what they do not
# ----------------------------------------------------------------------------------------------------------
def redundancy_experiment(n=1500, train=300, copies=3, bins=8, seed=1):
    """x1 (weak) and x2 (stronger) carry the class; then `copies` near-copies of x1 are added, so the product
    over feature pairs counts x1's evidence many times. Compares, on the remaining objects (leave-one-out):
    weights all 1 (the plain product: naive pair Bayes) against trained weights, with and without the copies.
    Returns (table rows, figure)."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    s = 2 * y - 1
    x1 = rng.normal(size=n) + 0.6 * s
    x2 = rng.normal(size=n) + 0.9 * s
    X = np.column_stack([x1, x2] + [x1 + rng.normal(0, 0.05, n) for _ in range(copies)])
    tr = np.sort(rng.choice(n, train, replace=False))
    rest = np.setdiff1d(np.arange(n), tr)
    rows, curves, pts = [], {}, {}
    for nf, label in [(2, "x1, x2"), (X.shape[1], f"x1, x2 + {copies} copies of x1")]:
        Xs = X[:, :nf]
        with _quiet():
            m = ct_dbnn.ParallelCTDBNN({"parallel_processing": False, "resol": bins})
            m.compute_likelihoods_only(Xs, y, [f"f{i}" for i in range(nf)])
            m.initialize_orthogonal_weights()
            P0 = m.predict_proba_counted(Xs[rest], y[rest])
            ev0 = m.evidence_orthogonality_on(Xs[rest], y[rest])
            m.train(Xs[tr], y[tr])
            P1 = m.predict_proba_counted(Xs[rest], y[rest])
            ev1 = m.evidence_orthogonality_on(Xs[rest], y[rest])
        k_true = m._encode_targets_to_k(m.preprocessor.transform_targets(y[rest])) - 1
        for P, w, ev in [(P0, "all 1 (plain product)", ev0), (P1, "trained (DBNN boosting)", ev1)]:
            pt = P[np.arange(len(rest)), k_true]
            rows.append({"features": label, "weights": w,
                         "accuracy, remaining data": round(float((P.argmax(1) == k_true).mean()), 3),
                         "mean -log P(true class)": round(float(-np.log(np.clip(pt, 1e-12, 1)).mean()), 3),
                         "share with P(max) > 0.99": round(float((P.max(1) > 0.99).mean()), 3),
                         "evidence |corr| R": round(ev["R"], 3) if ev else np.nan})
            pts[(label, w)] = pt
        curves[label] = [s_["accuracy"] for s_ in m.phase_history]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=("training accuracy (leave-one-out) per epoch",
                                        "remaining objects: right, and very sure"))
    for (label, c), col in zip(curves.items(), [BLUE, ORANGE]):
        fig.add_trace(go.Scatter(y=c, mode="lines+markers", name=label, line=dict(color=col)), 1, 1)
    xcat = [f"{r['features'].replace(' + ', '<br>+ ')}<br>weights {r['weights'].split(' (')[0]}" for r in rows]
    fig.add_trace(go.Bar(x=xcat, y=[r["accuracy, remaining data"] for r in rows], name="accuracy",
                         marker_color=GREEN, texttemplate="%{y:.3f}", textposition="outside"), 1, 2)
    fig.add_trace(go.Bar(x=xcat, y=[r["share with P(max) > 0.99"] for r in rows], name="share with P(max) > 0.99",
                         marker_color=PINK, texttemplate="%{y:.2f}", textposition="outside"), 1, 2)
    fig.update_layout(barmode="group", height=470, template="plotly_white", legend=dict(orientation="h", y=-0.42),
                      margin=dict(b=140))
    fig.update_xaxes(title_text="epoch", row=1, col=1)
    fig.update_yaxes(range=[0, 1.12], row=1, col=2)
    return rows, fig


# ----------------------------------------------------------------------------------------------------------
# 6. Class vectors in C^K: imposed (DFT) and learned
# ----------------------------------------------------------------------------------------------------------
def dft_class_vectors(K=5):
    """The imposed class vectors u_k[n] = exp(i theta_k n) / sqrt(K), theta_k = 2 pi (k - 1) / K: their phases on
    the unit circle, the components of each vector, and the Gram matrix |<u_j, u_k>| (the identity)."""
    theta = 2 * np.pi * np.arange(K) / K
    U = np.exp(1j * np.outer(theta, np.arange(K))) / np.sqrt(K)
    gram = np.abs(U.conj() @ U.T)
    fig = make_subplots(rows=1, cols=3, column_widths=[0.3, 0.4, 0.3], horizontal_spacing=0.08,
                        specs=[[{"type": "xy"}, {"type": "xy"}, {"type": "xy"}]],
                        subplot_titles=("class phases θ_k on the unit circle", "components u_k[n] (n = 0..K-1)",
                                        "|<u_j, u_k>|"))
    c = np.linspace(0, 2 * np.pi, 200)
    fig.add_trace(go.Scatter(x=np.cos(c), y=np.sin(c), mode="lines", line=dict(color="#bbb"), showlegend=False), 1, 1)
    for k in range(K):
        col = SERIES[k % len(SERIES)]
        fig.add_trace(go.Scatter(x=[0, np.cos(theta[k])], y=[0, np.sin(theta[k])], mode="lines+markers+text",
                                 text=["", f"class {k + 1}"], textposition="top center",
                                 line=dict(color=col, width=3), showlegend=False), 1, 1)
        for nn in range(K):
            z = U[k, nn] * np.sqrt(K)
            fig.add_trace(go.Scatter(x=[nn, nn + 0.35 * z.real], y=[k, k + 0.35 * z.imag], mode="lines",
                                     line=dict(color=col, width=3), showlegend=False), 1, 2)
    fig.add_trace(go.Heatmap(z=gram, x=[f"u{k + 1}" for k in range(K)], y=[f"u{k + 1}" for k in range(K)],
                             colorscale="Blues", zmin=0, zmax=1, showscale=False, texttemplate="%{z:.2f}"), 1, 3)
    fig.update_xaxes(range=[-1.4, 1.4], visible=False, row=1, col=1)
    fig.update_yaxes(range=[-1.4, 1.4], visible=False, scaleanchor="x", row=1, col=1)
    fig.update_xaxes(title_text="component n (each arrow: its phase)", row=1, col=2, dtick=1)
    fig.update_yaxes(title_text="class k", row=1, col=2, tickvals=list(range(K)),
                     ticktext=[str(k + 1) for k in range(K)])
    fig.update_yaxes(autorange="reversed", row=1, col=3)
    fig.update_layout(height=380, template="plotly_white", margin=dict(t=60))
    return fig


def learned_class_vectors(rate=0.05, train=40, bins=4, seed=0):
    """Wine with phase_mode='learned': random class vectors are rotated apart epoch by epoch. Frames: the
    class-overlap matrix mean |<u_j, u_k>| over feature pairs, and the orthogonality Omega and the cross-talk
    share rho per epoch. Returns (figure, model)."""
    from sklearn.datasets import load_wine
    X, y = load_wine(return_X_y=True)
    rng = np.random.default_rng(seed)
    tr = np.sort(np.concatenate([rng.choice(np.where(y == c)[0], train // 3, replace=False) for c in range(3)]))
    with _quiet():
        m = ct_dbnn.ParallelCTDBNN({"parallel_processing": False, "resol": bins, "phase_mode": "learned",
                                    "phase_learning_rate": rate, "phase_rate": rate, "phase_seed": seed})
        m.compute_likelihoods_only(X, y, [f"f{i}" for i in range(13)])
        m.train(X[tr], y[tr])
    h = m.phase_history
    K = m.outnodes
    om = [s["orthogonality"] for s in h]
    rho = [s["interference"] for s in h]
    lab = [f"class {k + 1}" for k in range(K)]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.42, 0.58], horizontal_spacing=0.12,
                        subplot_titles=("class overlap mean |<u_j, u_k>|", "Ω (1 = orthogonal) and ρ (cross-talk)"))
    fig.add_trace(go.Heatmap(z=h[0]["class_overlap"], x=lab, y=lab, zmin=0, zmax=1, colorscale="Blues",
                             showscale=False, texttemplate="%{z:.2f}"), 1, 1)
    fig.add_trace(go.Scatter(y=om, mode="lines+markers", name="Ω orthogonality", line=dict(color=BLUE)), 1, 2)
    fig.add_trace(go.Scatter(y=rho, mode="lines+markers", name="ρ cross-talk share", line=dict(color=ORANGE)), 1, 2)
    fig.add_trace(go.Scatter(x=[0], y=[om[0]], mode="markers", marker=dict(size=14, color="#222", symbol="circle-open"),
                             name="this epoch"), 1, 2)
    frames = [go.Frame(name=str(e), data=[go.Heatmap(z=np.asarray(s["class_overlap"], float)),
                                          go.Scatter(x=[e], y=[om[e]])], traces=[0, 3])
              for e, s in enumerate(h)]
    fig.frames = frames
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_xaxes(title_text="epoch", row=1, col=2)
    fig.update_layout(height=540, template="plotly_white", legend=dict(orientation="h", y=-0.6),
                      margin=dict(t=100, b=150), **_slider(frames, "epoch ", 300))
    return fig, m


# ----------------------------------------------------------------------------------------------------------
# 7. Objects in the complex plane
# ----------------------------------------------------------------------------------------------------------
def complex_plane(train=30, bins=4, seed=0, phase_mode="learned", rate=0.05):
    """Wine: after every epoch, each object x is placed at z(x) = sum_k P~_k(x) exp(i theta_k), with the
    tempered posterior P~ = softmax(log P / T), T = (number of features)^2 (the number of pair terms). A sure
    object of class k sits at exp(i theta_k); undecided objects sit near the centre. All 178 objects are
    shown, scored leave-one-out; the ringed ones are the training set. Returns (figure, model)."""
    from sklearn.datasets import load_wine
    X, y = load_wine(return_X_y=True)
    rng = np.random.default_rng(seed)
    tr = np.sort(np.concatenate([rng.choice(np.where(y == c)[0], train // 3, replace=False) for c in range(3)]))
    frames_P = []
    with _quiet():
        m = ct_dbnn.ParallelCTDBNN({"parallel_processing": False, "resol": bins, "phase_mode": phase_mode,
                                    "phase_learning_rate": rate, "phase_rate": rate, "phase_seed": seed})
        m.compute_likelihoods_only(X, y, [f"f{i}" for i in range(13)])
        fn_all = m._normalize_features(m.preprocessor.transform_features(X))
        b_all = m._find_closest_bins_batch(fn_all)
        k_all = m._encode_targets_to_k(m.preprocessor.transform_targets(y))
        m.epoch_observer = lambda mod, ep, probs, acc, interf: frames_P.append(
            (ep, mod._loo_eval(fn_all, b_all, k_all), float(acc)))
        m.train(X[tr], y[tr])
    m.epoch_observer = None
    K, T = m.outnodes, float(m.innodes ** 2)
    theta = 2 * np.pi * np.arange(K) / K
    is_tr = np.zeros(len(y), bool); is_tr[tr] = True

    def zpos(P):
        lp = np.log(np.clip(P, 1e-300, 1)) / T
        lp -= lp.max(1, keepdims=True)
        Pt = np.exp(lp); Pt /= Pt.sum(1, keepdims=True)
        return Pt @ np.exp(1j * theta)

    def traces(P):
        z = zpos(P)
        out = []
        for c in range(K):
            s = (k_all - 1) == c
            out.append(go.Scatter(x=z[s].real, y=z[s].imag, mode="markers", name=f"class {c + 1}",
                                  marker=dict(color=SERIES[c], size=np.where(is_tr[s], 11, 7),
                                              line=dict(color=np.where(is_tr[s], "#111", "white").tolist(),
                                                        width=np.where(is_tr[s], 2, 0.5).tolist()))))
        return out

    c = np.linspace(0, 2 * np.pi, 200)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.cos(c), y=np.sin(c), mode="lines", line=dict(color="#ccc"), showlegend=False,
                             hoverinfo="skip"))
    for k in range(K):
        fig.add_trace(go.Scatter(x=[1.12 * np.cos(theta[k])], y=[1.12 * np.sin(theta[k])], mode="text",
                                 text=[f"e^(iθ{k + 1})"], showlegend=False, hoverinfo="skip"))
    base = len(fig.data)
    for t_ in traces(frames_P[0][1]):
        fig.add_trace(t_)
    acc_rest = lambda P: float((P.argmax(1)[~is_tr] == (k_all - 1)[~is_tr]).mean())
    frames = [go.Frame(name=str(ep), data=traces(P), traces=list(range(base, base + K)),
                       layout=dict(title=dict(text=f"epoch {ep}: accuracy on the remaining {int((~is_tr).sum())} "
                                                   f"objects (leave-one-out) {acc_rest(P):.3f}")))
              for ep, P, a in frames_P]
    fig.frames = frames
    fig.update_xaxes(range=[-1.3, 1.3], visible=False)
    fig.update_yaxes(range=[-1.3, 1.3], visible=False, scaleanchor="x")
    fig.update_layout(height=640, width=660, template="plotly_white",
                      title=frames[0].layout.title.text, legend=dict(orientation="h", y=-0.2),
                      margin=dict(t=110, b=130), **_slider(frames, "epoch ", 500))
    return fig, m
