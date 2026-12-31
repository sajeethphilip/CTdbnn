"""
tutorial_tools.py: helpers for the CT-DBNN tutorials (CT_DBNN_Tutorials.ipynb)

  pick_bins / estimate_gb   choose a bin count that fits a memory budget
  RecordingCTDBNN           adaptive CT-DBNN that keeps a snapshot of every round for replay
  run_tutorial              one adaptive run with its replay, orthogonality dashboards and results
  replay_figure             the round-by-round replay (data map, accuracy, evidence orthogonality, training set)
  load_*                    the tutorial data sets (tables) and image sets
  images_to_features        image set -> class folders -> cdbnn autoencoder features
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

__version__ = "2026.12.31.3"

# ----------------------------------------------------------------------------------------- memory
# Peak memory of the adaptive wrapper, measured on Wine, breast cancer and digits: 6-10 times one float64
# likelihood tensor of (features+2)^2 x (bins+2)^2 x (classes+2) cells, plus about 0.35 GB for Python and
# the libraries. SAFETY uses the top of that range.
SAFETY = 10.0
BASE_GB = 0.35
BIN_CHOICES = (128, 96, 64, 48, 32, 24, 20, 16, 12, 10, 8, 6, 5, 4)


def tensor_gb(n_features, n_classes, bins, itemsize=8):
    return (n_features + 2) ** 2 * (bins + 2) ** 2 * (n_classes + 2) * itemsize / 1e9


def estimate_gb(n_features, n_classes, bins):
    return BASE_GB + SAFETY * tensor_gb(n_features, n_classes, bins)


def data_bins(class_count, per_cell=4):
    """Bins the data can fill: a feature pair has bins^2 cells, and a typical class (the median class size is
    passed in) should still have about `per_cell` objects per cell, so bins ~ sqrt(class_count / per_cell).
    The median rather than the smallest class: one rare class (51 late-type stars in 20,000 SDSS objects)
    would otherwise force the coarsest bins on every class. Finer bins leave most
    cells empty or holding one object, and the pair likelihoods turn into noise (XOR, 900 objects per class:
    accuracy 0.97 at 8 bins, 0.90 at 16, 0.68 at 32, 0.54 at 64)."""
    return max(BIN_CHOICES[-1], int(np.sqrt(max(class_count, 1) / per_cell)))


def pick_bins(n_features, n_classes, budget_gb, preferred=128, min_class_count=None, per_cell=4):
    """Largest bin count that (1) is at most `preferred`, (2) fits the memory budget and (3) the data can fill
    (see data_bins). Returns (bins, reason)."""
    cap, why = preferred, "preferred"
    if min_class_count is not None and data_bins(min_class_count, per_cell) < cap:
        cap, why = data_bins(min_class_count, per_cell), f"data: median class {min_class_count} objects"
    for b in BIN_CHOICES:
        if b <= cap and estimate_gb(n_features, n_classes, b) <= budget_gb:
            return b, (why if b == max(c for c in BIN_CHOICES if c <= cap) else "memory budget")
    return BIN_CHOICES[-1], "memory budget"


# ----------------------------------------------------------------------------------------- colours
# Categorical slots (validated light-mode palette), then two greys for classes 9 and 10. With more than
# ten classes the map colours points by right/wrong instead of by class.
CLASS_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
                "#5f5f5f", "#a8a8a8"]
RIGHT, WRONG = "#257de0", "#ec4647"


@contextlib.contextmanager
def quiet(log_path="tutorial_run.log"):
    """The library prints a lot; send it to a log file instead."""
    with open(log_path, "a") as f, contextlib.redirect_stdout(f):
        yield


def _import_ctdbnn():
    import ct_dbnn  # noqa: F401
    import adaptive_ctdbnn as A
    return A


# ----------------------------------------------------------------------------------------- recorder
def make_recorder_class():
    A = _import_ctdbnn()

    class RecordingCTDBNN(A.AdaptiveCTDBNN):
        """Adaptive CT-DBNN that stores, after every round, what the replay needs: the training set, the
        round's accuracies and evidence orthogonality, the predicted class of every displayed object and,
        for a 2-D map, of every grid point. Pool objects are scored leave-one-out (their own counts removed
        from the likelihoods) and held-out objects as they are, so the map shows honest predictions."""
        view_rows = None          # row indices of X_full to show on the map
        grid = None               # (n_grid, n_features) rows for the decision map, other features missing

        def _record_phase_round(self, label, test_accuracy, X_pool=None, y_pool=None):
            super()._record_phase_round(label, test_accuracy, X_pool, y_pool)
            try:
                self._capture(label)
            except Exception as e:          # the replay is optional; never stop the training for it
                print(f"replay capture failed in {label}: {e}")

        def _capture(self, label):
            if not hasattr(self, "replay"):
                self.replay = []
            X, y = np.asarray(self.X_full, float), np.asarray(self.y_full, float)
            v = np.asarray(self.view_rows if self.view_rows is not None else np.arange(len(X)), int)
            hold = np.zeros(len(X), bool)
            hold[list(self.holdout_indices or [])] = True
            pred = np.empty(len(v))
            h = hold[v]
            if h.any():
                pred[h] = np.asarray(self.model.predict(X[v[h]]), float)
            if (~h).any():
                pred[~h] = np.asarray(self._pool_predict(X[v[~h]], y[v[~h]]), float)
            snap = self.phase_round_history[-1] if self.phase_round_history else {}
            rec = {"label": label,
                   "stats": dict(self.round_stats[-1]) if self.round_stats else {},
                   "evidence_R": snap.get("evidence_R"), "evidence_R_pool": snap.get("evidence_R_pool"),
                   "orthogonality": snap.get("orthogonality"), "interference": snap.get("interference"),
                   "train_idx": np.asarray(self.training_indices, int).copy(),
                   "pred_view": pred}
            if self.grid is not None:
                rec["pred_grid"] = np.asarray(self.model.predict(self.grid), float)
            self.replay.append(rec)

    return RecordingCTDBNN


# ----------------------------------------------------------------------------------------- one run
class TutorialResult:
    pass


def module_defaults():
    """The settings adaptive_ctdbnn.py uses (window and command line): one source for the notebook too."""
    A = _import_ctdbnn()
    return dict(A.ADAPTIVE_DEFAULTS), dict(A.CORE_DEFAULTS)


def run_tutorial(name, df, target, features=None, *, budget_gb=2.5, bins=None, preferred_bins=None,
                 min_bins=None, rounds=None, per_round=None, initial_per_class=None, patience=None,
                 max_epochs=None, phase_mode="imposed", map_features=None, grid_n=60, view_max=2500, holdout=0.0,
                 seed=42, out_dir="tutorial_outputs", backend="auto", image_folder=None, features_csv=None,
                 save_model=True, log=print):
    """Adaptive CT-DBNN on df[features] -> df[target], recording every round, with the same settings and the
    same steps as adaptive_ctdbnn.py (window or command line): settings left None take the module's defaults
    (T.module_defaults()), and the bins are the module's 128, raised for images to ceil(sqrt(pixels per image)).
    Only the memory budget can lower them, and the log then says that the module would use more.
    image_folder / features_csv (images): the folder and the feature table made by dbnn_models.
    extract_image_features, as in the module, so that the run makes the PDF mosaics and the saved model predicts
    new images with the saved extractor. Returns a TutorialResult with the model (.am), the replay
    (.am.replay), the display rows, the map coordinates, the output folder and the equivalent command (.command)."""
    AD, CD = module_defaults()
    rounds = AD["max_adaptive_rounds"] if rounds is None else rounds
    per_round = AD["max_samples_per_round"] if per_round is None else per_round
    initial_per_class = AD["initial_samples_per_class"] if initial_per_class is None else initial_per_class
    patience = AD["patience"] if patience is None else patience
    max_epochs = CD["max_epochs"] if max_epochs is None else max_epochs
    preferred_bins = CD["resol"] if preferred_bins is None else preferred_bins
    features = list(features or [c for c in df.columns if c != target])
    df = df[features + [target]].copy()
    df = df[df[features].notna().any(axis=1) & df[target].notna()].reset_index(drop=True)
    n, K = len(features), df[target].nunique()
    min_count = int(df[target].value_counts().median() * (1 - holdout))   # all objects are counted (holdout 0)
    module_bins = None
    if bins is None:
        # the module's rule: its default bins, raised for images to the floor ceil(sqrt(pixels per image))
        module_bins = max(int(preferred_bins), int(min_bins or 0))
        bins = module_bins
        why = ("the module's default" if bins == preferred_bins else
               f"the image floor ceil(sqrt(N)) = {int(min_bins)}")
        if estimate_gb(n, K, bins) > budget_gb:
            fit = [b for b in range(bins, 3, -1) if estimate_gb(n, K, b) <= budget_gb]
            b2 = fit[0] if fit else 8
            log(f"{name}: {bins} bins (what adaptive_ctdbnn.py uses) need about {estimate_gb(n, K, bins):.1f} GB, over "
                f"the {budget_gb} GB budget (MEMORY_GB); using {b2} bins, so this run is NOT the module's. Raise "
                f"MEMORY_GB (a high-RAM or GPU runtime) to match it.")
            bins, why = b2, "the memory budget (below the module's bins)"
        per = min_count / bins ** 2
        if per < 1:
            log(f"   note: {bins} bins leave about {per:.2f} objects of a median class per pair cell; adaptive "
                f"learning adds the objects it needs (bin_scan(...) shows the effect of the bins on these data).")
    else:
        why = "set by hand"
    est = estimate_gb(n, K, bins)
    log(f"{name}: {len(df):,} objects, {n} features, {K} classes (median class {min_count} counted) -> {bins} bins "
        f"per feature, limited by {why}; estimated peak memory {est:.2f} GB (budget {budget_gb} GB)")
    out = os.path.join(out_dir, name)
    os.makedirs(out, exist_ok=True)
    csv = os.path.join(out, f"{name}_input.csv")
    df.to_csv(csv, index=False)

    Rec = make_recorder_class()
    # the configuration as adaptive_ctdbnn.py's command line builds it: core settings at the top level (and
    # copied into the core model), adaptive settings under 'adaptive_learning'
    core = {"resol": int(bins), "max_epochs": int(max_epochs), "backend": backend, "phase_mode": phase_mode,
            "likelihood_form": "class_conditional"}
    adaptive = {"max_adaptive_rounds": rounds, "max_samples_per_round": per_round,
                "initial_samples_per_class": initial_per_class, "patience": patience,
                "min_improvement": AD["min_improvement"], "holdout_fraction": holdout}
    cfg = dict(core, parallel_processing=False, random_state=seed, adaptive_learning=adaptive)
    t0 = time.time()
    with quiet(os.path.join(out, "run.log")):
        am = Rec(f"tut_{name}", cfg)
        am.model.config.update(core)
        am.visualizer.output_dir = os.path.join(out, "visualizations")
        if image_folder and features_csv:            # as the module does for image features
            import image_features as _IF
            pipe = _IF.pipeline_for(features_csv)
            am.image_pipeline_path = os.path.abspath(pipe) if pipe else None
            files = features_csv[:-4] + "_files.csv"
            if os.path.exists(files):
                files_out = os.path.join(out, f"{name}_input_files.csv")
                import shutil
                shutil.copyfile(files, files_out)
                am.image_files_csv, am.image_root = os.path.abspath(files_out), os.path.abspath(image_folder)
        am.load_and_preprocess_data(csv, target_column=target)
        X = np.asarray(am.X_full, float)
        rng = np.random.default_rng(seed)
        rows = np.arange(len(X))
        if len(rows) > view_max:                       # a stratified sample of objects for the map
            yv = np.asarray(am.y_full)
            keep = []
            for c in np.unique(yv):
                idx = rows[yv == c]
                keep.extend(rng.choice(idx, max(1, int(round(view_max * len(idx) / len(rows)))), replace=False))
            rows = np.sort(np.array(keep, int))
        am.view_rows = rows
        res = TutorialResult()
        res.map_kind, res.grid_axes = "pca", None
        if map_features and len(map_features) == 2 and all(f in am.feature_names for f in map_features):
            j = [list(am.feature_names).index(f) for f in map_features]
            miss = float(am.model.config.get("missing_value_placeholder", -99999))
            col = [X[:, k][X[:, k] != miss] for k in j]
            lo = [np.nanpercentile(c, 0.5) for c in col]
            hi = [np.nanpercentile(c, 99.5) for c in col]
            pad = [0.05 * (h - l) for l, h in zip(lo, hi)]
            gx = np.linspace(lo[0] - pad[0], hi[0] + pad[0], grid_n)
            gy = np.linspace(lo[1] - pad[1], hi[1] + pad[1], grid_n)
            G = np.full((grid_n * grid_n, len(am.feature_names)), miss)
            gg = np.meshgrid(gx, gy)
            G[:, j[0]], G[:, j[1]] = gg[0].ravel(), gg[1].ravel()
            am.grid = G
            res.map_kind, res.grid_axes, res.map_cols = "features", (gx, gy), j
        am.adaptive_learn()
        if save_model:
            os.makedirs(os.path.join(out, "Models"), exist_ok=True)
            am.save_model(os.path.join(out, "Models", f"{name}.bin"))
    res.seconds = time.time() - t0
    res.model_file = os.path.join(out, "Models", f"{name}.bin") if save_model else None
    res.module_bins, res.matches_module = module_bins, (module_bins is None or module_bins == bins)
    src = f"--csv {features_csv or csv} --target {target}"
    res.command = (f"python adaptive_ctdbnn.py {src} --bins {bins} --rounds {rounds} --patience {patience} "
                   f"--samples-per-round {per_round} --initial-per-class {initial_per_class} --max-epochs {max_epochs}")
    res.name, res.am, res.out, res.bins, res.features, res.target = name, am, out, bins, am.feature_names, target
    res.view_rows, res.estimate_gb = am.view_rows, est
    res.map_features = map_features if res.map_kind == "features" else None
    Xv = np.asarray(am.X_full, float)[am.view_rows]
    if res.map_kind == "pca":
        miss = float(am.model.config.get("missing_value_placeholder", -99999))
        Z = np.where(Xv == miss, np.nan, Xv)
        Z = (Z - np.nanmean(Z, 0)) / (np.nanstd(Z, 0) + 1e-12)
        Z = np.nan_to_num(Z)
        U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        res.map_xy = U[:, :2] * S[:2]
        res.map_labels = (f"PC1 ({S[0] ** 2 / (S ** 2).sum():.0%} of variance)",
                          f"PC2 ({S[1] ** 2 / (S ** 2).sum():.0%})")
    else:
        res.map_xy = Xv[:, res.map_cols]
        res.map_labels = tuple(map_features)
    res.class_codes = sorted(am.class_labels)
    res.class_names = [str(am.class_labels[c]) for c in res.class_codes]
    n_rounds = len(getattr(am, "replay", []))
    best = getattr(am, "best_round", None)
    why = getattr(am, "stop_reason", None)
    log(f"   {n_rounds} rounds of up to {rounds} in {res.seconds:.0f} s"
        + (f" (stopped: {why})" if why else "") + f"; best round R{best} with "
        f"{len(am.best_training_indices)} training objects")
    return res


def bin_scan(df, target, bins_list, features=None, seed=42, backend="auto", rounds=None, per_round=None,
             initial_per_class=None, patience=None, workdir="tutorial_outputs/bin_scan"):
    """How fine a grid the data can support, judged by CT-DBNN's own adaptive protocol: one adaptive run per bin
    count (likelihoods from all objects, adaptive training set), scored on the remaining objects, each with its own
    count left out. No cross-validation: the remaining objects' labels never train the weights. With enough rounds
    the remaining accuracy reaches 1 at any bin count (failures keep moving into training), so read it with the
    number of training objects it took."""
    import contextlib, io
    import adaptive_ctdbnn as A
    AD, CD = module_defaults()                     # None: the module's settings
    rounds = AD["max_adaptive_rounds"] if rounds is None else rounds
    per_round = AD["max_samples_per_round"] if per_round is None else per_round
    initial_per_class = AD["initial_samples_per_class"] if initial_per_class is None else initial_per_class
    patience = AD["patience"] if patience is None else patience
    features = list(features or [c for c in df.columns if c != target])
    d = df[features + [target]].dropna(subset=[target]).reset_index(drop=True)
    os.makedirs(workdir, exist_ok=True)
    path = os.path.abspath(os.path.join(workdir, "bin_scan_input.csv"))
    d.to_csv(path, index=False)
    n_med = float(d[target].value_counts().median())
    rows = []
    for nb in bins_list:
        cfg = {"parallel_processing": False, "backend": backend, "resol": int(nb), "max_adaptive_rounds": rounds,
               "max_samples_per_round": per_round, "initial_samples_per_class": initial_per_class,
               "patience": patience, "holdout_fraction": 0.0, "random_state": seed, "epoch_capture": "off",
               "reuse_label_map": False, "enable_visualization": False}
        here = os.getcwd()
        try:
            os.chdir(workdir)
            with contextlib.redirect_stdout(io.StringIO()), quiet():
                am = A.AdaptiveCTDBNN(f"binscan_{nb}", cfg)
                am.load_and_preprocess_data(path, target_column=target)
                am.adaptive_learn()
                X, y = np.asarray(am.X_full, float), np.asarray(am.y_full, float)
                P = am.model.predict_proba_counted(X, y)
        finally:
            os.chdir(here)
        codes = np.asarray(sorted(np.unique(y)), float)
        rem = np.ones(len(y), bool)
        rem[np.asarray(am.best_training_indices, int)] = False
        acc = float(np.mean(codes[P.argmax(1)][rem] == y[rem]))
        rows.append({"bins": nb, "accuracy, remaining data (adaptive, leave-one-out)": round(acc, 4),
                     "training objects": int((~rem).sum()),
                     "median class: objects per pair cell": round(n_med / nb ** 2, 2)})
    return pd.DataFrame(rows).set_index("bins")


def release(res):
    """Free the large arrays of a finished run (the likelihood tensor and weights): the model is saved on disk
    (res.model_file) and the tables and figures are already made. Keeps memory flat over many runs."""
    import gc
    m = getattr(getattr(res, "am", None), "model", None)
    for attr in ("global_anti_net", "anti_wts", "complex_weights", "training_features_norm", "global_anti_net_t",
                 "_lh_cache", "binned_cache"):
        if m is not None and hasattr(m, attr):
            try:
                setattr(m, attr, None)
            except Exception:
                pass
    am = getattr(res, "am", None)
    if am is not None:
        for attr in ("recorder", "grid"):
            if hasattr(am, attr):
                setattr(am, attr, None)
    gc.collect()


def round_table(res):
    rows = []
    for r in res.am.replay:
        s = r["stats"]
        rows.append({"round": r["label"], "training objects": s.get("training_size"),
                     "training accuracy": s.get("train_accuracy"),
                     "remaining data (leave-one-out)": s.get("pool_accuracy"),
                     "evidence |corr|, training set": r.get("evidence_R"),
                     "evidence |corr|, pool": r.get("evidence_R_pool")})
    return pd.DataFrame(rows).set_index("round").round(4)


def test_rows(res):
    """The remaining data: objects not in the final training set (or the held-out share, if one was set)."""
    am = res.am
    if len(am.holdout_indices or []):
        return np.asarray(am.holdout_indices, int), "held-out objects"
    tr = set(int(i) for i in am.best_training_indices)
    return np.array([i for i in range(len(am.X_full)) if i not in tr], int), "remaining objects"


def final_results(res):
    """Confusion matrix and recall per class of the final model on the remaining data, each object scored
    leave-one-out (they are in the likelihood counts, which come from all the data)."""
    am = res.am
    X, y = np.asarray(am.X_full, float), np.asarray(am.y_full, float)
    h, _ = test_rows(res)
    with quiet(os.path.join(res.out, "run.log")):
        p = (np.asarray(am.model.predict(X[h]), float) if len(am.holdout_indices or [])
             else np.asarray(am._pool_predict(X[h], y[h]), float))
    names = res.class_names
    codes = [float(c) for c in res.class_codes]
    cm = pd.crosstab(pd.Categorical([names[codes.index(v)] for v in y[h]], names),
                     pd.Categorical([names[codes.index(v)] if v in codes else "?" for v in p], names),
                     rownames=["true"], colnames=["predicted"], dropna=False)
    rec = pd.Series(p == y[h]).groupby([names[codes.index(v)] for v in y[h]]).mean().reindex(names)
    return float(np.mean(p == y[h])), cm, rec


# ----------------------------------------------------------------------------------------- replay
def replay_figure(res, title=None, height=640):
    """Round-by-round replay: data map (training set, objects added in the round, honest predictions and,
    for two chosen features, the decision regions), accuracy, evidence orthogonality, training set by class.
    Use the slider or Play."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    am, R = res.am, res.am.replay
    names, codes = res.class_names, [float(c) for c in res.class_codes]
    K = len(names)
    by_class = K <= len(CLASS_COLORS)
    ccol = {c: CLASS_COLORS[i % len(CLASS_COLORS)] for i, c in enumerate(codes)}
    y = np.asarray(am.y_full, float)
    v = np.asarray(res.view_rows, int)
    yv = y[v]
    pos = {r: i for i, r in enumerate(v)}
    xy = res.map_xy
    labels = [r["label"] for r in R]
    rounds = np.arange(1, len(R) + 1)
    acc_tr = [r["stats"].get("train_accuracy", np.nan) for r in R]
    acc_ho = [r["stats"].get("holdout_accuracy", np.nan) for r in R]
    has_hold = bool(np.isfinite(acc_ho).any())
    acc_po = [r["stats"].get("pool_accuracy", np.nan) for r in R]
    ev_tr = [r.get("evidence_R") if r.get("evidence_R") is not None else np.nan for r in R]
    ev_po = [r.get("evidence_R_pool") if r.get("evidence_R_pool") is not None else np.nan for r in R]

    fig = make_subplots(rows=3, cols=2, column_widths=[0.56, 0.44], horizontal_spacing=0.09,
                        vertical_spacing=0.13,
                        specs=[[{"rowspan": 3}, {}], [None, {}], [None, {}]],
                        subplot_titles=("", "Accuracy after each round",
                                        "Evidence |corr| between feature pairs, per round (0 = orthogonal)",
                                        "Training set by class (dark: added this round)"))

    def map_traces(k):
        r = R[k]
        tr = []
        if res.map_kind == "features" and "pred_grid" in r:
            gx, gy = res.grid_axes
            z = np.array([codes.index(c) if c in codes else np.nan for c in r["pred_grid"]], float)
            z = z.reshape(len(gy), len(gx))
            if by_class:
                cs = []
                for i in range(K):
                    cs += [[i / K, ccol[codes[i]]], [(i + 1) / K, ccol[codes[i]]]]
                tr.append(go.Heatmap(x=gx, y=gy, z=z + 0.5, zmin=0, zmax=K, colorscale=cs, opacity=0.22,
                                     showscale=False, hoverinfo="skip"))
            else:
                tr.append(go.Heatmap(x=gx, y=gy, z=z, showscale=False, opacity=0.2, hoverinfo="skip",
                                     colorscale="Greys"))
        else:
            tr.append(go.Heatmap(x=[0], y=[0], z=[[np.nan]], showscale=False, hoverinfo="skip"))
        ok = r["pred_view"] == yv
        col = [ccol[c] for c in yv] if by_class else [RIGHT if o else WRONG for o in ok]
        sym = np.where(ok, "circle", "x-thin-open")
        tr.append(go.Scattergl(x=xy[:, 0], y=xy[:, 1], mode="markers", showlegend=False,
                               marker=dict(size=np.where(ok, 5, 9), color=col, symbol=sym,
                                           opacity=np.where(ok, 0.5, 1.0).tolist(),
                                           line=dict(width=2, color=col)),
                               hoverinfo="skip"))
        tset = [pos[i] for i in r["train_idx"] if i in pos]
        prev = set(R[k - 1]["train_idx"].tolist()) if k > 0 else set()
        new = [pos[i] for i in r["train_idx"] if i in pos and i not in prev and k > 0]
        tr.append(go.Scatter(x=xy[tset, 0], y=xy[tset, 1], mode="markers", name="training set",
                             marker=dict(size=9, color=[ccol[c] for c in yv[tset]] if by_class else "#191919",
                                         line=dict(width=1.5, color="#191919")), hoverinfo="skip"))
        tr.append(go.Scatter(x=xy[new, 0], y=xy[new, 1], mode="markers", name="added this round",
                             marker=dict(size=16, symbol="star", color="rgba(0,0,0,0)",
                                         line=dict(width=2, color="#191919")), hoverinfo="skip"))
        return tr

    def side_traces(k):
        r = R[k]
        x = rounds[k]
        cur_acc = go.Scatter(x=[x, x], y=[-1, 2], mode="lines", line=dict(color="#8a8a8a", dash="dot"),
                             showlegend=False, hoverinfo="skip")
        hi = np.nanmax([np.nanmax(ev_tr), np.nanmax(ev_po), 0.05]) if len(R) else 1
        cur_ev = go.Scatter(x=[x, x], y=[0, hi * 1.05], mode="lines", line=dict(color="#8a8a8a", dash="dot"),
                            showlegend=False, hoverinfo="skip")
        yt = y[r["train_idx"]]
        prev = set(R[k - 1]["train_idx"].tolist()) if k > 0 else set()
        added = np.array([i not in prev for i in r["train_idx"]]) if k > 0 else np.zeros(len(yt), bool)
        old_n = [int(((yt == c) & ~added).sum()) for c in codes]
        new_n = [int(((yt == c) & added).sum()) for c in codes]
        b1 = go.Bar(x=names, y=old_n, marker_color="#8fb8e8", name="already in", showlegend=False)
        b2 = go.Bar(x=names, y=new_n, marker_color="#257de0", name="added this round", showlegend=False)
        return [cur_acc, cur_ev, b1, b2]

    # static traces: curves (drawn once)
    curves = [(acc_tr, "training set (leave-one-out)", "#8a8a8a", "dash"),
              (acc_po, "remaining data (leave-one-out)", "#257de0", None)]
    if has_hold:
        curves.append((acc_ho, "held-out share (never counted)", "#f47230", None))
    for ys, nm, c, d in curves:
        fig.add_trace(go.Scatter(x=rounds, y=ys, mode="lines+markers", name=nm, legendgroup="acc",
                                 line=dict(color=c, dash=d), marker=dict(size=4)), row=1, col=2)
    for ys, nm, c in [(ev_tr, "evidence |corr|, training set", "#00b894"), (ev_po, "evidence |corr|, pool", "#6a4ce2")]:
        fig.add_trace(go.Scatter(x=rounds, y=ys, mode="lines+markers", name=nm, line=dict(color=c),
                                 marker=dict(size=4)), row=2, col=2)
    if by_class:
        for c, nm in zip(codes, names):
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=nm, legendgroup="cls",
                                     marker=dict(size=8, color=ccol[c])), row=1, col=1)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="misclassified (x)",
                             marker=dict(size=8, symbol="x-thin-open", color="#191919", line=dict(width=1.5))),
                  row=1, col=1)
    n_static = len(fig.data)

    for t in map_traces(0):                     # opens at the first round; Play runs forward
        fig.add_trace(t, row=1, col=1)
    st = side_traces(0)
    fig.add_trace(st[0], row=1, col=2)
    fig.add_trace(st[1], row=2, col=2)
    fig.add_trace(st[2], row=3, col=2)
    fig.add_trace(st[3], row=3, col=2)
    dyn = list(range(n_static, len(fig.data)))

    frames = []
    for k in range(len(R)):
        s = R[k]["stats"]
        frames.append(go.Frame(data=map_traces(k) + side_traces(k), traces=dyn, name=labels[k],
                               layout=dict(title_text=(title or res.name) +
                                           f"  |  {labels[k]}: {s.get('training_size')} training objects, "
                                           f"accuracy on the remaining data {s.get('pool_accuracy', np.nan):.3f}")))
    fig.frames = frames
    steps = [dict(method="animate", label=l, args=[[l], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                             transition=dict(duration=0))]) for l in labels]
    fig.update_layout(
        height=height, barmode="stack", template="plotly_white",
        title_text=(title or res.name) + f"  |  {labels[0]}", title_font_size=15, title_y=0.985,
        legend=dict(orientation="h", x=0, y=0.955, yanchor="top", yref="container", font=dict(size=11),
                    traceorder="normal"),
        margin=dict(l=60, r=20, t=110, b=120),
        sliders=[dict(active=0, steps=steps, x=0.12, len=0.88, y=-0.06, yanchor="top",
                      currentvalue=dict(prefix="round ", font=dict(size=12)))],
        updatemenus=[dict(type="buttons", x=0.0, y=-0.06, xanchor="left", yanchor="top", direction="left",
                          buttons=[dict(label="▶ Play", method="animate",
                                        args=[None, dict(frame=dict(duration=700, redraw=True), fromcurrent=True,
                                                         transition=dict(duration=0))]),
                                   dict(label="❚❚", method="animate",
                                        args=[[None], dict(mode="immediate", frame=dict(duration=0))])])])
    fig.update_xaxes(title_text=res.map_labels[0], row=1, col=1)
    fig.update_yaxes(title_text=res.map_labels[1], row=1, col=1)
    lo = np.nanmin([np.nanmin(acc_tr), np.nanmin(acc_po)] + ([np.nanmin(acc_ho)] if has_hold else []))
    lo = max(0.0, np.floor((lo - 0.03) * 20) / 20)
    fig.update_yaxes(range=[lo, 1.01], row=1, col=2)
    for r_ in (1, 2):
        fig.update_xaxes(tickvals=list(rounds), ticktext=labels, row=r_, col=2)
    fig.update_yaxes(title_text="objects", row=3, col=2)
    if res.map_kind == "features":
        gx, gy = res.grid_axes
        fig.update_xaxes(range=[gx[0], gx[-1]], row=1, col=1)
        fig.update_yaxes(range=[gy[0], gy[-1]], row=1, col=1)
    return fig


def orthogonalisation_figure(res, level="epochs", round_label=None, height=560):
    """How the evidence of the feature pairs turns orthogonal, replayed epoch by epoch inside one round
    (level 'epochs', default the best round) or round by round (level 'rounds').
      left: mean |corr| between the evidence of feature pairs, per feature (0 = conditionally independent)
      right, top: |corr| over all pairs, pairs sharing a feature, disjoint pairs; and accuracy
      right, bottom: overlap of the class vectors (identity = orthogonal classes; changes only when
                     phase_mode is 'learned')"""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    am = res.am
    if level == "rounds":
        snaps = [s for s in am.phase_round_history if s.get("evidence_feature_matrix") is not None]
        xs = [s.get("label") for s in snaps]
        acc_name = "accuracy on the remaining data"
        what = "after each round"
    else:
        if round_label is None:
            round_label = f"R{am.best_round}" if f"R{am.best_round}" in am.phase_epoch_histories \
                else list(am.phase_epoch_histories)[-1]
        snaps = [s for s in am.phase_epoch_histories[round_label] if s.get("evidence_feature_matrix") is not None]
        xs = [f"epoch {s.get('epoch', i)}" for i, s in enumerate(snaps)]
        acc_name = "training accuracy"
        what = f"epoch by epoch in round {round_label}"
    if not snaps:
        raise ValueError("no orthogonality snapshots")
    feats = [str(f) if len(str(f)) <= 16 else str(f)[:15] + "…" for f in am.feature_names]
    names = res.class_names
    x = np.arange(len(snaps))
    R = [s.get("evidence_R", np.nan) for s in snaps]
    Rs = [s.get("evidence_R_shared", np.nan) for s in snaps]
    Rd = [s.get("evidence_R_disjoint", np.nan) for s in snaps]
    A = [s.get("accuracy", np.nan) for s in snaps]
    vmax = float(np.nanmax([np.nanmax(np.abs(s["evidence_feature_matrix"])) for s in snaps]))
    fig = make_subplots(rows=2, cols=2, column_widths=[0.5, 0.5], horizontal_spacing=0.14, vertical_spacing=0.16,
                        specs=[[{"rowspan": 2}, {}], [None, {}]],
                        subplot_titles=("Evidence |corr| between feature pairs, by feature",
                                        "Orthogonality and accuracy", "Class-vector overlap"))
    fig.add_trace(go.Scatter(x=x, y=R, name="|corr|, all pairs", line=dict(color="#00b894")), row=1, col=2)
    fig.add_trace(go.Scatter(x=x, y=Rs, name="|corr|, pairs sharing a feature", line=dict(color="#6a4ce2", dash="dot")),
                  row=1, col=2)
    fig.add_trace(go.Scatter(x=x, y=Rd, name="|corr|, disjoint pairs", line=dict(color="#f2a600", dash="dash")),
                  row=1, col=2)
    fig.add_trace(go.Scatter(x=x, y=A, name=acc_name, line=dict(color="#257de0")), row=1, col=2)
    n_static = len(fig.data)

    def dyn(k):
        s = snaps[k]
        M = np.abs(np.asarray(s["evidence_feature_matrix"], float))
        C = np.abs(np.asarray(s.get("class_overlap", np.eye(len(names))), float))
        return [go.Heatmap(z=M, x=feats, y=feats, zmin=0, zmax=vmax, colorscale="Blues", showscale=True,
                           colorbar=dict(x=0.43, len=0.9, thickness=10, title="|corr|"),
                           text=np.round(M, 2), texttemplate="%{text}" if len(feats) <= 12 else None),
                go.Scatter(x=[k, k], y=[-0.05, 1.05], mode="lines", line=dict(color="#8a8a8a", dash="dot"),
                           showlegend=False, hoverinfo="skip"),
                go.Heatmap(z=C, x=names, y=names, zmin=0, zmax=1, colorscale="Greys", showscale=False,
                           text=np.round(C, 2), texttemplate="%{text}" if len(names) <= 10 else None)]
    d0 = dyn(0)                                 # opens at the first epoch / round; Play runs forward
    fig.add_trace(d0[0], row=1, col=1)
    fig.add_trace(d0[1], row=1, col=2)
    fig.add_trace(d0[2], row=2, col=2)
    idx = list(range(n_static, len(fig.data)))
    fig.frames = [go.Frame(data=dyn(k), traces=idx, name=xs[k]) for k in range(len(snaps))]
    steps = [dict(method="animate", label=l, args=[[l], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
             for l in xs]
    fig.update_layout(height=height, template="plotly_white", title_text=f"{res.name}: orthogonalisation {what}",
                      title_y=0.985, margin=dict(l=60, r=20, t=90, b=150),
                      legend=dict(orientation="h", x=0.55, y=0.93, yref="container", yanchor="top", font=dict(size=11)),
                      sliders=[dict(active=0, steps=steps, x=0.12, len=0.88, y=-0.2, yanchor="top")],
                      updatemenus=[dict(type="buttons", x=0.0, y=-0.2, xanchor="left", yanchor="top", direction="left",
                                        buttons=[dict(label="▶ Play", method="animate",
                                                      args=[None, dict(frame=dict(duration=350, redraw=True),
                                                                       fromcurrent=True)]),
                                                 dict(label="❚❚", method="animate",
                                                      args=[[None], dict(mode="immediate", frame=dict(duration=0))])])])
    fig.update_yaxes(range=[-0.05, 1.05], row=1, col=2)
    fig.update_xaxes(title_text="epoch" if level != "rounds" else "round", row=1, col=2)
    if level == "rounds":
        fig.update_xaxes(tickvals=list(x), ticktext=xs, row=1, col=2)
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_yaxes(autorange="reversed", row=2, col=2)
    return fig


def save_replay(res, fig):
    path = os.path.join(res.out, f"{res.name}_replay.html")
    fig.write_html(path, include_plotlyjs="cdn", auto_play=False)
    return path


def orthogonality_dashboards(res, fmt="html"):
    """The wrapper's own dashboards: evidence orthogonality per round and per epoch of the best round, and
    (phase_mode 'learned') the class vectors turning orthogonal."""
    am, out = res.am, {}
    with quiet(os.path.join(res.out, "run.log")):
        for level in ["rounds", "epochs"]:
            try:
                out[level] = am.visualizer.create_evidence_orthogonality_dashboard(am, level=level, fmt=fmt)
            except Exception as e:
                out[level] = None
                print(f"{level} dashboard: {e}")
        if am.model.config.get("phase_mode") == "learned":
            for level in ["rounds", "epochs"]:
                try:
                    out["phase_" + level] = am.visualizer.create_learned_phase_dashboard(am, level=level, fmt=fmt)
                except Exception as e:
                    print(f"learned-phase {level} dashboard: {e}")
    return out


# ----------------------------------------------------------------------------------------- tables
def _uci(uci_id, urls=(), reader=None):
    """A UCI data set through ucimlrepo; if that fails, from a direct download with `reader`."""
    errors = []
    try:
        from ucimlrepo import fetch_ucirepo
        d = fetch_ucirepo(id=uci_id)
        X, y = d.data.features, d.data.targets
        return pd.concat([X.reset_index(drop=True), y.reset_index(drop=True)], axis=1)
    except Exception as e:
        errors.append(f"ucimlrepo: {e}")
    for u in urls:
        try:
            raw = urllib.request.urlopen(u, timeout=120).read()
            return reader(raw)
        except Exception as e:
            errors.append(f"{u}: {e}")
    raise RuntimeError("could not download: " + " | ".join(errors))


def load_xor(n=2000, noise_features=4, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (n, 2))
    df = pd.DataFrame(x, columns=["x1", "x2"])
    for k in range(noise_features):
        df[f"noise{k + 1}"] = rng.normal(size=n)
    df["label"] = np.where(x[:, 0] * x[:, 1] > 0, "same sign", "opposite sign")
    return df, "label", dict(map_features=("x1", "x2"))


def load_moons(n=2000, noise_features=2, seed=0):
    from sklearn.datasets import make_moons
    x, y = make_moons(n, noise=0.2, random_state=seed)
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(x, columns=["x1", "x2"])
    for k in range(noise_features):
        df[f"noise{k + 1}"] = rng.normal(size=n)
    df["label"] = np.where(y == 0, "upper moon", "lower moon")
    return df, "label", dict(map_features=("x1", "x2"))


def load_circles(n=2000, noise_features=2, seed=0):
    from sklearn.datasets import make_circles
    x, y = make_circles(n, noise=0.08, factor=0.5, random_state=seed)
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(x, columns=["x1", "x2"])
    for k in range(noise_features):
        df[f"noise{k + 1}"] = rng.normal(size=n)
    df["label"] = np.where(y == 0, "outer ring", "inner ring")
    return df, "label", dict(map_features=("x1", "x2"))


def load_penguins():
    try:
        from palmerpenguins import load_penguins as lp
        d = lp()
    except Exception:
        import seaborn as sns
        d = sns.load_dataset("penguins")
    cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
    df = d[cols + ["species"]]
    return df, "species", dict(map_features=("bill_length_mm", "bill_depth_mm"))


def load_banknote():
    names = ["variance", "skewness", "curtosis", "entropy", "class"]
    df = _uci(267, ["https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt"],
              lambda raw: pd.read_csv(io.BytesIO(raw), header=None, names=names))
    df.columns = names
    df["class"] = df["class"].map({0: "genuine", 1: "forged"}).fillna(df["class"].astype(str))
    return df, "class", dict(map_features=("variance", "skewness"))


def load_wine_table():
    from sklearn.datasets import load_wine
    d = load_wine(as_frame=True).frame
    d["target"] = d["target"].map({0: "cultivar 1", 1: "cultivar 2", 2: "cultivar 3"})
    return d, "target", dict(map_features=("proline", "flavanoids"))


def load_htru2():
    names = ["Profile_mean", "Profile_stdev", "Profile_skewness", "Profile_kurtosis",
             "DM_mean", "DM_stdev", "DM_skewness", "DM_kurtosis", "class"]

    def from_zip(raw):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            f = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
            return pd.read_csv(z.open(f), header=None, names=names)
    df = _uci(372, ["https://archive.ics.uci.edu/ml/machine-learning-databases/00372/HTRU2.zip",
                    "https://archive.ics.uci.edu/static/public/372/htru2.zip"], from_zip)
    df.columns = names
    df["class"] = df["class"].map({0: "noise / RFI", 1: "pulsar"}).fillna(df["class"].astype(str))
    return df, "class", dict(map_features=None)


def load_magic():
    names = ["fLength", "fWidth", "fSize", "fConc", "fConc1", "fAsym", "fM3Long", "fM3Trans", "fAlpha", "fDist",
             "class"]
    df = _uci(159, ["https://archive.ics.uci.edu/ml/machine-learning-databases/magic/magic04.data"],
              lambda raw: pd.read_csv(io.BytesIO(raw), header=None, names=names))
    df.columns = names
    df["class"] = df["class"].map({"g": "gamma", "h": "hadron"}).fillna(df["class"].astype(str))
    return df, "class", dict(map_features=None)


def load_drybean():
    def from_zip(raw):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            f = [n for n in z.namelist() if n.lower().endswith(".xlsx")][0]
            return pd.read_excel(z.open(f))
    df = _uci(602, ["https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"], from_zip)
    tgt = "Class" if "Class" in df.columns else df.columns[-1]
    return df, tgt, dict(map_features=None)


SDSS_FEATURES = ["um", "ug", "gr", "ri", "iz", "ur", "ui", "uz", "gi", "gz", "rz"]
SDSS_NAMES = {1: "STAR", 2: "GALAXY", 3: "QSO", 4: "HIZ_QSO", 6: "STAR_LATE"}


def load_sdss(n=20000, seed=0, files=("sdsstrain.csv", "sdss_pointsources.csv", "data_sdss/sdss_pointsources.csv")):
    """A stratified sample of SDSS point sources (11 colour features, 5 classes): the DR7 training file of
    Abraham et al. or the table from CT_DBNN_Colab_Demo.ipynb, if either is in the session folder."""
    for f in files:
        if os.path.exists(f):
            d = pd.read_csv(f)
            if "ObjectType" in d.columns and all(c in d.columns for c in SDSS_FEATURES):
                d = d[SDSS_FEATURES + ["ObjectType"]].dropna(subset=["ObjectType"])
                d["class"] = d["ObjectType"].astype(int).map(SDSS_NAMES)
                if len(d) > n:
                    d = d.groupby("class", group_keys=False).sample(frac=n / len(d), random_state=seed)
                return d.drop(columns="ObjectType").reset_index(drop=True), "class", dict(map_features=("ug", "gr"),
                                                                                         source=f)
    raise FileNotFoundError("no SDSS table: upload sdsstrain.csv (DR7, columns um, ug, ..., rz, ObjectType) or "
                            "sdss_pointsources.csv from CT_DBNN_Colab_Demo.ipynb's download bundle")


TABLES = {
    "xor": ("XOR with 4 noise features", load_xor),
    "moons": ("Two moons with 2 noise features", load_moons),
    "circles": ("Concentric circles with 2 noise features", load_circles),
    "penguins": ("Palmer penguins", load_penguins),
    "banknote": ("Banknote authentication", load_banknote),
    "wine": ("Wine", load_wine_table),
    "htru2": ("HTRU2 pulsar candidates", load_htru2),
    "magic": ("MAGIC gamma telescope", load_magic),
    "drybean": ("Dry beans", load_drybean),
    "sdss": ("SDSS point sources (stratified sample)", load_sdss),
}


# ----------------------------------------------------------------------------------------- images
def _stratified(images, labels, per_class, seed=0):
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        keep.extend(rng.choice(idx, min(per_class, len(idx)), replace=False))
    keep = np.sort(np.array(keep, int))
    return images[keep], labels[keep]


def load_digits_images(per_class=None):
    from sklearn.datasets import load_digits
    d = load_digits()
    imgs = (d.images / 16.0 * 255).astype(np.uint8)
    lab = d.target.astype(int)
    if per_class:
        imgs, lab = _stratified(imgs, lab, per_class)
    return imgs, lab, [str(i) for i in range(10)]


def load_shapes(per_class=300, size=32, seed=0):
    """Synthetic grey images: circle, square, triangle, star; random size, position, rotation and noise."""
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(seed)
    classes = ["circle", "square", "triangle", "star"]
    imgs, lab = [], []
    S = size * 4                                        # draw large, then shrink (antialiased edges)
    for ci, c in enumerate(classes):
        for _ in range(per_class):
            im = Image.new("L", (S, S), 0)
            dr = ImageDraw.Draw(im)
            r = rng.uniform(0.22, 0.38) * S
            cx, cy = rng.uniform(r + 4, S - r - 4, 2)
            a0 = rng.uniform(0, 2 * np.pi)
            if c == "circle":
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
            else:
                n_pts = {"square": 4, "triangle": 3, "star": 10}[c]
                rr = [r if (c != "star" or k % 2 == 0) else r * 0.45 for k in range(n_pts)]
                pts = [(cx + rr[k] * np.cos(a0 + 2 * np.pi * k / n_pts), cy + rr[k] * np.sin(a0 + 2 * np.pi * k / n_pts))
                       for k in range(n_pts)]
                dr.polygon(pts, fill=255)
            a = np.asarray(im.resize((size, size), Image.LANCZOS), float)
            a = a * rng.uniform(0.6, 1.0) + rng.normal(0, 18, a.shape)
            imgs.append(np.clip(a, 0, 255).astype(np.uint8))
            lab.append(ci)
    return np.array(imgs), np.array(lab), classes


def load_medmnist(flag="breastmnist", per_class=None, split="train"):
    import medmnist
    info = medmnist.INFO[flag]
    DataClass = getattr(medmnist, info["python_class"])
    ds = DataClass(split=split, download=True, size=28)
    imgs, lab = ds.imgs, ds.labels.ravel().astype(int)
    if per_class:
        imgs, lab = _stratified(imgs, lab, per_class)
    names = [info["label"][str(i)].split(" ")[0][:24] for i in range(len(info["label"]))]
    return imgs, lab, names


def load_olivetti():
    from sklearn.datasets import fetch_olivetti_faces
    d = fetch_olivetti_faces()
    return (d.images * 255).astype(np.uint8), d.target.astype(int), [f"person {i + 1:02d}" for i in range(40)]


def load_fashion(per_class=400):
    import torchvision
    ds = torchvision.datasets.FashionMNIST("fashion_mnist", train=True, download=True)
    imgs, lab = ds.data.numpy(), ds.targets.numpy().astype(int)
    imgs, lab = _stratified(imgs, lab, per_class)
    return imgs, lab, ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag",
                       "Ankle boot"]


GALAXY10_URLS = ["https://zenodo.org/records/10844811/files/Galaxy10.h5",
                 "http://www.astro.utoronto.ca/~bovy/Galaxy10/Galaxy10.h5"]
GALAXY10_NAMES = ["Disk, face-on, no spiral", "Smooth, completely round", "Smooth, in-between round",
                  "Smooth, cigar-shaped", "Disk, edge-on, rounded bulge", "Disk, edge-on, boxy bulge",
                  "Disk, edge-on, no bulge", "Disk, face-on, tight spiral", "Disk, face-on, medium spiral",
                  "Disk, face-on, loose spiral"]


def load_galaxy10(per_class=300, path="Galaxy10.h5", min_class=50):
    import h5py
    if not os.path.exists(path):
        err = []
        for u in GALAXY10_URLS:
            try:
                urllib.request.urlretrieve(u, path + ".part")
                os.replace(path + ".part", path)
                break
            except Exception as e:
                err.append(f"{u}: {e}")
        else:
            raise RuntimeError("Galaxy10.h5 could not be downloaded: " + " | ".join(err))
    with h5py.File(path, "r") as f:
        lab = np.array(f["ans"]).astype(int)
        rng = np.random.default_rng(0)
        keep = []
        for c in np.unique(lab):
            idx = np.flatnonzero(lab == c)
            if len(idx) < min_class:       # class 5 (edge-on, boxy bulge) has only 17 images
                continue
            keep.extend(rng.choice(idx, min(per_class, len(idx)), replace=False))
        keep = np.sort(np.array(keep, int))
        imgs = np.array(f["images"][keep])
    used = sorted(np.unique(lab[keep]))
    remap = {c: i for i, c in enumerate(used)}
    return imgs, np.array([remap[c] for c in lab[keep]]), [GALAXY10_NAMES[c] for c in used]


IMAGE_SETS = {
    "digits": ("scikit-learn digits (8x8, shown at 32x32)", load_digits_images),
    "shapes": ("Synthetic shapes", load_shapes),
    "breastmnist": ("MedMNIST BreastMNIST (ultrasound)", lambda: load_medmnist("breastmnist")),
    "pneumoniamnist": ("MedMNIST PneumoniaMNIST (chest X-ray), 600 per class",
                       lambda: load_medmnist("pneumoniamnist", per_class=600)),
    "bloodmnist": ("MedMNIST BloodMNIST (blood cells), 300 per class", lambda: load_medmnist("bloodmnist", per_class=300)),
    "olivetti": ("Olivetti faces (40 people, 10 images each)", load_olivetti),
    "fashion": ("Fashion-MNIST, 400 per class", load_fashion),
    "galaxy10": ("Galaxy10 SDSS, 300 per class", load_galaxy10),
    "galaxies": ("Synthetic galaxies: elliptical, spiral, ring, barred spiral",
                 lambda: __import__("image_features").synthetic_galaxies(per_class=250, size=64)),
}
# image sets whose classes differ in shape, not orientation or colour: extracted with the 'morphology' preset
MORPHOLOGY_SETS = {"galaxies", "galaxy10", "bloodmnist", "shapes"}


def deep_features(imgs, labels, class_names, method, preset="general", n_features=16, use_labels=False,
                  epochs=None, log=print):
    """image_features.extract (pretrained network or VICReg) -> (feature table with a 'target' column, 'target').
    'descriptors' gives the rotation-invariant morphology descriptors alone (no network)."""
    import image_features as IF
    if method == "descriptors":
        df = IF.morphology_descriptors(imgs)
    else:
        df = IF.extract(imgs, method, labels=np.asarray(labels), use_labels=use_labels, preset=preset,
                        n_features=n_features, epochs=epochs, log=log)
    df["target"] = [class_names[int(c)] for c in labels]
    return df, "target"


def write_class_folders(imgs, labels, class_names, folder, min_size=32):
    """One sub-folder per class, PNG images, small images enlarged to min_size (nearest neighbour)."""
    from PIL import Image
    import shutil
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    for ci, nm in enumerate(class_names):
        os.makedirs(os.path.join(folder, _safe(nm)), exist_ok=True)
    for k, (a, c) in enumerate(zip(imgs, labels)):
        im = Image.fromarray(a)
        if min(im.size) < min_size:
            f = int(np.ceil(min_size / min(im.size)))
            im = im.resize((im.size[0] * f, im.size[1] * f), Image.NEAREST)
        im.save(os.path.join(folder, _safe(class_names[int(c)]), f"{k:06d}.png"))
    return folder


def _safe(name):
    s = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(name)).strip("_")
    return s or "class"


def images_to_features(name, imgs, labels, class_names, idbnn_dir, epochs=10, cpu=None, work_root="image_sets",
                       log=print):
    """Image set -> class folders -> cdbnn autoencoder features. Returns (feature table, target column)."""
    import dbnn_models
    if cpu is None:
        try:
            import torch
            cpu = not torch.cuda.is_available()
        except Exception:
            cpu = True
    folder = write_class_folders(imgs, labels, class_names, os.path.join(work_root, name))
    work = os.path.join(work_root, f"{name}_cdbnn")
    t0 = time.time()
    csv, target = dbnn_models.extract_cdbnn_features(folder, idbnn_dir, data_name=name, work_dir=work,
                                                     epochs=epochs, cpu=cpu, log=lambda m: None)
    df = pd.read_csv(csv)
    log(f"{name}: cdbnn wrote {sum(c.startswith('feature_') for c in df.columns)} features for {len(df):,} images "
        f"in {time.time() - t0:.0f} s ({'CPU' if cpu else 'GPU'}, {epochs} epochs)")
    return df, target


_FOLDERS = {}


def module_image_features(name, imgs, labels, class_names, method, *, idbnn_dir="IDBNN", preset="general",
                          n_features=16, use_labels=False, epochs=None, work_root="image_sets", log=print):
    """Images -> features exactly as adaptive_ctdbnn.py makes them (window 'Image Folder' + Run, or the command
    line's --images): the images are written as one sub-folder per class, and dbnn_models.extract_image_features
    reads that folder with the chosen method (cdbnn, pretrained, vicreg, descriptors or pixels), saves the
    extractor (<features>_pipeline.pkl, for predicting new images) and the image information (the bin floor).
    Returns (feature table, target column, features csv, image folder, order): order[i] is the index in imgs of
    the image in row i (None for cdbnn, whose rows follow its own order)."""
    import dbnn_models
    folder = _FOLDERS.get(name)
    if not folder or not os.path.isdir(folder):
        folder = write_class_folders(imgs, labels, class_names, os.path.join(work_root, name))
        _FOLDERS[name] = folder
    work = os.path.join(work_root, f"{name}_{method}_work")
    t0 = time.time()
    if method == "cdbnn":
        try:
            import torch
            cpu = not torch.cuda.is_available()
        except Exception:
            cpu = True
        csv, target = dbnn_models.extract_cdbnn_features(folder, idbnn_dir, data_name=name, work_dir=work,
                                                         epochs=epochs or 20, cpu=cpu, log=lambda m: None)
    else:
        csv, target = dbnn_models.extract_image_features(folder, method, idbnn_dir=idbnn_dir, epochs=epochs,
                                                         preset=preset, n_features=n_features,
                                                         use_labels=use_labels, work_dir=work, log=log)
    df = pd.read_csv(csv)
    order = None
    files = csv[:-4] + "_files.csv"
    if os.path.exists(files):
        f = pd.read_csv(files)
        order = np.array([int(os.path.splitext(os.path.basename(p))[0]) for p in f["file"]], int)
    nfeat = len([c for c in df.columns if c != target])
    log(f"{name}: {method} features ({nfeat}) for {len(df):,} images in {time.time() - t0:.0f} s -> {csv}")
    return df, target, csv, folder, order


def pixel_pca_features(imgs, labels, class_names, n_components=12, seed=0):
    """A quick baseline extractor: principal components of the pixels (no training)."""
    from sklearn.decomposition import PCA
    X = imgs.reshape(len(imgs), -1).astype(float) / 255.0
    Z = PCA(n_components, random_state=seed).fit_transform(X)
    df = pd.DataFrame(Z, columns=[f"pc{i + 1}" for i in range(n_components)])
    df["target"] = [class_names[int(c)] for c in labels]
    return df, "target"


def gallery(imgs, labels, class_names, per_class=8, path=None, max_classes=10):
    """Example images of each class (a few rows), as a matplotlib figure."""
    import matplotlib.pyplot as plt
    classes = np.unique(labels)[:max_classes]
    fig, axs = plt.subplots(len(classes), per_class, figsize=(per_class * 0.9, len(classes) * 0.95))
    axs = np.atleast_2d(axs)
    rng = np.random.default_rng(0)
    for r, c in enumerate(classes):
        idx = rng.choice(np.flatnonzero(labels == c), min(per_class, int((labels == c).sum())), replace=False)
        for k in range(per_class):
            ax = axs[r, k]
            ax.axis("off")
            if k < len(idx):
                a = imgs[idx[k]]
                ax.imshow(a, cmap="gray" if a.ndim == 2 else None, interpolation="nearest")
        axs[r, 0].text(-0.15, 0.5, str(class_names[int(c)])[:22], transform=axs[r, 0].transAxes, ha="right",
                       va="center", fontsize=8)
    plt.subplots_adjust(left=0.22, wspace=0.05, hspace=0.05)
    if path:
        fig.savefig(path, dpi=110, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------------------------------- other tools
# Accuracies that papers report for the same public data sets. Their protocols (training share, test set,
# whole data set or not, raw pixels or features) differ from these tutorials', so they are context, not a
# like-for-like comparison: for that, see other_tools(), which runs standard classifiers on exactly the same
# objects, features and training set.
REPORTED = {
    "wine": [
        dict(method=m, accuracy=a, protocol="all 178 wines, leave-one-out (z-transformed data for 1-NN)",
             source="Aeberhard, Coomans & de Vel 1992, tech. rep. 92-02, as quoted in UCI wine.names",
             url="https://archive.ics.uci.edu/dataset/109/wine")
        for m, a in [("RDA", 1.000), ("QDA", 0.994), ("LDA", 0.989), ("1-nearest neighbour", 0.961)]],
    "htru2": [
        dict(method=m, accuracy=a, protocol="trained on 200 pulsars + 200 non-pulsars, tested on all the rest; "
                                            "mean of 500 random samples",
             source="Lyon et al. 2016, MNRAS 459, 1104, Table 11", url="https://doi.org/10.1093/mnras/stw656")
        for m, a in [("GH-VFDT (Hellinger tree)", 0.978), ("SVM", 0.961), ("MLP", 0.947), ("C4.5 tree", 0.946),
                     ("naive Bayes", 0.937)]],
    "drybean": [
        dict(method=m, accuracy=a, protocol="all 13,611 beans, 10-fold cross-validation",
             source="Koklu & Ozkan 2020, Comput. Electron. Agric. 174, 105507",
             url="https://doi.org/10.1016/j.compag.2020.105507")
        for m, a in [("SVM", 0.9313), ("decision tree", 0.9252), ("MLP", 0.9173), ("k-NN", 0.8792)]],
    "sdss": [
        dict(method="DBNN (61 bins)", accuracy=0.9969,
             protocol="SDSS DR7 point sources in a colour window: trained on 14,356 (about 10 %), tested on the "
                      "other spectroscopic objects; overall completeness (stars 0.9951, quasars 0.9996, "
                      "galaxies 0.8274)",
             source="Abraham et al. 2012, MNRAS 419, 80, Table 2",
             url="https://doi.org/10.1111/j.1365-2966.2011.19674.x")],
    "magic": [
        dict(method="random forest, neural networks, kernel and other methods", accuracy=np.nan,
             protocol="compared by ROC (hadron acceptance at low gamma loss), not accuracy",
             source="Bock et al. 2004, Nucl. Instrum. Meth. A 516, 511 (not read in full)",
             url="https://doi.org/10.1016/j.nima.2003.08.157")],
    "digits": [
        dict(method="k-nearest neighbours (k = 1)", accuracy=0.980,
             protocol="these 1,797 digits are the writer-independent test set of UCI optdigits; trained on the "
                      "other 3,823 digits (30 other writers); k = 3 to 11 give 0.974 to 0.979",
             source="Alpaydin & Kaynak 1998, UCI optdigits.names",
             url="https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits")],
    "fashion": [
        dict(method=m, accuracy=a, protocol="raw pixels, trained on all 60,000 training images, tested on the "
                                            "10,000 test images",
             source="Xiao, Rasul & Vollgraf 2017, arXiv:1708.07747, benchmark table",
             url="https://arxiv.org/abs/1708.07747")
        for m, a in [("gradient boosting", 0.880), ("random forest", 0.873), ("MLP", 0.871), ("k-NN", 0.854),
                     ("logistic regression", 0.842), ("Gaussian naive Bayes", 0.511)]],
    "olivetti": [
        dict(method=m, accuracy=a, protocol="5 images per person for training, the other 5 for testing",
             source="Lawrence et al. 1997, IEEE Trans. Neural Netw. 8, 98", url="https://doi.org/10.1109/72.554195")
        for m, a in [("self-organising map + convolutional network", 0.962), ("eigenfaces", 0.895)]],
    "galaxy10": [
        dict(method="convolutional network", accuracy=0.8473,
             protocol="all 21,785 images (unbalanced, 10 classes), 70/15/15 train/validation/test",
             source="Gharat & Dandawate 2022, MNRAS 511, 5120", url="https://doi.org/10.1093/mnras/stac457")],
}
_MEDMNIST = {  # Yang et al. 2023, Sci. Data 10, 41, Table 3 (ACC); official train/validation/test splits, 28x28 images
    "breastmnist": [("ResNet-18 (28)", 0.863), ("ResNet-50 (224)", 0.842), ("AutoKeras", 0.831),
                    ("auto-sklearn", 0.803), ("Google AutoML Vision", 0.861)],
    "pneumoniamnist": [("ResNet-18 (28)", 0.854), ("ResNet-50 (224)", 0.884), ("AutoKeras", 0.878),
                       ("auto-sklearn", 0.855), ("Google AutoML Vision", 0.946)],
    "bloodmnist": [("ResNet-18 (28)", 0.958), ("ResNet-50 (224)", 0.950), ("AutoKeras", 0.961),
                   ("auto-sklearn", 0.878), ("Google AutoML Vision", 0.966)],
}
for _k, _rows in _MEDMNIST.items():
    REPORTED[_k] = [dict(method=m, accuracy=a, protocol="official MedMNIST train/validation/test split, whole data set",
                         source="Yang et al. 2023, Sci. Data 10, 41, Table 3",
                         url="https://doi.org/10.1038/s41597-022-01721-8") for m, a in _rows]


def reported_table(key):
    """Published accuracies for this data set (None if there are none)."""
    rows = REPORTED.get(key)
    if not rows:
        return None
    df = pd.DataFrame(rows)[["method", "accuracy", "protocol", "source", "url"]]
    return df.rename(columns={"accuracy": "reported accuracy"})


def best_reported(key):
    rows = [r for r in REPORTED.get(key, []) if np.isfinite(r["accuracy"])]
    if not rows:
        return None
    r = max(rows, key=lambda r: r["accuracy"])
    return f"{r['accuracy']:.3f} ({r['method']}; {r['source'].split(',')[0]})"


def _tool_zoo(n, seed=0):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.naive_bayes import GaussianNB
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    pre = lambda: [SimpleImputer(strategy="median"), StandardScaler()]
    return {
        "Gaussian naive Bayes": make_pipeline(*pre(), GaussianNB()),
        "logistic regression": make_pipeline(*pre(), LogisticRegression(max_iter=2000)),
        "k-NN (k = 5)": make_pipeline(*pre(), KNeighborsClassifier(5)),
        "SVM (RBF)": make_pipeline(*pre(), SVC(C=1.0, gamma="scale")),
        "random forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestClassifier(300, n_jobs=-1, random_state=seed)),
        "gradient boosting": HistGradientBoostingClassifier(random_state=seed),
        "MLP (100)": make_pipeline(*pre(), MLPClassifier((100,), max_iter=600, early_stopping=n > 2000,
                                                         random_state=seed)),
    }


def other_tools(res, cv=5, seed=0, max_svm=10000):
    """Standard classifiers on exactly the data CT-DBNN saw (same objects, same features), two ways:
    'same training set': trained on CT-DBNN's adaptive training set, tested on the same remaining objects
    (compare with CT-DBNN's accuracy on the remaining data); '5-fold CV': trained and tested by 5-fold
    cross-validation over all objects (for the other tools only; CT-DBNN keeps its adaptive protocol).
    The SVM's cross-validation is skipped above max_svm objects (too slow on a laptop).
    Returns (table, predictions on the remaining objects by tool, test rows)."""
    import warnings
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.base import clone
    am = res.am
    X, y = np.asarray(am.X_full, float), np.asarray(am.y_full, float)
    tr = np.asarray(am.best_training_indices, int)
    te, _ = test_rows(res)
    rows, preds = [], {}
    names = res.class_names
    codes = [float(c) for c in res.class_codes]
    for name, model in _tool_zoo(len(X), seed).items():
        t0 = time.time()
        row = {"tool": name}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                if len(np.unique(y[tr])) < len(np.unique(y)) and name.startswith("SVM") is False:
                    pass
                m = clone(model).fit(X[tr], y[tr])
                p = m.predict(X[te])
                preds[name] = p
                row["accuracy, same training set"] = round(float(np.mean(p == y[te])), 4)
            except Exception as e:
                row["accuracy, same training set"] = np.nan
                row["note"] = str(e)[:80]
            if name.startswith("SVM") and len(X) > max_svm:
                row["accuracy, 5-fold CV (all objects)"] = np.nan
                row["note"] = f"CV skipped above {max_svm:,} objects"
            else:
                try:
                    k = min(cv, int(pd.Series(y).value_counts().min()))
                    pc = cross_val_predict(clone(model), X, y, cv=StratifiedKFold(max(k, 2), shuffle=True,
                                                                                  random_state=seed), n_jobs=1)
                    row["accuracy, 5-fold CV (all objects)"] = round(float(np.mean(pc == y)), 4)
                except Exception as e:
                    row["accuracy, 5-fold CV (all objects)"] = np.nan
                    row["note"] = str(e)[:80]
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
    table = pd.DataFrame(rows)
    if "note" not in table:
        table["note"] = ""
    table["note"] = table["note"].fillna("")
    return table, preds, te


def truth_table(y_true, y_pred, res):
    """Confusion matrix (true class down, predicted across) with the class names of a run."""
    names = res.class_names
    codes = [float(c) for c in res.class_codes]
    nm = lambda v: names[codes.index(float(v))] if float(v) in codes else "?"
    return pd.crosstab(pd.Categorical([nm(v) for v in y_true], names),
                       pd.Categorical([nm(v) for v in y_pred], names),
                       rownames=["true"], colnames=["predicted"], dropna=False)


# ----------------------------------------------------------------------------------------- CNNs on the images
def _images_tensor(imgs, size, channels):
    """uint8 images (N, H, W) or (N, H, W, 3) -> float tensor (N, channels, size, size), scaled to [0, 1]."""
    import torch
    import torch.nn.functional as F_
    x = torch.as_tensor(np.asarray(imgs), dtype=torch.float32) / 255.0
    x = x.unsqueeze(1) if x.ndim == 3 else x.permute(0, 3, 1, 2)
    if x.shape[1] == 1 and channels == 3:
        x = x.repeat(1, 3, 1, 1)
    elif x.shape[1] == 3 and channels == 1:
        x = x.mean(1, keepdim=True)
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F_.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return x


def _small_cnn(in_ch, n_classes):
    import torch.nn as nn

    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*block(in_ch, 32), *block(32, 64), *block(64, 128), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes))


def _resnet18(n_classes, pretrained):
    import torch.nn as nn
    import torchvision
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


_IMAGENET_MEAN, _IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _fit_predict_net(make, x_tr, y_tr, x_te, epochs, lr, batch, device, seed, normalise=None):
    """Train a network (AdamW, cosine schedule, random shifts of up to 1/8 of the image) and predict x_te."""
    import torch
    import torch.nn.functional as F_
    torch.manual_seed(seed)
    net = make().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * max(1, int(np.ceil(len(x_tr) / batch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    y_t = torch.as_tensor(y_tr, dtype=torch.long)
    pad = max(1, x_tr.shape[-1] // 8)
    norm = (lambda z: z) if normalise is None else normalise
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(x_tr), generator=g)
        for s in range(0, len(x_tr), batch):
            idx = perm[s:s + batch]
            xb = x_tr[idx]
            # random translation: pad, then crop back at a random offset
            xb = F_.pad(xb, (pad, pad, pad, pad), mode="replicate")
            i, j = np.random.randint(0, 2 * pad + 1, 2)
            xb = xb[..., i:i + x_tr.shape[-2], j:j + x_tr.shape[-1]]
            loss = F_.cross_entropy(net(norm(xb.to(device))), y_t[idx].to(device), label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(x_te), 256):
            out.append(net(norm(x_te[s:s + 256].to(device))).argmax(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, int)


def _resnet_features(x, device, batch=128):
    """ImageNet-pretrained ResNet-18 without its last layer: 512 features per image."""
    import torch
    import torch.nn as nn
    m = _resnet18(1000, True)
    m.fc = nn.Identity()
    m = m.to(device).eval()
    mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for s in range(0, len(x), batch):
            out.append(m(((x[s:s + batch] - mean) / std).to(device)).cpu().numpy())
    return np.concatenate(out)


def cnn_comparison(res, imgs, labels, class_names, same_rows=True, epochs=30, folds=5, pretrained="auto",
                   seed=0, log=print):
    """Convolutional networks on the raw images of an image tutorial, two ways like other_tools():
    trained on CT-DBNN's training set (or, when the feature table's rows cannot be matched to the images, as
    with cdbnn's table, on a random stratified set of the same size) and tested on the rest; and 5-fold
    cross-validation over all images. Networks:
      - a small CNN trained from scratch (3 blocks of two 3x3 convolutions, 32x32 input);
      - ResNet-18 pretrained on ImageNet, used as a fixed feature extractor + logistic regression (64x64 input);
      - ResNet-18 pretrained on ImageNet, fine-tuned (64x64; by default only on a GPU, it is slow on a CPU).
    The pretrained ones need the weights from download.pytorch.org; without them they are skipped.
    Returns (table, predictions on the test images by network, test rows, label names in test order)."""
    import time as _time
    try:
        import torch
    except ImportError:
        log("PyTorch is not installed: CNN comparison skipped")
        return pd.DataFrame(), {}, np.zeros(0, int), []
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if epochs is None:                      # fewer epochs on a CPU, where they cost far more
        epochs = 30 if device == "cuda" else 15
    y = np.asarray(labels, int)
    K = int(y.max()) + 1
    n = len(y)
    am = res.am
    rng = np.random.default_rng(seed)
    if same_rows and len(am.X_full) == n:
        tr = np.asarray(am.best_training_indices, int)
        what = "same training set"
    else:
        size = len(am.best_training_indices)
        frac = size / n
        tr = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), max(1, int(round(frac * (y == c).sum()))),
                                                replace=False) for c in range(K)]))
        what = f"random set of the same size ({len(tr)})"
    te = np.setdiff1d(np.arange(n), tr)
    folds_ = StratifiedKFold(min(folds, int(np.bincount(y).min())), shuffle=True, random_state=seed)
    in_ch = 3 if np.asarray(imgs).ndim == 4 else 1
    x32 = _images_tensor(imgs, 32, in_ch)
    rows, preds = [], {}

    def evaluate(name, fit_predict, note=""):
        t0 = _time.time()
        row = {"tool": name}
        try:
            p = fit_predict(tr, te)
            preds[name] = p
            row["accuracy, same training set"] = round(float(np.mean(p == y[te])), 4)
            pc = np.empty(n, int)
            for a, b in folds_.split(np.zeros(n), y):
                pc[b] = fit_predict(a, b)
            row["accuracy, 5-fold CV (all objects)"] = round(float(np.mean(pc == y)), 4)
        except Exception as e:
            row.setdefault("accuracy, same training set", np.nan)
            row["accuracy, 5-fold CV (all objects)"] = np.nan
            note = f"failed: {str(e)[:120]}"
        row["note"] = note
        row["seconds"] = round(_time.time() - t0)
        rows.append(row)
        log(f"   {name}: {row.get('accuracy, same training set')} ({what}), "
            f"{row.get('accuracy, 5-fold CV (all objects)')} (5-fold CV), {row['seconds']} s on {device}")

    evaluate("small CNN, trained from scratch",
             lambda a, b: _fit_predict_net(lambda: _small_cnn(in_ch, K), x32[a], y[a], x32[b], epochs, 3e-3,
                                           64, device, seed), f"32x32, {epochs} epochs")
    # pretrained ResNet-18
    weights_ok = True
    try:
        x64 = _images_tensor(imgs, 64, 3)
        feats = _resnet_features(x64, device)
    except Exception as e:
        weights_ok = False
        rows.append({"tool": "ResNet-18 (ImageNet) features + logistic regression",
                     "accuracy, same training set": np.nan, "accuracy, 5-fold CV (all objects)": np.nan,
                     "note": f"pretrained weights not available here ({type(e).__name__})", "seconds": 0})
    if weights_ok:
        lr_ = lambda a, b: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(
            feats[a], y[a]).predict(feats[b])
        evaluate("ResNet-18 (ImageNet) features + logistic regression", lr_, "64x64, frozen network")
        fine = (pretrained is True) or (pretrained == "auto" and device == "cuda")
        if fine:
            mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1).to(device)
            std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1).to(device)
            evaluate("ResNet-18 (ImageNet), fine-tuned",
                     lambda a, b: _fit_predict_net(lambda: _resnet18(K, True), x64[a], y[a], x64[b],
                                                   max(10, epochs // 2), 1e-3, 64, device, seed,
                                                   normalise=lambda z: (z - mean) / std),
                     f"64x64, {max(10, epochs // 2)} epochs")
        else:
            rows.append({"tool": "ResNet-18 (ImageNet), fine-tuned", "accuracy, same training set": np.nan,
                         "accuracy, 5-fold CV (all objects)": np.nan,
                         "note": "skipped on a CPU (set CNN_PRETRAINED = True to run it)", "seconds": 0})
    table = pd.DataFrame(rows)
    table.insert(1, "trained on", what)
    return table, preds, te, [class_names[int(c)] for c in y[te]]


# ----------------------------------------------------------------------------------------- inferences
def _score(text):
    """'random forest: 0.9871' or '0.980 (k-NN; ...)' -> (name, value); (None, nan) if absent."""
    import re
    if not isinstance(text, str) or not text or text == "none found":
        return None, np.nan
    m = re.match(r"\s*([0-9.]+)\s*\((.*)\)\s*$", text)
    if m:                                   # '0.980 (method; source)': the method is before the last ';'
        inner = m.group(2)
        return (inner.rsplit(";", 1)[0] if ";" in inner else inner).strip(), float(m.group(1))
    if ":" in text:
        name, v = text.rsplit(":", 1)
        try:
            return name.strip(), float(v)
        except ValueError:
            pass
    return None, np.nan


def inferences(summary, tie=0.01):
    """What the summary table shows, computed from it (so the text always matches the run).
    CT-DBNN is judged only by its adaptive protocol: likelihoods from all objects, an adaptive training set, the
    remaining objects scored leave-one-out. Cross-validation is used only for the other models.
    Returns (comparison table, figure, list of markdown bullet strings)."""
    import matplotlib.pyplot as plt
    rows = []
    for _, r in summary.iterrows():
        t_name, t_cv = _score(r.get("best other tool, 5-fold CV"))
        s_name, s_same = _score(r.get("best other tool, same training set"))
        c_name, c_cv = _score(r.get("best CNN, 5-fold CV"))
        p_name, p_val = _score(r.get("best published"))
        rows.append({
            "run": r["tutorial"], "objects": int(r["objects"]),
            "training share": r["training objects"] / r["objects"],
            "CT-DBNN, adaptive (remaining data)": r["accuracy, remaining data"],
            "best tool, same training set": s_same, "same-set tool": s_name,
            "best tool, 5-fold CV": t_cv, "tool": t_name,
            "best CNN, 5-fold CV": c_cv, "CNN": c_name, "best published": p_val, "published by": p_name,
            "extractor": r.get("extractor", np.nan)})
    T_ = pd.DataFrame(rows)
    ct = "CT-DBNN, adaptive (remaining data)"
    T_["difference to best tool, same objects"] = T_[ct] - T_["best tool, same training set"]
    T_["difference to best tool's CV"] = T_[ct] - T_["best tool, 5-fold CV"]
    notes = []
    same = T_.dropna(subset=["best tool, same training set"])
    if len(same):
        d = same["difference to best tool, same objects"]
        notes.append(
            f"**Same training objects, same test objects**: the other tools are trained on CT-DBNN's adaptive "
            f"training set (a median of {same['training share'].median():.0%} of the objects) and tested on the "
            f"same remaining objects. CT-DBNN is ahead in **{int((d > tie).sum())} of {len(same)}** runs, within "
            f"{100 * tie:.0f} point in {int((d.abs() <= tie).sum())}, behind in {int((d < -tie).sum())} (median "
            f"{d.median():+.3f}). Part of the lead is by design: CT-DBNN's likelihoods are counted from all objects "
            f"(each remaining object with its own count removed), the Bayesian use of all the data, while the other "
            f"tools learn only from the training set, which was chosen for CT-DBNN.")
    fair = T_.dropna(subset=["best tool, 5-fold CV"])
    if len(fair):
        d = fair["difference to best tool's CV"]
        notes.append(
            f"**Against the other tools' own best protocol** (5-fold cross-validation over all objects, for the "
            f"other tools only; CT-DBNN keeps its adaptive protocol, so the test objects differ): CT-DBNN is ahead "
            f"in {int((d > tie).sum())} of {len(fair)} runs, within {100 * tie:.0f} point in "
            f"{int((d.abs() <= tie).sum())}, behind in {int((d < -tie).sum())} (median {d.median():+.3f}).")
        behind = fair[d < -tie]
        if len(behind):
            worst = behind.sort_values("difference to best tool's CV").head(3)
            notes.append("Largest shortfalls: " + "; ".join(
                f"{w['run']} ({w[ct]:.3f} against {w['tool']} {w['best tool, 5-fold CV']:.3f})"
                for _, w in worst.iterrows()) + ". Where every tool is low on the same features, the features are "
                "weak; where only CT-DBNN is low, look at the bins and the size of the training set.")
    notes.append(
        "**What the CT-DBNN figure means**: accuracy on the objects left out of the adaptive training set, each "
        "scored with its own count removed. Adaptive learning moves the hard objects into training, so this is the "
        "accuracy on the objects the training set represents; the training objects themselves are not scored.")
    img = T_.dropna(subset=["best CNN, 5-fold CV"])
    if len(img):
        notes.append(
            "**Images**: the convolutional networks (5-fold CV), which see every pixel, reach " + "; ".join(
                f"{w['run']}: {w['best CNN, 5-fold CV']:.3f} against CT-DBNN {w[ct]:.3f}"
                for _, w in img.iterrows()) +
            ". CT-DBNN sees only the extracted features, so the gap measures mainly what the extractor loses: "
            "CT-DBNN can only be as good as its features.")
        ex = T_.dropna(subset=["extractor"])
        if ex["extractor"].nunique() > 1:
            base = ex["run"].str.rsplit(":", n=1).str[0]
            piv = ex.assign(base=base).pivot_table(index="base", columns="extractor", values=ct)
            if {"cdbnn", "pca"} <= set(piv.columns):
                better = (piv["cdbnn"] > piv["pca"] + tie).sum()
                notes.append(
                    f"**Feature extractors**: cdbnn's autoencoder features beat 12 principal components of the "
                    f"pixels in {better} of {len(piv)} image sets (" + "; ".join(
                        f"{b}: cdbnn {v['cdbnn']:.3f}, pixel PCA {v['pca']:.3f}" for b, v in piv.iterrows()) +
                    "). Where they do not, the autoencoder was probably trained too briefly (IMAGE_EPOCHS) for the "
                    "images to be summarised well in so few features.")
    pub = T_.dropna(subset=["best published"])
    if len(pub):
        notes.append(
            "**Published results** (other protocols, often the whole data set or another split, so context only): " +
            "; ".join(f"{w['run']}: CT-DBNN {w[ct]:.3f}, best published "
                      f"{w['best published']:.3f} ({w['published by']})" for _, w in pub.iterrows()) + ".")
    # figure
    T_ = T_.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(T_) + 1.4))
    yy = np.arange(len(T_))
    series = [(ct, "#f47230"), ("best tool, same training set", "#a8a8a8"), ("best tool, 5-fold CV", "#257de0"),
              ("best CNN, 5-fold CV", "#00b894")]
    h = 0.2
    for i, (col, c) in enumerate(series):
        v = T_[col].values.astype(float)
        ok = np.isfinite(v)
        ax.barh(yy[ok] + (i - 1.5) * h, v[ok], height=h, color=c, label=col)
    pv = T_["best published"].values.astype(float)
    okp = np.isfinite(pv)
    ax.scatter(pv[okp], yy[okp], marker="D", s=40, color="#222", zorder=3, label="best published (other protocol)")
    ax.set_yticks(yy)
    ax.set_yticklabels([t[:48] for t in T_["run"]], fontsize=8)
    ax.invert_yaxis()
    lo = np.nanmin(T_[[s for s, _ in series]].values.astype(float))
    ax.set_xlim(max(0, lo - 0.05), 1.005)
    ax.set_xlabel("accuracy")
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    show = T_[["run", "training share", ct, "best tool, same training set", "best tool, 5-fold CV", "tool",
               "difference to best tool, same objects", "difference to best tool's CV",
               "best CNN, 5-fold CV", "best published"]].round(3)
    return show, fig, notes
