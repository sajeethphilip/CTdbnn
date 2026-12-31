"""
candidate_selection.py: select candidates in a new survey with what CT-DBNN learned from classified images.

The same procedure serves astronomical and medical or biological images: learn the classes from images that
experts have classified, apply what was learned to a new set of objects, keep only those that the model
assigns with a measurable, repeatable confidence, and flag the rest.

    1. LEARN      classified images -> features from a frozen pipeline (pretrained network, VICReg, morphology
                  descriptors, pixels) -> adaptive CT-DBNN on all the labelled data, one per feature set.
    2. CALIBRATE  leave-one-out posteriors of the labelled objects -> for every class, the purity and
                  completeness reached at each confidence, and the threshold that gives the target purity.
    3. SELECT     new objects (cutouts + catalogue, or field images + catalogue) -> the same features -> each
                  object gets a class and a status:
                    candidate  the committee of models agrees and the confidence passes the class threshold;
                    uncertain  the models disagree, or the confidence is below the threshold;
                    novel      the object is unlike every labelled object (far from all of them in embedding
                               space): it is not forced into a class.
                  The class mix of the new survey is estimated (EM on the posteriors), and the probabilities are
                  re-weighted for it; a two-sample test checks whether the new survey looks like the training
                  survey at all.
    4. VET        an interactive HTML page (accept / reject / relabel, verdicts saved as CSV), a static gallery
                  with a CSV to fill in, or TOPCAT. The verdict CSV (id, verdict, class) can come from any tool.
    5. REFINE     vetted objects join the labelled set (marked as person-vetted) and the models retrain. The
                  uncertain objects closest to a threshold are offered for vetting first.

WARNING, printed in every report: the labels of new objects are predictions. The purity figures are measured
on the labelled survey and transfer only if the new survey resembles it (see the domain-shift check);
objects of a kind the training set never contained are flagged as novel only if they look different
enough; and a human has to check a sample before candidates are used.
"""
__version__ = "2026.12.31.4"

import base64
import io
import json
import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd

import image_features as IF

WARNING_TEXT = (
    "These labels are machine predictions, not classifications. Purity and completeness are measured on the "
    "labelled (training) survey and hold for the new survey only if it resembles the training survey (see "
    "the domain-shift check: depth, resolution, bands, preprocessing). Objects of a kind never seen in "
    "training are flagged as 'novel' only when they look different enough; some will still be put in a known "
    "class. Vet a random sample of the candidates before using them, and report the vetted purity.")


def _log(msg, log):
    if log is not None:
        log(msg)


# ============================================================================================ reading
def read_catalogue(path):
    """CSV, TSV, FITS, VOTable, parquet, Excel... -> DataFrame (via ctdbnn_topcat.read_table)."""
    try:
        import ctdbnn_topcat as CTOP
        return CTOP.read_table(path)
    except ImportError:
        return pd.read_csv(path)


def load_cutouts(cutout_dir, catalogue, file_col="file", size=None, log=print):
    """Cutout images named in a catalogue column -> (images N x H x W x C, the catalogue rows found).
    File names are taken relative to cutout_dir; rows whose file is missing are left out (and counted)."""
    cat = read_catalogue(catalogue) if isinstance(catalogue, str) else catalogue.copy()
    if file_col not in cat.columns:
        raise ValueError(f"catalogue has no column {file_col!r}; columns: {list(cat.columns)[:20]}")
    arrays, keep = [], []
    for i, f in enumerate(cat[file_col].astype(str)):
        p = f if os.path.isabs(f) else os.path.join(cutout_dir, f)
        if os.path.exists(p):
            try:
                arrays.append(IF.read_image_file(p)); keep.append(i)
            except Exception as e:
                _log(f"   unreadable {p}: {e}", log)
    missing = len(cat) - len(keep)
    if not arrays:
        raise ValueError(f"none of the {len(cat):,} files named in {file_col!r} were found in {cutout_dir}")
    _log(f"read {len(keep):,} cutouts" + (f"; {missing:,} catalogue rows had no readable image" if missing else ""), log)
    return IF.stack_images(arrays, size), cat.iloc[keep].reset_index(drop=True)


def make_cutouts(images, catalogue, size=64, ra_col=None, dec_col=None, x_col=None, y_col=None,
                 image_col=None, log=print):
    """Cut stamps out of large images at the positions of a catalogue.
    images: one path or a list (FITS with a WCS, or ordinary image files). Positions: ra_col/dec_col (degrees,
    needs a WCS) or x_col/y_col (pixels, 0-based). image_col: catalogue column naming the image of each row
    (otherwise each row goes to the first image whose footprint contains it). Stamps reaching past an edge
    are padded with zeros. Returns (images N x size x size x C, catalogue rows kept, with 'source_image')."""
    from astropy.nddata import Cutout2D
    cat = read_catalogue(catalogue) if isinstance(catalogue, str) else catalogue.copy()
    paths = [images] if isinstance(images, str) else list(images)
    sky = ra_col is not None and dec_col is not None
    if not sky and (x_col is None or y_col is None):
        raise ValueError("give ra_col and dec_col (with WCS images) or x_col and y_col (pixel positions)")
    loaded = []
    for p in paths:
        if p.lower().endswith((".fits", ".fit", ".fts", ".fz")):
            from astropy.io import fits
            from astropy.wcs import WCS
            with fits.open(p) as hd:
                hdu = next(h for h in hd if h.data is not None and h.data.ndim >= 2)
                data = np.asarray(hdu.data, np.float32)
                data = data if data.ndim == 2 else data[0]
                wcs = WCS(hdu.header) if sky else None
            loaded.append((p, data[..., None], wcs))
        else:
            loaded.append((p, IF.read_image_file(p), None))
    stamps, keep, src = [], [], []
    if sky:
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        coords = SkyCoord(cat[ra_col].values * u.deg, cat[dec_col].values * u.deg)
    for i in range(len(cat)):
        cands = loaded
        if image_col is not None:
            name = str(cat[image_col].iloc[i])
            cands = [l for l in loaded if os.path.basename(l[0]) == os.path.basename(name)] or loaded
        for p, data, wcs in cands:
            H, W = data.shape[:2]
            if sky:
                if wcs is None:
                    continue
                x, y = wcs.world_to_pixel(coords[i])
            else:
                x, y = float(cat[x_col].iloc[i]), float(cat[y_col].iloc[i])
            if not (0 <= x < W and 0 <= y < H):
                continue
            chans = [Cutout2D(data[..., c], (x, y), (size, size), mode="partial", fill_value=0).data
                     for c in range(data.shape[2])]
            st = np.stack(chans, -1).astype(np.float32)
            if data.dtype != np.uint8 and (st.max() > 1 or st.min() < 0):     # FITS: robust scale per stamp
                lo, hi = np.percentile(st, [0.5, 99.9])
                st = np.clip((st - lo) / max(hi - lo, 1e-12), 0, 1)
            stamps.append(st); keep.append(i); src.append(os.path.basename(p))
            break
    if not stamps:
        raise ValueError("no catalogue position fell inside the images")
    out = cat.iloc[keep].reset_index(drop=True)
    out["source_image"] = src
    _log(f"cut {len(stamps):,} stamps of {size}x{size} from {len(paths)} image(s)"
         + (f"; {len(cat) - len(keep):,} positions outside every image" if len(keep) < len(cat) else ""), log)
    return np.stack(stamps), out


def load_labelled(source, label_col=None, file_col="file", cutout_dir=None, size=None, log=print):
    """Classified images -> (images, class name per image, catalogue or None). source: a folder of class
    sub-folders, or a catalogue (with cutout_dir, file_col and label_col)."""
    if os.path.isdir(source) and label_col is None:
        imgs, names, paths = IF.read_image_folder(source, size=size, log=log)
        return imgs, np.asarray(names).astype(str), pd.DataFrame({"file": [os.path.relpath(p, source) for p in paths]})
    imgs, cat = load_cutouts(cutout_dir or os.path.dirname(source), source, file_col, size, log)
    if label_col not in cat.columns:
        raise ValueError(f"catalogue has no label column {label_col!r}")
    return imgs, cat[label_col].astype(str).values, cat


# ============================================================================================ CT-DBNN members
def _train_ctdbnn(F, y_names, name, bins, rounds, workdir, log):
    """Adaptive CT-DBNN on a feature table (likelihoods from all objects; adaptive training set). Returns
    (adaptive wrapper, leave-one-out log-posteriors of the labelled objects, class names in column order,
    mask of the remaining objects, i.e. those not in the adaptive training set)."""
    import contextlib
    import adaptive_ctdbnn as A
    os.makedirs(workdir, exist_ok=True)
    df = F.copy()
    df["target"] = y_names
    path = os.path.abspath(os.path.join(workdir, f"{name}_labelled.csv"))
    df.to_csv(path, index=False)
    cfg = {"resol": bins, "max_adaptive_rounds": rounds, "holdout_fraction": 0.0, "epoch_capture": "off",
           "reuse_label_map": False, "enable_visualization": False}
    buf = io.StringIO()
    here = os.getcwd()
    try:                                         # the wrapper's model and report files go into workdir
        os.chdir(workdir)
        with contextlib.redirect_stdout(buf):
            am = A.AdaptiveCTDBNN(f"cand_{name}", cfg)
            am.load_and_preprocess_data(path, target_column="target")
            am.adaptive_learn()
    finally:
        os.chdir(here)
    X, y = np.asarray(am.X_full, float), np.asarray(am.y_full, float)
    lab = am.class_labels
    codes = sorted(lab)
    names = [str(lab[c]) for c in codes]
    with contextlib.redirect_stdout(io.StringIO()):
        L = am.model.predict_log_proba_counted(X, y)          # leave-one-out, as log-probabilities
    # the remaining objects: not in the adaptive training set, so their labels never trained the weights; with
    # their own count removed they are the Bayesian test set (the training objects are not used for calibration)
    rem = np.ones(len(X), bool)
    rem[np.asarray(am.best_training_indices, int)] = False
    ok = np.asarray(names)[L.argmax(1)] == np.asarray(y_names)
    _log(f"   {name}: {int((~rem).sum()):,} training objects chosen of {len(X):,}; accuracy on the "
         f"{int(rem.sum()):,} remaining objects (leave-one-out) {float(ok[rem].mean()):.3f}", log)
    return am, L, names, rem


def _predict_new(am, F):
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        return am.model.predict_log_proba(np.asarray(F.values, float))


def fit_temperature(logp, y_idx):
    """Temperature scaling (Guo et al. 2017): the T that makes softmax(log P / T) best predict the true
    classes (lowest log loss) of the labelled objects, scored leave-one-out. Searched on a log grid."""
    logp = np.asarray(logp, float)
    best, bestT = np.inf, 1.0
    for T in np.geomspace(0.5, 5000, 120):
        z = logp / T
        z = z - z.max(1, keepdims=True)
        lse = np.log(np.exp(z).sum(1))
        nll = float(np.mean(lse - z[np.arange(len(z)), y_idx]))
        if nll < best:
            best, bestT = nll, float(T)
    return bestT


def scaled(logp, T):
    z = np.asarray(logp, float) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def tempered(logp, n_features):
    """softmax(log P / T) with T = n_features^2, the number of pair terms in the product. CT-DBNN's posterior
    multiplies n^2 factors, so it is 0 or 1 to machine precision for most objects and cannot rank them; the
    tempered posterior keeps the order and spreads the values, and the calibration (isotonic, on the labelled
    objects) then turns it into a measured probability of being right."""
    z = np.asarray(logp, float) / float(max(n_features, 1) ** 2)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ============================================================================================ selector
# ============================================================================================ data
class ColumnPipeline:
    """Catalogue columns as a committee member ('columns'): the columns themselves are CT-DBNN's features (its
    bins take any scale; missing values are left out of the product), and their z-scores are the space in which
    novelty is measured. Same interface as image_features.FeaturePipeline."""

    method = "columns"

    def __init__(self, columns):
        self.columns = list(columns)

    def fit_transform(self, X, y=None, log=None):
        X = np.asarray(X, float)
        self.mu_ = np.nanmean(X, 0)
        sd = np.nanstd(X, 0)
        self.sd_ = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        self.mu_ = np.where(np.isfinite(self.mu_), self.mu_, 0.0)
        return self.transform(X, log)

    def transform(self, X, log=None):
        X = np.asarray(X, float)
        F = pd.DataFrame(X, columns=self.columns)
        N = np.nan_to_num((X - self.mu_) / self.sd_, nan=0.0, posinf=0.0, neginf=0.0)
        return F, N


class ObjectData:
    """The objects a selector learns from or selects in: images (N x H x W [x C]), catalogue columns (N x d),
    or both for the same objects (a committee can then mix image members with a 'columns' member, e.g.
    morphology and photometry)."""

    def __init__(self, images=None, table=None, columns=None, rows=None):
        self.images = None if images is None else np.asarray(images)
        self.table = None if table is None else np.asarray(table, float)
        self.columns = list(columns or [])
        self.rows = rows                      # the catalogue rows as a DataFrame (for vetting cards), optional
        n = {len(a) for a in (self.images, self.table) if a is not None}
        if len(n) != 1:
            raise ValueError("give images, catalogue columns, or both for the same objects")

    @classmethod
    def make(cls, data=None, columns=None, catalogue=None):
        """images array | DataFrame (with columns: which to use; default every numeric one) | dict(images=...,
        table=DataFrame) | ObjectData. catalogue: the rows of the images, used for 'columns' if given."""
        if isinstance(data, ObjectData):
            return data
        images, table = None, None
        if isinstance(data, dict):
            images, table = data.get("images"), data.get("table")
        elif isinstance(data, pd.DataFrame):
            table = data
        else:
            images = data
        if table is None and columns and catalogue is not None:
            table = catalogue
        tab, cols = None, None
        if table is not None:
            cols = list(columns) if columns else [c for c in table.columns if pd.api.types.is_numeric_dtype(table[c])]
            miss = [c for c in cols if c not in table.columns]
            if miss:
                raise ValueError(f"columns not in the table: {miss}")
            tab = table[cols].apply(pd.to_numeric, errors="coerce").values
        return cls(images, tab, cols, table.reset_index(drop=True) if isinstance(table, pd.DataFrame) else None)

    def __len__(self):
        return len(self.images) if self.images is not None else len(self.table)

    @property
    def kind(self):
        return "both" if self.images is not None and self.table is not None else (
            "images" if self.images is not None else "table")

    def subset(self, idx):
        return ObjectData(None if self.images is None else self.images[idx],
                          None if self.table is None else self.table[idx], self.columns,
                          None if self.rows is None else self.rows.iloc[np.arange(len(self))[idx]].reset_index(drop=True))

    def for_member(self, m):
        if m == "columns":
            if self.table is None:
                raise ValueError("member 'columns' needs catalogue columns")
            return self.table
        if self.images is None:
            raise ValueError(f"member '{m}' needs images")
        return self.images

    def concat(self, other):
        imgs = None
        if self.images is not None:
            old = IF.as_float_images(self.images)
            new = IF.as_float_images(other.images)
            if new.shape[1:] != old.shape[1:]:              # other size or channels: match the labelled images
                new = IF.stack_images(list(new) + [old[0]], size=old.shape[1:3])[:-1]
                if new.shape[3] != old.shape[3]:
                    new = new.mean(3, keepdims=True) if old.shape[3] == 1 else np.repeat(new, old.shape[3], axis=3)
            imgs = np.concatenate([old, new])
        tab = None if self.table is None else np.concatenate([self.table, other.table])
        rows = None if self.rows is None or other.rows is None else pd.concat([self.rows, other.rows], ignore_index=True)
        return ObjectData(imgs, tab, self.columns, rows)


def table_bins(labels):
    """Bins per feature for catalogue columns: about sqrt(median class size), 8 to 64 (the pairs of a few
    hundred objects per class fill too few cells at 128 bins)."""
    counts = pd.Series(labels).value_counts()
    return int(min(64, max(8, round(np.sqrt(float(counts.median()))))))


class CandidateSelector:
    """Learn from classified objects (images, catalogue rows, or both), calibrate, and select candidates in
    new data. See the module text.

    members   feature sets, each with its own CT-DBNN; a candidate needs all of them to agree. Images:
              'pretrained' (DINOv2, or an ImageNet ResNet), 'vicreg', 'descriptors' (morphology numbers),
              'pixels'. Catalogues: 'columns' (the chosen columns: photometry, colours, sizes, ...).
    columns   catalogue columns for the 'columns' member (default: every numeric column).
    preset    'general' or 'morphology' (orientation- and colour-free, for galaxies and cells).
    purity    target purity of every class's candidate list (e.g. 0.95).
    """

    def __init__(self, members=("pretrained", "descriptors"), preset="general", purity=0.95, n_features=16,
                 bins=None, rounds=10, k_neighbours=10, novelty_quantile=0.99, min_selected=5,
                 vicreg_epochs=None, use_labels=False, calibration_share=0.25, seed=0, workdir="candidate_work",
                 columns=None):
        self.members, self.preset, self.purity = list(members), preset, purity
        self.columns = list(columns) if columns else None
        # Calibration needs objects whose errors are like the new survey's. The objects adaptive learning leaves
        # out are, by construction, the ones it already gets right (it moves the failures into training), so
        # thresholds set on them promise purity 1.0. A stratified share of the labelled objects is therefore
        # set aside: not counted, not trained on, not selected, and classified once by the finished model.
        # 0 calibrates on the remaining objects instead (optimistic).
        self.calibration_share, self.seed = float(calibration_share), int(seed)
        self.n_features, self.bins, self.rounds = n_features, bins, rounds
        self.k, self.novelty_quantile, self.min_selected = k_neighbours, novelty_quantile, min_selected
        self.vicreg_epochs, self.use_labels, self.workdir = vicreg_epochs, use_labels, workdir
        self.history = []

    # ------------------------------------------------------------------ learn and calibrate
    def fit(self, imgs, labels, label_source=None, log=print, catalogue=None):
        """imgs: N x H x W (x C) images, or a DataFrame of catalogue rows, or dict(images=..., table=...), or
        ObjectData; labels: class name per object; label_source: per object, e.g. 'expert' or
        'person-vetted' (default 'expert'); catalogue: the rows of the images (for a 'columns' member)."""
        t0 = time.time()
        self.__dict__.pop("_F_old", None)          # features of an earlier labelled set
        data = ObjectData.make(imgs, getattr(self, "columns", None), catalogue)
        if data.images is None:                      # catalogue only: the columns are the only member
            if [m for m in self.members if m != "columns"]:
                _log(f"   no images: the committee is the catalogue columns ({', '.join(data.columns)})", log)
            self.members = ["columns"]
        elif "columns" in self.members and data.table is None:
            raise ValueError("member 'columns' needs catalogue columns (give the catalogue and the columns)")
        self.columns = data.columns or None
        self.data_ = data
        self.imgs_ = data.images
        self.labels_ = np.asarray(labels).astype(str)
        self.label_source_ = np.asarray(label_source if label_source is not None else ["expert"] * len(labels))
        self.classes_ = sorted(set(self.labels_))
        K = len(self.classes_)
        yk = np.array([self.classes_.index(c) for c in self.labels_])
        # bins per feature: set by hand; for images at least ceil(sqrt(pixels per image)) (64 x 64 stamps ->
        # 64), never < 8; for catalogue columns only, about sqrt(median class size), 8 to 64
        if self.bins:
            self.bins_, why = int(self.bins), "set"
        elif data.images is not None:
            self.bins_ = max(8, IF.min_image_bins(data.images, "pixels"))
            why = f"ceil(sqrt(pixels per image)) for {data.images.shape[1]} x {data.images.shape[2]}"
        else:
            self.bins_, why = table_bins(self.labels_), "about sqrt(median class size)"
        what = {"images": "images", "table": "catalogue rows", "both": "objects (images and catalogue rows)"}[data.kind]
        _log(f"Learning {K} classes from {len(yk):,} classified {what} with members {self.members}"
             + (f" (preset {self.preset})" if data.images is not None else "")
             + (f", columns {', '.join(data.columns)}" if "columns" in self.members else "")
             + f"; {self.bins_} bins per feature ({why})", log)
        self.pipes_, self.models_, self.P_loo_, self.nov_, self.T_, self.rem_ = {}, {}, {}, {}, {}, {}
        cal = np.zeros(len(yk), bool)                # the calibration share (stratified)
        self.calibration_share = float(getattr(self, "calibration_share", 0.0))   # selectors saved before it: 0
        if self.calibration_share > 0:
            rng = np.random.default_rng(int(getattr(self, "seed", 0)))
            for k in range(K):
                idx = np.where(yk == k)[0]
                n_cal = int(round(self.calibration_share * len(idx)))
                if len(idx) - n_cal >= 2 and n_cal > 0:
                    cal[rng.choice(idx, n_cal, replace=False)] = True
            _log(f"   calibration share: {int(cal.sum()):,} labelled objects ({self.calibration_share:.0%}) set aside "
                 f"(not counted, not trained on); the purity thresholds are set on them", log)
        self.cal_ = cal
        for m in self.members:
            _log(f" member '{m}':", log)
            pipe = ColumnPipeline(data.columns) if m == "columns" else \
                IF.FeaturePipeline(m, self.preset, self.n_features, epochs=self.vicreg_epochs, use_labels=self.use_labels)
            X = data.for_member(m)
            F_fit, N_fit = pipe.fit_transform(X[~cal], yk[~cal], log=log)
            if cal.any():                              # the extractor never sees the calibration labels
                F_cal, N_cal = pipe.transform(X[cal], log=log)
                F = pd.concat([F_fit, F_cal]).iloc[np.argsort(np.r_[np.where(~cal)[0], np.where(cal)[0]])]
                F = F.reset_index(drop=True)
                N = np.empty((len(yk), N_fit.shape[1]))
                N[~cal], N[cal] = N_fit, N_cal
            else:
                F, N = F_fit, N_fit
            am, L_fit, names, rem_fit = _train_ctdbnn(F[~cal].reset_index(drop=True), self.labels_[~cal], m,
                                                      self.bins_, self.rounds, self.workdir, log)
            L = np.empty((len(yk), L_fit.shape[1]))
            L[~cal] = L_fit
            if cal.any():
                L[cal] = _predict_new(am, F[cal])
                ok = np.asarray(names)[L[cal].argmax(1)] == self.labels_[cal]
                _log(f"   {m}: accuracy on the {int(cal.sum()):,} calibration objects {ok.mean():.3f}", log)
                rem = cal.copy()
            else:
                rem = np.zeros(len(yk), bool)
                rem[~cal] = rem_fit
            self.rem_[m] = rem
            order = [names.index(c) for c in self.classes_]
            self.pipes_[m], self.models_[m] = pipe, (am, order)
            Lo = L[:, order]
            self.T_[m] = fit_temperature(Lo[rem], yk[rem])     # on the remaining objects only
            self.P_loo_[m] = scaled(Lo, self.T_[m])
            _log(f"   {m}: temperature {self.T_[m]:.1f} (log-probabilities divided by it give calibrated "
                 f"class probabilities; CT-DBNN's own are 0 or 1 to machine precision)", log)
            # ---- novelty in this member's space: distance to the k nearest labelled objects
            from sklearn.neighbors import NearestNeighbors
            nn_ = NearestNeighbors(n_neighbors=self.k + 1).fit(N)
            d, _ = nn_.kneighbors(N)
            d_loo = d[:, 1:].mean(1)                             # without itself
            self.nov_[m] = (nn_, float(np.quantile(d_loo, self.novelty_quantile)))
        # ---- committee on the labelled objects (leave-one-out) and calibration
        cls, score, agree = self._committee(self.P_loo_)
        correct = cls == yk
        # calibrate on the calibration share (or, with calibration_share=0, on the remaining data of every member)
        rem_all = np.all([self.rem_[m] for m in self.members], axis=0)
        self.calibration_, self.thresholds_ = self._calibrate(cls[rem_all], score[rem_all], correct[rem_all],
                                                              yk[rem_all])
        self.prior_train_ = np.bincount(yk, minlength=K) / len(yk)
        self.loo_ = pd.DataFrame({"true": self.labels_, "pred": np.asarray(self.classes_)[cls], "score": score,
                                  "agree": agree, "correct": correct, "remaining": rem_all})
        acc = float(correct[rem_all].mean())
        _log(f"Committee on the {int(rem_all.sum()):,} " + ("calibration objects (set aside: not counted, not trained "
             f"on)" if self.cal_.any() else "remaining labelled objects (no member trained on them; leave-one-out)") +
             f": agree on {agree[rem_all].mean():.1%}, accuracy {acc:.3f}; calibration and thresholds "
             f"use these objects only. Novelty: an object is novel when, in any member's feature space, it is farther from "
             f"its {self.k} nearest labelled objects than {self.novelty_quantile:.0%} of the labelled objects are. "
             f"Done in {time.time() - t0:.0f} s.", log)
        for c, t in self.thresholds_.items():
            _log(f"   {c:>20s}: confidence >= {t['threshold']:.3f} gives purity {t['purity']:.3f}, "
                 f"completeness {t['completeness']:.3f} (target {self.purity:.2f})" if np.isfinite(t["threshold"])
                 else f"   {c:>20s}: target purity {self.purity:.2f} not reached on the labelled data (best "
                      f"{t['purity']:.3f} for a list of at least {self.min_selected}); no candidates for this class", log)
        return self

    def recalibrate(self):
        """Thresholds again (e.g. after a new target purity), on the remaining labelled objects."""
        cls, score, agree = self._committee(self.P_loo_)
        yk = np.array([self.classes_.index(c) for c in self.labels_])
        r = np.all([self.rem_[m] for m in self.members], axis=0) if getattr(self, "rem_", None) else np.ones(len(yk), bool)
        self.calibration_, self.thresholds_ = self._calibrate(cls[r], score[r], (cls == yk)[r], yk[r])
        return self

    def _committee(self, Ps):
        """Per object: class of the first member, committee score = the lowest member posterior of that class
        if every member picks it, else 0; and whether they agree."""
        mats = [Ps[m] for m in self.members]
        cls = mats[0].argmax(1)
        agree = np.all([M.argmax(1) == cls for M in mats], axis=0)
        score = np.min([M[np.arange(len(cls)), cls] for M in mats], axis=0)
        return cls, np.where(agree, score, 0.0), agree

    def _calibrate(self, cls, score, correct, yk):
        """Per class: isotonic map score -> probability of being right (on the labelled objects, leave-one-
        out), and the lowest score whose candidate list reaches the target purity."""
        from sklearn.isotonic import IsotonicRegression
        cal, thr = {}, {}
        glob = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(score, correct)
        for k, c in enumerate(self.classes_):
            sel = cls == k
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(score[sel], correct[sel]) \
                if sel.sum() >= 30 and len(np.unique(correct[sel])) > 1 else glob
            cal[c] = iso
            s, ok = score[sel], correct[sel]
            order = np.argsort(-s)
            s, ok = s[order], ok[order]
            run_p = np.cumsum(ok) / np.arange(1, len(ok) + 1)
            n_true = int((yk == k).sum())
            # purity of everything at or above a threshold: walk down the ranking; keep the lowest score at
            # which the list still meets the target (with at least min_selected objects)
            good = np.where((run_p >= self.purity) & (np.arange(1, len(ok) + 1) >= self.min_selected) & (s > 0))[0]
            if len(good):
                j = good.max()
                thr[c] = {"threshold": float(s[j]), "purity": float(run_p[j]),
                          "completeness": float(ok[:j + 1].sum() / max(n_true, 1)), "selected": int(j + 1)}
            else:
                ok_n = run_p[self.min_selected - 1:] if len(run_p) >= self.min_selected else np.zeros(1)
                thr[c] = {"threshold": float("inf"), "purity": float(ok_n.max()),
                          "completeness": 0.0, "selected": 0}
            thr[c]["curve"] = pd.DataFrame({"score": s, "purity": run_p,
                                            "completeness": np.cumsum(ok) / max(n_true, 1)})
        return cal, thr

    # ------------------------------------------------------------------ select
    def select(self, imgs, catalogue=None, prior_shift=True, log=print):
        """New objects: images (with their catalogue rows, if any), a catalogue DataFrame (for a selector
        learned from catalogue columns), or both -> result table and report (also kept as self.result_ and
        self.report_)."""
        t0 = time.time()
        cols = getattr(self, "columns", None) if "columns" in self.members else None
        if isinstance(imgs, pd.DataFrame) and catalogue is None:
            catalogue = imgs
        data = ObjectData.make(imgs, cols, catalogue) if cols else ObjectData.make(imgs)
        if data.rows is None and isinstance(catalogue, pd.DataFrame):
            data.rows = catalogue.reset_index(drop=True)
        n, K = len(data), len(self.classes_)
        Ps, feats, novs = {}, {}, []
        for m in self.members:
            F, N = self.pipes_[m].transform(data.for_member(m), log=None)
            am, order = self.models_[m]
            Ps[m] = scaled(_predict_new(am, F)[:, order], self.T_[m])
            feats[m] = F
            nn_, thr_m = self.nov_[m]
            d, _ = nn_.kneighbors(N, n_neighbors=self.k)
            novs.append(d.mean(1) / thr_m)
        novelty = np.max(novs, axis=0)
        cls, score, agree = self._committee(Ps)
        p_cal = np.array([self.calibration_[self.classes_[k]].predict([s])[0] for k, s in zip(cls, score)])
        # ---- prior shift: class fractions of the new survey by EM (Saerens et al. 2002), non-novel objects
        Pm = np.mean([Ps[m] for m in self.members], axis=0)
        use = novelty <= 1
        pi_new = self.prior_train_.copy()
        if prior_shift and use.sum() >= 20:
            for _ in range(200):
                w = Pm[use] * (pi_new / np.maximum(self.prior_train_, 1e-9))
                w /= w.sum(1, keepdims=True)
                nxt = w.mean(0)
                if np.abs(nxt - pi_new).max() < 1e-6:
                    pi_new = nxt
                    break
                pi_new = nxt
        ratio = pi_new / np.maximum(self.prior_train_, 1e-9)
        # adjust the calibrated probability's odds by the prior ratio of the class against the others
        rest = (Pm * ratio).sum(1) - Pm[np.arange(n), cls] * ratio[cls]
        rest_w = rest / np.maximum(Pm.sum(1) - Pm[np.arange(n), cls], 1e-12)
        odds = p_cal / np.maximum(1 - p_cal, 1e-9) * ratio[cls] / np.maximum(rest_w, 1e-9)
        p_adj = odds / (1 + odds) if prior_shift else p_cal
        thr = np.array([self.thresholds_[self.classes_[k]]["threshold"] for k in cls])
        status = np.where(novelty > 1, "novel", np.where(agree & (score >= thr), "candidate", "uncertain"))
        res = pd.DataFrame() if catalogue is None else catalogue.reset_index(drop=True).copy()
        ours = {"class", "status", "committee_agrees", "score", "p_calibrated", "p_survey_prior", "novelty",
                "label_source"}
        clash = [c for c in res.columns if c in ours or str(c).startswith("P_")]
        if clash:                                    # keep the catalogue's own columns of these names
            res = res.rename(columns={c: f"{c}_catalogue" for c in clash})
            _log(f"   catalogue columns renamed (the result uses these names): "
                 + ", ".join(f"{c} -> {c}_catalogue" for c in clash), log)
        if "object" not in res.columns:
            res.insert(0, "object", np.arange(n))
        res["class"] = np.asarray(self.classes_)[cls]
        res["status"] = status
        res["committee_agrees"] = agree
        res["score"] = np.round(score, 5)
        res["p_calibrated"] = np.round(p_cal, 5)
        res["p_survey_prior"] = np.round(p_adj, 5)
        res["novelty"] = np.round(novelty, 4)
        for m in self.members:
            for j, c in enumerate(self.classes_):
                res[f"P_{m}_{c.replace(' ', '_')}"] = np.round(Ps[m][:, j], 5)      # temperature-scaled posteriors of each member
        res["label_source"] = "machine: CT-DBNN committee (" + "+".join(self.members) + ")"
        res["rank_in_class"] = res.groupby("class")["p_survey_prior"].rank(ascending=False, method="first").astype(int)
        # ---- domain shift: can a classifier tell labelled from new objects?
        shift = self._domain_shift(feats[self.members[0]], ratio, log)
        # ---- report
        rows = []
        for k, c in enumerate(self.classes_):
            s = (res["class"] == c) & (res["status"] == "candidate")
            exp_pur = float(res.loc[s, "p_survey_prior"].mean()) if s.any() else np.nan
            rows.append({"class": c, "candidates": int(s.sum()),
                         "uncertain": int(((res["class"] == c) & (res["status"] == "uncertain")).sum()),
                         "threshold": self.thresholds_[c]["threshold"],
                         "purity on labelled data": self.thresholds_[c]["purity"],
                         "completeness on labelled data": self.thresholds_[c]["completeness"],
                         "expected purity in this survey": exp_pur,
                         "expected contaminants": float((1 - res.loc[s, "p_survey_prior"]).sum()) if s.any() else 0.0,
                         "training fraction": float(self.prior_train_[k]),
                         "estimated survey fraction": float(pi_new[k])})
        summary = pd.DataFrame(rows)
        warn = [WARNING_TEXT]
        if shift["auc"] > 0.75:
            warn.append(f"DOMAIN SHIFT: a classifier tells the new objects from the labelled ones with AUC "
                        f"{shift['auc']:.2f} (0.5 = indistinguishable). The purity figures measured on the labelled "
                        f"survey probably do not hold here; most different features: {', '.join(shift['top'])}.")
        elif shift["auc"] > 0.6:
            warn.append(f"Mild domain shift (AUC {shift['auc']:.2f}): check a larger vetting sample.")
        nn_ = int((status == "novel").sum())
        if nn_:
            warn.append(f"{nn_:,} objects ({nn_ / n:.1%}) are unlike any labelled object and were not classified "
                        f"(status 'novel'); look at them: they may be a class the training set lacks.")
        if prior_shift and np.abs(pi_new - self.prior_train_).max() > 0.1:
            warn.append("The class mix of this survey differs from the training set's; probabilities were re-weighted "
                        "for the estimated mix (p_survey_prior). Rare classes become less pure.")
        no_thr = [c for c in self.classes_ if not np.isfinite(self.thresholds_[c]["threshold"])]
        if no_thr:
            warn.append(f"No candidates for {', '.join(no_thr)}: the target purity {self.purity:.2f} is not reached even "
                        f"on the labelled data.")
        self.result_, self.new_data_, self.new_imgs_ = res, data, data.images
        self.report_ = {"summary": summary, "warnings": warn, "domain_shift": shift,
                        "estimated_fractions": dict(zip(self.classes_, pi_new.round(4))),
                        "n_objects": n, "n_candidates": int((status == "candidate").sum()),
                        "n_uncertain": int((status == "uncertain").sum()), "n_novel": nn_,
                        "seconds": round(time.time() - t0)}
        _log(f"Selected {self.report_['n_candidates']:,} candidates, {self.report_['n_uncertain']:,} uncertain, "
             f"{nn_:,} novel of {n:,} objects ({time.time() - t0:.0f} s)", log)
        for w in warn:
            _log("⚠ " + w, log)
        return res

    def _domain_shift(self, F_new, ratio, log):
        """Can a classifier tell the new objects from the labelled ones? The labelled objects are first
        resampled to the new survey's estimated class mix, so that a different mix of the same kinds of
        objects does not count as a shift: what is left is a change in how objects of a class look
        (depth, resolution, noise, bands, preprocessing) or objects of new kinds."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_predict
        from sklearn.metrics import roc_auc_score
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        from scipy.stats import ks_2samp
        m0 = self.members[0]
        F_old, _ = self.pipes_[m0].transform(self._labelled().for_member(m0), log=None) \
            if not hasattr(self, "_F_old") else (self._F_old, None)
        self._F_old = F_old
        m = min(len(F_old), len(F_new), 3000)
        rng = np.random.default_rng(0)
        yk = np.array([self.classes_.index(c) for c in self.labels_])
        w = ratio[yk]
        med = np.nanmedian(F_old.values.astype(float), 0)                   # missing values: the median
        fill = lambda A: np.where(np.isfinite(A), A, med)
        a = fill(F_old.values.astype(float)[rng.choice(len(F_old), m, replace=True, p=w / w.sum())])
        b = fill(F_new.values.astype(float)[rng.choice(len(F_new), m, replace=False)])
        X = np.vstack([a, b]); y = np.r_[np.zeros(m), np.ones(m)]
        p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X, y, cv=5,
                              method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y, p))
        ks = sorted(((ks_2samp(F_old[c].dropna(), F_new[c].dropna()).statistic, c) for c in F_old.columns
                     if F_old[c].notna().any() and F_new[c].notna().any()), reverse=True)
        return {"auc": auc, "top": [c for _, c in ks[:4]], "ks": {c: round(float(v), 3) for v, c in ks}}

    def _labelled(self):
        """The labelled objects (selectors saved before catalogues were supported kept only imgs_)."""
        return getattr(self, "data_", None) or ObjectData(images=self.imgs_)

    # ------------------------------------------------------------------ vetting and refinement
    def vetting_queue(self, n=100):
        """The objects whose vetting teaches most: uncertain ones nearest their class threshold, and
        committee disagreements (active learning). Returns result rows."""
        r = self.result_
        u = r[r["status"] == "uncertain"].copy()
        thr = u["class"].map(lambda c: self.thresholds_[c]["threshold"]).replace(np.inf, 1.0)
        u["distance_to_threshold"] = (u["score"] - thr).abs()
        return u.sort_values(["committee_agrees", "distance_to_threshold"]).head(n)

    def add_verdicts(self, verdicts, log=print):
        """Vetted objects join the labelled set and the models retrain. verdicts: CSV path or DataFrame with
        columns 'object' (the result's object number) and 'verdict' (accept / reject / unsure) and,
        optionally, 'class' (the right class when it is not the predicted one). Accepted objects take the
        predicted class; rejected ones with a 'class' take that class; others are left out."""
        v = pd.read_csv(verdicts) if isinstance(verdicts, str) else verdicts.copy()
        r = self.result_.set_index("object")
        new_idx, new_lab = [], []
        for _, row in v.iterrows():
            o = int(row["object"])
            if o not in r.index:
                continue
            verdict = str(row.get("verdict", "")).strip().lower()
            cls = str(row.get("class", "") or "").strip()
            if cls in ("", "nan", "None"):
                cls = r.loc[o, "class"] if verdict == "accept" else ""
            if verdict in ("accept", "reject", "relabel") and cls in self.classes_:
                new_idx.append(o); new_lab.append(cls)
        if not new_idx:
            _log("no usable verdicts (accepted objects, or rejected ones with a class)", log)
            return self
        before = len(self.labels_)
        new_data = getattr(self, "new_data_", None) or ObjectData(images=self.new_imgs_)
        imgs = self._labelled().concat(new_data.subset(np.asarray(new_idx)))
        labels = np.concatenate([self.labels_, new_lab])
        src = np.concatenate([self.label_source_, ["person-vetted"] * len(new_lab)])
        self.history.append({"time": time.strftime("%Y-%m-%d %H:%M"), "added": len(new_lab), "labelled_before": before})
        _log(f"Adding {len(new_lab):,} vetted objects to the {before:,} labelled ones and retraining", log)
        return self.fit(imgs, labels, src, log=log)  # imgs: ObjectData

    def vetted_purity(self, verdicts):
        """Purity of the candidate lists measured from a person's verdicts on a RANDOM sample of candidates
        (the vetting page's 'random sample' tab), with 95 % Wilson intervals. Verdicts on the uncertain
        objects must not be used here: they are not a random sample of the candidates."""
        v = pd.read_csv(verdicts) if isinstance(verdicts, str) else verdicts.copy()
        r = self.result_.set_index("object")
        v = v[v["object"].isin(r.index[r["status"] == "candidate"])]
        v = v[v["verdict"].isin(["accept", "reject"])]
        rows = []
        for c, d in v.groupby(v["object"].map(r["class"])):
            n, k = len(d), int((d["verdict"] == "accept").sum())
            z = 1.96
            centre = (k + z * z / 2) / (n + z * z)
            half = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
            rows.append({"class": c, "vetted": n, "accepted": k, "purity": k / n,
                         "95% low": max(0, centre - half), "95% high": min(1, centre + half),
                         "expected": float(r.loc[d["object"], "p_survey_prior"].mean())})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ saving
    def save(self, path):
        """Pickle the selector (pipelines, models, calibration; the pretrained network itself is reloaded)."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        return path

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)

    # ------------------------------------------------------------------ outputs
    def write_outputs(self, out_dir, per_class=200, log=print):
        """Result table (CSV, VOTable), report (Markdown), calibration figure, interactive vetting page,
        static gallery and a verdict CSV to fill in. Returns a dict of paths."""
        os.makedirs(out_dir, exist_ok=True)
        r = self.result_
        paths = {"csv": os.path.join(out_dir, "candidates.csv")}
        r.to_csv(paths["csv"], index=False)
        try:
            import ctdbnn_topcat as CTOP
            paths["votable"] = os.path.join(out_dir, "candidates.vot")
            CTOP.write_table(r, paths["votable"])
        except Exception as e:
            _log(f"   VOTable not written: {e}", log)
        paths["calibration_png"] = self.plot_calibration(os.path.join(out_dir, "calibration.png"))
        paths["report"] = self.write_report(os.path.join(out_dir, "report.md"))
        paths["vetting_html"] = write_vetting_page(self, os.path.join(out_dir, "vetting.html"), per_class)
        paths["gallery_html"], paths["verdicts_csv"] = write_static_gallery(self, out_dir, per_class)
        _log("Outputs: " + ", ".join(f"{k}: {os.path.basename(v)}" for k, v in paths.items() if v), log)
        return paths

    def plot_calibration(self, path):
        # an Agg figure, not pyplot: safe from a worker thread (the Survey Workbench) and with any GUI backend
        import matplotlib
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        K = len(self.classes_)
        fig = Figure(figsize=(11, 4))
        FigureCanvasAgg(fig)
        ax = fig.subplots(1, 2)
        for k, c in enumerate(self.classes_):
            cur = self.thresholds_[c]["curve"]
            col = matplotlib.colormaps['tab10'](k % 10)
            ax[0].plot(cur["completeness"], cur["purity"], color=col, label=c)
            t = self.thresholds_[c]
            if np.isfinite(t["threshold"]):
                ax[0].plot(t["completeness"], t["purity"], "o", color=col)
        ax[0].axhline(self.purity, color="#888", ls="--", lw=1)
        ax[0].set_xlabel("completeness (labelled data, leave-one-out)")
        ax[0].set_ylabel("purity of the candidate list")
        ax[0].set_title("purity against completeness; dots: chosen thresholds", loc="left", fontsize=10)
        ax[0].legend(fontsize=8, frameon=False)
        if hasattr(self, "result_"):
            ax[1].hist(np.clip(self.result_["novelty"], 0, 4), bins=60, color="#257de0")
            ax[1].axvline(1, color="#f47230", lw=2)
            ax[1].set_xlabel("novelty (1 = farther than 99 % of labelled objects from their neighbours)")
            ax[1].set_ylabel("new objects")
            ax[1].set_title("how familiar the new objects are", loc="left", fontsize=10)
        else:
            ax[1].axis("off")
        for a in ax:
            a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        return path

    def write_report(self, path):
        rep = self.report_
        s = rep["summary"].copy()
        lines = [f"# Candidate selection report", "",
                 f"{rep['n_objects']:,} new objects: **{rep['n_candidates']:,} candidates**, {rep['n_uncertain']:,} "
                 f"uncertain, {rep['n_novel']:,} novel. Committee: {', '.join(self.members)}; preset {self.preset}; "
                 f"target purity {self.purity:.2f}; learned from {len(self.labels_):,} labelled objects "
                 f"({int((self.label_source_ == 'person-vetted').sum()):,} of them person-vetted).", "",
                 "## Warnings", ""] + [f"- {w}" for w in rep["warnings"]] + ["", "## Per class", "",
                 _markdown_table(s.round(3)),
                 "", f"Domain-shift check: AUC {rep['domain_shift']['auc']:.3f} (0.5 = the new objects look like the "
                 f"labelled ones).", "", "![calibration](calibration.png)", "",
                 "## How to vet", "",
                 "Open `vetting.html` in a browser: accept (a), reject (r), unsure (u), or pick the right class; the "
                 "verdicts are saved in the browser and downloaded as `verdicts.csv`. Or fill in "
                 "`verdicts_template.csv` from `gallery.html` or any other tool (columns: object, verdict, class). "
                 "Then `CandidateSelector.add_verdicts('verdicts.csv')` adds them to the labelled set and retrains. "
                 "Vet the **random sample** tab to measure the real purity (`CandidateSelector.vetted_purity`); "
                 "vet the **uncertain** tab to teach the model the hard cases. Do not mix the two when you quote a "
                 "purity."]
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        return path


def _markdown_table(df):
    """A DataFrame as a Markdown table, without needing the 'tabulate' package."""
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.values) + " |")
    return "\n".join(out)


# ============================================================================================ vetting pages
def _thumb(img, px=96):
    from PIL import Image
    a = np.asarray(img, np.float32)
    a = a if a.max() <= 1.5 else a / 255.0
    a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    a = a[..., 0] if a.ndim == 3 and a.shape[2] == 1 else a
    im = Image.fromarray(a).resize((px, px), Image.NEAREST if a.shape[0] < px / 2 else Image.BILINEAR)
    b = io.BytesIO()
    im.save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode()


def _card_picture(sel, o):
    """A thumbnail for image objects; for catalogue rows, the first few columns as text."""
    data = getattr(sel, "new_data_", None)
    if data is None or data.images is not None:
        imgs = data.images if data is not None else sel.new_imgs_
        return f'<img src="data:image/png;base64,{_thumb(imgs[o])}">'
    vals = "".join(f"<tr><td>{c}</td><td>{v:.4g}</td></tr>" for c, v in zip(data.columns[:8], data.table[o][:8]))
    return f'<table class="vals">{vals}</table>'


def _pages(sel, per_class):
    r = sel.result_
    tabs = []
    for c in sel.classes_:
        t = r[(r["class"] == c) & (r["status"] == "candidate")].sort_values("p_survey_prior", ascending=False)
        tabs.append((f"{c} (candidates)", t.head(per_class)))
    cand = r[r["status"] == "candidate"]
    if len(cand):
        nper = max(10, per_class // 4)
        rs = pd.concat([d.sample(min(len(d), nper), random_state=0) for _, d in cand.groupby("class")])
        tabs.append(("random sample of candidates: vet to measure purity", rs))
    tabs.append(("uncertain: vet these to improve the model", sel.vetting_queue(per_class)))
    tabs.append(("novel", r[r["status"] == "novel"].sort_values("novelty", ascending=False).head(per_class)))
    return tabs


def write_vetting_page(sel, path, per_class=200):
    """A self-contained HTML page: thumbnails per class (candidates by probability), the uncertain objects
    to vet first, and the novel ones. Click or press a / r / u to accept, reject or mark unsure, pick another
    class from the menu; verdicts are kept in the browser and downloaded as verdicts.csv."""
    tabs = _pages(sel, per_class)
    items, tab_html = [], []
    for ti, (name, t) in enumerate(tabs):
        cards = []
        for _, row in t.iterrows():
            o = int(row["object"])
            ident = next((str(row[c]) for c in ("id", "ID", "objid", "name", "object_id", "file") if c in row.index), str(o))
            cards.append(
                f'<div class="card" data-o="{o}" data-pred="{row["class"]}" tabindex="0">'
                + _card_picture(sel, o) +
                f'<div class="meta"><b>{row["class"]}</b> p={row["p_survey_prior"]:.2f} nov={row["novelty"]:.2f}<br>'
                f'<span class="id">{ident}</span></div>'
                f'<div class="btns"><button data-v="accept">✓</button><button data-v="reject">✗</button>'
                f'<button data-v="unsure">?</button><select>' +
                "".join(f'<option{" selected" if c == row["class"] else ""}>{c}</option>' for c in sel.classes_) +
                '</select></div></div>')
        tab_html.append(f'<section id="t{ti}" class="tab{" on" if ti == next((i for i, (_, tt) in enumerate(tabs) if len(tt)), 0) else ""}">'
                        f'<p class="hint">{len(t):,} shown</p><div class="grid">{"".join(cards)}</div></section>')
    first = next((i for i, (_, t) in enumerate(tabs) if len(t)), 0)
    buttons = "".join(f'<button class="tb{" on" if i == first else ""}" data-t="t{i}">{n} ({len(t)})</button>'
                      for i, (n, t) in enumerate(tabs))
    warn = "".join(f"<li>{w}</li>" for w in sel.report_["warnings"])
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Candidate vetting</title>
<style>
body{{font:14px system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}}
.warn{{background:#fff4e5;border-left:4px solid #f2a600;padding:8px 14px;margin-bottom:12px}}
.tabs{{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0}} .tb{{border:1px solid #ccc;background:#fff;padding:6px 10px;border-radius:6px;cursor:pointer}}
.tb.on{{background:#257de0;color:#fff;border-color:#257de0}} .tab{{display:none}} .tab.on{{display:block}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:8px}}
.card{{background:#fff;border:2px solid #ddd;border-radius:8px;padding:6px;outline:none}}
.card:focus{{border-color:#257de0}} .card img{{width:100%;image-rendering:auto;border-radius:4px;background:#000}}
.vals{{font-size:11px;border-collapse:collapse;width:100%}} .vals td{{padding:0 3px;border-bottom:1px solid #eee}}
.card.accept{{border-color:#00b894;background:#e9fbf5}} .card.reject{{border-color:#d63031;background:#fdeeee}}
.card.unsure{{border-color:#f2a600;background:#fff8e6}} .card.relabel{{border-color:#8b5cf6;background:#f3eefe}}
.meta{{font-size:11px;margin:4px 0}} .id{{color:#777}} .btns{{display:flex;gap:3px;flex-wrap:wrap}}
.btns button{{flex:1;padding:2px 0;cursor:pointer}} select{{width:100%;font-size:11px;margin-top:3px}}
.bar{{position:sticky;top:0;background:#fafafa;padding:8px 0;z-index:2;display:flex;gap:10px;align-items:center}}
.hint{{color:#666;font-size:12px}}
</style></head><body>
<h2>Candidate vetting</h2>
<div class="warn"><b>Read before vetting.</b><ul>{warn}</ul></div>
<div class="bar"><button id="dl">⬇ Download verdicts.csv</button><span id="count"></span>
<span class="hint">Keys on a focused card: <b>a</b> accept, <b>r</b> reject, <b>u</b> unsure, arrows move.
Rejecting with another class chosen in the menu relabels the object.</span></div>
<div class="tabs">{buttons}</div>
{''.join(tab_html)}
<script>
const KEY = "ctdbnn_vetting_" + location.pathname;
let V = {{}};
try {{ V = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{ V = {{}}; }}
function save() {{ try {{ localStorage.setItem(KEY, JSON.stringify(V)); }} catch (e) {{}} count(); }}
function count() {{ document.getElementById("count").textContent = Object.keys(V).length + " verdicts"; }}
function paint(card) {{
  const v = V[card.dataset.o]; card.classList.remove("accept", "reject", "unsure", "relabel");
  if (v) {{ card.classList.add(v.verdict === "reject" && v.cls && v.cls !== card.dataset.pred ? "relabel" : v.verdict);
           card.querySelector("select").value = v.cls || card.dataset.pred; }}
}}
function setV(card, verdict) {{
  const cls = card.querySelector("select").value;
  V[card.dataset.o] = {{verdict: verdict, cls: (verdict === "reject" && cls !== card.dataset.pred) ? cls : (verdict === "accept" ? card.dataset.pred : ""), pred: card.dataset.pred}};
  paint(card); save();
}}
document.querySelectorAll(".card").forEach(c => {{
  paint(c);
  c.querySelectorAll("button").forEach(b => b.onclick = () => setV(c, b.dataset.v));
  c.querySelector("select").onchange = () => setV(c, c.querySelector("select").value === c.dataset.pred ? "accept" : "reject");
  c.onkeydown = e => {{
    if (e.key === "a") setV(c, "accept"); else if (e.key === "r") setV(c, "reject"); else if (e.key === "u") setV(c, "unsure");
    else if (e.key === "ArrowRight" && c.nextElementSibling) c.nextElementSibling.focus();
    else if (e.key === "ArrowLeft" && c.previousElementSibling) c.previousElementSibling.focus();
  }};
}});
document.querySelectorAll(".tb").forEach(b => b.onclick = () => {{
  document.querySelectorAll(".tb,.tab").forEach(x => x.classList.remove("on"));
  b.classList.add("on"); document.getElementById(b.dataset.t).classList.add("on");
}});
document.getElementById("dl").onclick = () => {{
  let s = "object,verdict,class,predicted\\n";
  for (const [o, v] of Object.entries(V)) s += [o, v.verdict, v.cls || "", v.pred].join(",") + "\\n";
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([s], {{type: "text/csv"}}));
  a.download = "verdicts.csv"; a.click();
}};
count();
</script></body></html>"""
    with open(path, "w") as f:
        f.write(html)
    return path


def write_static_gallery(sel, out_dir, per_class=200):
    """Thumbnail pages without scripts, and verdicts_template.csv to fill in (object, verdict, class)."""
    tabs = _pages(sel, per_class)
    parts, rows = [], []
    for name, t in tabs:
        cells = "".join(f'<figure>{_card_picture(sel, int(r_["object"]))}'
                        f'<figcaption>#{int(r_["object"])} {r_["class"]} p={r_["p_survey_prior"]:.2f}</figcaption></figure>'
                        for _, r_ in t.iterrows())
        parts.append(f"<h3>{name} ({len(t)})</h3><div>{cells}</div>")
        rows += [{"object": int(r_["object"]), "predicted": r_["class"], "status": r_["status"], "verdict": "",
                  "class": ""} for _, r_ in t.iterrows()]
    warn = "".join(f"<li>{w}</li>" for w in sel.report_["warnings"])
    html = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Candidate gallery</title><style>"
            "body{font:13px system-ui,sans-serif;margin:16px}figure{display:inline-block;margin:4px;width:110px}"
            "img{width:110px;background:#000}figcaption{font-size:11px}.w{background:#fff4e5;padding:6px 12px}"
            "</style></head><body><h2>Candidate gallery</h2><div class='w'><ul>" + warn + "</ul></div>"
            "<p>Fill in <code>verdicts_template.csv</code>: verdict = accept, reject or unsure; class = the right "
            "class for a rejected object, if known.</p>" + "".join(parts) + "</body></html>")
    gpath = os.path.join(out_dir, "gallery.html")
    with open(gpath, "w") as f:
        f.write(html)
    vpath = os.path.join(out_dir, "verdicts_template.csv")
    pd.DataFrame(rows).drop_duplicates("object").to_csv(vpath, index=False)
    return gpath, vpath


# ============================================================================================ command line
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Candidate selection with CT-DBNN (see the module text for the steps)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="learn from classified images")
    t.add_argument("labelled", help="folder of class sub-folders, or a catalogue (with --cutouts and --label-col)")
    t.add_argument("--label-col"); t.add_argument("--file-col", default="file"); t.add_argument("--cutouts")
    t.add_argument("--members", default="pretrained,descriptors")
    t.add_argument("--preset", default="general", choices=list(IF.PRESETS))
    t.add_argument("--purity", type=float, default=0.95); t.add_argument("--bins", type=int, default=None, help="bins per feature (default: ceil(sqrt(pixels per image)), at least 8)")
    t.add_argument("--rounds", type=int, default=10); t.add_argument("--n-features", type=int, default=16)
    t.add_argument("--vicreg-epochs", type=int); t.add_argument("--size", type=int)
    t.add_argument("--columns", help="catalogue columns for a 'columns' member, comma separated (without cutouts: "
                   "learn from the catalogue alone; with them: images and columns together)")
    t.add_argument("--calibration-share", type=float, default=0.25,
                   help="share of the labelled objects set aside for the purity thresholds (default 0.25; 0: "
                        "calibrate on what adaptive learning left out, which is optimistic)")
    t.add_argument("--out", default="candidate_selector.pkl")
    s = sub.add_parser("select", help="select candidates in new data")
    s.add_argument("--model", default="candidate_selector.pkl")
    s.add_argument("--catalogue", required=True)
    s.add_argument("--cutouts", help="folder of cutouts named in --file-col")
    s.add_argument("--file-col", default="file")
    s.add_argument("--fields", nargs="+", help="large images (FITS with WCS, or image files) to cut stamps from")
    s.add_argument("--ra"); s.add_argument("--dec"); s.add_argument("--x"); s.add_argument("--y")
    s.add_argument("--image-col"); s.add_argument("--size", type=int, default=64)
    s.add_argument("--purity", type=float, help="change the target purity (re-calibrates the thresholds)")
    s.add_argument("--no-prior-shift", action="store_true")
    s.add_argument("--out-dir", default="candidates"); s.add_argument("--per-class", type=int, default=200)
    s.add_argument("--topcat", action="store_true", help="send the result table to TOPCAT")
    u = sub.add_parser("update", help="add vetted objects and retrain")
    u.add_argument("--model", default="candidate_selector.pkl"); u.add_argument("--verdicts", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        cols = [c.strip() for c in a.columns.split(",")] if a.columns else None
        members = a.members.split(",") + (["columns"] if cols and "columns" not in a.members else [])
        sel = CandidateSelector(members, a.preset, a.purity, a.n_features, a.bins, a.rounds,
                                vicreg_epochs=a.vicreg_epochs, calibration_share=a.calibration_share, columns=cols)
        if cols and not a.cutouts and os.path.isfile(a.labelled):          # the catalogue alone
            cat = read_catalogue(a.labelled)
            sel.fit(cat, cat[a.label_col].astype(str).values)
        else:
            imgs, labels, cat = load_labelled(a.labelled, a.label_col, a.file_col, a.cutouts, a.size)
            sel.fit(imgs, labels, catalogue=cat if cols else None)
        print("saved", sel.save(a.out))
    elif a.cmd == "select":
        sel = CandidateSelector.load(a.model)
        if a.purity:
            sel.purity = a.purity
            sel.recalibrate()
        if "columns" in sel.members and not (a.fields or a.cutouts):        # the catalogue alone
            sel.select(read_catalogue(a.catalogue), prior_shift=not a.no_prior_shift)
            paths = sel.write_outputs(a.out_dir, a.per_class)
            sel.save(a.model)
            print(sel.report_["summary"].round(3).to_string(index=False))
            return
        if a.fields:
            imgs, cat = make_cutouts(a.fields, a.catalogue, a.size, a.ra, a.dec, a.x, a.y, a.image_col)
        else:
            imgs, cat = load_cutouts(a.cutouts or os.path.dirname(a.catalogue), a.catalogue, a.file_col)
        sel.select(imgs, cat, prior_shift=not a.no_prior_shift)
        paths = sel.write_outputs(a.out_dir, a.per_class)
        sel.save(a.model)
        if a.topcat:
            import ctdbnn_topcat as CTOP
            print(CTOP.TOPCATIntegration().open_in_topcat(sel.result_, name="candidates", fmt="vot"))
    elif a.cmd == "update":
        sel = CandidateSelector.load(a.model)
        sel.add_verdicts(a.verdicts)
        print("saved", sel.save(a.model), "- run 'select' again for the new candidates")


if __name__ == "__main__":
    main()
