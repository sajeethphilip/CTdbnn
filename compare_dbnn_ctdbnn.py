"""
compare_dbnn_ctdbnn.py: why does adaptive CT-DBNN fail on SDSS? Side-by-side with the original adaptive DBNN
(sajeethphilip/DBNN_py) and the other DBNN models.

The DBNN way (default, --holdout 0): every model is given ALL the data; CT-DBNN counts its likelihoods from
all of it, every adaptive learner selects its training set from all of it, and every model is tested on its
remaining data, the objects it did not train on. Objects that are in a model's likelihood counts (CT-DBNN)
are scored leave-one-out, with their own count removed; models that count only their training set (DBNN_py,
adbnn, Convex-T, k-NN) see the remaining objects as new. References trained on all objects are scored
leave-one-out over all of them. With --holdout F > 0 the older design is used instead: a fixed share is set
aside, never counted, trained on or selected, and every model is scored on it.

    python compare_dbnn_ctdbnn.py --table sdss_input.csv --target ObjectType \
        --dbnn-dir DBNN_py --ct-dir . --out compare_out [--rounds 100] [--holdout 0]

Experiments:
  A  adaptive DBNN_py (unchanged code, Histogram model)       -> its own training set T_dbnn
  B  adaptive CT-DBNN (unchanged code)                         -> its own training set T_ct
  C  swap: each model trained once on T_dbnn, on T_ct, and on random sets of the same sizes
     (separates "which objects were selected" from "which model learns from them")
  D  CT-DBNN with likelihoods counted on its training set only, as DBNN_py does
     (separates "likelihoods from the whole pool" from the rest of the model)
  E  k-nearest neighbours (k = 15, standardised features): a reference with no binning at all,
     on the whole pool and on random sets of the same sizes
  F  binning diagnostics: how the objects spread over each feature's bins in each program
  G  (with --adbnn-dir) adaptive adbnn.py from sajeethphilip/IDBNN, and the same on a random set of its size
  I  Convex-T DBNN (convex_dbnn.py): on the whole pool, on DBNN_py's set and a random set of its size,
     and adaptive with its own untouched 10 % stopping set
  H  CT-DBNN's self-counting: the remaining objects scored as counted (their own count votes for their own
     class) against leave-one-out (and, with --holdout, against never-counted objects), at several bins
Writes summary.json, results.csv, recall_per_class.csv, binning.csv, and predictions.csv.gz (every test
object, the prediction of each experiment and whether that experiment trained on it).
"""
import argparse, json, os, subprocess, sys, time, io, contextlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument("--target", default="ObjectType")
ap.add_argument("--features", default=None, help="comma-separated; default: every column but the target")
ap.add_argument("--dbnn-dir", required=True)
ap.add_argument("--ct-dir", required=True)
ap.add_argument("--out", default="compare_out")
ap.add_argument("--rounds", type=int, default=100)
ap.add_argument("--ct-samples-per-round", type=int, default=25)
ap.add_argument("--dbnn-epochs", type=int, default=100)
ap.add_argument("--bins", type=int, default=64, help="bins per feature for every model (at least 64)")
ap.add_argument("--dbnn-bins", type=int, default=None, help="override --bins for DBNN_py")
ap.add_argument("--ct-bins", type=int, default=None, help="override --bins for CT-DBNN (its resol)")
ap.add_argument("--adbnn-bins", type=int, default=None, help="override --bins for IDBNN adbnn")
ap.add_argument("--adbnn-dir", default=None, help="IDBNN folder: adds experiment G (adbnn.py)")
ap.add_argument("--convex-bins", type=int, default=None, help="override --bins for Convex-T DBNN")
ap.add_argument("--convex-device", default="auto", help="Convex-T DBNN: auto (GPU when present), cuda or cpu")
ap.add_argument("--holdout", type=float, default=0.0,
                help="0 (default): test each model on its remaining data; > 0: a fixed share set aside")
ap.add_argument("--merge", default="4:3", help="classes counted as one in an extra accuracy column, e.g. 4:3 (HIZ_QSO as QSO); empty to skip")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--batch", type=int, default=65536)
ap.add_argument("--backend", default="numba", help="CT-DBNN backend: numba, torch or auto")
ap.add_argument("--skip", default="", help="comma-separated experiment letters to skip")
ap.add_argument("--carry", default="", help="comma-separated columns (not features) copied into the held-out "
                                           "predictions, e.g. objID,ra,dec,z")
a = ap.parse_args()
skip = set(a.skip.upper().split(",")) - {""}
CT_BINS, DBNN_BINS, AD_BINS = (a.ct_bins or a.bins), (a.dbnn_bins or a.bins), (a.adbnn_bins or a.bins)
CT_CFG = {"parallel_processing": False, "backend": a.backend, "resol": CT_BINS}

OUT = os.path.abspath(a.out); os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(a.ct_dir))
q = lambda: contextlib.redirect_stdout(io.StringIO())
with q():
    import ct_dbnn, adaptive_ctdbnn as A

tab = pd.read_csv(a.table)
CARRY = [c for c in a.carry.split(",") if c and c in tab.columns]
F = a.features.split(",") if a.features else [c for c in tab.columns if c != a.target and c not in CARRY]
carry_tab = tab[CARRY].reset_index(drop=True)
tab = tab[F + [a.target]].reset_index(drop=True)
y = tab[a.target].values
REMAINING = a.holdout <= 0
if REMAINING:                       # all data in the pool; each model is tested on what it did not train on
    pool_idx, hold_idx = np.arange(len(tab)), np.zeros(0, int)
else:
    pool_idx, hold_idx = train_test_split(np.arange(len(tab)), test_size=a.holdout, random_state=a.seed, stratify=y)
pool = tab.iloc[np.sort(pool_idx)].reset_index(drop=True)
hold = tab.iloc[np.sort(hold_idx)].reset_index(drop=True)
pool.to_csv(f"{OUT}/pool.csv", index=False)
if not REMAINING:
    hold.to_csv(f"{OUT}/holdout.csv", index=False)
yp = pool[a.target].values
TEST = pool if REMAINING else hold                    # the rows every prediction is made for
yh = TEST[a.target].values
EVAL_CSV = f"{OUT}/pool.csv" if REMAINING else f"{OUT}/holdout.csv"
classes = sorted(np.unique(y))
print(f"table {len(tab):,} objects, {len(F)} features; " +
      ("all of them given to every model, each tested on its remaining data" if REMAINING else
       f"pool {len(pool):,}, held out {len(hold):,}"), flush=True)
print(f"bins per feature: CT-DBNN {CT_BINS}, DBNN_py {DBNN_BINS}" + (f", adbnn {AD_BINS}" if a.adbnn_dir else ""), flush=True)

RESULTS, RECALL, PRED, TRAINED = [], {}, {}, {}
# --merge "4:3" counts class 4 as class 3 in an extra accuracy column (HIZ_QSO and QSO are both quasars)
MERGE = {}
for pair in (a.merge or "").split(","):
    if ":" in pair:
        k, v = pair.split(":")
        MERGE[float(k)] = float(v)
def _merged(v):
    v = pd.to_numeric(pd.Series(np.asarray(v)), errors="coerce")
    return v.replace(MERGE).values
def record(name, pred, n_train, note="", train_rows=None, loo_all=False):
    """pred: predictions for every TEST row. In the remaining-data mode the accuracy is over the rows not in
    train_rows; loo_all=True means the model trained on all rows and pred is leave-one-out for every row."""
    pred = np.asarray(pred)
    test = np.ones(len(yh), bool)
    if REMAINING and train_rows is not None and not loo_all:
        test[np.asarray(train_rows, int)] = False
    acc = float(np.mean(pred[test] == yh[test]))
    rec = pd.Series(pred[test] == yh[test]).groupby(yh[test]).mean()
    what = ("held-out set" if not REMAINING else "all objects, leave-one-out" if loo_all else
            "remaining data" + (" (leave-one-out)" if "CT-DBNN" in name and "only" not in name else ""))
    row = {"experiment": name, "training objects": int(n_train), "test objects": int(test.sum()),
           "test accuracy": round(acc, 4), "tested on": what}
    if MERGE:
        acc_m = float(np.mean(_merged(pred[test]) == _merged(yh[test])))
        row["test accuracy, QSO merged"] = round(acc_m, 4)
    row.update({"mean recall": round(float(rec.mean()), 4), "note": note})
    RESULTS.append(row)
    RECALL[name] = rec; PRED[name] = pred; TRAINED[name] = ~test
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"  {name:55s} n_train {n_train:>7,}  test {test.sum():>7,}  acc {acc:.4f}"
          + (f" (merged classes {row['test accuracy, QSO merged']:.4f})" if MERGE else "") + f"  mean recall {rec.mean():.4f}"
          f"  (peak memory {peak:.1f} GB)", flush=True)
    pd.DataFrame(RESULTS).to_csv(f"{OUT}/results.csv", index=False)

def dbnn_py(tag, extra, program="dbnn"):
    d = f"{OUT}/{program}_{tag}"
    if program == "dbnn":
        cmd = [sys.executable, os.path.join(HERE, "run_dbnn_py.py"), "--dbnn-dir", os.path.abspath(a.dbnn_dir),
               "--batch", str(a.batch), "--bins", str(DBNN_BINS)]
    else:
        cmd = [sys.executable, os.path.join(HERE, "run_adbnn.py"), "--adbnn-dir", os.path.abspath(a.adbnn_dir),
               "--bins", str(AD_BINS), "--seed", str(a.seed)]
    cmd += ["--csv", f"{OUT}/pool.csv", "--target", a.target, "--name", f"{program}_{tag}",
            "--epochs", str(a.dbnn_epochs), "--eval-csv", EVAL_CSV, "--out", d] + extra
    t0 = time.time()
    with open(f"{d}.log", "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    ev = pd.read_csv(f"{d}/eval_predictions.csv")
    rows = np.loadtxt(f"{d}/final_training_rows.txt", dtype=int, ndmin=1)
    info = json.load(open(f"{d}/dbnn_rounds.json"))
    return ev["pred"].values, rows, info, time.time() - t0

def ct_train_once(rows, lik_from="pool", label=""):
    """CT-DBNN trained once on pool rows; predictions for every TEST row. Likelihoods from the whole pool
    (all the data) score counted rows leave-one-out; from the training rows only, the rest are new to it."""
    with q():
        m = ct_dbnn.make_core_model(dict(CT_CFG))
        src = pool if lik_from == "pool" else pool.iloc[rows]
        m.compute_likelihoods_only(src[F], src[a.target], F)
        m.train(pool.iloc[rows][F], pool.iloc[rows][a.target])
        if REMAINING and lik_from == "pool":
            return m.predict_counted(TEST[F], TEST[a.target])
        return m.predict(TEST[F])

def knn(rows, loo_all=False):
    sc = StandardScaler().fit(pool[F])
    if loo_all:                     # every object predicted from its 15 nearest others
        k = KNeighborsClassifier(n_neighbors=16, n_jobs=-1).fit(sc.transform(pool[F]), yp)
        _, J = k.kneighbors(sc.transform(pool[F]))
        out = []
        for i, row in enumerate(J):
            nb = [j for j in row if j != i][:15]
            vals, cnt = np.unique(yp[nb], return_counts=True)
            out.append(vals[cnt.argmax()])
        return np.array(out)
    k = KNeighborsClassifier(n_neighbors=min(15, len(rows)), n_jobs=-1).fit(sc.transform(pool.iloc[rows][F]),
                                                                         pool.iloc[rows][a.target])
    return k.predict(sc.transform(TEST[F]))

def random_rows(n, seed=0):
    n = max(len(classes), min(int(n), len(pool) - len(classes)))
    r, _ = train_test_split(np.arange(len(pool)), train_size=n, random_state=seed, stratify=pool[a.target])
    return np.sort(r)

T = {}
# ------------------------------------------------------------------ A: adaptive DBNN_py
if "A" not in skip:
    print("\nA  adaptive DBNN_py on the pool", flush=True)
    p, rows, info, dt = dbnn_py("adaptive", ["--rounds", str(a.rounds)])
    T["dbnn"] = rows
    record("A  DBNN_py adaptive (its own selection)", p, len(rows),
           f"{info['summary']['rounds']} rounds, {dt:.0f} s", train_rows=rows)
    pd.DataFrame([{k: v for k, v in r.items() if k != "train_indices"} for r in info["rounds"]]).to_csv(
        f"{OUT}/rounds_dbnn_py.csv", index=False)

# ------------------------------------------------------------------ B: adaptive CT-DBNN
if "B" not in skip:
    print("\nB  adaptive CT-DBNN on the pool", flush=True)
    t0 = time.time()
    with q():
        am = A.AdaptiveCTDBNN("cmp_ct", {**CT_CFG, "max_adaptive_rounds": a.rounds,
                                         "max_samples_per_round": a.ct_samples_per_round,
                                         "reuse_label_map": False, "holdout_fraction": 0.0,
                                         "epoch_capture": "off"})
        am.load_and_preprocess_data(f"{OUT}/pool.csv", target_column=a.target)
        am.adaptive_learn()
        if REMAINING:           # all data counted: every object scored leave-one-out
            p = am.decode_labels(am._pool_predict(np.asarray(am.X_full, float), np.asarray(am.y_full, float)))
        else:
            p = am.decode_labels(am.model.predict(hold[F]))
        p = p.astype(type(yh[0]))
    T["ct"] = np.sort(np.array(am.best_training_indices, dtype=int))
    record("B  CT-DBNN adaptive (its own selection)", p, len(T["ct"]),
           f"{len(am.phase_round_history) - 1} rounds, {time.time() - t0:.0f} s", train_rows=T["ct"])
    pd.DataFrame([{"round": r["label"], "training_size": r["training_size"], "pool_accuracy": r["accuracy"],
                   "evidence_R_train": r.get("evidence_R"), "evidence_R_pool": r.get("evidence_R_pool")}
                  for r in am.phase_round_history]).to_csv(f"{OUT}/rounds_ct.csv", index=False)

# ------------------------------------------------------------------ C, D, E
for key, label in [("dbnn", "DBNN_py's set"), ("ct", "CT-DBNN's set")]:
    if key not in T:
        continue
    rows = T[key]; R = random_rows(len(rows))
    np.savetxt(f"{OUT}/rows_{key}.txt", rows, fmt="%d"); np.savetxt(f"{OUT}/rows_random_{key}.txt", R, fmt="%d")
    print(f"\nC/D/E on {label} ({len(rows):,} objects) and a random set of the same size", flush=True)
    if "C" not in skip:
        if key == "ct":
            p, _, _, _ = dbnn_py("on_ct_set", ["--train-indices", f"{OUT}/rows_ct.txt"])
            record(f"C  DBNN_py trained once on CT-DBNN's set", p, len(rows), train_rows=rows)
        else:
            record(f"C  CT-DBNN trained once on DBNN_py's set", ct_train_once(rows), len(rows), train_rows=rows)
        p, _, _, _ = dbnn_py(f"random_{key}", ["--train-indices", f"{OUT}/rows_random_{key}.txt"])
        record(f"C  DBNN_py, random set the size of {label}", p, len(R), train_rows=R)
        record(f"C  CT-DBNN, random set the size of {label}", ct_train_once(R), len(R), train_rows=R)
    if "D" not in skip:
        record(f"D  CT-DBNN on {label}, likelihoods from the training set only", ct_train_once(rows, "train"),
               len(rows), train_rows=rows)
        record(f"D  CT-DBNN, random set the size of {label}, likelihoods from it only",
               ct_train_once(R, "train"), len(R), train_rows=R)
    if "E" not in skip:
        record(f"E  15-nearest neighbours on {label}", knn(rows), len(rows), train_rows=rows)
        record(f"E  15-nearest neighbours, random set the size of {label}", knn(R), len(R), train_rows=R)
if "E" not in skip:
    print("\nE  reference on the whole pool", flush=True)
    allr = np.arange(len(pool))
    record("E  15-nearest neighbours on the whole pool", knn(allr, loo_all=REMAINING), len(pool),
           train_rows=allr, loo_all=REMAINING)
    record("E  CT-DBNN trained once on the whole pool", ct_train_once(allr), len(pool),
           train_rows=allr, loo_all=REMAINING)

# ------------------------------------------------------------------ G: IDBNN adbnn.py
if a.adbnn_dir and "G" not in skip:
    print("\nG  adaptive adbnn.py (IDBNN) on the pool", flush=True)
    p, rows, info, dt = dbnn_py("adaptive", ["--rounds", str(a.rounds)], program="adbnn")
    T["adbnn"] = rows
    record("G  IDBNN adbnn adaptive (its own selection)", p, len(rows), f"{info['summary']['rounds']} rounds, {dt:.0f} s",
           train_rows=rows)
    pd.DataFrame(info["rounds"]).to_csv(f"{OUT}/rounds_adbnn.csv", index=False)
    R = random_rows(len(rows))
    np.savetxt(f"{OUT}/rows_adbnn.txt", rows, fmt="%d"); np.savetxt(f"{OUT}/rows_random_adbnn.txt", R, fmt="%d")
    p, _, _, _ = dbnn_py("random", ["--train-indices", f"{OUT}/rows_random_adbnn.txt"], program="adbnn")
    record("G  IDBNN adbnn, random set the size of its own set", p, len(R), train_rows=R)
    if "C" not in skip:
        record("G  CT-DBNN trained once on adbnn's set", ct_train_once(rows), len(rows), train_rows=rows)
        record("G  CT-DBNN, random set the size of adbnn's set", ct_train_once(R), len(R), train_rows=R)
    if "E" not in skip:
        record("G  15-nearest neighbours, random set the size of adbnn's set", knn(R), len(R), train_rows=R)

# ------------------------------------------------------------------ I: Convex-T DBNN (convex_dbnn.py)
if "I" not in skip:
    from convex_dbnn import ConvexDBNN
    CV_BINS = a.convex_bins or a.bins
    print(f"\nI  Convex-T DBNN ({CV_BINS} bins): weights from one convex fit", flush=True)
    def cvx(rows):
        m = ConvexDBNN(bins=CV_BINS, device=a.convex_device, verbose=False, seed=a.seed)
        t0 = time.time()
        m.fit(pool.iloc[rows][F], yp[rows], X_bins=pool[F])
        return m.predict(TEST[F]), m, time.time() - t0
    if not REMAINING:               # trained on everything: no remaining data to test on (no leave-one-out here)
        p, m, dt = cvx(np.arange(len(pool)))
        record("I  Convex-T DBNN on the whole pool", p, len(pool), f"scale {m.beta:.3f}, lambda {m.lam_used:g}, {dt:.0f} s")
    if "dbnn" in T:
        R = np.loadtxt(f"{OUT}/rows_random_dbnn.txt", dtype=int)
        p, m, dt = cvx(R)
        record("I  Convex-T DBNN, random set the size of DBNN_py's set", p, len(R), f"{dt:.0f} s", train_rows=R)
        p, m, dt = cvx(T["dbnn"])
        record("I  Convex-T DBNN trained once on DBNN_py's set", p, len(T["dbnn"]), f"{dt:.0f} s",
               train_rows=T["dbnn"])
    m = ConvexDBNN(bins=CV_BINS, device=a.convex_device, verbose=False, seed=a.seed)
    t0 = time.time()
    hist = m.adaptive_fit(pool[F], yp, rounds=a.rounds, start_per_class=10, add_per_class=100, holdout=0.0)
    pd.DataFrame(hist).to_csv(f"{OUT}/rounds_convex.csv", index=False)
    record("I  Convex-T DBNN adaptive (its own selection)", m.predict(TEST[F]),
           len(m.best_training_rows), f"{len(hist)} rounds, {time.time() - t0:.0f} s",
           train_rows=m.best_training_rows)

# ------------------------------------------------------------------ H: CT-DBNN self-counting
if "H" not in skip:
    # CT-DBNN counts its likelihoods on all the data, so an object's own count is in the cells it is scored
    # with. Train once on a random set and score the remaining objects as counted (own count votes) and
    # leave-one-out (own count removed); with --holdout also the never-counted objects.
    print("\nH  CT-DBNN: remaining objects scored as counted against leave-one-out", flush=True)
    Rh = random_rows(min(1000, len(pool) // 2), seed=1)
    rest = np.setdiff1d(np.arange(len(pool)), Rh)
    hrows = []
    for nb_ in sorted({8, 32, 64, CT_BINS}):
        with q():
            m = ct_dbnn.make_core_model({**CT_CFG, "resol": nb_})
            m.compute_likelihoods_only(pool[F], pool[a.target], F)
            m.train(pool.iloc[Rh][F], pool.iloc[Rh][a.target])
            yr = pool.iloc[rest][a.target].values
            a_cnt = float(np.mean(m.predict(pool.iloc[rest][F]) == yr))
            a_loo = float(np.mean(m.predict_counted(pool.iloc[rest][F], yr) == yr))
            a_hold = float(np.mean(m.predict(hold[F]) == hold[a.target].values)) if len(hold) else float("nan")
        r_ = {"bins": nb_, "training objects": len(Rh), "remaining, scored as counted": round(a_cnt, 4),
              "remaining, leave-one-out": round(a_loo, 4), "gap": round(a_cnt - a_loo, 4)}
        if len(hold):
            r_["held out (never counted)"] = round(a_hold, 4)
        hrows.append(r_)
        print(f"  bins {nb_:4d}: as counted {a_cnt:.4f}  leave-one-out {a_loo:.4f}  gap {a_cnt - a_loo:+.4f}"
              + (f"  held out {a_hold:.4f}" if len(hold) else ""), flush=True)
    pd.DataFrame(hrows).to_csv(f"{OUT}/self_counting.csv", index=False)

# ------------------------------------------------------------------ F: binning diagnostics
if "F" not in skip:
    rows = []
    Z = StandardScaler().fit_transform(pool[F])
    for j, f in enumerate(F):
        x = pool[f].values
        schemes = [(f"CT-DBNN, {CT_BINS} bins, min to max", x, CT_BINS, 0.0),
                   (f"DBNN_py, {DBNN_BINS} bins, min to max + 1%", Z[:, j], DBNN_BINS, 0.01)]
        if a.adbnn_dir:
            schemes.append((f"IDBNN adbnn, {AD_BINS} bins, min to max + 1%", Z[:, j], AD_BINS, 0.01))
        for scheme, v, nb, pad in schemes:
            lo, hi = np.nanmin(v), np.nanmax(v)
            w = (hi - lo) * (1 + 2 * pad) / nb
            b = np.clip(((v - (lo - pad * (hi - lo))) / w).astype(int), 0, nb - 1)
            occ = np.bincount(b, minlength=nb) / len(b)
            srt = np.sort(occ)[::-1]
            rows.append({"feature": f, "binning": scheme, "min": round(float(np.nanmin(x)), 3),
                         "p0.5": round(float(np.nanpercentile(x, 0.5)), 3),
                         "p99.5": round(float(np.nanpercentile(x, 99.5)), 3), "max": round(float(np.nanmax(x)), 3),
                         "share in fullest bin": round(float(srt[0]), 3),
                         "bins holding 95%": int(np.searchsorted(np.cumsum(srt), 0.95) + 1),
                         "empty bins": int((occ == 0).sum())})
    pd.DataFrame(rows).to_csv(f"{OUT}/binning.csv", index=False)
    print("\nF  binning diagnostics written", flush=True)

rec = pd.DataFrame(RECALL).T
rec.columns = [str(c) for c in rec.columns]
rec.round(4).to_csv(f"{OUT}/recall_per_class.csv")
hp = carry_tab.iloc[np.sort(pool_idx if REMAINING else hold_idx)].reset_index(drop=True)
hp["true"] = yh
for k, v in PRED.items():
    hp[k] = v
    hp[f"trained | {k}"] = TRAINED[k]              # True: this experiment trained on the object (not tested)
hp.to_csv(f"{OUT}/predictions.csv.gz", index=False)
json.dump({"bins": {"CT-DBNN": CT_BINS, "DBNN_py": DBNN_BINS, "adbnn": AD_BINS if a.adbnn_dir else None},
           "table": a.table, "objects": len(tab), "pool": len(pool), "holdout": len(hold), "features": F,
           "test": "remaining data of each model" if REMAINING else "fixed held-out set",
           "results": RESULTS}, open(f"{OUT}/summary.json", "w"), indent=1, default=str)
print("\nDONE", flush=True)
