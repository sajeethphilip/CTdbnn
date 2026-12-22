"""
Experiments reported in ctdbnn.tex, run with ct_dbnn.py / adaptive_ctdbnn.py as distributed.

  python run_experiments.py <code_dir> <sdss_csv> <out_dir>

Writes <out_dir>/results.json and CSV tables used by the figures:
  sdss_curves.csv        per-epoch accuracy and evidence correlation, three update schemes
  sdss_featmat_*.csv     feature-level evidence correlation, epoch 0 and the last epoch
  sdss_bands.csv         error rate against the own-class share of the object's cells
  sdss_adaptive.csv      per-round results of the adaptive run on SDSS

E1  Standard data sets: 30 training samples, 5 seeds, likelihoods from all samples;
    P(cell|class) vs P(class|cell); imposed vs learned class vectors.
E2  The default posterior equals the explicit product of P(cell|class) W over pairs, times the prior.
E3  SDSS DR7 (Abraham et al. 2012 training set): 500 training objects, 60 epochs.
    Evidence correlation R per epoch under DBNN boosting, with both likelihood forms, and under
    a control that applies the same number of updates of the same size to random training objects.
E4  Library training on the same split; per-class recall, contamination bands, confusion.
E5  Adaptive learning: standard data sets, and a 20,000-object SDSS subsample.
"""
import sys, os, io, json, time, contextlib
import numpy as np
import pandas as pd

CODE, SDSS_CSV, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, CODE)
os.makedirs(OUT, exist_ok=True)
quiet = lambda: contextlib.redirect_stdout(io.StringIO())
with quiet():
    import ct_dbnn
    import adaptive_ctdbnn as A
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split

RESULTS = {}
BASE = {"parallel_processing": False}


def model(X, y, **cfg):
    with quiet():
        m = ct_dbnn.ParallelCTDBNN({**BASE, **cfg})
        m.compute_likelihoods_only(X, y, [f"f{i}" for i in range(X.shape[1])])
    return m


def prepare(m, X, y):
    fn = m._normalize_features(m.preprocessor.transform_features(X))
    return fn, m._find_closest_bins_batch(fn), m._encode_targets_to_k(m.preprocessor.transform_targets(y))


# ---------------------------------------------------------------- E1
STD = [("Iris", load_iris), ("Wine", load_wine), ("Breast cancer", load_breast_cancer)]
CONFIGS = [("P(cell|class)", "imposed", {"likelihood_form": "class_conditional", "phase_mode": "imposed"}),
           ("P(class|cell)", "imposed", {"likelihood_form": "posterior", "phase_mode": "imposed"}),
           ("P(cell|class)", "learned", {"likelihood_form": "class_conditional", "phase_mode": "learned"})]
e1 = []
for dname, loader in STD:
    X, y = loader(return_X_y=True)
    for form, vec, cfg in CONFIGS:
        for seed in range(5):
            Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=30, random_state=seed, stratify=y)
            m = model(X, y, **cfg)
            with quiet():
                t0 = time.time(); m.train(Xtr, ytr); dt = time.time() - t0
                p = m.predict_proba(Xte)
                fn, b, yk = prepare(m, Xte, yte)
                acc = float(np.mean(p.argmax(1) + 1 == yk))
                rho = float(m.interference_ratio(Xte))
            h = m.training_history
            e1.append(dict(data=dname, N=X.shape[1], K=len(np.unique(y)), S=len(y), form=form, vectors=vec,
                           seed=seed, acc=acc, epochs=len(m.phase_history) - 1, best_epoch=h["best_epoch"],
                           R0=h["evidence_R_start"], R1=h["evidence_R_end"], rho=rho,
                           maxpost=float(p.max(1).mean()), ms=dt * 1000))
e1 = pd.DataFrame(e1)
e1.to_csv(f"{OUT}/standard_runs.csv", index=False)
RESULTS["E1"] = (e1.groupby(["data", "form", "vectors"], sort=False)
                 .agg(N=("N", "first"), K=("K", "first"), S=("S", "first"), acc=("acc", "mean"),
                      acc_sd=("acc", "std"), epochs=("epochs", "mean"), R0=("R0", "mean"), R1=("R1", "mean"),
                      rho=("rho", "mean"), maxpost=("maxpost", "mean"), ms_min=("ms", "min"), ms_max=("ms", "max"))
                 .reset_index().round(4).to_dict("records"))
print("E1 done")

# ---------------------------------------------------------------- E2
X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=30, random_state=1, stratify=y)
m = model(X, y, likelihood_form="class_conditional")
with quiet():
    m.train(Xtr, ytr)
    p_model = m.predict_proba(Xte)
fn, b, _ = prepare(m, Xte, yte)
K, n = m.outnodes, m.innodes
counts = m.class_counts()
logp = np.tile(np.log(counts / counts.sum()), (len(Xte), 1))
for i in range(n):
    for l in range(n):
        c = m.global_anti_net[i + 1, b[:, i] + 1, l + 1, b[:, l] + 1][:, 1:K + 1]
        w = m.anti_wts[i + 1, b[:, i] + 1, l + 1, b[:, l] + 1][:, 1:K + 1]
        n_pair = m.global_anti_net[i + 1, :, l + 1, :, 1:K + 1].sum(axis=(0, 1))   # class counts, pair observed
        logp += np.log(c / n_pair) + np.log(w)
p_prod = np.exp(logp - logp.max(1, keepdims=True)); p_prod /= p_prod.sum(1, keepdims=True)
RESULTS["E2_max_abs_diff"] = float(np.abs(p_model - p_prod).max())
print("E2", RESULTS["E2_max_abs_diff"])

# ---------------------------------------------------------------- E3
sd = pd.read_csv(SDSS_CSV)
FEAT = [c for c in sd.columns if c != "ObjectType"]
NAMES = {1: "STAR", 2: "GALAXY", 3: "QSO", 4: "HIZ_QSO", 6: "STAR_LATE"}
Xs, ys = sd[FEAT].values, sd["ObjectType"].values
Xtr, Xrest, ytr, yrest = train_test_split(Xs, ys, train_size=500, random_state=0, stratify=ys)
Xte, _, yte, _ = train_test_split(Xrest, yrest, train_size=20000, random_state=0, stratify=yrest)
EPOCHS, GAIN = 60, 0.1
RESULTS["E3_setup"] = dict(objects=int(len(ys)), per_class={NAMES[k]: int((ys == k).sum()) for k in NAMES},
                           train=500, heldout=20000, epochs=EPOCHS, gain=GAIN)


def curve(form, scheme, seed=0):
    m = model(Xs, ys, likelihood_form=form, phase_mode="imposed")
    with quiet():
        m.initialize_orthogonal_weights()
    fn_tr, b_tr, yk_tr = prepare(m, Xtr, ytr)
    fn_te, b_te, yk_te = prepare(m, Xte, yte)
    sub = np.random.RandomState(1).choice(len(yk_te), 5000, replace=False)       # held-out R on 5,000 objects
    K, n = m.outnodes, m.innodes
    rng = np.random.RandomState(seed + 7)
    rows, mats = [], {}
    for epoch in range(EPOCHS + 1):
        p_tr, _ = m._complex_eval(fn_tr, b_tr)
        p_te, _ = m._complex_eval(fn_te, b_te)
        r_tr = m.evidence_orthogonality(fn_tr, yk_tr, b_tr)
        r_te = m.evidence_orthogonality(fn_te[sub], yk_te[sub], b_te[sub])
        rows.append(dict(form=form, scheme=scheme, epoch=epoch,
                         acc_train=float(np.mean(p_tr.argmax(1) + 1 == yk_tr)),
                         acc_heldout=float(np.mean(p_te.argmax(1) + 1 == yk_te)),
                         R_train=r_tr["R"], R_train_shared=r_tr["R_shared"], R_train_disjoint=r_tr["R_disjoint"],
                         R_heldout=r_te["R"]))
        if epoch in (0, EPOCHS):
            mats[epoch] = r_tr["feature_matrix"]
        if epoch == EPOCHS:
            break
        wrong = (p_tr.argmax(1) + 1) != yk_tr
        if scheme == "DBNN boosting":
            t_used, p_used = yk_tr.astype(np.int64), p_tr
        else:   # same number of updates, same mean size g(1 - P_t/P_q), on randomly chosen objects
            pt, pq = p_tr[np.arange(len(yk_tr)), yk_tr - 1], p_tr.max(1)
            r = float(np.mean(pt[wrong] / pq[wrong])) if wrong.any() else 1.0
            pick = rng.choice(len(yk_tr), size=int(wrong.sum()), replace=False)
            t_used = np.zeros(len(yk_tr), dtype=np.int64); t_used[pick] = yk_tr[pick]
            p_used = np.zeros_like(p_tr)
            for s in pick:
                q = (yk_tr[s] % K) + 1
                p_used[s, q - 1], p_used[s, yk_tr[s] - 1] = 0.5, 0.5 * r
        with quiet():
            ct_dbnn._boost_and_orthogonalise_numba(m.anti_wts, m.class_vectors, fn_tr, b_tr, t_used, p_used, n, K,
                                                   float(m.config["missing_value_placeholder"]), GAIN, 0.0, False, 0.1)
    return rows, mats


curves = []
for form, scheme in [("class_conditional", "DBNN boosting"), ("posterior", "DBNN boosting"),
                     ("class_conditional", "random updates")]:
    t0 = time.time()
    rows, mats = curve(form, scheme)
    curves += rows
    if scheme == "DBNN boosting" and form == "class_conditional":
        for ep, M in mats.items():
            pd.DataFrame(M, index=FEAT, columns=FEAT).to_csv(f"{OUT}/sdss_featmat_epoch{ep}.csv")
    print("E3", form, scheme, f"{time.time() - t0:.0f}s", rows[0]["R_train"], "->", rows[-1]["R_train"])
curves = pd.DataFrame(curves)
curves.to_csv(f"{OUT}/sdss_curves.csv", index=False)
RESULTS["E3"] = [dict(form=f, scheme=s, **{k: g.iloc[i][k] for k in ["acc_train", "acc_heldout", "R_train",
                                                                       "R_train_shared", "R_train_disjoint",
                                                                       "R_heldout"] for i in [0]},
                      **{k + "_end": g.iloc[-1][k] for k in ["acc_train", "acc_heldout", "R_train", "R_train_shared",
                                                               "R_train_disjoint", "R_heldout"]})
                 for (f, s), g in curves.groupby(["form", "scheme"], sort=False)]

# ---------------------------------------------------------------- E4
e4 = {}
for form in ["class_conditional", "posterior"]:
    m = model(Xs, ys, likelihood_form=form, phase_mode="imposed", max_epochs=EPOCHS)
    with quiet():
        t0 = time.time(); m.train(Xtr, ytr); dt = time.time() - t0
        p = m.predict_proba(Xte)
        _, _, yk = prepare(m, Xte, yte)
    pred = p.argmax(1) + 1
    dec = m.preprocessor.target_decoder
    rec = {NAMES[int(dec[float(k)])]: float(np.mean(pred[yk == k] == k)) for k in range(1, m.outnodes + 1)}
    h = m.training_history
    e4[form] = dict(acc_heldout=float(np.mean(pred == yk)), recall=rec, best_epoch=h["best_epoch"],
                    train_accuracy=h["train_accuracy"], R0=h["evidence_R_start"], R1=h["evidence_R_end"],
                    R_heldout=m.evidence_orthogonality_on(Xte, yte, max_samples=5000)["R"], train_s=dt)
    if form == "class_conditional":
        with quiet():
            cont = m.contamination_report(Xte, yte)
        pd.DataFrame(cont["bands"]).to_csv(f"{OUT}/sdss_bands.csv", index=False)
        e4[form]["contamination"] = dict(bands=cont["bands"], share_correct=cont["share_correct"],
                                         share_wrong=cont["share_wrong"], accuracy=cont["accuracy"],
                                         confusion=cont["confusion"].tolist(),
                                         classes=[NAMES[int(dec[float(k)])] for k in range(1, m.outnodes + 1)])
RESULTS["E4"] = e4
print("E4", {f: round(v["acc_heldout"], 4) for f, v in e4.items()})

# ---------------------------------------------------------------- E5
e5 = []
for dname, loader in STD:
    d = loader(as_frame=True).frame
    path = f"{OUT}/_{dname.replace(' ', '_')}.csv"; d.to_csv(path, index=False)
    with quiet():
        am = A.AdaptiveCTDBNN(dname.replace(" ", "_"), {**BASE, "max_adaptive_rounds": 10})
        am.load_and_preprocess_data(path, target_column="target")
        t0 = time.time(); am.adaptive_learn(); dt = time.time() - t0
    rh = am.phase_round_history
    e5.append(dict(data=dname, rounds=len(rh) - 1, T=len(am.best_training_indices),
                   acc_T=am.best_train_accuracy, acc_U=am.best_test_accuracy, acc=am.best_accuracy,
                   R_train_final=rh[-1].get("evidence_R"), R_pool_final=rh[-1].get("evidence_R_pool"), seconds=dt))
sub = sd.groupby("ObjectType", group_keys=False).sample(frac=20000 / len(sd), random_state=0)
path = f"{OUT}/_sdss20k.csv"; sub.to_csv(path, index=False)
with quiet():
    am = A.AdaptiveCTDBNN("sdss20k", {**BASE, "max_adaptive_rounds": 6, "max_samples_per_round": 25})
    am.load_and_preprocess_data(path, target_column="ObjectType")
    t0 = time.time(); am.adaptive_learn(); dt = time.time() - t0
rows = [dict(round=r["label"], T=r["training_size"], acc_pool=r["accuracy"], R_train=r.get("evidence_R"),
             R_pool=r.get("evidence_R_pool"), best_epoch=r.get("epoch")) for r in am.phase_round_history]
pd.DataFrame(rows).to_csv(f"{OUT}/sdss_adaptive.csv", index=False)
e5.append(dict(data="SDSS 20k", rounds=len(rows) - 1, T=len(am.best_training_indices), acc_T=am.best_train_accuracy,
               acc_U=am.best_test_accuracy, acc=am.best_accuracy, R_train_final=rows[-1]["R_train"],
               R_pool_final=rows[-1]["R_pool"], seconds=dt))
RESULTS["E5"] = e5
RESULTS["E5_sdss_rounds"] = rows
print("E5", [(r["data"], round(r["acc"], 4)) for r in e5])

json.dump(RESULTS, open(f"{OUT}/results.json", "w"), indent=1, default=float)
print("written", f"{OUT}/results.json")
