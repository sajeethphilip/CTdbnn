"""
dbnn_models.py: one entry point for the DBNN family, used by the adaptive_ctdbnn GUI and command line.

Models
  ct       CT-DBNN (ct_dbnn.py / adaptive_ctdbnn.py)                 run by adaptive_ctdbnn itself
  convex   Convex-T DBNN (convex_dbnn.py): weights from one convex fit, GPU when available
  adbnn    IDBNN adbnn.py (class OptimizedDBNN), from github.com/sajeethphilip/IDBNN, unchanged
Input stage
  cdbnn    IDBNN cdbnn.py: images in one folder per class -> autoencoder features -> a CSV that any of
           the models above can train on

Command line:
  python dbnn_models.py --model convex --csv data.csv --target class [--bins 128] [--adaptive]
  python dbnn_models.py --model adbnn  --csv data.csv --target class --idbnn-dir IDBNN [--rounds 100]
  python dbnn_models.py --images DIR --idbnn-dir IDBNN --model convex [--cdbnn-epochs 20]
"""
from __future__ import annotations
# Missing or conflicting packages (for example numba older than the installed NumPy): when run as a
# program, build or repair the DBNN environment (dbnn_env.py, default ~/.dbnn-venv) and restart in it.
if __name__ == "__main__":
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    try:
        import dbnn_env as _dbnn_env
        _dbnn_env.ensure_environment(__file__)
    except ImportError:
        pass


import argparse
import contextlib
import glob
import io
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

__version__ = "2026.12.25.3"
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:                    # convex_dbnn.py and run_adbnn.py sit beside this file
    sys.path.insert(0, _HERE)
MODELS = {"ct": "CT-DBNN", "convex": "Convex-T DBNN", "adbnn": "IDBNN adbnn"}



# A GUI sets this to a callable (no arguments) that keeps its window alive while a model runs
IDLE_HOOK = None


def _idle():
    if IDLE_HOOK is not None:
        try:
            IDLE_HOOK()
        except Exception:
            pass


def _stream(cmd, log, logfile, cwd=None, show=lambda line: True, every=2.0):
    """Run cmd and pass its output to log while it runs: every line that show() accepts, and progress bars
    (lines ended by a carriage return) at most every `every` seconds. Also writes everything to logfile and
    keeps a GUI alive (IDLE_HOOK) while the program is quiet. Returns the exit code."""
    import queue as _queue, threading as _threading, re as _re
    q = _queue.Queue()
    env = dict(os.environ, PYTHONUNBUFFERED="1")          # the child's prints arrive as they happen
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)

    def reader():
        while True:
            chunk = p.stdout.read1(4096) if hasattr(p.stdout, "read1") else p.stdout.read(4096)
            if not chunk:
                break
            q.put(chunk.decode("utf-8", "replace"))
        q.put(None)
    _threading.Thread(target=reader, daemon=True).start()
    buf, last_bar, last_out, t0, done = "", 0.0, time.time(), time.time(), False
    with open(logfile, "w") as lf:
        while not done:
            try:
                text = q.get(timeout=0.2)
            except _queue.Empty:
                _idle()
                if time.time() - last_out > 30:           # quiet for a while: say it is still running
                    log(f"   ... still running ({time.time() - t0:.0f} s)")
                    last_out = time.time()
                continue
            if text is None:
                done, text = True, "\n"
            lf.write(text)
            buf += text
            parts = _re.split(r"(\r\n|\n|\r)", buf)
            buf = parts[-1]
            for line, end in zip(parts[0:-1:2], parts[1:-1:2]):
                line = line.rstrip()
                if not line:
                    continue
                if end == "\r":                          # progress bar: show now and then
                    if time.time() - last_bar >= every:
                        log("   " + line[:200]); last_bar = last_out = time.time()
                elif show(line):
                    log(line[:200]); last_out = time.time()
            _idle()
    return p.wait()

def _numeric_features(df, target, features=None):
    if features:
        return list(features)
    return [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c])]


# ---------------------------------------------------------------------- Convex-T DBNN
def run_convex(csv, target, features=None, out_dir="convex_out", bins=128, adaptive=True, rounds=50,
               start_per_class=10, add_per_class=50, holdout=0.0, balanced=False, device="auto",
               dtype="float64", log=print, **kw):
    """Train Convex-T DBNN on a CSV: adaptively, selecting the training set from all rows and testing on the
    remaining rows (or on a held-out share if holdout > 0), or on all rows with a 20 % check set. Writes the
    model, the rounds and the predictions for every row to out_dir."""
    from convex_dbnn import ConvexDBNN
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv) if isinstance(csv, str) else csv
    F = _numeric_features(df, target, features)
    m = ConvexDBNN(bins=bins, class_weight="balanced" if balanced else None, device=device, dtype=dtype, **kw)
    m._log = lambda *a: log(" ".join(str(x) for x in a)) if m.verbose else None
    t0 = time.time()
    y = df[target].values
    if adaptive:
        hist = m.adaptive_fit(df[F], y, rounds=rounds, start_per_class=start_per_class,
                              add_per_class=add_per_class, holdout=holdout)
        pd.DataFrame(hist).to_csv(os.path.join(out_dir, "convex_rounds.csv"), index=False)
        np.savetxt(os.path.join(out_dir, "convex_training_rows.txt"), m.best_training_rows, fmt="%d")
        check = m.holdout_rows if len(m.holdout_rows) else \
            np.setdiff1d(np.arange(len(df)), m.best_training_rows)
    else:
        rng = np.random.default_rng(0)
        check = np.sort(np.concatenate([rng.permutation(np.flatnonzero(y == c))[:max(1, int(0.2 * np.sum(y == c)))]
                                        for c in pd.unique(y)]))
        train = np.setdiff1d(np.arange(len(df)), check)
        m.fit(df[F].iloc[train], y[train])
    acc = m.score(df[F].iloc[check], y[check])
    pr = m.predict_proba(df[F])
    out = df.copy()
    out["predicted"] = m.classes_[pr.argmax(1)]
    for j, c in enumerate(m.classes_):
        out[f"P_{c}"] = pr[:, j]
    out.to_csv(os.path.join(out_dir, "convex_predictions.csv"), index=False)
    path = m.save(os.path.join(out_dir, "convex_dbnn_model.npz"))
    res = {"model": "Convex-T DBNN", "test_accuracy": round(acc, 4), "test_objects": int(len(check)),
           "training_objects": int(m.n_train), "bins": bins, "scale": round(m.beta, 4), "lambda": m.lam_used,
           "device": m.device, "seconds": round(time.time() - t0, 1), "model_file": path}
    json.dump(res, open(os.path.join(out_dir, "convex_summary.json"), "w"), indent=1)
    log(f"Convex-T DBNN: accuracy {acc:.4f} on {len(check):,} objects it did not train on "
        f"({m.n_train:,} training objects, {res['seconds']} s on {m.device})")
    return res


# ---------------------------------------------------------------------- IDBNN adbnn
def run_adbnn(csv, target, idbnn_dir, features=None, out_dir="adbnn_out", bins=128, rounds=100, epochs=100,
              adaptive=True, device="auto", seed=0, log=print):
    """Run IDBNN's adbnn.py (OptimizedDBNN) unchanged on a CSV in a separate process. Adaptive (default):
    it selects its training set from ALL the rows and is tested on the remaining rows. Trained once on
    all rows (adaptive=False): a 20 % check set it never sees is kept back for testing."""
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv) if isinstance(csv, str) else csv
    F = _numeric_features(df, target, features)
    y = df[target].values
    if adaptive:
        pool, check = np.arange(len(df)), None
    else:
        rng = np.random.default_rng(seed)
        check = np.sort(np.concatenate([rng.permutation(np.flatnonzero(y == c))[:max(1, int(0.2 * np.sum(y == c)))]
                                        for c in pd.unique(y)]))
        pool = np.setdiff1d(np.arange(len(df)), check)
    df.iloc[pool][F + [target]].to_csv(os.path.join(out_dir, "adbnn_pool.csv"), index=False)
    eval_rows = pool if adaptive else check
    df.iloc[eval_rows][F + [target]].to_csv(os.path.join(out_dir, "adbnn_check.csv"), index=False)
    runner = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_adbnn.py")
    cmd = [sys.executable, runner, "--adbnn-dir", os.path.abspath(idbnn_dir),
           "--csv", os.path.join(os.path.abspath(out_dir), "adbnn_pool.csv"), "--target", target,
           "--bins", str(bins), "--epochs", str(epochs), "--device", device, "--seed", str(seed),
           "--eval-csv", os.path.join(os.path.abspath(out_dir), "adbnn_check.csv"),
           "--out", os.path.join(os.path.abspath(out_dir), "run")]
    if adaptive:
        cmd += ["--rounds", str(rounds)]
    else:
        np.savetxt(os.path.join(out_dir, "all_rows.txt"), np.arange(len(pool)), fmt="%d")
        cmd += ["--train-indices", os.path.join(os.path.abspath(out_dir), "all_rows.txt")]
    t0 = time.time()
    rc = _stream(cmd, log, os.path.join(out_dir, "adbnn.log"))
    if rc:
        raise RuntimeError(f"adbnn failed: see {out_dir}/adbnn.log")
    ev = pd.read_csv(os.path.join(out_dir, "run", "eval_predictions.csv"))
    ok = ev["true"].astype(str).values == ev["pred"].astype(str).values
    if adaptive:                                     # test on the rows it did not train on
        trained = np.loadtxt(os.path.join(out_dir, "run", "final_training_rows.txt"), dtype=int, ndmin=1)
        rest = np.setdiff1d(np.arange(len(ev)), trained)
        acc, n_test, what = float(np.mean(ok[rest])), len(rest), "remaining objects it did not train on"
    else:
        acc, n_test, what = float(np.mean(ok)), len(check), "objects it never saw"
    res = {"model": "IDBNN adbnn", "test_accuracy": round(acc, 4), "test_objects": int(n_test), "test": what,
           "bins": bins, "seconds": round(time.time() - t0, 1)}
    json.dump(res, open(os.path.join(out_dir, "adbnn_summary.json"), "w"), indent=1)
    log(f"IDBNN adbnn: accuracy {acc:.4f} on {n_test:,} {what} ({res['seconds']} s)")
    return res


# ---------------------------------------------------------------------- cdbnn: images -> features
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp", ".fits", ".fit", ".fts",
             ".fits.gz", ".fit.gz", ".dcm", ".npy")


def _is_image(name):
    n = name.lower()
    return any(n.endswith(e) for e in IMAGE_EXT)


def scan_image_folder(image_dir):
    """Classes and image counts of a folder laid out the way cdbnn reads it: one sub-folder per class,
    named after the class (image_dir/<class>/...), or the same inside image_dir/train/. Images in deeper
    sub-folders count for their class folder. Returns (class_root, {class: n_images})."""
    image_dir = os.path.abspath(image_dir)
    if not os.path.isdir(image_dir):
        raise NotADirectoryError(f"{image_dir} is not a folder")
    root = os.path.join(image_dir, "train") if os.path.isdir(os.path.join(image_dir, "train")) else image_dir
    counts, nested = {}, {}
    for d in sorted(os.listdir(root)):
        full = os.path.join(root, d)
        if os.path.isdir(full) and not d.startswith("."):
            n = sum(1 for _, _, files in os.walk(full) for f in files if _is_image(f))
            if n:
                counts[d] = n
                direct = sum(1 for f in os.listdir(full) if _is_image(f))
                subs = [x for x in os.listdir(full) if os.path.isdir(os.path.join(full, x))
                        and any(_is_image(f) for _, _, fs in os.walk(os.path.join(full, x)) for f in fs)]
                if direct == 0 and len(subs) >= 2:
                    nested[d] = sorted(subs)
    if counts and len(nested) == len(counts):
        # every "class" holds only further class-like folders: this is a folder of data sets
        raise ValueError(f"{root} holds data sets, not classes: " +
                         "; ".join(f"{d}/ has the classes {', '.join(v[:6])}" for d, v in nested.items()) +
                         ". Choose one of these folders.")
    if not counts:
        loose = [f for f in os.listdir(root) if _is_image(f)]
        raise ValueError(f"no class sub-folders with images in {root}" +
                         (f" ({len(loose)} images lie directly in it: put each class in a sub-folder named after it)"
                          if loose else ""))
    if len(counts) < 2:
        raise ValueError(f"only one class folder ({list(counts)[0]}) in {root}: a classifier needs at least two")
    return root, counts


def find_idbnn(hint="IDBNN"):
    """Folder holding IDBNN's cdbnn.py and adbnn.py: the given one, or IDBNN beside the working folder,
    beside these scripts, or in the home folder. None if not found."""
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [hint, os.path.join(os.getcwd(), hint or ""), os.path.join(here, hint or ""), here,
             os.path.join(os.getcwd(), "IDBNN"), os.path.join(here, "IDBNN"), os.path.join(here, "..", "IDBNN"),
             os.path.expanduser("~/IDBNN"), os.getcwd()]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "cdbnn.py")):
            return os.path.abspath(c)
    return None


def is_image_folder(path):
    try:
        scan_image_folder(path)
        return True
    except Exception:
        return False


def extract_cdbnn_features(image_dir, idbnn_dir, data_name=None, work_dir="cdbnn_work", epochs=20,
                           batch_size=32, cpu=False, extra_args=(), log=print):
    """Train IDBNN's cdbnn.py autoencoder on an image folder (one sub-folder per class, as cdbnn expects)
    and write its feature table. Returns (csv_path, target_column)."""
    image_dir = os.path.abspath(image_dir)
    class_root, folder_counts = scan_image_folder(image_dir)
    log(f"cdbnn input: {sum(folder_counts.values()):,} images in {len(folder_counts)} class folders: " +
        ", ".join(f"{k} ({v})" for k, v in folder_counts.items()))
    data_name = data_name or os.path.basename(os.path.normpath(image_dir))
    os.makedirs(work_dir, exist_ok=True)
    idbnn_dir = find_idbnn(idbnn_dir) or idbnn_dir
    script = os.path.join(os.path.abspath(idbnn_dir), "cdbnn.py")
    if not os.path.exists(script):
        raise FileNotFoundError(f"{script} not found: give the folder of a clone of github.com/sajeethphilip/IDBNN")
    # Python 3.14 starts multiprocessing workers with "forkserver" instead of "fork" on Linux, and cdbnn's
    # data loader then has to pickle a class defined inside a function, which fails. cdbnn is therefore
    # started through a small launcher that keeps the "fork" start method (where the system has it).
    # The launcher also covers a gap in cdbnn.py: for 10-19 classes it creates `HybridAutoencoder`, a class
    # cdbnn.py does not define (NameError). If the name is still missing, such sets get the model cdbnn uses
    # for fewer classes, EnhancedBaseAutoencoder; a cdbnn.py that defines the class is not affected.
    launcher = ("import multiprocessing as m, runpy, sys\n"
                "if 'fork' in m.get_all_start_methods():\n"
                "    m.set_start_method('fork', force=True)\n"
                "def HybridAutoencoder(config):\n"
                "    g = sys.modules['__main__'].__dict__\n"
                "    print('dbnn_models: cdbnn.py has no HybridAutoencoder; using EnhancedBaseAutoencoder')\n"
                "    return g['EnhancedBaseAutoencoder'](config)\n"
                "s = sys.argv[1]; sys.argv = sys.argv[1:]; sys.path.insert(0, __import__('os').path.dirname(s))\n"
                "runpy.run_path(s, init_globals={'HybridAutoencoder': HybridAutoencoder}, run_name='__main__')\n")
    base = [sys.executable, "-c", launcher, script, "--data_name", data_name, "--data_type", "custom", "--data_path", image_dir,
            "--batch_size", str(batch_size)] + (["--cpu"] if cpu else []) + list(extra_args)
    # cdbnn's train mode writes the feature table itself (data/<name>/<name>.csv); its predict mode needs a
    # saved model path and is not needed here
    log(f"cdbnn train: {data_name} ({epochs} epochs)")
    rc = _stream(base[:4] + ["--mode", "train"] + base[4:] + ["--epochs", str(epochs)], log,
                 os.path.join(work_dir, "cdbnn_train.log"), cwd=work_dir)
    if rc:
        with open(os.path.join(work_dir, "cdbnn_train.log")) as lf:
            tail = [l.rstrip() for l in lf.readlines() if l.strip()][-12:]
        for l in tail:
            log("   " + l[:200])
        raise RuntimeError(f"cdbnn train failed (exit {rc}); last lines:\n  " + "\n  ".join(tail[-6:]) +
                           f"\nFull log: {os.path.abspath(os.path.join(work_dir, 'cdbnn_train.log'))}")
    name = "".join(c if c.isalnum() or c == "_" else "_" for c in data_name.lower()).strip("_") or "dataset"
    while "__" in name:
        name = name.replace("__", "_")
    src = os.path.join(work_dir, "data", name, f"{name}.csv")
    if not os.path.exists(src):
        raise FileNotFoundError(f"cdbnn wrote no feature table at {src}")
    df = pd.read_csv(src)
    F = [c for c in df.columns if c.startswith("feature_")]
    if "target" not in df.columns or not F:
        raise ValueError(f"{src} has no target column or no feature_ columns")
    # Only the features and the target are kept. In cdbnn's table the file-name columns (original_filename,
    # filepath, folder_name) are not in the same row order as the features and target, so they cannot be
    # used to trace an object back to its image.
    # cdbnn writes the class folder's name as target (a number when the folder names are numbers): check
    # the classes and their counts against the folders, so a mislabelled table cannot pass unnoticed
    tgt = df["target"].astype(str)
    got = tgt.value_counts().to_dict()
    want = {str(k): v for k, v in folder_counts.items()}
    if set(got) != set(want):
        if set(got) <= {str(i) for i in range(len(want))} and sorted(got.values()) == sorted(want.values()):
            names = sorted(want)                               # codes in sorted folder order, as cdbnn assigns
            df["target"] = [names[int(v)] for v in tgt]
            log(f"cdbnn wrote class numbers; mapped to the folder names {names}")
        else:
            raise ValueError(f"cdbnn's classes {got} do not match the class folders {want}")
    elif any(got[k] != want[k] for k in want):
        log(f"⚠️ image counts differ from the folders: table {got}, folders {want} (unreadable images are skipped)")
    csv = os.path.join(work_dir, f"{name}_cdbnn_features.csv")
    df[F + ["target"]].to_csv(csv, index=False)
    target = "target"
    log(f"cdbnn features: {csv} ({len(df):,} images, {len(F)} features)")
    return csv, target


IMAGE_EXTRACTORS = {"cdbnn": "cdbnn autoencoder (IDBNN)", "pretrained": "pretrained network (DINOv2)",
                    "vicreg": "self-supervised CNN (VICReg)", "descriptors": "morphology descriptors (no training)",
                    "pixels": "pixel PCA (no training)"}


def extract_image_features(image_dir, method="cdbnn", idbnn_dir="IDBNN", epochs=None, preset="general",
                           n_features=16, use_labels=False, network="dinov2_vits14", work_dir="features_work",
                           log=print):
    """Image folder (one sub-folder per class) -> feature table for the classifiers. method:
    'cdbnn'      IDBNN cdbnn.py's autoencoder (epochs: its training epochs, default 20);
    'pretrained' a frozen pretrained network, DINOv2 (or an ImageNet ResNet), reduced to n_features;
    'vicreg'     a small CNN trained on these images by VICReg self-supervision (epochs: default 100 on a GPU,
                 40 on a CPU), reduced to n_features.
    For the last two, preset 'morphology' makes the features independent of orientation and colour and adds
    rotation-invariant shape descriptors (for galaxies, cells: spirals against rings; n_features counts them),
    and use_labels adds the
    class labels (linear discriminant directions; for VICReg also supervised contrast). Returns (csv, target)."""
    if method == "cdbnn":
        return extract_cdbnn_features(image_dir, idbnn_dir, epochs=epochs or 20, log=log)
    import image_features as IF
    root, counts = scan_image_folder(image_dir)
    log(f"{IMAGE_EXTRACTORS.get(method, method)} on {sum(counts.values()):,} images in {len(counts)} classes "
        f"(preset {preset}, {n_features} features{', labels used' if use_labels else ''})")
    os.makedirs(work_dir, exist_ok=True)
    name = os.path.basename(os.path.normpath(image_dir))
    out_csv = os.path.join(work_dir, f"{name}_{method}_{preset}{'_labels' if use_labels else ''}_features.csv")
    return IF.extract_folder(image_dir, method, preset=preset, n_features=n_features, use_labels=use_labels,
                             network=network, epochs=epochs, out_csv=out_csv, log=log)


# ---------------------------------------------------------------------- command line
def main(argv=None):
    ap = argparse.ArgumentParser(description="Run a DBNN-family model on a table or on images")
    ap.add_argument("--model", choices=["convex", "adbnn", "ct"], default="convex")
    ap.add_argument("--csv")
    ap.add_argument("--target")
    ap.add_argument("--features", default=None)
    ap.add_argument("--images", default=None, help="image folder (one sub-folder per class): cdbnn features first")
    ap.add_argument("--idbnn-dir", default="IDBNN")
    ap.add_argument("--cdbnn-epochs", type=int, default=20)
    ap.add_argument("--bins", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--no-adaptive", action="store_true")
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--fresh", action="store_true", help="CT-DBNN: start without any earlier training state")
    a = ap.parse_args(argv)
    csv, target = a.csv, a.target
    if csv and os.path.isdir(csv):               # a folder of class sub-folders is an image set
        a.images, csv = csv, None
    if a.images:
        csv, target = extract_cdbnn_features(a.images, a.idbnn_dir, epochs=a.cdbnn_epochs,
                                             cpu=a.device == "cpu")
    if not csv or not target:
        ap.error("give --csv and --target, or --images")
    F = a.features.split(",") if a.features else None
    out = a.out or f"{a.model}_out"
    if a.model == "convex":
        run_convex(csv, target, F, out, bins=a.bins, adaptive=not a.no_adaptive, rounds=a.rounds,
                   balanced=a.balanced, device=a.device, dtype=a.dtype)
    elif a.model == "adbnn":
        run_adbnn(csv, target, a.idbnn_dir, F, out, bins=a.bins, rounds=a.rounds, adaptive=not a.no_adaptive,
                  device=a.device)
    else:
        args = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "adaptive_ctdbnn.py"),
                "--csv", csv, "--target", target, "--bins", str(a.bins), "--rounds", str(a.rounds)]
        if F:
            args += ["--features", ",".join(F)]
        if a.fresh:
            args += ["--fresh"]
        subprocess.run(args, check=True)


if __name__ == "__main__":
    main()
