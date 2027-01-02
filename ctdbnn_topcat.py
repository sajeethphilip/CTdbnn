"""
ctdbnn_topcat.py: TOPCAT integration and table tools for adaptive_ctdbnn.py

  read_table / write_table   CSV, TSV, Excel, FITS (.fits .fit .fits.gz), VOTable (.vot .xml), ECSV, Parquet, DAT
  TOPCATIntegration          open a table in TOPCAT (through SAMP when a hub is running, else by starting
                             TOPCAT), import the table back, column operations, statistics
  evaluate_expression        TOPCAT-like column expressions, evaluated safely (no eval of arbitrary code):
                             + - * / ^ (power) %, comparisons, && || !, cond ? a : b, functions such as
                             sqrt log10 ln exp sin cos atan2 abs min max pow hypot, columns by name or
                             col("name with spaces"), constants PI and E
  predictions_table          every object with its features, true and predicted class, class probabilities,
                             whether it was trained on or held out: for exploring the errors in TOPCAT

TOPCAT: http://www.star.bristol.ac.uk/mbt/topcat/ . It is found as `topcat` on the PATH, through the
environment variable TOPCAT (a command) or TOPCAT_JAR (topcat-full.jar, run with java), or the path given.
"""
from __future__ import annotations

import ast
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

__version__ = "2027.01.02.1"

# ============================================================================================= tables
TABLE_TYPES = [("Tables", "*.csv *.tsv *.txt *.dat *.fits *.fit *.fits.gz *.fts *.vot *.xml *.ecsv *.parquet "
                          "*.xlsx *.xls"),
               ("CSV", "*.csv"), ("FITS", "*.fits *.fit *.fits.gz *.fts"), ("VOTable", "*.vot *.xml"),
               ("All files", "*.*")]


def _ext(path):
    p = str(path).lower()
    for e in (".fits.gz", ".fit.gz"):
        if p.endswith(e):
            return ".fits"
    return os.path.splitext(p)[1]


def _astropy_to_pandas(t):
    """astropy Table -> DataFrame: multidimensional columns dropped (TOPCAT can hold them, pandas cannot),
    byte strings decoded, masked values -> NaN."""
    drop = [n for n in t.colnames if len(t[n].shape) > 1]
    if drop:
        print(f"⚠️ Vector columns left out: {', '.join(drop)}")
        t = t[[n for n in t.colnames if n not in drop]]
    df = t.to_pandas()
    for c in df.columns:
        if df[c].dtype == object and len(df) and isinstance(df[c].iloc[0], bytes):
            df[c] = df[c].str.decode("utf-8", errors="replace").str.strip()
    return df


def read_table(path, hdu=None):
    """Read a table by its extension. FITS: the first table HDU unless hdu is given."""
    e = _ext(path)
    if e in (".csv",):
        return pd.read_csv(path)
    if e in (".tsv", ".tab"):
        return pd.read_csv(path, sep="\t")
    if e in (".xlsx", ".xls"):
        _need("openpyxl")
        return pd.read_excel(path)
    if e == ".parquet":
        _need("pyarrow")
        return pd.read_parquet(path)
    if e in (".fits", ".fit", ".fts"):
        _need("astropy")
        from astropy.io import fits
        from astropy.table import Table
        if hdu is None:
            with fits.open(path) as hl:
                hdu = next((i for i, h in enumerate(hl) if isinstance(h, (fits.BinTableHDU, fits.TableHDU))), None)
                if hdu is None:                                  # an image: rows = first axis
                    data = next((h.data for h in hl if h.data is not None), None)
                    if data is None:
                        raise ValueError(f"{path}: no table or data in any HDU")
                    data = np.asarray(data)
                    data = data.reshape(data.shape[0], -1)
                    return pd.DataFrame(data, columns=[f"feature_{i}" for i in range(data.shape[1])])
        return _astropy_to_pandas(Table.read(path, hdu=hdu))
    if e in (".vot", ".xml", ".votable"):
        _need("astropy")
        from astropy.table import Table
        return _astropy_to_pandas(Table.read(path, format="votable", use_names_over_ids=True))
    if e == ".ecsv":
        _need("astropy")
        from astropy.table import Table
        return _astropy_to_pandas(Table.read(path, format="ascii.ecsv"))
    if e in (".dat", ".txt"):
        try:
            return pd.read_csv(path, sep=r"\s+", comment="#")
        except Exception:
            return pd.read_csv(path)
    return pd.read_csv(path)


def _need(*modules):
    """Install a format's package on first use if this Python lacks it (survey_query.need: pip, ensurepip or
    uv into this environment), then import it."""
    import importlib.util
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    if not missing:
        return
    try:
        from survey_query import need
        need(*missing)
    except ImportError:
        raise ImportError(f"{', '.join(missing)} is needed for this file type: pip install {' '.join(missing)}")


def write_table(df, path, meta=None):
    """Write a table by its extension (FITS, VOTable, ECSV, CSV, Parquet)."""
    e = _ext(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if e in (".fits", ".fit", ".fts", ".vot", ".xml", ".ecsv"):
        _need("astropy")
        from astropy.table import Table
        d = df.copy()
        for c in d.columns:                       # object columns -> str (FITS/VOTable need one type)
            if d[c].dtype == object:
                d[c] = d[c].astype(str)
        d.columns = [str(c) for c in d.columns]
        t = Table.from_pandas(d)
        for k, v in (meta or {}).items():
            t.meta[str(k)[:8].upper() if e != ".vot" and e != ".xml" else str(k)] = str(v)[:68]
        fmt = {".vot": "votable", ".xml": "votable", ".ecsv": "ascii.ecsv"}.get(e, "fits")
        t.write(path, format=fmt, overwrite=True)
    elif e == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
    return path


# ============================================================================================= expressions
_FUNCS = {
    "sqrt": np.sqrt, "log10": np.log10, "ln": np.log, "log": np.log, "log2": np.log2, "exp": np.exp,
    "exp10": lambda x: np.power(10.0, x), "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin,
    "acos": np.arccos, "atan": np.arctan, "atan2": np.arctan2, "sinh": np.sinh, "cosh": np.cosh,
    "tanh": np.tanh, "abs": np.abs, "floor": np.floor, "ceil": np.ceil, "round": np.round, "sign": np.sign,
    "min": np.minimum, "max": np.maximum, "pow": np.power, "hypot": np.hypot, "square": np.square,
    "radiansToDegrees": np.degrees, "degreesToRadians": np.radians, "degrees": np.degrees, "radians": np.radians,
    "isnan": lambda x: pd.isna(x), "isNull": lambda x: pd.isna(x), "isBad": lambda x: pd.isna(x),
    "where": np.where, "clip": np.clip, "mean": lambda x: np.nanmean(x) + 0 * x, "std": lambda x: np.nanstd(x) + 0 * x,
    "median": lambda x: np.nanmedian(x) + 0 * x,
    "mag2flux": lambda m: np.power(10.0, -0.4 * m), "flux2mag": lambda f: -2.5 * np.log10(f),
}
_CONST = {"PI": np.pi, "pi": np.pi, "E": np.e, "e": np.e, "NaN": np.nan, "nan": np.nan, "true": True,
          "false": False, "True": True, "False": False}
_BIN = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.true_divide,
        ast.Pow: np.power, ast.Mod: np.mod, ast.FloorDiv: np.floor_divide,
        ast.BitAnd: np.logical_and, ast.BitOr: np.logical_or}
_CMP = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal,
        ast.Eq: np.equal, ast.NotEq: np.not_equal}


def _translate(expr):
    """TOPCAT/Java syntax -> Python syntax: ^ power, && || ! logic, c ? a : b, $col references."""
    s = expr.strip()
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    s = s.replace("^", "**").strip()
    s = re.sub(r"\$([A-Za-z_][A-Za-z0-9_]*)", r"\1", s)
    # c ? a : b  (one level, right-associative is enough for typical use)
    m = re.match(r"^(.*?)\?(.*):(.*)$", s)
    if m and "?" not in m.group(2):
        s = f"where({m.group(1)}, {m.group(2)}, {m.group(3)})"
    return s.strip()


def evaluate_expression(df, expression):
    """Value of a TOPCAT-like expression on the table (a Series of len(df), or a scalar broadcast).
    Only arithmetic, comparisons, the listed functions, constants and columns are allowed."""
    tree = ast.parse(_translate(expression), mode="eval")
    cols = {str(c): c for c in df.columns}

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float, bool)):
            return n.value
        if isinstance(n, ast.Name):
            if n.id in cols:
                return df[cols[n.id]].to_numpy()
            if n.id in _CONST:
                return _CONST[n.id]
            raise NameError(f"unknown column or name '{n.id}'")
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            return _BIN[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            if isinstance(n.op, ast.USub):
                return -v
            if isinstance(n.op, ast.UAdd):
                return v
            if isinstance(n.op, (ast.Invert, ast.Not)):
                return np.logical_not(v)
        if isinstance(n, ast.BoolOp):
            vals = [ev(v) for v in n.values]
            f = np.logical_and if isinstance(n.op, ast.And) else np.logical_or
            out = vals[0]
            for v in vals[1:]:
                out = f(out, v)
            return out
        if isinstance(n, ast.Compare):
            left, out = ev(n.left), True
            for op, c in zip(n.ops, n.comparators):
                if type(op) not in _CMP:
                    break
                right = ev(c)
                out = np.logical_and(out, _CMP[type(op)](left, right))
                left = right
            else:
                return out
        if isinstance(n, ast.IfExp):
            return np.where(ev(n.test), ev(n.body), ev(n.orelse))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            if n.func.id == "col" and len(n.args) == 1 and isinstance(n.args[0], ast.Constant):
                name = str(n.args[0].value)
                if name not in cols:
                    raise NameError(f"unknown column '{name}'")
                return df[cols[name]].to_numpy()
            if n.func.id in _FUNCS:
                return _FUNCS[n.func.id](*[ev(a) for a in n.args])
            raise NameError(f"function '{n.func.id}' is not available")
        raise ValueError(f"not allowed in an expression: {ast.dump(n)[:60]}")

    with np.errstate(all="ignore"):
        v = ev(tree)
    if np.ndim(v) == 0:
        v = np.full(len(df), v)
    return pd.Series(np.asarray(v), index=df.index)


# ============================================================================================= column operations
def numeric_columns(df, exclude=()):
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]


def add_columns(df, definitions, log=print):
    """definitions: {new column: expression}. Returns (new table, list of added names)."""
    out, added = df.copy(), []
    for name, expr in definitions.items():
        try:
            out[name] = evaluate_expression(out, expr)
            added.append(name)
            log(f"✅ {name} = {expr}")
        except Exception as e:
            log(f"❌ {name} = {expr}: {e}")
    return out, added


def op_normalize(df, cols):
    d = {}
    for c in cols:
        lo, hi = float(np.nanmin(df[c])), float(np.nanmax(df[c]))
        if hi > lo:
            d[f"norm_{c}"] = f"(col(\"{c}\") - {lo!r}) / {hi - lo!r}"
    return d


def op_standardize(df, cols):
    d = {}
    for c in cols:
        mu, sd = float(np.nanmean(df[c])), float(np.nanstd(df[c]))
        if sd > 0:
            d[f"z_{c}"] = f"(col(\"{c}\") - {mu!r}) / {sd!r}"
    return d


def op_log10(df, cols):
    return {f"log_{c}": f"log10(col(\"{c}\"))" for c in cols if np.nanmin(df[c]) > 0}


def op_sqrt(df, cols):
    return {f"sqrt_{c}": f"sqrt(col(\"{c}\"))" for c in cols if np.nanmin(df[c]) >= 0}


def op_interactions(df, cols, max_terms=10):
    d = {}
    for a, b in list(zip(*np.triu_indices(len(cols), 1)))[:max_terms]:
        d[f"{cols[a]}_x_{cols[b]}"] = f"col(\"{cols[a]}\") * col(\"{cols[b]}\")"
    return d


def op_polynomial(df, cols, max_cols=3):
    d = {}
    for c in cols[:max_cols]:
        d[f"{c}_squared"] = f"col(\"{c}\") ^ 2"
        d[f"{c}_cubed"] = f"col(\"{c}\") ^ 3"
    return d


def op_statistical(df, cols, n=3):
    if len(cols) < 2:
        return {}
    use = cols[:n]
    terms = " + ".join(f"col(\"{c}\")" for c in use)
    return {"feature_mean": f"({terms}) / {len(use)}",
            "feature_range": f"max(col(\"{cols[0]}\"), col(\"{cols[1]}\")) - min(col(\"{cols[0]}\"), col(\"{cols[1]}\"))"}


def op_colours(df, mag_cols):
    """All pairwise differences of magnitude columns (colour indices), in the given order."""
    d = {}
    for i in range(len(mag_cols)):
        for j in range(i + 1, len(mag_cols)):
            a, b = mag_cols[i], mag_cols[j]
            d[f"{a}_minus_{b}"] = f"col(\"{a}\") - col(\"{b}\")"
    return d


QUICK_OPS = {"Normalize (0-1)": op_normalize, "Standardize (z)": op_standardize, "Log10": op_log10,
             "Square root": op_sqrt, "Interactions": op_interactions, "Polynomial": op_polynomial,
             "Statistical": op_statistical, "Colour indices": op_colours}


def column_statistics(df):
    rows = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            rows.append({"column": c, "type": str(s.dtype), "min": np.nanmin(s) if s.notna().any() else np.nan,
                         "max": np.nanmax(s) if s.notna().any() else np.nan, "mean": s.mean(), "std": s.std(),
                         "missing": int(s.isna().sum()), "unique": int(s.nunique())})
        else:
            rows.append({"column": c, "type": str(s.dtype), "missing": int(s.isna().sum()),
                         "unique": int(s.nunique()),
                         "most frequent": s.mode().iloc[0] if s.notna().any() else None})
    return pd.DataFrame(rows)


# ============================================================================================= predictions
def predictions_table(adaptive, include_features=True):
    """Every object: features, true and predicted class, probabilities, held out / trained on, round added.
    Objects counted in the likelihoods are scored leave-one-out (their own counts removed), as in training."""
    a = adaptive
    m = a.model
    X, y = np.asarray(a.X_full, float), np.asarray(a.y_full, float)
    lab = getattr(a, "class_labels", {}) or {}
    codes = sorted(lab) if lab else sorted(np.unique(y))
    names = [str(lab.get(c, int(c))) for c in codes]
    hold = np.zeros(len(X), bool)
    hold[list(getattr(a, "holdout_indices", []) or [])] = True
    P = np.zeros((len(X), len(codes)))
    if hold.any():
        P[hold] = m.predict_proba(X[hold])
    if (~hold).any():
        try:
            P[~hold] = a._pool_proba(X[~hold], y[~hold])
        except Exception:
            P[~hold] = m.predict_proba(X[~hold])
    pred = np.asarray(codes)[P.argmax(1)]
    out = pd.DataFrame()
    od = getattr(a, "original_data", None)
    if od is not None and len(od) == len(X):
        keep = [c for c in od.columns if c not in getattr(a, "feature_names", [])]
        for c in keep:
            out[c] = od[c].values
    out.insert(0, "row", np.arange(len(X)))
    if include_features:
        miss = float(m.config.get("missing_value_placeholder", -99999))
        for j, f in enumerate(getattr(a, "feature_names", [])):
            v = X[:, j].copy()
            v[np.isclose(v, miss)] = np.nan
            out[str(f)] = v
    out["true_class"] = [str(lab.get(float(v), v)) for v in y]
    out["pred_class"] = [str(lab.get(float(v), v)) for v in pred]
    out["correct"] = pred == y
    for k, n in enumerate(names):
        out[f"P_{n}"] = P[:, k]
    out["P_max"] = P.max(1)
    out["held_out"] = hold
    tr = set(int(i) for i in (getattr(a, "best_training_indices", []) or []))
    out["in_training_set"] = [i in tr for i in range(len(X))]
    added = {}
    for h in getattr(a, "sample_selection_history", []) or []:
        added.setdefault(int(h["sample_index"]), int(h["round"]))
    out["round_added"] = [added.get(i, 0 if i in tr else -1) for i in range(len(X))]
    return out


# ============================================================================================= TOPCAT
class TOPCATIntegration:
    """Open tables in TOPCAT and take them back.

    open_in_topcat(df): writes the table (VOTable keeps column metadata; FITS on request) and sends it to
    a running TOPCAT through SAMP (TOPCAT runs a SAMP hub), or starts TOPCAT with the file.
    After editing in TOPCAT (Analysis > Column Arithmetic etc.), save the table there (File > Save Table)
    and use import_table(path)."""

    def __init__(self, work_dir="topcat_work", topcat=None, log=print):
        self.work = Path(work_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        self.topcat = topcat
        self.log = log
        self.process = None
        self._samp = None

    # ------------------------------------------------------------------ TOPCAT command
    def find_topcat(self):
        """The command that starts TOPCAT, as a list, or None."""
        cand = self.topcat or os.environ.get("TOPCAT")
        if cand:
            if cand.endswith(".jar"):
                java = shutil.which("java")
                return [java, "-jar", cand] if java and os.path.exists(cand) else None
            exe = shutil.which(cand) or (cand if os.path.exists(cand) else None)
            if exe:
                return [exe]
        exe = shutil.which("topcat")
        if exe:
            return [exe]
        jars = [os.environ.get("TOPCAT_JAR", ""), "topcat-full.jar",
                os.path.expanduser("~/topcat/topcat-full.jar"), os.path.expanduser("~/bin/topcat-full.jar"),
                "/usr/share/topcat/topcat-full.jar", "/opt/topcat/topcat-full.jar",
                "/Applications/TOPCAT.app/Contents/Resources/Java/topcat-full.jar"]
        java = shutil.which("java")
        for j in jars:
            if j and os.path.exists(j) and java:
                return [java, "-jar", j]
        return None

    # ------------------------------------------------------------------ files
    def export(self, df, name="table", fmt="vot", meta=None):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        path = self.work / f"{safe}_{stamp}.{ 'fits' if fmt == 'fits' else 'vot' if fmt == 'vot' else 'csv'}"
        meta = dict(meta or {})
        meta.setdefault("CREATOR", "adaptive_ctdbnn")
        try:
            write_table(df, str(path), meta)
        except Exception as e:                       # e.g. a column type FITS/VOTable cannot hold
            self.log(f"⚠️ {fmt} export failed ({e}); writing CSV")
            path = path.with_suffix(".csv")
            df.to_csv(path, index=False)
        self.log(f"📄 Exported {len(df):,} rows × {df.shape[1]} columns: {path}")
        return str(path)

    # ------------------------------------------------------------------ SAMP
    def samp_send(self, path, name=None, timeout=5):
        """Send the table to every SAMP client that loads tables (TOPCAT among them). True if sent."""
        import warnings
        try:
            from pyvo.samp import SAMPIntegratedClient          # astropy.samp moved to pyvo (astropy 8)
        except Exception:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    from astropy.samp import SAMPIntegratedClient
            except Exception:
                return False
        try:
            if self._samp is None or not self._samp.is_connected:
                self._samp = SAMPIntegratedClient(name="adaptive_ctdbnn", description="CT-DBNN tables")
                self._samp.connect()
            url = Path(path).resolve().as_uri()
            mtype = "table.load.fits" if _ext(path) == ".fits" else "table.load.votable"
            if _ext(path) not in (".fits", ".vot", ".xml"):
                return False
            clients = self._samp.get_subscribed_clients(mtype)
            if not clients:
                return False
            self._samp.notify_all({"samp.mtype": mtype,
                                   "samp.params": {"url": url, "name": name or Path(path).stem,
                                                   "table-id": Path(path).stem}})
            self.log(f"📡 Sent to {len(clients)} SAMP client(s) ({mtype})")
            return True
        except Exception as e:
            self.log(f"ℹ️ No SAMP hub reached ({str(e)[:120]})")
            self._samp = None
            return False

    def samp_disconnect(self):
        if self._samp is not None:
            try:
                self._samp.disconnect()
            except Exception:
                pass
            self._samp = None

    # ------------------------------------------------------------------ open / import
    def launch(self, path=None):
        cmd = self.find_topcat()
        if not cmd:
            self.log("❌ TOPCAT not found. Install it (http://www.star.bristol.ac.uk/mbt/topcat/), put `topcat` "
                     "on the PATH, or set TOPCAT_JAR to topcat-full.jar (needs java).")
            return None
        args = cmd + ([str(path)] if path else [])
        self.process = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.log(f"🚀 TOPCAT started: {' '.join(args)}")
        return self.process

    def open_in_topcat(self, df, name="table", fmt="vot", use_samp=True, meta=None):
        """Export and show in TOPCAT: SAMP if a TOPCAT is running, otherwise start one with the file."""
        path = self.export(df, name, fmt, meta)
        if use_samp and fmt in ("vot", "fits") and self.samp_send(path, name):
            return path
        self.launch(path)
        self.instructions(path)
        return path

    def instructions(self, path):
        self.log("ℹ️ In TOPCAT: Views > Column Info for statistics; Graphics > Plane/Cube Plot; "
                 "Views > Row Subsets; Analysis > Column Arithmetic (+) for new columns, e.g. gmag - rmag, "
                 "log10(flux), sqrt(x*x + y*y). Save with File > Save Table, then import it here.")

    def import_table(self, path):
        df = read_table(path)
        self.log(f"📥 Imported {len(df):,} rows × {df.shape[1]} columns from {path}")
        return df

    def cleanup(self):
        for f in self.work.glob("*"):
            try:
                f.unlink()
            except Exception:
                pass
