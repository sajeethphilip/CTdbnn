"""
abraham_repro.py — reproduce three Abraham et al. studies with adaptive CT-DBNN, and go beyond them.

  1. Quasars:  Abraham, Philip, Kembhavi, Wadadekar & Sinha 2012, MNRAS 419, 80 (DBNN on SDSS DR7 point
               sources; 10 colours + u, colour window, i = 14-21.3). Here: SDSS DR18 spectroscopic point sources
               with the same cuts, CT-DBNN on the paper's 11 features, then the same plus Gaia DR3 parallax and
               proper motion.
  2. Bars:     Abraham, Aniyan, Kembhavi, Philip & Vaghmare 2018, MNRAS 477, 894 (CNN on SDSS cutouts, 9,346
               galaxies, z 0.009-0.2; catalogue of 25,781 barred galaxies among 111,838, VizieR J/MNRAS/477/894).
  3. Rings:    Abraham L., Abraham S., Kembhavi, Philip, Aniyan, Barway & Kumar 2025, ApJ 978, 137 (CNN, Buta
               2017 rings vs Nair & Abraham 2010 non-rings; DR18 catalogue of 29,420 galaxies, z 0.01-0.1,
               g < 16; Zenodo 10.5281/zenodo.13371749).

For the image studies the labelled galaxies are fetched in several surveys (SDSS, DESI Legacy Surveys DR10,
Pan-STARRS DR2, HSC and DES through HiPS), the surveys are compared by eye, by an image-quality measure and by
the accuracy CT-DBNN reaches on each, and the best one is used. Each study ends with a PDF catalogue of where
the reproduced classification differs from the paper's. Finally, new bar and ring candidates are selected to a
chosen redshift with calibrated purity, confirmed in a second survey.

All network access goes through survey_query.py. OFFLINE = True replaces every archive with synthetic stand-ins
of the same shape (colours and astrometry drawn per class; toy galaxy images, blurred and noised per survey), so
that the whole pipeline can be tested without a network. Offline numbers are NOT results.

Everything a slide needs is written with SlideResults into slides/results.tex (LaTeX macros) and
slides/figures/, which CT_DBNN_Abraham_Reproduction.tex reads.
"""
import io
import json
import os
import re
import time

import numpy as np
import pandas as pd

import survey_query as SQ

__version__ = "2027.01.01.1"

OFFLINE = False          # True: synthetic stand-ins for every archive (tests only; numbers are not results)
LOG = print

# ----------------------------------------------------------------------------------------------- papers
# Numbers as the papers give them (see the module text for the references).
PAPER = {
    "quasar": {
        "ref": "Abraham et al. 2012, MNRAS 419, 80",
        "features": ["u-g", "u-r", "u-i", "u-z", "g-r", "g-i", "g-z", "r-i", "r-z", "i-z", "u"],
        "bins": 61, "training": 14356, "training_by_class": {"QSO": 9236, "STAR": 3968, "GALAXY": 851,
                                                           "late-type star": 301},
        "completeness": {"STAR": 99.51, "GALAXY": 82.74, "QSO": 99.96},
        "contamination": {"STAR": 0.47, "GALAXY": 0.00, "QSO": 0.28},
        "total_completeness": 99.69, "catalogue": 6038247,
        "catalogue_by_class": {"QSO": 2430625, "STAR": 3544036, "GALAXY": 63586},
        "window": {"u-g": (-0.25, 1.00), "g-r": (-0.25, 0.75), "r-i": (-0.30, 0.50), "i-z": (-0.30, 0.50)},
        "i_range": (14.0, 21.3),
    },
    "bar": {
        "ref": "Abraham et al. 2018, MNRAS 477, 894",
        "sample": 9346, "barred": 3864, "unbarred": 5482, "z": (0.009, 0.2),
        "precision": {"barred": 86.41, "unbarred": 97.83}, "recall": {"barred": 95.07, "unbarred": 93.69},
        "overall": 94.1, "auc": 0.94, "catalogue": 111838, "catalogue_barred": 25781,
        "gz2_barred": 4803, "gz2_recovered": 2695, "vizier": "J/MNRAS/477/894",
    },
    "ring": {
        "ref": "Abraham L. et al. 2025, ApJ 978, 137",
        "training_ringed": 1122, "training_nonringed": 10639, "accuracy": 98.0,
        "precision_ring": 93.0, "recall_ring": 89.0, "catalogue": 29420, "catalogue_rings_090": 4855,
        "ring_fraction": 16.5, "barred_ringed": 2087, "z": (0.01, 0.1), "g_max": 16.0,
        "zenodo": "https://zenodo.org/records/13371749/files/prediction_catalogue.csv?download=1",
        "zenodo_bar_rings": "https://zenodo.org/records/13371749/files/barred_rings_catalog.csv?download=1",
    },
}


def _log(msg):
    if LOG:
        LOG(msg)


def pick(df, *names, contains=None, required=True):
    """The first column of df whose name matches one of names (case-insensitive), else the first whose name
    contains one of the contains strings. Catalogue column names differ between releases and mirrors."""
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    for s in (contains or ()):
        for c in df.columns:
            if s.lower() in c.lower():
                return c
    if required:
        raise KeyError(f"none of {names} / *{contains}* in columns {list(df.columns)[:40]}")
    return None


# ----------------------------------------------------------------------------------------------- archives
VIZIER_SERVERS = ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu", "vizier.iucaa.in"]


def vizier(catalog, table=None, row_limit=-1):
    """A whole VizieR table (all columns), trying the mirrors in turn."""
    from astroquery.vizier import Vizier
    last = None
    for server in VIZIER_SERVERS:
        try:
            v = Vizier(columns=["**"], row_limit=row_limit)
            v.VIZIER_SERVER = server
            tl = v.get_catalogs(catalog)
            if not len(tl):
                raise RuntimeError("empty answer")
            keys = list(tl.keys())
            k = next((k for k in keys if table and k.endswith(table)), keys[0])
            df = SQ._to_frame(tl[k])
            _log(f"VizieR {k} ({server}): {len(df):,} rows, columns {list(df.columns)[:14]}")
            return df
        except Exception as e:
            last = e
            _log(f"   VizieR {server}: {str(e)[:120]}")
    raise RuntimeError(f"VizieR {catalog}: no mirror answered ({last})")


def sdss_sql(sql, limit=500000):
    return SQ.query_table("sdss", query=sql, limit=limit, log=_log)


def fetch_csv(url):
    r = SQ._get(url, timeout=300)
    return pd.read_csv(io.StringIO(r.text))


# ================================================================================================
# 1. Quasars and other point sources
# ================================================================================================
BANDS = "ugriz"


def quasar_sql(spec_class, n, i_range=(14.0, 21.3), mod=1):
    """SDSS DR18: spectroscopic point sources of one class, in the colour window of Abraham et al. (2012) Table 1,
    with extinction-corrected PSF magnitudes, clean photometry and the paper's error caps (i < 0.4, g < 0.2).
    mod > 1 keeps one object in mod (by objID), spreading a TOP-n sample over the sky."""
    m = {b: f"(p.psfMag_{b}-p.extinction_{b})" for b in BANDS}
    w = PAPER["quasar"]["window"]
    cut = "\n  AND ".join(f"{m[a]}-{m[b]} BETWEEN {lo} AND {hi}" for (a, b), (lo, hi) in
                          ((k.split("-"), v) for k, v in w.items()))
    return f"""SELECT TOP {int(n)} p.objID AS objid, p.ra, p.dec,
  {m['u']} AS u, {m['g']} AS g, {m['r']} AS r, {m['i']} AS i, {m['z']} AS z,
  p.psfMagErr_i AS ei, p.psfMagErr_g AS eg, s.class AS spec_class, s.z AS redshift
FROM SpecObj AS s JOIN PhotoObj AS p ON s.bestObjID = p.objID
WHERE p.type = 6 AND p.clean = 1 AND s.zWarning = 0 AND s.class = '{spec_class}'
  AND {m['i']} BETWEEN {i_range[0]} AND {i_range[1]}
  AND p.psfMagErr_i < 0.4 AND p.psfMagErr_g < 0.2
  AND {cut}""" + (f"\n  AND (p.objID % {int(mod)}) = 0" if mod > 1 else "")


def add_colours(df):
    """The paper's 11 inputs: all 10 colours of ugriz and the u magnitude."""
    out = df.copy()
    for k, a in enumerate(BANDS):
        for b in BANDS[k + 1:]:
            out[f"{a}-{b}"] = out[a] - out[b]
    return out


def quasar_sample(n_per_class=6000, classes=("QSO", "STAR", "GALAXY"), mod=3, seed=0):
    """Labelled point sources, n per class (GALAXY: all there are, up to n)."""
    if OFFLINE:
        return _offline_quasars(n_per_class, classes, seed)
    parts = []
    for c in classes:
        t0 = time.time()
        d = sdss_sql(quasar_sql(c, n_per_class, PAPER["quasar"]["i_range"], mod if c != "GALAXY" else 1))
        _log(f"   {c}: {len(d):,} objects ({time.time() - t0:.0f} s)")
        parts.append(d)
    df = pd.concat(parts, ignore_index=True).drop_duplicates("objid")
    return add_colours(df)


def add_gaia(df, radius_arcsec=1.0):
    """Gaia DR3 parallax and proper motion for each object (CDS X-Match with I/355/gaiadr3, nearest within
    radius). Objects without a Gaia match keep NaN: CT-DBNN leaves missing values out of the product, so faint
    quasars are classified from their colours alone. Adds plx, plx_snr, pm, pm_snr and gaia (matched or not)."""
    out = df.copy()
    if OFFLINE:
        g = _offline_gaia(out)
    else:
        m = SQ.crossmatch(out[["objid", "ra", "dec"]], "vizier:I/355/gaiadr3", radius_arcsec, log=_log)
        col = lambda *n: m[pick(m, *n)] if pick(m, *n, required=False) else np.nan
        g = pd.DataFrame({"objid": m["objid"],
                          "plx": col("Plx", "parallax"), "e_plx": col("e_Plx", "parallax_error"),
                          "pmra": col("pmRA", "pmra"), "e_pmra": col("e_pmRA", "pmra_error"),
                          "pmde": col("pmDE", "pmdec"), "e_pmde": col("e_pmDE", "pmdec_error"),
                          "gaia_g": col("Gmag", "phot_g_mean_mag"), "gaia_bp": col("BPmag", "phot_bp_mean_mag"),
                          "gaia_rp": col("RPmag", "phot_rp_mean_mag"),
                          "bprp_excess": col("E(BR/RP)", "E_BR_RP_", "phot_bp_rp_excess_factor"),
                          "ruwe": col("RUWE", "ruwe")})
    out = out.merge(g, on="objid", how="left")
    out["plx_snr"] = out["plx"] / out["e_plx"]
    out["pm"] = np.hypot(out["pmra"], out["pmde"])
    out["pm_snr"] = np.hypot(out["pmra"] / out["e_pmra"], out["pmde"] / out["e_pmde"])
    out["gaia"] = out["plx"].notna() | out["gaia_g"].notna()
    # Gaia photometry: broad G, BP, RP bands observed ~15 years after SDSS. BP-RP and G-RP sample the spectrum
    # differently from ugriz; G-r and G-i mix band shape with variability between the epochs (quasars vary);
    # the BP/RP flux excess measures how extended or blended a source is (unresolved galaxies).
    out["bp_rp"] = out["gaia_bp"] - out["gaia_rp"]
    out["g_rp"] = out["gaia_g"] - out["gaia_rp"]
    out["G-r"] = out["gaia_g"] - out["r"]
    out["G-i"] = out["gaia_g"] - out["i"]
    _log(f"Gaia DR3: {int(out['gaia'].sum()):,} of {len(out):,} objects matched within {radius_arcsec}″ "
         + ", ".join(f"{c} {out.loc[out.spec_class == c, 'gaia'].mean():.0%}" for c in sorted(out.spec_class.unique())))
    return out


GAIA_FEATURES = ["plx", "plx_snr", "pm", "pm_snr"]            # astrometry
GAIA_COLOURS = ["bp_rp", "g_rp", "G-r", "G-i", "bprp_excess", "ruwe"]   # photometry and source quality


def gaia_information(df, sdss=None, gaia=None, seed=0):
    """How much of each Gaia quantity the SDSS inputs cannot predict: R^2 of a quadratic ridge regression of the
    Gaia quantity on the 11 SDSS inputs (10 colours + u), on half the matched objects, scored on the other half.
    1 - R^2 is the share of its variance that is new information (or noise). Also per class."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    sdss = sdss or PAPER["quasar"]["features"]
    gaia = gaia or GAIA_COLOURS + ["plx_snr", "pm_snr"]
    rows = []
    for q in gaia:
        d = df[sdss + [q, "spec_class"]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(d) < 60:
            continue
        lo, hi = d[q].quantile([0.005, 0.995])
        d = d[(d[q] >= lo) & (d[q] <= hi)]
        rng = np.random.default_rng(seed)
        tr = rng.random(len(d)) < 0.5
        mdl = make_pipeline(StandardScaler(), PolynomialFeatures(2), RidgeCV(alphas=np.logspace(-3, 3, 13)))
        mdl.fit(d.loc[tr, sdss], d.loc[tr, q])
        res = d.loc[~tr, q] - mdl.predict(d.loc[~tr, sdss])
        r2 = 1 - res.var() / d.loc[~tr, q].var()
        row = {"quantity": q, "objects": len(d), "R2 from SDSS": r2, "new share (1-R2)": 1 - r2}
        for c in sorted(d.spec_class.unique()):
            k = (d.loc[~tr, "spec_class"] == c).values
            row[f"residual sd {c}"] = float(res[k].std()) if k.sum() > 5 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("quantity")


def published_quasar_classes(df, radius_arcsec=1.0):
    """The class each object has in the published catalogue (VizieR J/MNRAS/419/80), by position. Returns df
    with paper_class (QSO / STAR / GALAXY / late-type star) and paper_conf where matched."""
    out = df.copy()
    if OFFLINE:
        rng = np.random.default_rng(3)
        flip = rng.random(len(out)) < 0.02
        out["paper_class"] = np.where(flip, rng.choice(["QSO", "STAR", "GALAXY"], len(out)), out["spec_class"])
        out["paper_conf"] = rng.uniform(0.6, 1.0, len(out))
        return out
    m = SQ.crossmatch(out[["objid", "ra", "dec"]], "vizier:J/MNRAS/419/80/catalog", radius_arcsec, log=_log)
    cc = pick(m, "Class1", "MostProb", "Class", "Type", contains=("class", "prob", "type"))
    conf = pick(m, "Conf1", "Conf", contains=("conf",), required=False)
    _log(f"   published class column {cc!r}: {m[cc].value_counts().head(8).to_dict()}")
    out = out.merge(pd.DataFrame({"objid": m["objid"], "paper_raw": m[cc],
                                  "paper_conf": m[conf] if conf else np.nan}), on="objid", how="left")
    out["paper_class"] = out["paper_raw"].map(_paper_code)
    return out


def _paper_code(v):
    """The published catalogue's class codes -> names (text or numeric codes; unknown codes stay as given)."""
    if pd.isna(v):
        return np.nan
    s = str(v).strip().upper()
    table = {"Q": "QSO", "QSO": "QSO", "QUASAR": "QSO", "S": "STAR", "STAR": "STAR", "MS": "STAR",
             "G": "GALAXY", "GAL": "GALAXY", "GALAXY": "GALAXY", "L": "late-type star", "LT": "late-type star",
             "LQ": "QSO", "HQ": "QSO", "LOWZQ": "QSO", "HIGHZQ": "QSO"}
    if s in table:
        return table[s]
    for k, name in (("QSO", "QSO"), ("QUAS", "QSO"), ("STAR", "STAR"), ("GAL", "GALAXY")):
        if k in s:
            return name
    return s


def completeness_table(true, pred, classes):
    """Completeness (recall) and contamination (1 - precision), in per cent, as in the paper's Table 2."""
    true, pred = np.asarray(true), np.asarray(pred)
    rows = []
    for c in classes:
        t, p = true == c, pred == c
        rows.append({"class": c, "objects": int(t.sum()), "correct": int((t & p).sum()),
                     "completeness %": 100 * (t & p).sum() / max(t.sum(), 1),
                     "contamination %": 100 * (p & ~t).sum() / max(p.sum(), 1)})
    rows.append({"class": "total", "objects": len(true), "correct": int((true == pred).sum()),
                 "completeness %": 100 * np.mean(true == pred),
                 "contamination %": 100 * np.mean(true != pred)})
    return pd.DataFrame(rows).set_index("class").round(2)


def remaining_predictions(res):
    """Per object of the remaining data (not in the final training set): row in the input table, true and
    predicted class names, scored leave-one-out as the module scores them."""
    import tutorial_tools as T
    am = res.am
    X, y = np.asarray(am.X_full, float), np.asarray(am.y_full, float)
    h, _ = T.test_rows(res)
    with T.quiet(os.path.join(res.out, "run.log")):
        p = np.asarray(am._pool_predict(X[h], y[h]), float)
    names, codes = res.class_names, [float(c) for c in res.class_codes]
    nm = lambda v: names[codes.index(v)] if v in codes else "?"
    return pd.DataFrame({"row": h, "true": [nm(v) for v in y[h]], "pred": [nm(v) for v in p]})


def completeness_by_mag(pred_tables, mags, bins=np.arange(14, 21.6, 0.5)):
    """Quasar completeness in bins of i magnitude, for several runs: {label: remaining_predictions table}."""
    out = {}
    for lab, t in pred_tables.items():
        m = np.asarray(mags)[t["row"].values]
        q = t["true"].values == "QSO"
        k = np.digitize(m, bins)
        out[lab] = [np.mean(t["pred"].values[q & (k == j)] == "QSO") if (q & (k == j)).sum() >= 10 else np.nan
                    for j in range(1, len(bins))]
    return pd.DataFrame(out, index=[f"{a:.1f}-{b:.1f}" for a, b in zip(bins[:-1], bins[1:])])


# ================================================================================================
# 2./3. Galaxies: labelled samples, papers' catalogues, sizes
# ================================================================================================
def nair_abraham():
    """Nair & Abraham (2010) visual classifications of 14,034 SDSS galaxies (VizieR J/ApJS/186/427)."""
    d = vizier("J/ApJS/186/427", "table2")
    out = pd.DataFrame({"ra": d[pick(d, "_RA", "RAJ2000", "RA_ICRS", "RAdeg", contains=("ra",))],
                        "dec": d[pick(d, "_DE", "DEJ2000", "DE_ICRS", "DEdeg", contains=("de",))],
                        "z": d[pick(d, "z", "zsp", contains=("z",), required=False)] if pick(d, "z", "zsp", required=False) else np.nan,
                        "ttype": d[pick(d, "TType", "T", contains=("ttype",))],
                        "bar": d[pick(d, "Bar", contains=("bar",))],
                        "ring": d[pick(d, "Ring", contains=("ring",))],
                        "rflag": d[pick(d, "RFlag", "Rflag", contains=("rf",), required=False)]
                        if pick(d, "RFlag", "Rflag", required=False) else 0})
    return out


def buta2017():
    """Buta (2017) ringed galaxies in the SDSS/Galaxy Zoo 2 sample (VizieR J/MNRAS/471/4027)."""
    d = vizier("J/MNRAS/471/4027")
    return pd.DataFrame({"ra": d[pick(d, "_RA", "RAJ2000", "RA_ICRS", contains=("ra",))],
                         "dec": d[pick(d, "_DE", "DEJ2000", "DE_ICRS", contains=("de",))]})


def _sep_match(a, b, radius_arcsec=3.0):
    """For each row of a, whether an object of b lies within radius (astropy), and the index of the nearest."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    ca = SkyCoord(a["ra"].values * u.deg, a["dec"].values * u.deg)
    cb = SkyCoord(b["ra"].values * u.deg, b["dec"].values * u.deg)
    idx, d2, _ = ca.match_to_catalog_sky(cb)
    return d2.arcsec < radius_arcsec, idx


def bar_labels(n_per_class=1200, seed=0):
    """Barred (NA10 strong or intermediate bar, bits 2 and 4) and unbarred (no bar flag) disc galaxies
    (T-type >= -3: lenticulars and later), n of each."""
    if OFFLINE:
        return _offline_galaxies(n_per_class, {"barred": "barred spiral", "unbarred": "spiral"}, seed, "bar")
    na = nair_abraham()
    na["bar"] = pd.to_numeric(na["bar"], errors="coerce").fillna(0).astype(int)
    disc = pd.to_numeric(na["ttype"], errors="coerce") >= -3
    na["label"] = np.where((na["bar"] & 6) != 0, "barred", np.where(na["bar"] == 0, "unbarred", None))
    na = na[disc & na["label"].notna()]
    _log(f"NA10 disc galaxies: {na.label.value_counts().to_dict()}")
    return _balance(na, n_per_class, seed)


def ring_labels(n_per_class=1000, seed=0):
    """Ringed: Buta (2017); non-ringed: NA10 galaxies with ring and ring-flag columns zero (as in the paper) and
    no Buta ring within 3″."""
    if OFFLINE:
        return _offline_galaxies(n_per_class, {"ring": "ring", "nonring": ("spiral", "elliptical")}, seed, "ring")
    bu = buta2017().assign(label="ring")
    na = nair_abraham()
    non = na[(pd.to_numeric(na["ring"], errors="coerce").fillna(0) == 0) &
             (pd.to_numeric(na["rflag"], errors="coerce").fillna(0) == 0)].copy()
    near, _ = _sep_match(non, bu)
    non = non[~near].assign(label="nonring")
    df = pd.concat([bu[["ra", "dec", "label"]], non[["ra", "dec", "label"]]], ignore_index=True)
    _log(f"ring labels: {df.label.value_counts().to_dict()}")
    return _balance(df, n_per_class, seed)


def _balance(df, n, seed):
    parts = [g.sample(min(n, len(g)), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)


def paper_bar_catalogue():
    """Abraham et al. (2018) predictions (VizieR J/MNRAS/477/894): ra, dec, objid if given, paper_label
    (barred / unbarred) and paper_p (probability of a bar, where the table has one)."""
    if OFFLINE:
        return None
    d = vizier(PAPER["bar"]["vizier"])
    out = pd.DataFrame({"ra": d[pick(d, "_RA", "RAJ2000", "RA_ICRS", "RAdeg", contains=("ra",))],
                        "dec": d[pick(d, "_DE", "DEJ2000", "DE_ICRS", "DEdeg", contains=("de",))]})
    oid = pick(d, "objID", "SDSS", contains=("objid",), required=False)
    if oid:
        out["objid"] = d[oid]
    pc = pick(d, "Prob", "Pbar", "P", contains=("prob", "pbar", "conf", "score"), required=False)
    cc = pick(d, "Class", "Bar", contains=("class", "bar", "type"), required=False)
    if pc:
        out["paper_p"] = pd.to_numeric(d[pc], errors="coerce")
    if cc and cc != pc:
        raw = d[cc].astype(str).str.lower()
        out["paper_label"] = np.where(raw.str.contains("un|non|^0$|^n"), "unbarred",
                                      np.where(raw.str.contains("bar|^1$|^b|^y"), "barred", None))
    elif pc:
        out["paper_label"] = np.where(out["paper_p"] >= 0.5, "barred", "unbarred")
    _log(f"paper bar catalogue: {len(out):,} rows; labels {pd.Series(out.get('paper_label')).value_counts().to_dict()}")
    return out


def paper_ring_catalogue():
    """Abraham L. et al. (2025) predictions (Zenodo prediction_catalogue.csv): ra, dec, objid, redshift,
    paper_p (the network's ring score) and paper_label (ring / nonring at the paper's 0.90 threshold)."""
    if OFFLINE:
        return None
    d = fetch_csv(PAPER["ring"]["zenodo"])
    out = pd.DataFrame({"ra": d[pick(d, "ra")], "dec": d[pick(d, "dec")],
                        "objid": d[pick(d, "objid", "SDSS_Objid", contains=("objid",))]})
    z = pick(d, "redshift", "z", required=False)
    out["z"] = d[z] if z else np.nan
    out["paper_p"] = pd.to_numeric(d[pick(d, "Prediction", contains=("pred", "prob"))], errors="coerce")
    out["paper_label"] = np.where(out["paper_p"] >= 0.90, "ring", "nonring")
    _log(f"paper ring catalogue: {len(out):,} rows, {int((out.paper_label == 'ring').sum()):,} rings at >= 0.90")
    return out


def sample_paper(cat, n_per_label, seed=0, exclude=None):
    """A balanced sample of a paper's catalogue (positives and negatives), leaving out labelled objects."""
    if cat is None:
        return None
    c = cat.dropna(subset=["paper_label"])
    if exclude is not None and len(exclude):
        near, _ = _sep_match(c, exclude)
        c = c[~near]
    return _balance(c.rename(columns={"paper_label": "label"}), n_per_label, seed).rename(
        columns={"label": "paper_label"})


def sdss_photometry(df, chunk=150):
    """For each position the nearest SDSS DR18 photometric object (within 3″): objid, petroR50_r, petroR90_r,
    extinction-corrected g and r, and the spectroscopic redshift where there is one. Keeps the input order."""
    if OFFLINE:
        out = df.copy()
        rng = np.random.default_rng(1)
        out["objid"] = out.get("objid", pd.Series(np.arange(len(out)) + 1237650000000000000))
        out["petroR90_r"] = rng.uniform(8, 25, len(out))
        out["petroR50_r"] = out["petroR90_r"] / 2.5
        out["z"] = out["z"] if "z" in out else rng.uniform(0.01, 0.1, len(out))
        return out
    parts = []
    src = df.reset_index(drop=True)
    for a in range(0, len(src), chunk):
        sub = src.iloc[a:a + chunk]
        vals = ",".join(f"({a + k},{r.ra:.7f},{r.dec:.7f})" for k, r in enumerate(sub.itertuples()))
        sql = f"""SELECT t.k, p.objID AS objid, p.petroR50_r, p.petroR90_r,
  p.petroMag_g-p.extinction_g AS gmag, p.petroMag_r-p.extinction_r AS rmag, s.z AS zsp
FROM (VALUES {vals}) AS t(k, ra, dec)
CROSS APPLY dbo.fGetNearestObjEq(t.ra, t.dec, 0.05) AS n
JOIN PhotoObj AS p ON p.objID = n.objID
LEFT JOIN SpecObj AS s ON s.bestObjID = p.objID AND s.sciencePrimary = 1"""
        parts.append(sdss_sql(sql, limit=chunk + 10))
    ph = pd.concat(parts, ignore_index=True).drop_duplicates("k").set_index("k")
    out = src.copy()
    for c in ("objid", "petroR50_r", "petroR90_r", "gmag", "rmag", "zsp"):
        if c == "objid" and "objid" in out.columns:
            out["objid"] = out["objid"].where(out["objid"].notna(), ph["objid"].reindex(out.index))
        else:
            out[c] = ph[c].reindex(out.index).values
    if "z" not in out.columns or out["z"].isna().all():
        out["z"] = out["zsp"]
    _log(f"SDSS photometry: {out['petroR90_r'].notna().sum():,} of {len(out):,} positions matched")
    return out


def pixel_scale(df, size=64, fill=4.0, lo=0.15, hi=3.0):
    """Arcsec per pixel so that a galaxy spans its cutout: field = fill x petroR90_r (default 4: the galaxy's
    R90 circle fills half the width). Galaxies without a size get 0.396″/px (SDSS)."""
    r90 = pd.to_numeric(df.get("petroR90_r"), errors="coerce")
    return np.clip((fill * r90 / size).fillna(0.396), lo, hi)


# ================================================================================================
# Images from several surveys
# ================================================================================================
SURVEYS = {
    "SDSS":          dict(service="sdss", seeing=(1.6, 2.2), noise=0.07),
    "Legacy DR10":   dict(service="legacy", layer="ls-dr10", seeing=(0.9, 1.2), noise=0.03),
    "Pan-STARRS":    dict(service="panstarrs", seeing=(1.2, 1.6), noise=0.05),
    "HSC (HiPS)":    dict(service="hips", hips="CDS/P/HSC/DR2/wide/color-i-r-g", seeing=(0.6, 0.9), noise=0.02),
    "DES DR2 (HiPS)": dict(service="hips", hips="CDS/P/DES-DR2/ColorIRG", seeing=(0.9, 1.3), noise=0.03),
}


def _slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()


def get_cutouts(df, survey, root, label_col="label", size=64, id_col="objid", workers=8):
    """Cutouts of every row in one survey, into root/<survey>/<label>/; each galaxy scaled to fill its cutout
    (df['scale'], see pixel_scale). Returns the cutout table (file, status)."""
    s = SURVEYS[survey]
    out = os.path.join(root, _slug(survey))
    if OFFLINE:
        return _offline_cutouts(df, survey, out, label_col, size, id_col)
    kw = dict(service=s["service"], label_col=label_col, id_col=id_col, size=size, fmt="jpg",
              layer=s.get("layer", "ls-dr10"), hips=s.get("hips", "CDS/P/DSS2/color"), workers=workers, log=_log)
    import inspect
    if "scale_col" in inspect.signature(SQ.download_cutouts).parameters:
        return SQ.download_cutouts(df, out, scale_col="scale", **kw)
    # an older survey_query.py (one scale per call): download in groups of similar scale
    d = df.reset_index(drop=True).copy()
    d["_sc"] = np.round(pd.to_numeric(d.get("scale"), errors="coerce").fillna(0.396) / 0.05) * 0.05
    parts = [SQ.download_cutouts(g.drop(columns="_sc"), out, scale=float(sc), **kw) for sc, g in d.groupby("_sc")]
    res = pd.concat(parts, ignore_index=True)
    res.to_csv(os.path.join(out, "cutouts.csv"), index=False)
    return res


def load_images(cut, root, survey, size=64):
    """(images, rows) of the cutouts that downloaded, as candidate_selection reads them."""
    import candidate_selection as CS
    ok = cut[cut["status"].astype(str).str.startswith("ok")]
    return CS.load_cutouts(os.path.join(root, _slug(survey)), ok, size=size, log=_log)


def image_quality(imgs):
    """Per image: sharpness (share of the image's variance in its finest scales: Laplacian energy over total
    variance) and signal-to-noise (central light over the noise measured in the border). Medians returned."""
    from scipy.ndimage import laplace
    g = imgs.mean(-1) if imgs.ndim == 4 else imgs
    sharp, snr = [], []
    for a in g:
        a = a.astype(float)
        v = a.var() + 1e-12
        sharp.append(np.var(laplace(a)) / v)
        h, w = a.shape
        b = np.concatenate([a[:4].ravel(), a[-4:].ravel(), a[:, :4].ravel(), a[:, -4:].ravel()])
        noise = 1.4826 * np.median(np.abs(b - np.median(b))) + 1e-6
        c = a[h // 2 - h // 8:h // 2 + h // 8, w // 2 - w // 8:w // 2 + w // 8]
        snr.append((c.mean() - np.median(b)) / noise)
    return {"sharpness": float(np.median(sharp)), "snr": float(np.median(snr))}


def survey_grid(images_by_survey, rows, labels, path, n=6, title=None):
    """One row per galaxy, one column per survey: the same galaxies side by side."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    names = list(images_by_survey)
    fig, axs = plt.subplots(n, len(names), figsize=(1.55 * len(names), 1.6 * n + 0.4))
    axs = np.atleast_2d(axs)
    for j, s in enumerate(names):
        axs[0, j].set_title(s, fontsize=8)
    for i in range(n):
        for j, s in enumerate(names):
            ax = axs[i, j]
            ax.set_xticks([]), ax.set_yticks([])
            im = images_by_survey[s].get(rows[i]) if rows[i] is not None else None
            if im is None:
                ax.text(0.5, 0.5, "no image", ha="center", va="center", fontsize=7, transform=ax.transAxes)
                ax.set_facecolor("#eeeeee")
            else:
                ax.imshow(im if im.shape[-1] == 3 else im[..., 0], cmap=None if im.shape[-1] == 3 else "gray")
            if j == 0:
                ax.set_ylabel(str(labels[i])[:14], fontsize=7)
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def images_by_id(imgs, rows, id_col="objid"):
    return {r: imgs[k] for k, r in enumerate(rows[id_col].values)}


# ================================================================================================
# Classification (candidate_selection: CT-DBNN committee with a calibration share)
# ================================================================================================
def train_selector(imgs, labels, members=("descriptors",), preset="morphology", purity=0.9, rounds=20,
                   workdir="abraham_work", seed=0):
    import candidate_selection as CS
    sel = CS.CandidateSelector(members=members, preset=preset, purity=purity, rounds=rounds, workdir=workdir,
                               seed=seed)
    sel.fit(imgs, labels, log=_log)
    return sel


def selector_metrics(sel, positive):
    """Honest scores on the calibration share (objects set aside: not counted, not trained on): accuracy,
    precision and recall of each class, and the ROC AUC of the positive class."""
    loo, cal = sel.loo_, np.asarray(sel.cal_, bool)
    t, p = loo["true"].values[cal], loo["pred"].values[cal]
    out = {"n": int(cal.sum()), "accuracy": float(np.mean(t == p))}
    for c in sel.classes_:
        tp = np.sum((t == c) & (p == c))
        out[f"precision_{c}"] = float(tp / max(np.sum(p == c), 1))
        out[f"recall_{c}"] = float(tp / max(np.sum(t == c), 1))
    P = np.mean([np.asarray(v) for v in sel.P_loo_.values()], 0)
    k = list(sel.classes_).index(positive)
    try:
        from sklearn.metrics import roc_auc_score
        out["auc"] = float(roc_auc_score(t == positive, P[cal, k]))
    except Exception:
        out["auc"] = float("nan")
    return out


def positive_probability(sel, positive):
    """P(positive) for each new object of the last select() (mean over members, calibrated)."""
    r = sel.result_
    cols = [c for c in r.columns if c.startswith("P_") and c.endswith("_" + positive.replace(" ", "_"))]
    if cols:
        return r[cols].mean(1).values
    return np.where(r["class"] == positive, r["p_calibrated"], 1 - r["p_calibrated"])


def agreement(paper_label, ours, positive):
    """2 x 2 table: the paper's label against the reproduction's."""
    a = pd.Series(np.asarray(paper_label) == positive).map({True: f"paper: {positive}", False: f"paper: not"})
    b = pd.Series(np.asarray(ours) == positive).map({True: f"CT-DBNN: {positive}", False: f"CT-DBNN: not"})
    t = pd.crosstab(a, b)
    return t.reindex(index=[f"paper: {positive}", "paper: not"], columns=[f"CT-DBNN: {positive}", "CT-DBNN: not"],
                     fill_value=0)


# ================================================================================================
# PDF catalogue of the differences
# ================================================================================================
def difference_catalogue(rows, positive, image_sets, path, title, per_page=8, max_per_group=48,
                         paper_col="paper_label", ours_col="ours", p_paper="paper_p", p_ours="p_ours",
                         preview_png=None, groups=None):
    """A PDF: a cover with the agreement table and the paper's and CT-DBNN's counts, then one section per
    group (paper only, CT-DBNN only, both, neither), each galaxy shown in every survey of image_sets
    ({survey: {objid: image}}) with its id, redshift and both scores. The disagreements come first, sorted by
    how sure CT-DBNN is, so the pages most worth looking at are at the front."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    r = rows.copy()
    pp, oo = r[paper_col].values == positive, r[ours_col].values == positive
    if groups is None:
        groups = [(f"{positive.capitalize()} in the paper, not in the reproduction", pp & ~oo),
                  (f"{positive.capitalize()} in the reproduction, not in the paper", ~pp & oo),
                  (f"{positive.capitalize()} in both", pp & oo),
                  (f"{positive.capitalize()} in neither", ~pp & ~oo)]
    saved = False
    surveys = list(image_sets)
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.08, 0.93, title, fontsize=15, weight="bold")
        fig.text(0.08, 0.895, f"{len(r):,} galaxies; images: {', '.join(surveys)}", fontsize=10)
        y = 0.83
        for name, m in groups:
            fig.text(0.1, y, f"{name}: {int(m.sum()):,}", fontsize=11)
            y -= 0.035
        agree = float(np.mean(pp == oo)) if len(r) else float("nan")
        if paper_col != ours_col:
            fig.text(0.1, y - 0.02, f"Agreement: {agree:.1%}", fontsize=12, weight="bold")
        fig.text(0.08, 0.1, "Each row: one galaxy in each survey, with the SDSS objID, redshift, the paper's score\n"
                            "and CT-DBNN's calibrated probability. Disagreements come first.", fontsize=9)
        pdf.savefig(fig)
        plt.close(fig)
        for name, m in groups:
            sub = r[m].copy()
            if p_ours in sub:
                sub = sub.sort_values(p_ours, ascending=not ("reproduction, not" in name or "both" in name))
            sub = sub.head(max_per_group)
            for a in range(0, len(sub), per_page):
                page = sub.iloc[a:a + per_page]
                fig, axs = plt.subplots(per_page, len(surveys) + 1, figsize=(8.27, 11.69),
                                        gridspec_kw={"width_ratios": [1] * len(surveys) + [1.6]})
                axs = np.atleast_2d(axs)
                fig.suptitle(f"{name} ({a + 1}-{a + len(page)} of {len(sub)})", fontsize=11)
                for i in range(per_page):
                    for j in range(len(surveys) + 1):
                        axs[i, j].axis("off")
                    if i >= len(page):
                        continue
                    o = page.iloc[i]
                    for j, s in enumerate(surveys):
                        im = image_sets[s].get(o["objid"])
                        if im is not None:
                            axs[i, j].imshow(im if im.shape[-1] == 3 else im[..., 0],
                                             cmap=None if im.shape[-1] == 3 else "gray")
                        if i == 0:
                            axs[i, j].set_title(s, fontsize=7)
                    txt = (f"objID {int(o['objid']) if pd.notna(o['objid']) else '?'}\n"
                           f"z = {o['z']:.3f}\n" if pd.notna(o.get("z", np.nan)) else
                           f"objID {o['objid']}\n")
                    txt += (f"paper: {o[paper_col]}" + (f" ({o[p_paper]:.2f})" if pd.notna(o.get(p_paper, np.nan)) else "")
                            + f"\nCT-DBNN: {o[ours_col]}" + (f" ({o[p_ours]:.2f})" if pd.notna(o.get(p_ours, np.nan)) else ""))
                    axs[i, -1].text(0.02, 0.5, txt, fontsize=7, va="center", family="monospace")
                fig.tight_layout(rect=(0, 0, 1, 0.97))
                pdf.savefig(fig)
                if preview_png and not saved:
                    fig.savefig(preview_png, dpi=110)
                    saved = True
                plt.close(fig)
    _log(f"PDF catalogue of differences: {path}")
    return path


# ================================================================================================
# 4. New candidates
# ================================================================================================
def new_galaxy_sql(z_max=0.1, z_min=0.01, g_max=16.0, n=5000):
    """SDSS DR18 galaxies with spectra, as in the ring paper's DR18 query (z range, g < g_max), with sizes."""
    return f"""SELECT TOP {int(n)} p.objID AS objid, p.ra, p.dec, s.z, p.petroR50_r, p.petroR90_r,
  p.petroMag_g-p.extinction_g AS gmag, p.petroMag_r-p.extinction_r AS rmag
FROM SpecObj AS s JOIN PhotoObjAll AS p ON s.bestObjID = p.objID
WHERE s.class = 'GALAXY' AND s.zWarning = 0 AND s.z BETWEEN {z_min} AND {z_max}
  AND (p.g - p.extinction_g) < {g_max} AND p.petroR90_r > 3"""


def new_galaxies(z_max=0.1, g_max=16.0, n=5000, exclude=None, seed=0):
    if OFFLINE:
        df = _offline_galaxies(n // 4, {"barred": "barred spiral", "ring": "ring", "spiral": "spiral",
                                        "elliptical": "elliptical"}, seed + 7, "new")
        df = df.rename(columns={"label": "hidden_truth"})
        return df
    df = sdss_sql(new_galaxy_sql(z_max, 0.01, g_max, n), limit=n)
    if exclude is not None and len(exclude):
        near, _ = _sep_match(df, exclude)
        df = df[~near].reset_index(drop=True)
    _log(f"new galaxies to z = {z_max}: {len(df):,} (labelled objects left out)")
    return df


def mark_known(df, catalogues, radius_arcsec=3.0):
    """For each {name: catalogue with paper_label}, the paper's label of the nearest entry within radius."""
    out = df.copy()
    for name, cat in catalogues.items():
        if cat is None or not len(cat):
            out[f"in_{name}"] = np.nan
            continue
        near, idx = _sep_match(out, cat, radius_arcsec)
        out[f"in_{name}"] = np.where(near, cat["paper_label"].values[idx], None)
    return out


def candidates_pdf(cands, image_sets, path, title, kinds=("bar", "ring"), preview_png=None, max_per_group=64):
    """PDF of new candidates: sections for bar and ring candidates (confirmed in both surveys first), each
    galaxy in every survey of image_sets, with both classifiers' probabilities and whether a paper had it."""
    r = cands.copy()
    groups = []
    for k in kinds:
        both = r[f"{k}_candidate"] & r[f"{k}_confirmed"]
        groups.append((f"New {k} candidates confirmed in both surveys", both.values))
        groups.append((f"{k.capitalize()} candidates in the best survey only", (r[f"{k}_candidate"] & ~r[f"{k}_confirmed"]).values))
    r["paper_label"] = [("; ".join(f"{c[3:]}: {v}" for c, v in zip(kc, vals) if isinstance(v, str)) or "new")
                        for vals, kc in [(row, [c for c in r.columns if c.startswith("in_")])
                                         for row in r[[c for c in r.columns if c.startswith("in_")]].values]] \
        if any(c.startswith("in_") for c in r.columns) else "new"
    r["ours"] = [", ".join(k for k in kinds if row[f"{k}_candidate"]) or "-" for _, row in r.iterrows()]
    r["p_ours"] = r[[f"p_{k}" for k in kinds]].max(1)
    return difference_catalogue(r, "x", image_sets, path, title, paper_col="paper_label", ours_col="ours",
                                p_paper="_none", p_ours="p_ours", preview_png=preview_png, groups=groups,
                                max_per_group=max_per_group)


# ================================================================================================
# Terminal mode (Colab has no Tk window) and showing the outputs in the browser
# ================================================================================================
def module_file(name="adaptive_ctdbnn.py"):
    """Full path of a CT-DBNN script on sys.path (the cloned repository)."""
    import sys
    for d in sys.path:
        p = os.path.join(d or ".", name)
        if os.path.exists(p):
            return os.path.abspath(p)
    raise FileNotFoundError(f"{name} not found on sys.path (clone https://github.com/sajeethphilip/CTdbnn)")


def run_module(args, cwd=".", script="adaptive_ctdbnn.py", log_file=None, show_lines=True):
    """Run adaptive_ctdbnn.py (or another CT-DBNN script) in terminal mode, as you would type it, streaming its
    output here. With arguments the module never opens its window, so this works in Colab and on servers.
    Returns (exit code, the full log text)."""
    import subprocess, sys
    cmd = [sys.executable, module_file(script)] + [str(a) for a in args]
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    env.pop("DISPLAY", None)
    os.makedirs(cwd, exist_ok=True)
    _log("$ python " + " ".join([script] + [(f'"{a}"' if " " in str(a) or "," in str(a) else str(a)) for a in args]))
    out = []
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        out.append(line)
        if show_lines:
            print(line, end="")
    p.wait()
    text = "".join(out)
    if log_file:
        with open(log_file, "w") as f:
            f.write(text)
    if p.returncode:
        _log(f"exit code {p.returncode}")
    return p.returncode, text


def in_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


_SERVER = {}


def serve(root=".", port=8765):
    """Serve a folder over HTTP from this runtime (once), so that HTML pages with their scripts and PDFs open in the
    browser: in Colab through Colab's proxy, in Jupyter on localhost."""
    import http.server, socketserver, threading, functools
    root = os.path.abspath(root)
    if _SERVER.get("root") == root:
        return _SERVER["port"]
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=root)
    handler.log_message = lambda *a, **k: None
    for p in range(port, port + 20):
        try:
            httpd = socketserver.ThreadingTCPServer(("127.0.0.1", p), handler)
            break
        except OSError:
            continue
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    _SERVER.update(root=root, port=p, httpd=httpd)
    return p


def _url(path, root="."):
    rel = os.path.relpath(os.path.abspath(path), os.path.abspath(root)).replace(os.sep, "/")
    port = serve(root)
    if in_colab():
        from google.colab.output import eval_js
        base = eval_js(f"google.colab.kernel.proxyPort({port})")
        return base.rstrip("/") + "/" + rel
    return f"http://127.0.0.1:{port}/{rel}"


def show(path, height=620, root="."):
    """Show an output in the notebook: an HTML page (interactive Plotly pages included) or a PDF in a frame, an
    image inline. Also prints a link that opens it in a new browser tab."""
    from IPython.display import display, HTML, Image
    if path.lower().endswith((".png", ".jpg", ".jpeg", ".gif")):
        display(Image(filename=path))
        return
    if in_colab() and path.lower().endswith(".html"):
        from google.colab import output
        port = serve(root)
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(root)).replace(os.sep, "/")
        output.serve_kernel_port_as_iframe(port, path="/" + rel, height=height)
    else:
        display(HTML(f'<iframe src="{_url(path, root)}" width="100%" height="{height}" style="border:1px solid #ccc"></iframe>'))
    display(HTML(f'<a href="{_url(path, root)}" target="_blank">open {os.path.basename(path)} in a new tab</a>'))


def browse(folder, patterns=(".html", ".pdf", ".png"), root=".", limit=60):
    """Clickable links to every page, PDF and picture a run wrote under folder (newest first)."""
    from IPython.display import display, HTML
    files = []
    for dp, _, fs in os.walk(folder):
        files += [os.path.join(dp, f) for f in fs if f.lower().endswith(tuple(patterns))]
    files.sort(key=os.path.getmtime, reverse=True)
    items = "".join(f'<li><a href="{_url(f, root)}" target="_blank">{os.path.relpath(f, folder)}</a></li>'
                    for f in files[:limit])
    display(HTML(f"<b>{len(files)} outputs in {folder}</b><ul style='columns:2'>{items}</ul>"))
    return files


def remaining_from_export(preds_csv):
    """The module's exported predictions (--export-predictions) -> remaining objects (not in the final training
    set), which the module scores leave-one-out: row, true, pred, P_max."""
    p = pd.read_csv(preds_csv)
    r = p[~p["in_training_set"].astype(bool)]
    return pd.DataFrame({"row": r["row"].values, "true": r["true_class"].astype(str).values,
                         "pred": r["pred_class"].astype(str).values, "P_max": r["P_max"].values}), p


def last_line(text, key):
    """The last line of a module log containing key (e.g. 'Adaptive learning completed')."""
    hits = [l for l in text.splitlines() if key in l]
    return hits[-1].strip() if hits else ""


# ================================================================================================
# Results for the slides
# ================================================================================================
class SlideResults:
    """Collects numbers and tables for the Beamer deck and writes slides/results.tex: one macro per number
    (\\res<Name>) and small tables as tabular bodies, plus slides/results.json."""

    def __init__(self, folder="slides"):
        self.folder = folder
        self.fig_dir = os.path.join(folder, "figures")
        os.makedirs(self.fig_dir, exist_ok=True)
        self.values, self.tables = {}, {}
        self.offline = OFFLINE

    def fig(self, name):
        return os.path.join(self.fig_dir, name)

    def set(self, name, value, fmt=None):
        if isinstance(value, (float, np.floating)):
            value = (fmt or "{:.3f}").format(float(value)) if np.isfinite(value) else "--"
        elif isinstance(value, (int, np.integer)):
            value = f"{int(value):,}".replace(",", "{,}")
        self.values[name] = str(value)

    def table(self, name, df, floatfmt="{:.2f}"):
        lines = []
        for idx, row in df.iterrows():
            cells = [str(idx)] + [(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v))
                                  for v in row.values]
            lines.append(" & ".join(_tex(c) for c in cells) + r" \\")
        self.tables[name] = "\n".join(lines)

    def write(self):
        os.makedirs(self.folder, exist_ok=True)
        with open(os.path.join(self.folder, "results.tex"), "w") as f:
            f.write("% written by abraham_repro.SlideResults - do not edit; re-run the notebook instead\n")
            f.write(r"\def\resAvailable{1}" + "\n")
            f.write(r"\def\resOffline{" + ("1" if self.offline else "0") + "}\n")
            for k, v in self.values.items():
                f.write(rf"\expandafter\def\csname res{k}\endcsname{{{v}}}" + "\n")
            for k, v in self.tables.items():
                f.write(rf"\expandafter\def\csname tab{k}\endcsname{{{v}}}" + "\n")
        with open(os.path.join(self.folder, "results.json"), "w") as f:
            json.dump({"values": self.values, "offline": self.offline, "written": time.strftime("%Y-%m-%d %H:%M")},
                      f, indent=1)
        _log(f"slides: {len(self.values)} numbers, {len(self.tables)} tables -> {self.folder}/results.tex")


def _tex(s):
    return (str(s).replace("\\", "/").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
            .replace("#", r"\#"))


# ================================================================================================
# Offline stand-ins (tests only)
# ================================================================================================
def _offline_quasars(n, classes, seed):
    rng = np.random.default_rng(seed)
    centres = {"QSO": ([20.2, 0.25, 0.15, 0.10, 0.05], [0.25, 0.15, 0.12, 0.12]),
               "STAR": ([19.3, 0.75, 0.35, 0.12, 0.03], [0.18, 0.15, 0.10, 0.10]),
               "GALAXY": ([20.0, 0.85, 0.55, 0.30, 0.25], [0.15, 0.12, 0.10, 0.10])}
    rows = []
    for c in classes:
        m = n if c != "GALAXY" else max(n // 6, 50)
        (u0, ug, gr, ri, iz), sd = centres[c]
        u = rng.normal(u0, 0.9, m)
        col = np.column_stack([rng.normal(x, s, m) for x, s in zip((ug, gr, ri, iz), sd)])
        g = u - col[:, 0]; r = g - col[:, 1]; i = r - col[:, 2]; z = i - col[:, 3]
        rows.append(pd.DataFrame({"u": u, "g": g, "r": r, "i": i, "z": z, "spec_class": c,
                                  "ra": rng.uniform(120, 240, m), "dec": rng.uniform(-5, 60, m)}))
    df = pd.concat(rows, ignore_index=True)
    df["objid"] = np.arange(len(df)) + 1237640000000000000
    df["redshift"] = np.where(df.spec_class == "QSO", rng.uniform(0.3, 3, len(df)), 0.0)
    return add_colours(df)


def _offline_gaia(df):
    rng = np.random.default_rng(5)
    bright = df["i"] < 20.5
    star = (df["spec_class"] == "STAR").values
    plx = np.where(star, rng.gamma(2.0, 0.35, len(df)), rng.normal(0, 0.25, len(df)))
    pm = np.where(star, rng.gamma(2.0, 4.0, len(df)), rng.normal(0, 0.3, len(df)))
    ang = rng.uniform(0, 2 * np.pi, len(df))
    e = np.where(df["i"] > 19.5, 0.5, 0.2)
    qso = (df["spec_class"] == "QSO").values
    gal = (df["spec_class"] == "GALAXY").values
    G = 0.6 * df["r"] + 0.4 * df["i"] + rng.normal(0, 0.03, len(df)) + np.where(qso, rng.normal(0, 0.25, len(df)), 0)
    bp = df["g"] + 0.1 + rng.normal(0, 0.05, len(df))
    rp = df["i"] - 0.05 + rng.normal(0, 0.05, len(df))
    g = pd.DataFrame({"objid": df["objid"], "plx": plx + rng.normal(0, e), "e_plx": e,
                      "pmra": pm * np.cos(ang), "e_pmra": e, "pmde": pm * np.sin(ang), "e_pmde": e,
                      "gaia_g": G, "gaia_bp": bp, "gaia_rp": rp,
                      "bprp_excess": 1.2 + np.where(gal, rng.gamma(2, 0.3, len(df)), rng.gamma(2, 0.03, len(df))),
                      "ruwe": np.where(star, rng.lognormal(0.05, 0.3, len(df)), rng.lognormal(0.0, 0.1, len(df)))})
    return g[bright.values].reset_index(drop=True)


def _offline_galaxies(n_per_class, mapping, seed, tag):
    rng = np.random.default_rng(seed)
    rows = []
    for label, kinds in mapping.items():
        kinds = [kinds] if isinstance(kinds, str) else list(kinds)
        for k in range(n_per_class):
            rows.append({"label": label, "_kind": kinds[k % len(kinds)]})
    df = pd.DataFrame(rows)
    df["ra"], df["dec"] = rng.uniform(120, 240, len(df)), rng.uniform(0, 60, len(df))
    df["_seed"] = rng.integers(0, 2 ** 31, len(df))
    base = {"bar": 1237660000000000000, "ring": 1237670000000000000, "new": 1237680000000000000}[tag]
    df["objid"] = base + np.arange(len(df))
    df["z"] = rng.uniform(0.01, 0.1, len(df))
    df["petroR90_r"] = rng.uniform(8, 25, len(df))
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def _offline_cutouts(df, survey, out, label_col, size, id_col):
    from PIL import Image
    import image_features as IF
    s = SURVEYS[survey]
    os.makedirs(out, exist_ok=True)
    rows = df.reset_index(drop=True).copy()
    files, status = [], []
    for _, r in rows.iterrows():
        sub = str(r[label_col]) if label_col and label_col in rows and pd.notna(r[label_col]) else ""
        f = os.path.join(sub, f"{int(r[id_col])}.jpg") if sub else f"{int(r[id_col])}.jpg"
        p = os.path.join(out, f)
        if not os.path.exists(p):
            im, _, _ = IF.synthetic_galaxies(counts={r["_kind"]: 1}, classes=[r["_kind"]], size=size,
                                             seed=int(r["_seed"]), seeing=s["seeing"], noise=s["noise"])
            os.makedirs(os.path.dirname(p), exist_ok=True)
            Image.fromarray(im[0]).convert("RGB").save(p, quality=92)
        files.append(f)
        status.append("ok")
    rows["file"], rows["status"] = files, status
    rows.to_csv(os.path.join(out, "cutouts.csv"), index=False)
    return rows
