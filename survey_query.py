#!/usr/bin/env python3
"""
survey_query.py — one way to get tables and images from astronomical surveys, for CT-DBNN
==========================================================================================

Tables (catalogues) and images (cutouts) from the main survey archives, through astropy, astroquery and
pyvo where they help, and plain HTTP where an archive offers a simple web interface:

  tables  SDSS (SkyServer SQL), Gaia (ESA TAP), SIMBAD (TAP), VizieR (any catalogue, by cone or TAP),
          IRSA (AllWISE, 2MASS, ... TAP), NOIRLab Astro Data Lab (Legacy Surveys, ... TAP), NED,
          MAST catalogues (Pan-STARRS, TIC, GALEX, ...), and any other TAP service by its URL.
          Queries by cone (an object name or RA/Dec and a radius) or by the archive's own query language
          (ADQL for TAP services, SQL for SkyServer); each service fills in a template to start from.
          Cross-match of a table with any VizieR catalogue (CDS X-Match).
  images  cutouts around every row of a table: SDSS colour JPEG, Legacy Surveys (JPEG or FITS),
          Pan-STARRS colour, any HiPS survey through hips2fits (DSS2, 2MASS, AllWISE, ...), SkyView.
          With a label column the cutouts go into one sub-folder per class: the layout that
          adaptive_ctdbnn.py's Image Folder and the candidate selection read. A catalogue of the cutouts
          (cutouts.csv: file, ra, dec, label, the table's other columns) is written beside them.

Everything returns pandas DataFrames, so a result can be saved (CSV, VOTable, FITS), loaded as data in
adaptive_ctdbnn.py, sent to TOPCAT (ctdbnn_topcat.py) or used for candidate selection.

Command line:
  python survey_query.py services
  python survey_query.py table   --service gaia  --name "M 31" --radius 5 --limit 2000 --out gaia.csv
  python survey_query.py table   --service sdss  --query "SELECT TOP 100 ra, dec, class FROM SpecObj" --out s.csv
  python survey_query.py xmatch  --table s.csv --catalogue vizier:I/355/gaiadr3 --radius 2 --out sx.csv
  python survey_query.py cutouts --table s.csv --service legacy --label-col class --size 64 --out-dir cut/

The archives must be reachable from the machine (they are public; a firewall or proxy can block them).
"""

import os
import sys
import io
import re
import time
import threading
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

__version__ = "2027.01.01.7"

# SDSS release on SkyServer (cumulative; DR20, July 2026). Set DBNN_SDSS_RELEASE=dr18 (etc.) to use another.
import os as _os
SDSS_RELEASE = _os.environ.get("DBNN_SDSS_RELEASE", "dr20").lower()

USER_AGENT = f"CT-DBNN survey_query/{__version__} (+https://github.com/sajeethphilip)"


def _log(msg, log):
    if log is not None:
        log(msg)


def need(*modules, log=print):
    """Import the given modules, installing the missing ones on the fly (dbnn_env), as the rest of CT-DBNN.
    If they still cannot be imported, the error says why and gives the pip command for this Python."""
    import importlib, importlib.util, site
    top = lambda m: m.split(".")[0]
    missing = sorted({top(m) for m in modules if importlib.util.find_spec(top(m)) is None})
    if missing:
        ok, why = True, ""
        try:
            import dbnn_env
            _log(f"🔧 Installing {', '.join(missing)} into {sys.executable} ...", log)
            res = dbnn_env.install_here(missing, images=False, log=lambda m: _log(m, log))
            ok = bool(res[0]) if isinstance(res, tuple) else bool(res)
            if not ok:
                why = "pip could not install here (see the lines above)"
        except Exception as e:
            ok, why = False, str(e)
        # pip falls back to a --user install when it cannot write to this Python: that folder may not have existed
        # when Python started, so it is not on sys.path yet
        try:
            us = site.getusersitepackages()
            if os.path.isdir(us) and us not in sys.path:
                site.addsitedir(us)
        except Exception:
            pass
        importlib.invalidate_caches()
        still = [m for m in missing if importlib.util.find_spec(m) is None]
        if still:
            pipname = {"astroquery": "astroquery", "pyvo": "pyvo", "astropy": "astropy"}
            cmd = f'"{sys.executable}" -m pip install ' + " ".join(pipname.get(m, m) for m in still)
            raise ImportError(f"{', '.join(still)} is not installed in the Python running CT-DBNN ({sys.executable})"
                              + (f": {why}" if why else "") + f". In a terminal run:  {cmd}  and restart the window "
                              "(or run python dbnn_env.py, which sets up ~/.dbnn-venv when this Python is protected).")
        _log(f"   installed {', '.join(missing)}", log)
    return [importlib.import_module(m) for m in modules]


def _session():
    import requests
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def _get(url, params=None, timeout=120, retries=2, stream=False, session=None):
    """HTTP GET with a few retries on network errors and 5xx answers. Raises on failure."""
    import requests
    s = session or _session()
    last = None
    for attempt in range(retries + 1):
        try:
            r = s.get(url, params=params, timeout=timeout, stream=stream)
            if r.status_code >= 400:
                msg = r.text[:600]
                try:                                     # SkyServer and others answer errors in JSON
                    j = r.json()
                    msg = j.get("ErrorMessage") or j.get("message") or msg
                except Exception:
                    pass
                last = RuntimeError(f"HTTP {r.status_code}: " + " ".join(str(msg).split())[:500])
                if r.status_code >= 500 and attempt < retries:
                    time.sleep(2 * (attempt + 1))
                    continue
                break
            return r
        except requests.RequestException as e:
            last = e
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{urllib.parse.urlsplit(url).netloc}: {last}")


# ---------------------------------------------------------------------------------------------------------
# positions
# ---------------------------------------------------------------------------------------------------------

def resolve(name, log=print):
    """Object name -> (ra, dec) in degrees (CDS Sesame, through astropy)."""
    coordinates, = need("astropy.coordinates", log=log)
    c = coordinates.SkyCoord.from_name(name)
    _log(f"📍 {name}: RA {c.ra.deg:.6f}, Dec {c.dec.deg:.6f}", log)
    return float(c.ra.deg), float(c.dec.deg)


def parse_position(text, log=print):
    """'M 31', '10.68 41.27', '00:42:44.3 +41:16:09' or '10.68,41.27' -> (ra, dec) in degrees."""
    t = str(text).strip()
    parts = t.replace(",", " ").split()
    try:
        if len(parts) == 2:
            return float(parts[0]), float(parts[1])
    except ValueError:
        pass
    if len(parts) in (2, 6) and any(ch in t for ch in ":hms"):
        coordinates, units = need("astropy.coordinates", "astropy.units", log=log)
        c = coordinates.SkyCoord(t, unit=(units.hourangle, units.deg))
        return float(c.ra.deg), float(c.dec.deg)
    return resolve(t, log)


# ---------------------------------------------------------------------------------------------------------
# table services
# ---------------------------------------------------------------------------------------------------------

class TableService:
    """A catalogue service: how to run a query in its own language, and a cone-search template."""

    def __init__(self, key, label, kind, url=None, language="ADQL", cone=None, note="", catalog_hint=None,
                 mirrors=()):
        self.key, self.label, self.kind, self.url = key, label, kind, url
        self.mirrors = list(mirrors)             # tried in turn when the main address fails
        self.language, self.cone_template, self.note, self.catalog_hint = language, cone, note, catalog_hint

    def cone(self, ra, dec, radius_arcmin, limit=1000, catalog=None):
        """The query text for a cone search (to show in the editor and to run)."""
        if self.cone_template is None:
            return ""
        return self.cone_template.format(ra=ra, dec=dec, r_deg=radius_arcmin / 60.0, r_arcmin=radius_arcmin,
                                         limit=int(limit), catalog=catalog or self.catalog_hint or "")


def _tap_cone(table, racol="ra", deccol="dec"):
    """A TAP cone search on a table (template: {ra}, {dec}, {r_deg}, {limit} are filled in later)."""
    return ("SELECT TOP {limit} *, DISTANCE(POINT('ICRS', %s, %s), POINT('ICRS', {ra}, {dec})) AS dist_deg\n"
            "FROM %s\nWHERE 1 = CONTAINS(POINT('ICRS', %s, %s), CIRCLE('ICRS', {ra}, {dec}, {r_deg}))\n"
            "ORDER BY dist_deg") % (racol, deccol, table, racol, deccol)


SERVICES = {s.key: s for s in [
    TableService("sdss", f"SDSS {SDSS_RELEASE.upper()} (SkyServer SQL)", "skyserver",
                 f"https://skyserver.sdss.org/{SDSS_RELEASE}/SkyServerWS/SearchTools/SqlSearch", "SQL",
                 "SELECT TOP {limit} p.objID, p.ra, p.dec, p.type, p.u, p.g, p.r, p.i, p.z,\n"
                 "       p.petroR50_r, p.petroR90_r, s.class, s.subClass, s.z AS redshift, n.distance AS dist_arcmin\n"
                 "FROM dbo.fGetNearbyObjEq({ra}, {dec}, {r_arcmin}) AS n\n"
                 "JOIN PhotoObj AS p ON p.objID = n.objID\n"
                 "LEFT JOIN SpecObj AS s ON s.bestObjID = p.objID\nORDER BY n.distance",
                 "SDSS photometry and spectroscopy (SQL Server dialect: TOP, functions dbo.fGet...)."),
    TableService("gaia", "Gaia DR3 (ESA TAP)", "tap", "https://gea.esac.esa.int/tap-server/tap", "ADQL",
                 "SELECT TOP {limit} source_id, ra, dec, parallax, parallax_error, pmra, pmdec, ruwe,\n"
                 "       phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp, radial_velocity,\n"
                 "       classprob_dsc_combmod_quasar, classprob_dsc_combmod_galaxy, classprob_dsc_combmod_star,\n"
                 "       DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra}, {dec})) AS dist_deg\n"
                 "FROM gaiadr3.gaia_source\n"
                 "WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {r_deg}))\nORDER BY dist_deg",
                 "Astrometry, photometry, astrophysical parameters (gaiadr3.gaia_source and more)."),
    TableService("simbad", "SIMBAD (CDS TAP)", "tap", "https://simbad.cds.unistra.fr/simbad/sim-tap", "ADQL",
                 "SELECT TOP {limit} main_id, ra, dec, otype, sp_type, rvz_redshift, galdim_majaxis,\n"
                 "       DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra}, {dec})) AS dist_deg\n"
                 "FROM basic\nWHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {r_deg}))\n"
                 "ORDER BY dist_deg", "Identifications and object types (otype) of known objects.",
                 mirrors=["https://simbad.idia.ac.za/simbad/sim-tap", "https://simbad.cfa.harvard.edu/simbad/sim-tap"]),
    TableService("vizier", "VizieR (any catalogue)", "vizier", "https://tapvizier.cds.unistra.fr/TAPVizieR/tap",
                 "ADQL", None, "Give the catalogue (e.g. I/355/gaiadr3, II/246/out, J/ApJS/...) for a cone; "
                 "the query box takes ADQL on TAPVizieR (table names in double quotes).",
                 catalog_hint="II/246/out"),
    TableService("irsa", "IRSA (AllWISE, 2MASS, ... TAP)", "tap", "https://irsa.ipac.caltech.edu/TAP", "ADQL",
                 _tap_cone("allwise_p3as_psd"), "Infrared catalogues; tables: allwise_p3as_psd, fp_psc (2MASS), ..."),
    TableService("datalab", "NOIRLab Astro Data Lab (Legacy Surveys, ... TAP)", "tap",
                 "https://datalab.noirlab.edu/tap", "ADQL", _tap_cone("ls_dr10.tractor"),
                 "Legacy Surveys DR10 Tractor catalogue, DES, SMASH, ..."),
    TableService("ned", "NED (cone)", "ned", None, "", "", "Extragalactic objects and redshifts (cone only)."),
    TableService("mast", "MAST catalogues (Pan-STARRS, TIC, GALEX, ...; cone)", "mast", None, "", "",
                 "Give the catalogue name: Panstarrs, TIC, Ctl, Gaia, Galex, Hsc, ...", catalog_hint="Panstarrs"),
    TableService("tap", "Any TAP service (URL)", "tap", None, "ADQL",
                 _tap_cone("your_schema.your_table"), "Give the service URL and write the ADQL."),
]}


def _split_union(sql):
    """The parts of a query joined by UNION ALL at the top level (outside brackets and quotes)."""
    parts, depth, quote, start, i, up = [], 0, False, 0, 0, sql.upper()
    while i < len(sql):
        c = sql[i]
        if c == "'":
            quote = not quote
        elif not quote and c == "(":
            depth += 1
        elif not quote and c == ")":
            depth -= 1
        elif not quote and depth == 0 and up.startswith("UNION", i) and (i == 0 or not up[i - 1].isalnum()):
            m = re.match(r"UNION\s+ALL\b", up[i:])
            if m:
                parts.append(sql[start:i])
                i += m.end()
                start = i
                continue
        i += 1
    parts.append(sql[start:])
    return [p.strip() for p in parts if p.strip()]


def _skyserver_sql(url, sql, limit, log):
    """SkyServer's SqlSearch (CSV). Its answer starts with a '#Table1' line. SkyServer's web service refuses
    UNION ALL, so a query built of parts joined by UNION ALL is sent part by part and the answers joined."""
    parts = _split_union(sql)
    if len(parts) > 1:
        _log(f"   SkyServer does not accept UNION ALL: running the {len(parts)} parts one by one", log)
        out = []
        for k, q in enumerate(parts, 1):
            d = _skyserver_sql(url, q, limit, log)
            _log(f"   part {k}: {len(d):,} rows", log)
            out.append(d)
        return pd.concat(out, ignore_index=True)
    r = _get(url, params={"cmd": sql, "format": "csv"}, timeout=300)
    text = r.text
    if text.lstrip().lower().startswith(("<!doctype", "<html")) or "error" in text[:200].lower():
        raise RuntimeError("SkyServer: " + " ".join(text.split())[:400])
    lines = text.splitlines()
    if lines and lines[0].startswith("#Table"):
        lines = lines[1:]
    df = pd.read_csv(io.StringIO("\n".join(lines)))
    num = df.select_dtypes("number").columns
    flagged = int(df[num].isin([-9999, -999]).sum().sum())
    if flagged:                                 # SDSS marks missing values with -9999 (or -999)
        df[num] = df[num].mask(df[num].isin([-9999, -999]))
        _log(f"   {flagged:,} values of -9999 / -999 (SDSS: missing) set to NaN", log)
    return df


# ----------------------------------------------------------------------------------- SDSS: the whole sky in blocks
BLOCK_MAX_ROWS = 100000     # a block that returns this many rows is split (it may have been cut short)


def has_ra_blocks(sql):
    return "{ra_lo}" in sql and "{ra_hi}" in sql


def _fill_ra(sql, lo, hi):
    return sql.replace("{ra_lo}", f"{lo:.6f}").replace("{ra_hi}", f"{hi:.6f}")


def skyserver_count(url, sql, log=print):
    """How many rows the query gives over the whole sky: SELECT COUNT(*) around it (RA 0-360)."""
    body = re.sub(r"(?is)\border\s+by\b.*$", "", _fill_ra(sql, 0.0, 360.0)).strip()
    body = re.sub(r"(?is)^\s*select\s+top\s+\d+\s+", "SELECT ", body)
    d = _skyserver_sql(url, f"SELECT COUNT(*) AS n FROM ({body}) AS t", None, lambda *a, **k: None)
    return int(d.iloc[0, 0])


def skyserver_blocks(url, sql, block_deg=5.0, min_deg=0.05, stop=None, log=print):
    """Every row of an SDSS query over the whole sky, fetched in RA blocks [ra_lo, ra_hi) that each stay within
    SkyServer's row and time limits. The query holds {ra_lo} and {ra_hi}, e.g.
        ... WHERE ... AND p.ra >= {ra_lo} AND p.ra < {ra_hi}
    Blocks are half-open, so no object is fetched twice or missed. A block that fails (time limit) or returns
    BLOCK_MAX_ROWS rows is split in two and fetched again. First the rows are counted over the whole sky; at the
    end the rows received are compared with that count (df.attrs['expected_rows'], ['complete'])."""
    if "union" in sql.lower() and _split_union(sql) and len(_split_union(sql)) > 1:
        parts = [skyserver_blocks(url, q, block_deg, min_deg, stop, log) for q in _split_union(sql)]
        df = pd.concat(parts, ignore_index=True)
        exp = [p.attrs.get("expected_rows") for p in parts]
        df.attrs["expected_rows"] = sum(exp) if all(e is not None for e in exp) else None
        df.attrs["complete"] = all(p.attrs.get("complete") for p in parts)
        return df
    try:
        expected = skyserver_count(url, sql, log)
        _log(f"🧮 The query gives {expected:,} rows over the whole sky; fetching them in RA blocks of {block_deg:g}°", log)
    except Exception as e:
        expected = None
        _log(f"🧮 Could not count the rows first ({str(e)[:120]}); fetching in RA blocks of {block_deg:g}° anyway", log)
    edges = list(np.arange(0.0, 360.0, block_deg)) + [360.0]
    queue = list(zip(edges[:-1], edges[1:]))
    parts, got, t0 = [], 0, time.time()
    quiet = lambda *a, **k: None
    while queue:
        if stop is not None and stop.is_set():
            raise RuntimeError(f"stopped after {got:,} rows")
        lo, hi = queue.pop(0)
        try:
            d = _skyserver_sql(url, _fill_ra(sql, lo, hi), None, quiet)
        except Exception as e:
            if hi - lo > min_deg:
                mid = (lo + hi) / 2
                _log(f"   RA {lo:g}-{hi:g}°: failed ({str(e)[:80]}); splitting", log)
                queue[:0] = [(lo, mid), (mid, hi)]
                continue
            raise
        if len(d) >= BLOCK_MAX_ROWS and hi - lo > min_deg:
            mid = (lo + hi) / 2
            _log(f"   RA {lo:g}-{hi:g}°: {len(d):,} rows, at the block limit; splitting", log)
            queue[:0] = [(lo, mid), (mid, hi)]
            continue
        parts.append(d)
        got += len(d)
        _log(f"   RA {lo:6.2f}-{hi:6.2f}°: {len(d):7,} rows   total {got:,}"
             + (f" of {expected:,} ({100 * got / max(expected, 1):.1f}%)" if expected else "")
             + f"   {time.time() - t0:.0f} s", log)
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    num = df.select_dtypes("number").columns
    if len(num):
        df[num] = df[num].mask(df[num].isin([-9999, -999]))
    complete = expected is None or got == expected
    df.attrs["expected_rows"], df.attrs["complete"] = expected, complete
    if expected is None:
        _log(f"✅ {got:,} rows (the total could not be counted beforehand)", log)
    elif complete:
        _log(f"✅ Complete: {got:,} of {expected:,} rows", log)
    else:
        _log(f"⚠️ INCOMPLETE: {got:,} rows received, {expected:,} expected ({got - expected:+,})", log)
    return df


def _tap(url, adql, limit, log, upload=None):
    pyvo, = need("pyvo", log=log)
    svc = pyvo.dal.TAPService(url)
    kw = {"maxrec": int(limit)} if limit else {}
    if upload is not None:
        kw["uploads"] = upload
    try:
        res = svc.run_sync(adql, **kw)
    except Exception as e:
        if "time" in str(e).lower() or "limit" in str(e).lower():       # long queries: the async route
            _log("   synchronous query timed out; running it as an asynchronous job", log)
            return _tap_async(svc, adql, kw, log)
        raise
    t = res.to_table()
    return _to_frame(t)


def _tap_async(svc, adql, kw, log, timeout=3600):
    """An asynchronous TAP job; on failure the service's own error message is raised."""
    job = svc.submit_job(adql, **kw)
    job.run()
    try:
        job.wait(phases=["COMPLETED", "ERROR", "ABORTED"], timeout=timeout)
    except Exception:
        pass
    phase = job.phase
    if phase != "COMPLETED":
        msg = ""
        try:
            msg = job.errorsummary.message if job.errorsummary else ""
        except Exception:
            pass
        try:
            job.delete()
        except Exception:
            pass
        raise RuntimeError(f"TAP job {phase}" + (f": {msg}" if msg else "") + f" ({svc.baseurl})")
    t = job.fetch_result().to_table()
    try:
        job.delete()
    except Exception:
        pass
    return _to_frame(t)


def _to_frame(t):
    """astropy Table -> DataFrame (masked values as NaN, bytes as text, multidimensional columns dropped)."""
    keep = [c for c in t.colnames if len(t[c].shape) <= 1]
    t = t[keep]
    df = t.to_pandas()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: v.decode() if isinstance(v, bytes) else v)
    return df


def query_table(service="gaia", *, position=None, ra=None, dec=None, radius_arcmin=2.0, query=None,
                limit=1000, catalog=None, tap_url=None, stop=None, block_deg=5.0, log=print):
    """Run a query and return a DataFrame. Either a cone (position: a name or 'ra dec'; or ra/dec in degrees,
    radius in arcmin) or a query in the service's own language (query=...; templates: SERVICES[s].cone(...)).
    An SDSS query holding {ra_lo} and {ra_hi} (e.g. 'AND p.ra >= {ra_lo} AND p.ra < {ra_hi}') is run over the
    whole sky in RA blocks of block_deg degrees, with a completeness check (see skyserver_blocks)."""
    s = SERVICES[service] if isinstance(service, str) else service
    if query is None or not str(query).strip():
        if ra is None or dec is None:
            if position is None:
                raise ValueError("give a position (name or RA Dec) or a query")
            ra, dec = parse_position(position, log)
    t0 = time.time()
    _log(f"🔭 {s.label}: " + (f"cone RA {ra:.5f} Dec {dec:.5f}, {radius_arcmin:g}′" if not query else
                               "query " + " ".join(str(query).split())[:160]), log)
    if s.kind == "skyserver" and query and has_ra_blocks(query):
        df = skyserver_blocks(s.url, query, block_deg=block_deg, stop=stop, log=log)
    elif s.kind == "skyserver":
        df = _skyserver_sql(s.url, query or s.cone(ra, dec, radius_arcmin, limit), limit, log)
    elif s.kind == "tap":
        urls = [tap_url] if tap_url else [s.url] + s.mirrors
        if not urls[0]:
            raise ValueError("give the TAP service URL")
        for k, url in enumerate(urls):
            try:
                df = _tap(url, query or s.cone(ra, dec, radius_arcmin, limit), limit, log)
                break
            except Exception as e:
                if k == len(urls) - 1 or "ADQL" in str(e) or "syntax" in str(e).lower():
                    raise
                _log(f"   {urllib.parse.urlsplit(url).netloc} failed ({str(e)[:120]}); trying the mirror "
                     f"{urllib.parse.urlsplit(urls[k + 1]).netloc}", log)
    elif s.kind == "vizier":
        if query:
            df = _tap(s.url, query, limit, log)
        else:
            vz, coord, units = need("astroquery.vizier", "astropy.coordinates", "astropy.units", log=log)
            res = None
            for k, server in enumerate(["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu", "vizier.iucaa.in"]):
                try:
                    V = vz.Vizier(columns=["**", "+_r"], row_limit=int(limit) if limit else -1, vizier_server=server)
                    res = V.query_region(coord.SkyCoord(ra, dec, unit="deg"), radius=radius_arcmin * units.arcmin,
                                         catalog=catalog or s.catalog_hint)
                    break
                except Exception as e:
                    if k == 2:
                        raise
                    _log(f"   {server} failed ({str(e)[:100]}); trying a mirror", log)
            if len(res) == 0:
                df = pd.DataFrame()
            else:
                if len(res) > 1:
                    _log(f"   {len(res)} tables in that catalogue; using the first ({res.keys()[0]})", log)
                df = _to_frame(res[0])
    elif s.kind == "ned":
        ned, coord, units = need("astroquery.ipac.ned", "astropy.coordinates", "astropy.units", log=log)
        df = _to_frame(ned.Ned.query_region(coord.SkyCoord(ra, dec, unit="deg"), radius=radius_arcmin * units.arcmin))
        if limit:
            df = df.head(int(limit))
    elif s.kind == "mast":
        mast, coord, units = need("astroquery.mast", "astropy.coordinates", "astropy.units", log=log)
        df = _to_frame(mast.Catalogs.query_region(coord.SkyCoord(ra, dec, unit="deg"),
                                                  radius=radius_arcmin * units.arcmin,
                                                  catalog=catalog or s.catalog_hint))
        if limit:
            df = df.head(int(limit))
    else:
        raise ValueError(f"unknown service kind {s.kind}")
    _log(f"   {len(df):,} rows, {len(df.columns)} columns in {time.time() - t0:.1f} s", log)
    return df


GAIA_CATALOGUES = ("vizier:i/355/gaiadr3", "gaia", "gaiadr3", "gaia:dr3", "esa:gaiadr3")


def crossmatch(df, catalogue="vizier:I/355/gaiadr3", radius_arcsec=2.0, ra_col=None, dec_col=None, log=print):
    """Cross-match a table (RA/Dec columns) with a VizieR catalogue or SIMBAD through CDS X-Match; the
    result has the table's columns, the matched catalogue's columns and angDist (arcsec), nearest only.
    Gaia DR3 (vizier:I/355/gaiadr3, or 'gaia') falls back to ESA's Gaia archive when CDS cannot be reached,
    with the same column names; catalogue='esa:gaiadr3' goes to ESA directly."""
    ra_col = ra_col or find_column(df, ("ra", "raj2000", "ra_icrs", "_raj2000", "radeg"))
    dec_col = dec_col or find_column(df, ("dec", "dej2000", "de_icrs", "_dej2000", "dedeg"))
    if ra_col is None or dec_col is None:
        raise ValueError("no RA/Dec columns found: give ra_col and dec_col")
    gaia = str(catalogue).strip().lower() in GAIA_CATALOGUES
    if str(catalogue).strip().lower() in ("esa:gaiadr3", "gaia", "gaiadr3", "gaia:dr3"):
        return gaia_crossmatch(df, radius_arcsec, ra_col, dec_col, log=log)
    xm, units, table = need("astroquery.xmatch", "astropy.units", "astropy.table", log=log)
    t = table.Table.from_pandas(df.reset_index(drop=True).assign(_row=np.arange(len(df))))
    _log(f"🔗 X-Match {len(df):,} rows with {catalogue} within {radius_arcsec}″", log)
    try:
        xm.XMatch.TIMEOUT = 600
        res = _to_frame(xm.XMatch.query(cat1=t, cat2=catalogue, max_distance=radius_arcsec * units.arcsec,
                                        colRA1=ra_col, colDec1=dec_col))
    except Exception as e:
        network = any(k in (type(e).__name__ + str(e)).lower() for k in
                      ("timeout", "timed out", "connection", "max retries", "502", "503", "504", "unreachable"))
        if gaia and network:
            _log(f"   CDS X-Match cannot be reached ({type(e).__name__}); using ESA's Gaia archive instead", log)
            return gaia_crossmatch(df, radius_arcsec, ra_col, dec_col, log=log)
        if network:
            raise RuntimeError(f"CDS X-Match (cdsxmatch.cds.unistra.fr) cannot be reached: {type(e).__name__}. "
                               "CDS may be down, or a firewall blocks it; try again later. For Gaia DR3 use the "
                               "catalogue 'gaia', which goes to ESA's Gaia archive.") from None
        raise
    res = res.sort_values("angDist").drop_duplicates("_row").sort_values("_row")
    _log(f"   {len(res):,} of {len(df):,} rows matched", log)
    return res.drop(columns="_row").reset_index(drop=True)


GAIA_CACHE = "gaia_xmatch_cache"     # finished batches, so that a rerun resumes instead of starting over


def _esa_job(url, adql, upload, log, tries=5):
    """One batch at ESA's Gaia archive, always as an asynchronous job: anonymous synchronous queries stop after
    30 s and then return at most 2,000 rows; asynchronous jobs run up to 90 min and return up to 3,000,000 rows.
    A busy archive (HTTP 503, time-outs) is retried after 30 s, 1, 2 and 4 minutes."""
    pyvo, = need("pyvo", log=log)
    svc = pyvo.dal.TAPService(url)
    wait = 30
    for k in range(tries):
        try:
            return _tap_async(svc, adql, {"uploads": upload}, log, timeout=5400)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            busy = any(t in msg.lower() for t in ("503", "502", "504", "timeout", "timed out", "connection",
                                                   "unavailable", "max retries", "aborted"))
            if not busy or k == tries - 1:
                raise
            _log(f"   ESA busy ({msg[:90]}); trying this batch again in {wait} s", log)
            time.sleep(wait)
            wait *= 2


def _esa_batches(url, adql, up, key_cols, chunk, what, log):
    """Send the uploaded table in batches, each kept on disk in GAIA_CACHE once done (keyed by its content), so
    that after a failure a rerun skips the finished batches."""
    import hashlib
    table, = need("astropy.table", log=log)
    os.makedirs(GAIA_CACHE, exist_ok=True)
    parts, t0, n = [], time.time(), len(up)
    nb = (n + chunk - 1) // chunk
    for b, a in enumerate(range(0, n, chunk), 1):
        sub = up.iloc[a:a + chunk]
        key = hashlib.sha1((adql + sub[key_cols].to_csv(index=False)).encode()).hexdigest()[:16]
        path = os.path.join(GAIA_CACHE, f"{key}.csv")
        if os.path.exists(path):
            d = pd.read_csv(path)
            _log(f"   batch {b}/{nb}: {len(d):,} matches (from the cache)", log)
        else:
            sub_up = sub.copy()
            sub_up["rowid"] = np.arange(len(sub_up))          # ids within the batch, mapped back below
            d = _esa_job(url, adql, {"t": table.Table.from_pandas(sub_up)}, log)
            d.columns = [c.lower() for c in d.columns]
            d["rowid"] = sub["rowid"].values[d["rowid"].astype(int).values]
            if len(d) == 2000:
                _log(f"   ⚠️ batch {b}: exactly 2,000 rows - ESA's cut for slow queries; this batch may be "
                     "incomplete (delete its file in gaia_xmatch_cache and run again)", log)
            d.to_csv(path, index=False)
            _log(f"   batch {b}/{nb}: {len(d):,} matches   {min(a + chunk, n):,} / {n:,} {what}   "
                 f"{time.time() - t0:.0f} s", log)
        parts.append(d)
    m = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["rowid", "angdist"])
    m.columns = [c.lower() for c in m.columns]
    return m


def _gaia_assemble(src, m, log):
    m.columns = [c.lower() for c in m.columns]
    m = m.sort_values("angdist").drop_duplicates("rowid")
    m = m.rename(columns={f"g_{a}": b for a, b in _GAIA_COLS}).rename(columns={"angdist": "angDist"})
    m = m.sort_values("rowid")
    out = src.iloc[m["rowid"].astype(int).values].reset_index(drop=True)
    gcols = [b for _, b in _GAIA_COLS if b in m.columns] + ["angDist"]
    clash = {c: f"{c}_gaia" for c in gcols if c in out.columns}
    res = pd.concat([out, m[gcols].rename(columns=clash).reset_index(drop=True)], axis=1)
    _log(f"   {len(res):,} of {len(src):,} rows matched", log)
    return res


def _gaia_by_sdss_objid(src, ids, radius_arcsec, chunk, log):
    table, = need("astropy.table", log=log)
    up = pd.DataFrame({"rowid": np.arange(len(src)), "objid": ids}).dropna()
    up["objid"] = up["objid"].astype("int64")
    cols = ", ".join(f"g.{a} AS g_{a}" for a, _ in _GAIA_COLS)
    adql = (f"SELECT u.rowid, {cols}, x.angular_distance AS angdist\n"
            f"FROM tap_upload.t AS u\n"
            f"JOIN gaiadr3.sdssdr13_best_neighbour AS x ON x.original_ext_source_id = u.objid\n"
            f"JOIN gaiadr3.gaia_source AS g ON g.source_id = x.source_id\n"
            f"WHERE x.angular_distance <= {float(radius_arcsec)}")
    url = SERVICES["gaia"].url
    _log(f"🔗 Gaia DR3 (ESA archive), by SDSS objID through gaiadr3.sdssdr13_best_neighbour: {len(up):,} objects, "
         f"pairs within {radius_arcsec}″, batches of {chunk:,} as asynchronous jobs", log)
    m = _esa_batches(url, adql, up, ["objid"], chunk, "objects", log)
    return _gaia_assemble(src, m, log)


# ESA gaia_source column -> the VizieR (I/355/gaiadr3) name, so results look the same by either route
_GAIA_COLS = [("source_id", "Source"), ("ra", "RA_ICRS"), ("dec", "DE_ICRS"), ("parallax", "Plx"),
              ("parallax_error", "e_Plx"), ("pmra", "pmRA"), ("pmra_error", "e_pmRA"), ("pmdec", "pmDE"),
              ("pmdec_error", "e_pmDE"), ("ruwe", "RUWE"), ("phot_g_mean_mag", "Gmag"),
              ("phot_bp_mean_mag", "BPmag"), ("phot_rp_mean_mag", "RPmag"), ("bp_rp", "BP-RP"),
              ("phot_bp_rp_excess_factor", "E(BR/RP)"), ("astrometric_excess_noise", "epsi"),
              ("classprob_dsc_combmod_quasar", "PQSO"), ("classprob_dsc_combmod_galaxy", "PGal"),
              ("classprob_dsc_combmod_star", "PSS")]


def gaia_crossmatch(df, radius_arcsec=1.0, ra_col=None, dec_col=None, chunk=None, log=print):
    """Gaia DR3 source for each row, from ESA's Gaia archive. Matched rows only, with the table's columns,
    Gaia's columns under their VizieR names (Plx, e_Plx, pmRA, pmDE, Gmag, BPmag, RPmag, E(BR/RP), RUWE, ...)
    and angDist in arcsec.
    With an SDSS objID column (objid, objID, bestObjID): ESA's own Gaia-SDSS DR13 cross-match
    (gaiadr3.sdssdr13_best_neighbour), looked up by objID - fast, and done with Gaia's full astrometry; pairs
    farther apart than the radius are dropped. Otherwise: nearest Gaia source by position (slower: small
    chunks)."""
    table, = need("astropy.table", log=log)
    ra_col = ra_col or find_column(df, ("ra", "raj2000", "ra_icrs", "_raj2000", "radeg"))
    dec_col = dec_col or find_column(df, ("dec", "dej2000", "de_icrs", "_dej2000", "dedeg"))
    src = df.reset_index(drop=True)
    oid = find_column(src, ("objid", "objID", "bestobjid", "sdss_objid", "objid_sdss"))
    ids = pd.to_numeric(src[oid], errors="coerce") if oid else None
    if oid is not None and ids.notna().mean() > 0.9 and (ids.dropna() > 1e17).all():
        return _gaia_by_sdss_objid(src, ids, radius_arcsec, chunk or 50000, log)
    pos = pd.DataFrame({"rowid": np.arange(len(src)), "ra": pd.to_numeric(src[ra_col], errors="coerce"),
                        "dec": pd.to_numeric(src[dec_col], errors="coerce")}).dropna()
    chunk = chunk or 1000
    r_deg = radius_arcsec / 3600.0
    cols = ", ".join(f"g.{a} AS g_{a}" for a, _ in _GAIA_COLS)
    adql = (f"SELECT u.rowid, {cols},\n"
            f"  3600 * DISTANCE(POINT('ICRS', u.ra, u.dec), POINT('ICRS', g.ra, g.dec)) AS angdist\n"
            f"FROM tap_upload.t AS u JOIN gaiadr3.gaia_source AS g\n"
            f"  ON 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', u.ra, u.dec, {r_deg:.8f}))")
    url = SERVICES["gaia"].url
    _log(f"🔗 Gaia DR3 (ESA archive), by position: {len(pos):,} positions within {radius_arcsec}″, "
         f"batches of {chunk:,} as asynchronous jobs", log)
    m = _esa_batches(url, adql, pos, ["ra", "dec"], chunk, "positions", log)
    return _gaia_assemble(src, m, log)


def find_column(df, names):
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def save_table(df, path, log=print):
    """CSV/TSV, VOTable (.vot/.xml), FITS (.fits), parquet, by the extension."""
    ext = os.path.splitext(path)[1].lower()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if ext in (".csv", ""):
        df.to_csv(path, index=False)
    elif ext in (".tsv", ".txt"):
        df.to_csv(path, index=False, sep="\t")
    elif ext == ".parquet":
        df.to_parquet(path, index=False)
    else:
        table, = need("astropy.table", log=log)
        t = table.Table.from_pandas(df)
        t.write(path, format={".vot": "votable", ".xml": "votable", ".fits": "fits", ".fit": "fits"}.get(ext, "ascii.ecsv"),
                overwrite=True)
    _log(f"💾 {len(df):,} rows -> {path}", log)
    return path


# ---------------------------------------------------------------------------------------------------------
# image services
# ---------------------------------------------------------------------------------------------------------

HIPS_SURVEYS = ["CDS/P/DSS2/color", "CDS/P/SDSS9/color", "CDS/P/PanSTARRS/DR1/color-z-zg-g", "CDS/P/2MASS/color",
                "CDS/P/allWISE/color", "CDS/P/DES-DR2/ColorIRG", "CDS/P/GALEXGR6_7/color", "CDS/P/Fermi/color"]


class ImageService:
    def __init__(self, key, label, formats, default_scale, note=""):
        self.key, self.label, self.formats, self.default_scale, self.note = key, label, formats, default_scale, note


IMAGE_SERVICES = {s.key: s for s in [
    ImageService("sdss", "SDSS colour (JPEG)", ["jpg"], 0.396, "SDSS footprint only; scale in arcsec/pixel"),
    ImageService("legacy", "Legacy Surveys DR10 (JPEG or FITS)", ["jpg", "fits"], 0.262,
                 "layer ls-dr10 (or ls-dr9, sdss, unwise-neo7, ...); FITS: g, r, z planes"),
    ImageService("panstarrs", "Pan-STARRS DR2 colour (JPEG)", ["jpg"], 0.25, "dec > -30°; gri colour"),
    ImageService("hips", "Any HiPS survey (CDS hips2fits)", ["jpg", "png", "fits"], 1.0,
                 "DSS2, SDSS9, 2MASS, AllWISE, DES, GALEX, ... (the HiPS ID)"),
    ImageService("skyview", "SkyView (NASA; FITS)", ["fits"], 1.0, "survey names as SkyView lists them: DSS, 2MASS-J, WISE 3.4, ..."),
]}


def cutout_url(service, ra, dec, size=64, scale=None, fmt="jpg", layer="ls-dr10", hips="CDS/P/DSS2/color",
               bands="grz"):
    """The URL of one cutout (None for services that need a client: Pan-STARRS's two steps, SkyView)."""
    s = IMAGE_SERVICES[service]
    scale = float(scale or s.default_scale)
    if service == "sdss":
        return (f"https://skyserver.sdss.org/{SDSS_RELEASE}/SkyServerWS/ImgCutout/getjpeg?" +
                urllib.parse.urlencode({"ra": ra, "dec": dec, "scale": scale, "width": size, "height": size}))
    if service == "legacy":
        q = {"ra": ra, "dec": dec, "layer": layer, "pixscale": scale, "size": size}
        if fmt == "fits":
            q["bands"] = bands
        return f"https://www.legacysurvey.org/viewer/cutout.{'fits' if fmt == 'fits' else 'jpg'}?" + urllib.parse.urlencode(q)
    if service == "hips":
        return ("https://alasky.cds.unistra.fr/hips-image-services/hips2fits?" +
                urllib.parse.urlencode({"hips": hips, "ra": ra, "dec": dec, "width": size, "height": size,
                                        "fov": size * scale / 3600.0, "projection": "TAN",
                                        "format": {"jpg": "jpg", "png": "png", "fits": "fits"}[fmt]}))
    return None


def _panstarrs_jpeg(ra, dec, size, scale, session):
    """Pan-STARRS: list the g, r, i stack images, then ask fitscut for a colour JPEG (0.25″/pixel natively)."""
    r = _get("https://ps1images.stsci.edu/cgi-bin/ps1filenames.py", {"ra": ra, "dec": dec, "filters": "gri"},
             timeout=60, session=session)
    tab = pd.read_csv(io.StringIO(r.text), sep=r"\s+")
    if tab.empty:
        raise RuntimeError("outside the Pan-STARRS footprint")
    files = {f: n for f, n in zip(tab["filter"], tab["filename"])}
    native = int(round(size * float(scale) / 0.25))
    q = {"ra": ra, "dec": dec, "size": native, "output_size": size, "format": "jpg",
         "red": files["i"], "green": files["r"], "blue": files["g"]}
    return _get("https://ps1images.stsci.edu/cgi-bin/fitscut.cgi", q, timeout=120, session=session).content


def _skyview_fits(ra, dec, size, scale, survey, log):
    sv, coord, units = need("astroquery.skyview", "astropy.coordinates", "astropy.units", log=None)
    hdus = sv.SkyView.get_images(position=coord.SkyCoord(ra, dec, unit="deg"), survey=[survey], pixels=size,
                                 width=size * float(scale) * units.arcsec, height=size * float(scale) * units.arcsec)
    buf = io.BytesIO()
    hdus[0].writeto(buf)
    return buf.getvalue()


def _safe(name):
    keep = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(name)).strip("._")
    return keep or "unlabelled"


def download_cutouts(df, out_dir, service="legacy", ra_col=None, dec_col=None, label_col=None, id_col=None,
                     size=64, scale=None, fmt="jpg", layer="ls-dr10", hips="CDS/P/DSS2/color",
                     skyview_survey="DSS", workers=4, skip_existing=True, stop=None, scale_col=None, log=print):
    """A cutout around every row of df, saved in out_dir (with label_col: out_dir/<label>/, the class-folder
    layout of adaptive_ctdbnn.py and candidate selection). Writes out_dir/cutouts.csv: the rows with a file
    column (relative to out_dir) and a status column; returns that table. stop: a threading.Event.
    scale_col: a column with each object's own pixel scale (arcsec/pixel), so that every object fills its cutout
    (for example 4 x its Petrosian R90 / size); rows without one use scale."""
    s = IMAGE_SERVICES[service]
    if fmt not in s.formats:
        fmt = s.formats[0]
    ra_col = ra_col or find_column(df, ("ra", "raj2000", "ra_icrs", "_raj2000", "radeg", "ra_deg"))
    dec_col = dec_col or find_column(df, ("dec", "dej2000", "de_icrs", "_dej2000", "dedeg", "dec_deg"))
    if ra_col is None or dec_col is None:
        raise ValueError(f"no RA/Dec columns found in {list(df.columns)[:15]}: give ra_col and dec_col")
    os.makedirs(out_dir, exist_ok=True)
    rows = df.reset_index(drop=True).copy()
    ext = {"jpg": ".jpg", "png": ".png", "fits": ".fits"}[fmt]
    files = []
    for i, r in rows.iterrows():
        ident = _safe(r[id_col]) if id_col and id_col in rows.columns else f"obj{i:06d}"
        sub = _safe(r[label_col]) if label_col and label_col in rows.columns and pd.notna(r[label_col]) else ""
        files.append(os.path.join(sub, ident + ext) if sub else ident + ext)
    rows["file"], rows["status"] = files, ""
    session = _session()
    t0 = time.time()
    _log(f"🖼 {len(rows):,} cutouts from {s.label}, {size}×{size} px at {float(scale or s.default_scale):g}″/px "
         f"({fmt}) -> {out_dir}" + (f", one sub-folder per {label_col}" if label_col else ""), log)

    def one(i):
        if stop is not None and stop.is_set():
            return i, "stopped"
        path = os.path.join(out_dir, rows.at[i, "file"])
        if skip_existing and os.path.exists(path) and os.path.getsize(path) > 0:
            return i, "ok (existing)"
        ra, dec = float(rows.at[i, ra_col]), float(rows.at[i, dec_col])
        if not (np.isfinite(ra) and np.isfinite(dec)):
            return i, "no position"
        sc = scale
        if scale_col and scale_col in rows.columns:
            v = pd.to_numeric(rows.at[i, scale_col], errors="coerce")
            sc = float(v) if np.isfinite(v) and v > 0 else scale
        try:
            if service == "panstarrs":
                data = _panstarrs_jpeg(ra, dec, size, sc or s.default_scale, session)
            elif service == "skyview":
                data = _skyview_fits(ra, dec, size, sc or s.default_scale, skyview_survey, log)
            else:
                data = _get(cutout_url(service, ra, dec, size, sc, fmt, layer, hips), timeout=120,
                            session=session).content
            if len(data) < 200 or data[:15].lower().startswith((b"<!doctype", b"<html")):
                return i, "no image (outside the survey?)"
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
            return i, "ok"
        except Exception as e:
            return i, f"failed: {str(e)[:120]}"

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(one, i) for i in range(len(rows))]
        for f in as_completed(futs):
            i, st = f.result()
            rows.at[i, "status"] = st
            done += 1
            if done % 25 == 0 or done == len(rows):
                ok = rows["status"].str.startswith("ok").sum()
                _log(f"   {done:,}/{len(rows):,} ({ok:,} ok) {time.time() - t0:.0f} s", log)
    ok = rows["status"].str.startswith("ok")
    rows.to_csv(os.path.join(out_dir, "cutouts.csv"), index=False)
    bad = rows.loc[~ok, "status"].value_counts()
    _log(f"✅ {int(ok.sum()):,} of {len(rows):,} cutouts in {out_dir} (catalogue: cutouts.csv)" +
         ("; " + ", ".join(f"{n} {k}" for k, n in bad.items()) if len(bad) else ""), log)
    return rows


# ---------------------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------------------

def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Tables and cutouts from astronomical surveys (CT-DBNN)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("services", help="list the services")
    t = sub.add_parser("table", help="a cone search or a query")
    t.add_argument("--service", default="gaia", choices=list(SERVICES))
    t.add_argument("--name", help="object name or 'ra dec'"); t.add_argument("--radius", type=float, default=2.0, help="arcmin")
    t.add_argument("--query", help="query text (ADQL, or SQL for sdss); @file reads it from a file")
    t.add_argument("--catalog", help="VizieR or MAST catalogue"); t.add_argument("--tap-url")
    t.add_argument("--limit", type=int, default=1000); t.add_argument("--out", default="query.csv")
    x = sub.add_parser("xmatch", help="cross-match a table with a VizieR catalogue (CDS X-Match)")
    x.add_argument("--table", required=True); x.add_argument("--catalogue", default="vizier:I/355/gaiadr3")
    x.add_argument("--radius", type=float, default=2.0, help="arcsec"); x.add_argument("--ra"); x.add_argument("--dec")
    x.add_argument("--out", default="xmatch.csv")
    c = sub.add_parser("cutouts", help="a cutout around every row of a table")
    c.add_argument("--table", required=True); c.add_argument("--service", default="legacy", choices=list(IMAGE_SERVICES))
    c.add_argument("--ra"); c.add_argument("--dec"); c.add_argument("--label-col"); c.add_argument("--id-col")
    c.add_argument("--size", type=int, default=64); c.add_argument("--scale", type=float, help="arcsec/pixel")
    c.add_argument("--format", default="jpg", choices=["jpg", "png", "fits"]); c.add_argument("--layer", default="ls-dr10")
    c.add_argument("--hips", default="CDS/P/DSS2/color"); c.add_argument("--skyview-survey", default="DSS")
    c.add_argument("--workers", type=int, default=4); c.add_argument("--out-dir", default="cutouts")
    a = ap.parse_args(argv)
    if a.cmd == "services":
        print("Tables:")
        for s in SERVICES.values():
            print(f"  {s.key:8s} {s.label}: {s.note}")
        print("Images:")
        for s in IMAGE_SERVICES.values():
            print(f"  {s.key:8s} {s.label}: {s.note}")
        return
    import ctdbnn_topcat as CTOP
    if a.cmd == "table":
        q = a.query
        if q and q.startswith("@"):
            q = open(q[1:]).read()
        df = query_table(a.service, position=a.name, radius_arcmin=a.radius, query=q, limit=a.limit,
                         catalog=a.catalog, tap_url=a.tap_url)
        save_table(df, a.out)
    elif a.cmd == "xmatch":
        save_table(crossmatch(CTOP.read_table(a.table), a.catalogue, a.radius, a.ra, a.dec), a.out)
    elif a.cmd == "cutouts":
        download_cutouts(CTOP.read_table(a.table), a.out_dir, a.service, a.ra, a.dec, a.label_col, a.id_col,
                         a.size, a.scale, a.format, a.layer, a.hips, a.skyview_survey, a.workers)


if __name__ == "__main__":
    main()
