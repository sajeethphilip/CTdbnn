#!/usr/bin/env python3
"""
survey_workbench.py — the Survey Workbench window of adaptive_ctdbnn.py
=========================================================================

One window for the whole path from an archive to vetted candidates:

  1. Query    tables from SDSS, Gaia, SIMBAD, VizieR, IRSA, Astro Data Lab, NED, MAST or any TAP service
              (cone search or the archive's own query language), cross-match with VizieR, open local tables.
  2. Images   cutouts around every row of the current table (SDSS, Legacy Surveys, Pan-STARRS, any HiPS,
              SkyView), into class sub-folders when a label column is given.
  3. Candidates  learn from classified objects (images, catalogue columns, or both), calibrate on a
              set-aside share, select candidates in new data, vet them in the browser, retrain.

Every table can be saved, sent to TOPCAT, or loaded as data in the main window; every cutout folder can be
used as the main window's Image Folder. Long work (queries, downloads, learning) runs in the background:
the window stays usable and ⏹ Stop ends it (downloads at once, CT-DBNN training at the end of the epoch).

Opened from adaptive_ctdbnn.py (🔭 Survey Workbench), or alone:  python survey_workbench.py
"""

import os
import sys
import queue
import threading
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

import numpy as np
import pandas as pd

import survey_query as SQ

__version__ = "2027.01.01.4"

IMAGE_MEMBERS = [("pretrained", "pretrained DINOv2"), ("vicreg", "VICReg (GPU)"),
                 ("descriptors", "morphology descriptors"), ("pixels", "pixels")]




def open_page(path):
    """Open an HTML page or URL in a new tab of the running browser (dbnn_browser.py; without it, Python's
    webbrowser in a new tab)."""
    try:
        from dbnn_browser import open_in_browser
        return open_in_browser(path)
    except ImportError:
        import os as _os
        import webbrowser as _wb
        p = str(path)
        return _wb.open_new_tab(p if p.startswith(("http://", "https://", "file://"))
                                else "file://" + _os.path.abspath(p))

def _read_table(path):
    try:
        import ctdbnn_topcat as CTOP
        return CTOP.read_table(path)
    except ImportError:
        return pd.read_csv(path)


# ------------------------------------------------------------------ mouse wheel (same handler as adaptive_ctdbnn)
_NATIVE_WHEEL = ("Text", "Listbox", "Treeview")             # scroll themselves (Tk class bindings)
_WHEEL_LEAVE = ("Scale", "TScale")                          # the wheel drags the slider
_WHEEL_PASS = ("TCombobox", "Spinbox", "TSpinbox")          # Tk's wheel would change their value: scroll the page


def _scrollable(view):
    lo, hi = view()
    return lo > 0.0 or hi < 1.0


def enable_wheel_scrolling(root):
    """One mouse-wheel handler for the whole application (main window and its Toplevels): the wheel scrolls
    the scrollable area under the pointer - a canvas-based panel or a whole tab - and Shift + wheel scrolls
    sideways. Text boxes, lists and tables keep their own scrolling. Over a drop-down list or spin box the wheel
    scrolls the page and does not change the value, so a setting is never changed by accident. Works with Windows/macOS <MouseWheel> and
    X11 <Button-4>/<Button-5>."""
    if getattr(root, "_dbnn_wheel", False):
        return
    root._dbnn_wheel = True

    def handler(e, horizontal=False):
        try:
            w = root.winfo_containing(e.x_root, e.y_root)
        except Exception:
            w = None
        if w is None:
            return None
        num = getattr(e, "num", None)
        delta = getattr(e, "delta", 0) or 0
        if num == 4:
            step = -1
        elif num == 5:
            step = 1
        elif delta:
            step = -int(delta / 120) if abs(delta) >= 120 else (-1 if delta > 0 else 1)   # Windows / macOS
        else:
            return None
        while w is not None:
            try:
                cls = w.winfo_class()
            except Exception:
                return None
            if cls in _WHEEL_LEAVE:
                return None
            if cls in _WHEEL_PASS:
                w = w.master
                continue
            if cls in _NATIVE_WHEEL:
                try:
                    if _scrollable(w.xview if horizontal else w.yview):
                        return None          # the widget scrolls itself
                except Exception:
                    return None
            if cls == "Canvas":
                view = w.xview if horizontal else w.yview
                try:
                    if _scrollable(view):
                        (w.xview_scroll if horizontal else w.yview_scroll)(step, "units")
                        return "break"
                except Exception:
                    pass
            try:
                w = w.master
            except Exception:
                return None
        return None

    # drop-down lists and spin boxes: the wheel scrolls the page instead of changing the value (Tk's default)
    for cls in _WHEEL_PASS:
        root.bind_class(cls, "<MouseWheel>", lambda e: handler(e) or "break")
        root.bind_class(cls, "<Shift-MouseWheel>", lambda e: handler(e, True) or "break")
        for n in (4, 5):
            root.bind_class(cls, f"<Button-{n}>", lambda e: handler(e) or "break")
            root.bind_class(cls, f"<Shift-Button-{n}>", lambda e: handler(e, True) or "break")
    root.bind_all("<MouseWheel>", lambda e: handler(e), add="+")
    root.bind_all("<Shift-MouseWheel>", lambda e: handler(e, True), add="+")
    for n in (4, 5):
        root.bind_all(f"<Button-{n}>", lambda e: handler(e), add="+")
        root.bind_all(f"<Shift-Button-{n}>", lambda e: handler(e, True), add="+")


class SurveyWorkbench:
    def __init__(self, master=None, app=None):
        self.app = app                                   # the AdaptiveCTDBNNGUI, if opened from it
        self.win = tk.Toplevel(master) if master is not None else tk.Tk()
        enable_wheel_scrolling(self.win._root())      # one handler per application (the main window may have it)
        self.win.title("🔭 Survey Workbench — tables, images and candidates (CT-DBNN)")
        self.win.geometry("1250x900")
        self.queue = queue.Queue()
        self.stop = threading.Event()
        self.busy = None
        self.tables = {}                                 # name -> DataFrame
        self.current = tk.StringVar(value="")
        self.selector = None
        self.cand_paths = {}
        self.last_cutouts = None                         # (folder, catalogue DataFrame)

        top = ttk.Frame(self.win, padding=(6, 4))
        top.pack(fill=tk.X)
        ttk.Label(top, text="Current table:").pack(side=tk.LEFT)
        self.table_box = ttk.Combobox(top, textvariable=self.current, width=38, state="readonly")
        self.table_box.pack(side=tk.LEFT, padx=4)
        self.table_box.bind("<<ComboboxSelected>>", lambda e: self.show_table())
        self.rows_label = ttk.Label(top, text="no table yet", foreground="gray")
        self.rows_label.pack(side=tk.LEFT, padx=6)
        ttk.Button(top, text="📂 Open table file…", command=self.open_table).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="💾 Save…", command=self.save_table).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="➡ Use as data in main window", command=self.to_main).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="🔭 TOPCAT", command=self.to_topcat).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="⏹ Stop", command=self.request_stop).pack(side=tk.RIGHT, padx=2)

        pan = ttk.PanedWindow(self.win, orient=tk.VERTICAL)
        pan.pack(fill=tk.BOTH, expand=True)
        self.nb = ttk.Notebook(pan)
        pan.add(self.nb, weight=3)
        bottom = ttk.Notebook(pan)
        pan.add(bottom, weight=2)
        tf = ttk.Frame(bottom); bottom.add(tf, text="Table")
        self.tree = ttk.Treeview(tf, show="headings")
        ys = ttk.Scrollbar(tf, orient=tk.VERTICAL, command=self.tree.yview)
        xs = ttk.Scrollbar(tf, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.tree.grid(row=0, column=0, sticky="nsew"); ys.grid(row=0, column=1, sticky="ns"); xs.grid(row=1, column=0, sticky="ew")
        tf.rowconfigure(0, weight=1); tf.columnconfigure(0, weight=1)
        lf = ttk.Frame(bottom); bottom.add(lf, text="Log")
        self.logbox = scrolledtext.ScrolledText(lf, height=12, font=("Courier", 9))
        self.logbox.pack(fill=tk.BOTH, expand=True)
        self.bottom = bottom
        self.status = tk.StringVar(value="Ready")
        ttk.Label(self.win, textvariable=self.status, relief=tk.SUNKEN, anchor=tk.W).pack(fill=tk.X)

        self._query_tab()
        self._images_tab()
        self._candidates_tab()
        self.win.after(100, self._poll)
        self.log(f"Survey Workbench {__version__}, survey_query {SQ.__version__} ({os.path.abspath(SQ.__file__)}).")
        self.log(f"Survey Workbench {__version__}. Archives are reached over the network; a firewall or proxy "
                 f"may block some of them.")

    # ------------------------------------------------------------------ plumbing
    def log(self, msg):
        self.queue.put(str(msg))

    def _poll(self):
        try:
            while True:
                m = self.queue.get_nowait()
                if callable(m):
                    try:
                        m()
                    except Exception as e:
                        self.logbox.insert(tk.END, f"❌ {e}\n")
                    continue
                self.logbox.insert(tk.END, m + "\n")
                self.logbox.see(tk.END)
        except queue.Empty:
            pass
        except tk.TclError:
            return
        try:
            if self.win.winfo_exists():
                self.win.after(100, self._poll)
        except tk.TclError:
            pass

    def ui(self, fn):
        """Run fn on the window's thread (from a worker)."""
        self.queue.put(fn)

    def run(self, label, fn, done=None):
        """Run fn() in the background; done(result) afterwards on the window's thread."""
        if self.busy:
            messagebox.showinfo("Busy", f"Still busy: {self.busy}. Wait, or press ⏹ Stop.", parent=self.win)
            return
        self.busy = label
        self.stop.clear()
        try:
            import ct_dbnn
            ct_dbnn.STOP_TRAINING.clear()
        except Exception:
            pass
        self.status.set(f"⏳ {label}...")
        self.bottom.select(1)
        self.log(f"⏳ {label}")

        def work():
            try:
                res = fn()
                self.ui(lambda res=res: self._finish(label, done, res, None))
            except Exception as e:
                err = (e, traceback.format_exc())
                self.ui(lambda err=err: self._finish(label, None, None, err))
        threading.Thread(target=work, daemon=True).start()

    def _finish(self, label, done, res, err):
        self.busy = None
        if err:
            e, tb = err
            self.log(f"❌ {label}: {e}")
            print(tb, file=sys.stderr)
            self.status.set(f"❌ {label}: {str(e)[:120]}")
            return
        self.status.set(f"✅ {label}")
        if done:
            try:
                done(res)
            except Exception as e:
                self.log(f"❌ {e}")

    def request_stop(self):
        if not self.busy:
            self.log("⏹ Nothing is running")
            return
        self.stop.set()
        try:
            import ct_dbnn
            ct_dbnn.STOP_TRAINING.set()
        except Exception:
            pass
        self.log(f"⏹ Stop requested ({self.busy}): downloads stop now, training at the end of the epoch; a query "
                 f"already sent to an archive finishes there")

    # ------------------------------------------------------------------ tables
    def add_table(self, name, df):
        self.tables[name] = df.reset_index(drop=True)
        self.table_box["values"] = list(self.tables)
        self.current.set(name)
        self.show_table()
        self._refresh_columns()

    def table(self, required=True):
        df = self.tables.get(self.current.get())
        if df is None and required:
            messagebox.showinfo("No table", "Run a query or open a table file first.", parent=self.win)
        return df

    def show_table(self):
        df = self.tables.get(self.current.get())
        self.tree.delete(*self.tree.get_children())
        if df is None:
            return
        cols = [str(c) for c in df.columns[:60]]
        self.tree["columns"] = cols
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=max(60, min(160, 9 * len(c))), stretch=False)
        for _, r in df.head(500).iterrows():
            self.tree.insert("", tk.END, values=[_fmt(v) for v in r.values[:60]])
        more = f"; showing 500" if len(df) > 500 else ""
        self.rows_label.config(text=f"{len(df):,} rows, {len(df.columns)} columns{more}")
        self.bottom.select(0)

    def open_table(self):
        p = filedialog.askopenfilename(parent=self.win, title="Open a table",
                                       filetypes=[("Tables", "*.csv *.tsv *.txt *.fits *.fit *.vot *.xml *.parquet"),
                                                  ("All", "*.*")])
        if p:
            self.add_table(os.path.basename(p), _read_table(p))
            self.log(f"📂 {p}")

    def save_table(self):
        df = self.table()
        if df is None:
            return
        p = filedialog.asksaveasfilename(parent=self.win, defaultextension=".csv",
                                         initialfile=_safe_name(self.current.get()) + ".csv",
                                         filetypes=[("CSV", "*.csv"), ("VOTable", "*.vot"), ("FITS", "*.fits"),
                                                    ("Parquet", "*.parquet")])
        if p:
            SQ.save_table(df, p, log=self.log)
        return p

    def _write_for_main(self, df, name):
        os.makedirs("survey_tables", exist_ok=True)
        path = os.path.abspath(os.path.join("survey_tables", _safe_name(name) + ".csv"))
        df.to_csv(path, index=False)
        return path

    def to_main(self):
        df = self.table()
        if df is None:
            return
        if self.app is None:
            messagebox.showinfo("Main window", "Opened without adaptive_ctdbnn.py: save the table instead.", parent=self.win)
            return
        path = self._write_for_main(df, self.current.get())
        self.app.data_file_var.set(path)
        self.app.data_loaded = False
        self.app.load_data_file()
        self.log(f"➡ {path} loaded in the main window: choose the target and the features there (Data tab)")
        try:
            self.app.notebook.select(0)
            self.app.root.lift()
        except Exception:
            pass

    def to_topcat(self, df=None, name=None):
        df = self.table() if df is None else df
        if df is None:
            return
        try:
            import ctdbnn_topcat as CTOP
            tc = getattr(self.app, "topcat", None) or CTOP.TOPCATIntegration()
            use_samp = bool(self.app.use_samp_var.get()) if self.app is not None and hasattr(self.app, "use_samp_var") else True
            self.log("🔭 " + str(tc.open_in_topcat(df, name=_safe_name(name or self.current.get()), fmt="vot", use_samp=use_samp)))
        except Exception as e:
            self.log(f"❌ TOPCAT: {e}")

    def _refresh_columns(self):
        df = self.tables.get(self.current.get())
        cols = [""] + ([str(c) for c in df.columns] if df is not None else [])
        for box in getattr(self, "col_boxes", []):
            box["values"] = cols
        if df is not None:
            ra = SQ.find_column(df, ("ra", "raj2000", "ra_icrs", "_raj2000", "radeg", "ra_deg"))
            dec = SQ.find_column(df, ("dec", "dej2000", "de_icrs", "_dej2000", "dedeg", "dec_deg"))
            if ra and not self.iv["ra"].get():
                self.iv["ra"].set(ra)
            if dec and not self.iv["dec"].get():
                self.iv["dec"].set(dec)

    # ------------------------------------------------------------------ 1. query
    def _query_tab(self):
        tab = ttk.Frame(self.nb, padding=6)
        self.nb.add(tab, text="1. Query tables")
        self.qv = {k: tk.StringVar(value=v) for k, v in {
            "service": SQ.SERVICES["gaia"].label, "position": "M 87", "radius": "2", "limit": "1000",
            "catalog": "", "tap_url": "", "xcat": "vizier:I/355/gaiadr3", "xrad": "2"}.items()}
        r = ttk.Frame(tab); r.pack(fill=tk.X, pady=2)
        ttk.Label(r, text="Archive:").pack(side=tk.LEFT)
        box = ttk.Combobox(r, textvariable=self.qv["service"], values=[s.label for s in SQ.SERVICES.values()],
                           width=48, state="readonly")
        box.pack(side=tk.LEFT, padx=4)
        box.bind("<<ComboboxSelected>>", lambda e: self._service_changed())
        self.service_note = ttk.Label(r, foreground="gray", wraplength=600, justify=tk.LEFT)
        self.service_note.pack(side=tk.LEFT, padx=6)
        r = ttk.Frame(tab); r.pack(fill=tk.X, pady=2)
        for lab, key, w in [("Object or RA Dec:", "position", 26), ("radius (′):", "radius", 6),
                            ("max rows:", "limit", 8), ("catalogue:", "catalog", 16)]:
            ttk.Label(r, text=lab).pack(side=tk.LEFT, padx=(6, 2))
            ttk.Entry(r, textvariable=self.qv[key], width=w).pack(side=tk.LEFT)
        ttk.Button(r, text="📍 Resolve", command=self.resolve).pack(side=tk.LEFT, padx=6)
        ttk.Button(r, text="🔎 Cone search", command=self.cone).pack(side=tk.LEFT, padx=2)
        r = ttk.Frame(tab); r.pack(fill=tk.X, pady=2)
        ttk.Label(r, text="TAP URL (Any TAP service):").pack(side=tk.LEFT)
        ttk.Entry(r, textvariable=self.qv["tap_url"], width=60).pack(side=tk.LEFT, padx=4)
        qf = ttk.LabelFrame(tab, text="Query in the archive's language (ADQL for TAP services, SQL for SDSS)", padding=4)
        qf.pack(fill=tk.BOTH, expand=True, pady=4)
        self.query_text = scrolledtext.ScrolledText(qf, height=9, font=("Courier", 10))
        self.query_text.pack(fill=tk.BOTH, expand=True)
        r = ttk.Frame(qf); r.pack(fill=tk.X, pady=2)
        ttk.Button(r, text="📝 Cone template", command=self.template).pack(side=tk.LEFT, padx=2)
        ttk.Button(r, text="▶ Run query", command=self.run_query).pack(side=tk.LEFT, padx=2)
        ttk.Label(r, foreground="gray", text="the template fills in the position and radius above; edit it freely").pack(side=tk.LEFT, padx=8)
        xf = ttk.LabelFrame(tab, text="Cross-match the current table (CDS X-Match: nearest within the radius)", padding=4)
        xf.pack(fill=tk.X, pady=2)
        r = ttk.Frame(xf); r.pack(fill=tk.X)
        ttk.Label(r, text="with:").pack(side=tk.LEFT)
        ttk.Combobox(r, textvariable=self.qv["xcat"], width=30, values=[
            "vizier:I/355/gaiadr3", "vizier:II/246/out", "vizier:II/328/allwise", "vizier:V/154/sdss16",
            "vizier:II/349/ps1", "simbad"]).pack(side=tk.LEFT, padx=4)
        ttk.Label(r, text="radius (″):").pack(side=tk.LEFT, padx=(8, 2))
        ttk.Entry(r, textvariable=self.qv["xrad"], width=6).pack(side=tk.LEFT)
        ttk.Button(r, text="🔗 Cross-match", command=self.xmatch).pack(side=tk.LEFT, padx=8)
        self._service_changed()

    def _service(self):
        return next(s for s in SQ.SERVICES.values() if s.label == self.qv["service"].get())

    def _service_changed(self):
        s = self._service()
        self.service_note.config(text=s.note)
        if s.catalog_hint and not self.qv["catalog"].get():
            self.qv["catalog"].set(s.catalog_hint)

    # Tk variables are read here, on the window's thread; the workers get plain values (Tk is not thread-safe)
    def _snap(self, d):
        return {k: v.get() for k, v in d.items()}

    def resolve(self):
        pos = self.qv["position"].get()
        self.run("Resolving the position", lambda: SQ.parse_position(pos, log=self.log),
                 lambda rd: self.log(f"RA {rd[0]:.6f}, Dec {rd[1]:.6f}"))

    def template(self):
        s = self._service()
        if not s.cone_template:
            self.log(f"{s.label} has no query language here: use Cone search")
            return

        v = self._snap(self.qv)

        def work():
            ra, dec = SQ.parse_position(v["position"], log=self.log)
            return s.cone(ra, dec, float(v["radius"]), int(v["limit"]), v["catalog"])

        def done(q):
            self.query_text.delete("1.0", tk.END)
            self.query_text.insert("1.0", q)
        self.run("Writing the cone template", work, done)

    def cone(self):
        s = self._service()
        v = self._snap(self.qv)

        def work():
            ra, dec = SQ.parse_position(v["position"], log=self.log)
            if s.kind in ("tap", "skyserver"):
                q = s.cone(ra, dec, float(v["radius"]), int(v["limit"]))
                return SQ.query_table(s, query=q, limit=int(v["limit"]), tap_url=v["tap_url"] or None, log=self.log)
            return SQ.query_table(s, ra=ra, dec=dec, radius_arcmin=float(v["radius"]),
                                  limit=int(v["limit"]), catalog=v["catalog"] or None, log=self.log)
        self.run(f"Cone search in {s.label}", work,
                 lambda df: self.add_table(f"{s.key} cone {v['position']} {v['radius']}′", df))

    def run_query(self):
        s = self._service()
        q = self.query_text.get("1.0", tk.END).strip()
        if not q:
            messagebox.showinfo("Query", "Write a query, or press Cone template.", parent=self.win)
            return
        v = self._snap(self.qv)
        self.run(f"Query in {s.label}",
                 lambda: SQ.query_table(s, query=q, limit=int(v["limit"]), tap_url=v["tap_url"] or None,
                                        catalog=v["catalog"] or None, stop=self.stop, log=self.log),
                 lambda df: self.add_table(f"{s.key} query {len(self.tables) + 1}", df))

    def xmatch(self):
        df = self.table()
        if df is None:
            return
        v = self._snap(self.qv)
        ra, dec = self.iv["ra"].get() or None, self.iv["dec"].get() or None
        name = self.current.get()
        self.run("Cross-match", lambda: SQ.crossmatch(df, v["xcat"], float(v["xrad"]), ra, dec, log=self.log),
                 lambda out: self.add_table(f"{name} × {v['xcat']}", out))

    # ------------------------------------------------------------------ 2. images
    def _images_tab(self):
        tab = ttk.Frame(self.nb, padding=6)
        self.nb.add(tab, text="2. Images (cutouts)")
        self.iv = {k: tk.StringVar(value=v) for k, v in {
            "ra": "", "dec": "", "label": "", "id": "", "service": SQ.IMAGE_SERVICES["legacy"].label,
            "format": "jpg", "size": "64", "scale": "", "layer": "ls-dr10", "hips": SQ.HIPS_SURVEYS[0],
            "skyview": "DSS", "workers": "4", "out": "survey_cutouts"}.items()}
        self.col_boxes = []
        r = ttk.Frame(tab); r.pack(fill=tk.X, pady=2)
        ttk.Label(r, text="From the current table — columns:").pack(side=tk.LEFT)
        for lab, key in [("RA", "ra"), ("Dec", "dec"), ("label (class folders)", "label"), ("name / id", "id")]:
            ttk.Label(r, text=lab + ":").pack(side=tk.LEFT, padx=(8, 2))
            b = ttk.Combobox(r, textvariable=self.iv[key], width=14)
            b.pack(side=tk.LEFT)
            self.col_boxes.append(b)
        r = ttk.Frame(tab); r.pack(fill=tk.X, pady=2)
        ttk.Label(r, text="Survey:").pack(side=tk.LEFT)
        ttk.Combobox(r, textvariable=self.iv["service"], values=[s.label for s in SQ.IMAGE_SERVICES.values()],
                     width=36, state="readonly").pack(side=tk.LEFT, padx=4)
        ttk.Label(r, text="format:").pack(side=tk.LEFT, padx=(8, 2))
        ttk.Combobox(r, textvariable=self.iv["format"], values=["jpg", "png", "fits"], width=5, state="readonly").pack(side=tk.LEFT)
        for lab, key, w in [("size (px):", "size", 5), ("scale (″/px, blank: survey's):", "scale", 6),
                            ("parallel downloads:", "workers", 4)]:
            ttk.Label(r, text=lab).pack(side=tk.LEFT, padx=(8, 2))
            ttk.Entry(r, textvariable=self.iv[key], width=w).pack(side=tk.LEFT)
        r = ttk.Frame(tab); r.pack(fill=tk.X, pady=2)
        ttk.Label(r, text="Legacy layer:").pack(side=tk.LEFT)
        ttk.Combobox(r, textvariable=self.iv["layer"], width=14,
                     values=["ls-dr10", "ls-dr9", "sdss", "unwise-neo7", "galex", "des-dr1"]).pack(side=tk.LEFT, padx=4)
        ttk.Label(r, text="HiPS:").pack(side=tk.LEFT, padx=(8, 2))
        ttk.Combobox(r, textvariable=self.iv["hips"], values=SQ.HIPS_SURVEYS, width=32).pack(side=tk.LEFT)
        ttk.Label(r, text="SkyView survey:").pack(side=tk.LEFT, padx=(8, 2))
        ttk.Entry(r, textvariable=self.iv["skyview"], width=12).pack(side=tk.LEFT)
        r = ttk.Frame(tab); r.pack(fill=tk.X, pady=2)
        ttk.Label(r, text="Output folder:").pack(side=tk.LEFT)
        ttk.Entry(r, textvariable=self.iv["out"], width=40).pack(side=tk.LEFT, padx=4)
        ttk.Button(r, text="Browse", command=lambda: self.iv["out"].set(
            filedialog.askdirectory(parent=self.win) or self.iv["out"].get())).pack(side=tk.LEFT)
        ttk.Button(r, text="⬇ Download cutouts", command=self.download).pack(side=tk.LEFT, padx=10)
        r = ttk.Frame(tab); r.pack(fill=tk.X, pady=4)
        ttk.Button(r, text="➡ Use as Image Folder in the main window", command=self.cutouts_to_main).pack(side=tk.LEFT, padx=2)
        ttk.Button(r, text="🎯 Use as classified objects (step 3)", command=lambda: self.cutouts_to_cand("lab")).pack(side=tk.LEFT, padx=2)
        ttk.Button(r, text="🎯 Use as new data (step 3)", command=lambda: self.cutouts_to_cand("new")).pack(side=tk.LEFT, padx=2)
        ttk.Label(tab, foreground="gray", wraplength=1150, justify=tk.LEFT, text=(
            "With a label column the cutouts go into one sub-folder per class: the main window's Image Folder and "
            "the candidate selection read that layout. cutouts.csv beside them lists every row with its file and "
            "download status. Cutouts already on disk are not downloaded again.")).pack(anchor=tk.W, pady=4)
        self.thumbs = ttk.Frame(tab)
        self.thumbs.pack(fill=tk.BOTH, expand=True)

    def _image_service_key(self):
        return next(k for k, s in SQ.IMAGE_SERVICES.items() if s.label == self.iv["service"].get())

    def download(self):
        df = self.table()
        if df is None:
            return
        v = self._snap(self.iv)
        key = self._image_service_key()
        out = os.path.abspath(v["out"].strip() or "survey_cutouts")

        def work():
            return SQ.download_cutouts(df, out, key, v["ra"] or None, v["dec"] or None,
                                       v["label"] or None, v["id"] or None, int(v["size"]),
                                       float(v["scale"]) if v["scale"].strip() else None,
                                       v["format"], v["layer"], v["hips"], v["skyview"],
                                       int(v["workers"]), stop=self.stop, log=self.log)

        def done(rows):
            self.last_cutouts = (out, rows)
            self.add_table(f"cutouts {os.path.basename(out)}", rows)
            self._show_thumbs(out, rows)
        self.run(f"Downloading cutouts from {SQ.IMAGE_SERVICES[key].label}", work, done)

    def _show_thumbs(self, folder, rows, n=16):
        for w in self.thumbs.winfo_children():
            w.destroy()
        try:
            from PIL import Image, ImageTk
            import image_features as IF
        except Exception:
            return
        self._thumb_refs = []
        ok = rows[rows["status"].astype(str).str.startswith("ok")].head(n)
        for j, (_, r) in enumerate(ok.iterrows()):
            try:
                a = np.asarray(IF.read_image_file(os.path.join(folder, r["file"])), np.float32)
                a = a if a.max() > 1.5 else a * 255
                im = Image.fromarray(np.clip(a.squeeze(), 0, 255).astype(np.uint8)).resize((96, 96))
                ph = ImageTk.PhotoImage(im)
                self._thumb_refs.append(ph)
                cell = ttk.Frame(self.thumbs)
                cell.grid(row=j // 8, column=j % 8, padx=2, pady=2)
                ttk.Label(cell, image=ph).pack()
                ttk.Label(cell, text=os.path.basename(str(r["file"]))[:16], font=("TkDefaultFont", 7)).pack()
            except Exception:
                continue

    def cutouts_to_main(self):
        if not self.last_cutouts:
            messagebox.showinfo("Cutouts", "Download cutouts first.", parent=self.win)
            return
        folder, rows = self.last_cutouts
        if not self.iv["label"].get():
            messagebox.showinfo("Cutouts", "The main window's Image Folder needs one sub-folder per class: download "
                                "again with a label column.", parent=self.win)
            return
        if self.app is None:
            return
        self.app.stage_image_folder(folder)
        self.log(f"➡ {folder} is the main window's image folder: press ▶ Run there to extract the features")
        try:
            self.app.notebook.select(0)
            self.app.root.lift()
        except Exception:
            pass

    def cutouts_to_cand(self, which):
        if not self.last_cutouts:
            messagebox.showinfo("Cutouts", "Download cutouts first.", parent=self.win)
            return
        folder, rows = self.last_cutouts
        cat = os.path.join(folder, "cutouts.csv")
        cv = self.cv
        if which == "lab":
            cv["lab_mode"].set("catalogue")
            cv["labelled"].set(cat); cv["lab_cutouts"].set(folder); cv["file_col"].set("file")
            if self.iv["label"].get():
                cv["label_col"].set(self.iv["label"].get())
        else:
            cv["new_mode"].set("cutouts")
            cv["catalogue"].set(cat); cv["cutouts"].set(folder); cv["new_file_col"].set("file")
        self.nb.select(2)
        self.log(f"🎯 {cat} set as the {'classified objects' if which == 'lab' else 'new data'} of step 3")

    # ------------------------------------------------------------------ 3. candidates
    def _candidates_tab(self):
        outer = ttk.Frame(self.nb)
        self.nb.add(outer, text="3. Candidates")
        canvas = tk.Canvas(outer, highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient=tk.VERTICAL, command=canvas.yview)
        tab = ttk.Frame(canvas, padding=6)
        tab.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        _cwin = canvas.create_window((0, 0), window=tab, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(_cwin, width=e.width))
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True); sb.pack(side=tk.RIGHT, fill=tk.Y)
        V = lambda v="": tk.StringVar(value=v)
        self.cv = {k: V(v) for k, v in {
            "lab_mode": "folder", "labelled": "", "label_col": "", "file_col": "file", "lab_cutouts": "",
            "columns": "", "new_mode": "cutouts", "catalogue": "", "cutouts": "", "new_file_col": "file",
            "fields": "", "ra": "ra", "dec": "dec", "x": "", "y": "", "size": "64", "preset": "general",
            "purity": "0.95", "bins": "auto", "rounds": "10", "cal": "0.25", "out": "candidates",
            "model": "candidate_selector.pkl", "verdicts": ""}.items()}
        self.members = {m: tk.BooleanVar(value=m in ("pretrained", "descriptors")) for m, _ in IMAGE_MEMBERS}
        self.members["columns"] = tk.BooleanVar(value=False)
        self.prior_shift = tk.BooleanVar(value=True)
        cv = self.cv

        def row(parent, label, key, width=50, browse=None):
            r = ttk.Frame(parent); r.pack(fill=tk.X, pady=1)
            ttk.Label(r, text=label, width=26).pack(side=tk.LEFT)
            ttk.Entry(r, textvariable=cv[key], width=width).pack(side=tk.LEFT, padx=2)
            if browse == "dir":
                ttk.Button(r, text="Browse", command=lambda: cv[key].set(filedialog.askdirectory(parent=self.win) or cv[key].get())).pack(side=tk.LEFT)
            elif browse == "file":
                ttk.Button(r, text="Browse", command=lambda: cv[key].set(filedialog.askopenfilename(parent=self.win) or cv[key].get())).pack(side=tk.LEFT)
            elif browse == "files":
                ttk.Button(r, text="Browse", command=lambda: cv[key].set(";".join(filedialog.askopenfilenames(parent=self.win)) or cv[key].get())).pack(side=tk.LEFT)
            return r

        ttk.Label(tab, foreground="#a15c00", wraplength=1150, justify=tk.LEFT, text=(
            "⚠ The classes given to new objects are machine predictions. Purity is measured on a share of the "
            "classified objects set aside for it, and transfers to a new survey only if that survey resembles the "
            "classified one: read the domain-shift warning, look at the 'novel' objects, and vet a random sample "
            "before using candidates.")).pack(fill=tk.X, pady=(2, 4))

        f1 = ttk.LabelFrame(tab, text="1. Learn from classified objects (images, catalogue columns, or both)", padding=6)
        f1.pack(fill=tk.X, pady=3)
        r = ttk.Frame(f1); r.pack(fill=tk.X)
        for txt, val in [("image folder (one sub-folder per class)", "folder"), ("catalogue file (+ cutouts)", "catalogue"),
                         ("the current table", "table")]:
            ttk.Radiobutton(r, text=txt, variable=cv["lab_mode"], value=val).pack(side=tk.LEFT, padx=4)
        row(f1, "Folder or catalogue file:", "labelled", browse="file")
        r = ttk.Frame(f1); r.pack(fill=tk.X, pady=1)
        for lab, key, w in [("label column:", "label_col", 14), ("file column:", "file_col", 10), ("cutout folder:", "lab_cutouts", 30)]:
            ttk.Label(r, text=lab).pack(side=tk.LEFT, padx=(4, 2)); ttk.Entry(r, textvariable=cv[key], width=w).pack(side=tk.LEFT)
        r = ttk.Frame(f1); r.pack(fill=tk.X, pady=1)
        ttk.Label(r, text="Catalogue columns (comma):", width=26).pack(side=tk.LEFT)
        ttk.Entry(r, textvariable=cv["columns"], width=70).pack(side=tk.LEFT, padx=2)
        ttk.Button(r, text="numeric columns of the table", command=self.fill_columns).pack(side=tk.LEFT, padx=4)
        r = ttk.Frame(f1); r.pack(fill=tk.X, pady=2)
        ttk.Label(r, text="Committee (all must agree):").pack(side=tk.LEFT)
        for m, txt in IMAGE_MEMBERS + [("columns", "catalogue columns")]:
            ttk.Checkbutton(r, text=txt, variable=self.members[m]).pack(side=tk.LEFT, padx=4)
        r = ttk.Frame(f1); r.pack(fill=tk.X, pady=2)
        ttk.Label(r, text="Preset:").pack(side=tk.LEFT)
        ttk.Combobox(r, textvariable=cv["preset"], values=["general", "morphology"], width=11, state="readonly").pack(side=tk.LEFT, padx=2)
        for lab, key in [("Target purity:", "purity"), ("Bins:", "bins"), ("Rounds:", "rounds"), ("Calibration share:", "cal")]:
            ttk.Label(r, text=lab).pack(side=tk.LEFT, padx=(10, 2)); ttk.Entry(r, textvariable=cv[key], width=6).pack(side=tk.LEFT)
        ttk.Button(r, text="🧠 Learn and calibrate", command=self.cand_train).pack(side=tk.LEFT, padx=10)

        f2 = ttk.LabelFrame(tab, text="2. Select candidates in new data", padding=6)
        f2.pack(fill=tk.X, pady=3)
        r = ttk.Frame(f2); r.pack(fill=tk.X)
        for txt, val in [("cutouts + catalogue", "cutouts"), ("field images + catalogue", "fields"),
                         ("catalogue only", "catalogue"), ("the current table", "table")]:
            ttk.Radiobutton(r, text=txt, variable=cv["new_mode"], value=val).pack(side=tk.LEFT, padx=4)
        row(f2, "Catalogue (CSV/FITS/VOT):", "catalogue", browse="file")
        r = row(f2, "Cutout folder:", "cutouts", 36, browse="dir")
        ttk.Label(r, text="file column:").pack(side=tk.LEFT, padx=(8, 2)); ttk.Entry(r, textvariable=cv["new_file_col"], width=10).pack(side=tk.LEFT)
        row(f2, "Field images (; separated):", "fields", browse="files")
        r = ttk.Frame(f2); r.pack(fill=tk.X, pady=1)
        for lab, key in [("RA column:", "ra"), ("Dec column:", "dec"), ("or x column:", "x"), ("y column:", "y"), ("cutout size:", "size")]:
            ttk.Label(r, text=lab).pack(side=tk.LEFT, padx=(4, 2)); ttk.Entry(r, textvariable=cv[key], width=8).pack(side=tk.LEFT)
        r = ttk.Frame(f2); r.pack(fill=tk.X, pady=2)
        ttk.Checkbutton(r, text="re-weight for the new survey's class mix", variable=self.prior_shift).pack(side=tk.LEFT)
        ttk.Label(r, text="Output folder:").pack(side=tk.LEFT, padx=(10, 2)); ttk.Entry(r, textvariable=cv["out"], width=20).pack(side=tk.LEFT)
        ttk.Button(r, text="🎯 Select candidates", command=self.cand_select).pack(side=tk.LEFT, padx=10)

        f3 = ttk.LabelFrame(tab, text="3. Vet and refine", padding=6)
        f3.pack(fill=tk.X, pady=3)
        r = ttk.Frame(f3); r.pack(fill=tk.X)
        ttk.Button(r, text="🖼 Open vetting page", command=lambda: self._open("vetting_html")).pack(side=tk.LEFT, padx=2)
        ttk.Button(r, text="📄 Open static gallery", command=lambda: self._open("gallery_html")).pack(side=tk.LEFT, padx=2)
        ttk.Button(r, text="📝 Open report", command=lambda: self._open("report")).pack(side=tk.LEFT, padx=2)
        ttk.Button(r, text="🔭 Candidates to TOPCAT", command=self.cand_topcat).pack(side=tk.LEFT, padx=2)
        ttk.Button(r, text="📋 Candidates as current table", command=self.cand_table).pack(side=tk.LEFT, padx=2)
        r = row(f3, "Verdicts CSV:", "verdicts", 36, browse="file")
        ttk.Button(r, text="📏 Measure purity (random sample)", command=self.cand_purity).pack(side=tk.LEFT, padx=4)
        ttk.Button(r, text="➕ Add verdicts and retrain", command=self.cand_update).pack(side=tk.LEFT, padx=4)
        r = row(f3, "Selector file:", "model", 36)
        ttk.Button(r, text="💾 Save", command=self.cand_save).pack(side=tk.LEFT, padx=2)
        ttk.Button(r, text="📂 Load", command=self.cand_load).pack(side=tk.LEFT, padx=2)
        ttk.Label(f3, foreground="gray", wraplength=1150, justify=tk.LEFT, text=(
            "Vetting page: a / r / u on a card accepts, rejects or marks it unsure; another class in the menu "
            "relabels it; 'Download verdicts.csv' saves the verdicts (columns object, verdict, class). Vet the "
            "'random sample' tab to MEASURE purity and the 'uncertain' tab to IMPROVE the model; never quote a "
            "purity from the uncertain ones.")).pack(anchor=tk.W, pady=(4, 0))

    def fill_columns(self):
        df = self.table()
        if df is None:
            return
        skip = {self.cv["label_col"].get(), "file", "status"}
        cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in skip
                and not str(c).lower().startswith(("ra", "dec", "objid", "source_id", "specobjid", "dist", "_r"))]
        self.cv["columns"].set(",".join(map(str, cols)))
        self.members["columns"].set(True)
        self.log("Catalogue columns: " + ", ".join(map(str, cols)) + " (positions and identifiers left out; edit freely)")

    def _need(self):
        if self.selector is None:
            messagebox.showinfo("Candidates", "Learn from classified objects first (step 1), or load a selector.", parent=self.win)
            return False
        return True

    def cand_train(self):
        import candidate_selection as CS
        cv = self._snap(self.cv)
        members = [m for m, v in self.members.items() if v.get()]
        cols = [c.strip() for c in cv["columns"].split(",") if c.strip()] or None
        if not members:
            messagebox.showwarning("Candidates", "Tick at least one committee member.", parent=self.win)
            return
        if "columns" in members and not cols:
            messagebox.showwarning("Candidates", "Give the catalogue columns (or untick 'catalogue columns').", parent=self.win)
            return
        mode, src, lab = cv["lab_mode"], cv["labelled"].strip(), cv["label_col"].strip()
        table = self.table(required=False) if mode == "table" else None
        if mode == "table" and (table is None or lab not in table.columns):
            messagebox.showwarning("Candidates", "The current table needs a label column (give its name).", parent=self.win)
            return
        if mode != "table" and not src:
            messagebox.showwarning("Candidates", "Choose the classified images or catalogue.", parent=self.win)
            return

        def work():
            sel = CS.CandidateSelector(members, cv["preset"], float(cv["purity"]),
                                       bins=None if cv["bins"].strip().lower() in ("", "auto") else int(cv["bins"]),
                                       rounds=int(cv["rounds"]), calibration_share=float(cv["cal"]),
                                       columns=cols)
            images_wanted = any(m != "columns" for m in members)
            if mode == "table" or (mode == "catalogue" and not images_wanted):
                cat = table if mode == "table" else CS.read_catalogue(src)
                if images_wanted:
                    imgs, cat2 = CS.load_cutouts(cv["lab_cutouts"].strip() or os.path.dirname(src or "."), cat,
                                                 cv["file_col"].strip(), log=self.log)
                    sel.fit(imgs, cat2[lab].astype(str).values, catalogue=cat2, log=self.log)
                else:
                    cat = cat[cat[lab].notna()]
                    sel.fit(cat, cat[lab].astype(str).values, log=self.log)
            else:
                imgs, labels, cat = CS.load_labelled(src, lab or None, cv["file_col"].strip(),
                                                     cv["lab_cutouts"].strip() or None, log=self.log)
                sel.fit(imgs, labels, catalogue=cat if cols else None, log=self.log)
            return sel

        def done(sel):
            self.selector = sel
            self.log("✅ Learned and calibrated; next: select candidates in new data")
        self.run("Learning and calibrating", work, done)

    def cand_select(self):
        import candidate_selection as CS
        if not self._need():
            return
        cv = self._snap(self.cv)
        prior = bool(self.prior_shift.get())
        mode = cv["new_mode"]
        cat = cv["catalogue"].strip()
        table = self.table(required=False) if mode == "table" else None
        if mode == "table" and table is None:
            return
        sel = self.selector

        def work():
            only_columns = sel.members == ["columns"]
            if mode in ("catalogue", "table") and only_columns:
                sel.select(table if mode == "table" else CS.read_catalogue(cat), prior_shift=prior, log=self.log)
            elif mode == "fields":
                fields = [f for f in cv["fields"].split(";") if f.strip()]
                sky = bool(cv["ra"].strip() and cv["dec"].strip()) and not cv["x"].strip()
                imgs, catdf = CS.make_cutouts(fields, cat, int(cv["size"]),
                                              cv["ra"].strip() if sky else None, cv["dec"].strip() if sky else None,
                                              cv["x"].strip() or None, cv["y"].strip() or None, log=self.log)
                sel.select(imgs, catdf, prior_shift=prior, log=self.log)
            else:
                src = table if mode == "table" else cat
                imgs, catdf = CS.load_cutouts(cv["cutouts"].strip() or os.path.dirname(cat or "."), src,
                                              cv["new_file_col"].strip(), log=self.log)
                sel.select(imgs, catdf, prior_shift=prior, log=self.log)
            return sel.write_outputs(cv["out"].strip() or "candidates", log=self.log)

        def done(paths):
            self.cand_paths = paths
            self.log(sel.report_["summary"].round(3).to_string(index=False))
            self.log("✅ Candidates selected: open the vetting page")
        self.run("Selecting candidates", work, done)

    def _open(self, key):
        p = self.cand_paths.get(key)
        if not p:
            messagebox.showinfo("Candidates", "Select candidates first.", parent=self.win)
            return
        open_page(p)

    def cand_topcat(self):
        if self._need() and getattr(self.selector, "result_", None) is not None:
            self.to_topcat(self.selector.result_, "candidates")

    def cand_table(self):
        if self._need() and getattr(self.selector, "result_", None) is not None:
            self.add_table("candidates", self.selector.result_)

    def cand_purity(self):
        if not self._need():
            return
        v = self.cv["verdicts"].get().strip()
        if not v:
            messagebox.showwarning("Candidates", "Choose the verdicts CSV (from the random-sample tab).", parent=self.win)
            return
        try:
            self.log("Purity from the vetted random sample (95 % interval):\n" +
                     self.selector.vetted_purity(v).round(3).to_string(index=False))
        except Exception as e:
            self.log(f"❌ {e}")

    def cand_update(self):
        if not self._need():
            return
        v = self.cv["verdicts"].get().strip()
        if not v:
            messagebox.showwarning("Candidates", "Choose the verdicts CSV.", parent=self.win)
            return
        self.run("Adding verdicts and retraining", lambda: self.selector.add_verdicts(v, log=self.log),
                 lambda _: self.log("✅ Retrained with the vetted objects; select again for the new candidates"))

    def cand_save(self):
        if self._need():
            self.log(f"💾 Selector saved: {self.selector.save(self.cv['model'].get().strip())}")

    def cand_load(self):
        import candidate_selection as CS
        try:
            self.selector = CS.CandidateSelector.load(self.cv["model"].get().strip())
            self.log(f"📂 Selector loaded: classes {self.selector.classes_}, members {self.selector.members}")
        except Exception as e:
            self.log(f"❌ {e}")


def _fmt(v):
    if isinstance(v, float):
        return "" if not np.isfinite(v) else f"{v:.6g}"
    return str(v)


def _safe_name(s):
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(s)).strip("_") or "table"


def open_workbench(master=None, app=None):
    return SurveyWorkbench(master, app)


if __name__ == "__main__":
    wb = SurveyWorkbench()
    wb.win.mainloop()
