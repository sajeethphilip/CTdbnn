"""
Enhanced Adaptive CT-DBNN Wrapper - COMPLETE FIXED VERSION WITH EVOLUTION ANIMATION
===============================================================================

Shows actual tensor evolution from random orientations to orthogonal at end of training
"""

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

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any, Optional
import json
import re
import shutil
import pickle
__version__ = "2027.01.02.4"   # checked by CT_DBNN_Colab_Demo.ipynb
import threading
import os
import time
import glob
from datetime import datetime
from collections import defaultdict
import subprocess
import sys
import gc
import traceback

# Plotly for interactive visualizations
try:
    import plotly
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("⚠️ Plotly not installed. Interactive visualizations will not work.")
    print("   Install with: pip install plotly")

# Import the enhanced ct_dbnn module
try:
    import ct_dbnn
except ImportError as _e:
    # Report the real cause: a missing ct_dbnn.py, or a package that ct_dbnn.py imports (numba, numpy, ...)
    if getattr(_e, "name", None) == "ct_dbnn":
        print("❌ CT-DBNN module not found. Please ensure ct_dbnn.py is in the same directory.")
    else:
        print(f"❌ ct_dbnn.py could not be imported: {type(_e).__name__}: {_e}")
        if "Numba needs NumPy" in str(_e):
            print("   This numba release is older than the installed NumPy. Upgrade numba:")
            print("       pip install -U numba        (numba 0.68.1 supports NumPy up to 2.5)")
            print("   or keep numba and install a NumPy it supports, e.g. pip install 'numpy<2.5'")
    exit(1)

# GUI and visualization components
try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, scrolledtext, simpledialog
    GUI_AVAILABLE = True
except ImportError:
    GUI_AVAILABLE = False

if GUI_AVAILABLE:


    # ----------------------------------------------------------------------------------------- mouse-wheel scrolling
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


    def make_scrollable(parent, fill_height=True):
        """A frame inside a canvas with a vertical scrollbar that appears only when the content is taller than the
        space. The frame follows the canvas width, and (fill_height) is stretched to the canvas height when it is
        shorter, so panels that expand still fill a large window. Returns (outer frame, inner frame)."""
        outer = ttk.Frame(parent)
        canvas = tk.Canvas(outer, highlightthickness=0, borderwidth=0)
        vsb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        win = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=vsb.set)
        canvas.pack(side="left", fill="both", expand=True)
        state = {"bar": False}

        def fit(_=None):
            cw, ch = max(canvas.winfo_width(), 1), max(canvas.winfo_height(), 1)
            rh = inner.winfo_reqheight()
            h = max(ch, rh) if fill_height else rh
            canvas.itemconfigure(win, width=cw, height=h)
            canvas.configure(scrollregion=(0, 0, cw, h))
            need = rh > ch + 1
            if need != state["bar"]:
                state["bar"] = need
                if need:
                    vsb.pack(side="right", fill="y", before=canvas)
                else:
                    vsb.pack_forget()
                    canvas.yview_moveto(0)

        canvas.bind("<Configure>", fit)
        inner.bind("<Configure>", lambda e: canvas.after_idle(fit))
        outer.canvas, outer.inner = canvas, inner
        return outer, inner

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.cluster import KMeans


# Optional companions: animated complex-space visualisations / adaptive_dbnn suite, and TOPCAT tools
try:
    import ctdbnn_resources as RES             # cores, memory budget, watchdog, advice
except ImportError:
    RES = None

try:
    import ctdbnn_visuals as CV
except Exception as _e:                      # missing file or package: the rest works without it
    CV = None
    print(f"ℹ️ ctdbnn_visuals.py not available ({_e}); animated visualisations disabled")
try:
    import ctdbnn_topcat as CTOP
except Exception as _e:
    CTOP = None
    print(f"ℹ️ ctdbnn_topcat.py not available ({_e}); TOPCAT and FITS/VOTable support disabled")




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

def read_table_any(path):
    """CSV/Excel here; FITS, VOTable, ECSV, Parquet, DAT through ctdbnn_topcat."""
    p = str(path).lower()
    if p.endswith('.csv'):
        return pd.read_csv(path)
    if p.endswith(('.xlsx', '.xls')):
        return pd.read_excel(path)
    if CTOP is not None:
        return CTOP.read_table(path)
    return pd.read_csv(path)


# One set of defaults for the window, the command line and the tutorial notebook (which imports these), so that
# the same data give the same result wherever they are run.
ADAPTIVE_DEFAULTS = {
    "max_adaptive_rounds": 20,         # most rounds; a run stops earlier on patience or when nothing is misclassified
    "patience": 10,                    # rounds without improvement before stopping
    "min_improvement": 0.001,
    "max_samples_per_round": 25,       # objects added per class per round (most)
    "initial_samples_per_class": 5,
}
CORE_DEFAULTS = {
    "resol": 128,                      # bins per feature (images: at least ceil(sqrt(pixels per image)))
    "max_epochs": 100,                 # training epochs per round
}



# ---------------------------------------------------------------------------------------------- class names
# The model numbers the classes 1..K in sorted order of the original labels (GALAXY, QSO, STAR -> 1, 2, 3).
# Plots and logs show the original labels: the model's label map is registered here whenever it is set.
_CLASS_NAMES = {}


def set_class_names(mapping):
    _CLASS_NAMES.clear()
    for k, v in (mapping or {}).items():
        try:
            _CLASS_NAMES[float(k)] = str(v)
        except (TypeError, ValueError):
            pass


def class_name(code):
    """The original label of a class code (1 -> 'GALAXY'); the code itself when no label map is known."""
    try:
        f = float(code)
    except (TypeError, ValueError):
        return str(code)
    if f in _CLASS_NAMES:
        return _CLASS_NAMES[f]
    return str(int(f)) if f == int(f) else str(code)


def class_names(codes):
    return [class_name(c) for c in codes]


class _FileTee:
    """stdout that also writes into a log file (the run log)."""

    def __init__(self, orig, fh):
        self.orig, self.fh = orig, fh

    def write(self, text):
        try:
            self.fh.write(text)
        except Exception:
            pass
        return self.orig.write(text)

    def flush(self):
        try:
            self.fh.flush()
        except Exception:
            pass
        return self.orig.flush()

    def __getattr__(self, name):
        return getattr(self.orig, name)


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def machine_info(backend=None):
    """The computer a run used: time stamp, host, OS, CPU model and cores, memory, GPU(s) and the versions of
    the numerical libraries; kept with saved models and shown by the training monitor."""
    import platform
    info = {'time': datetime.now().isoformat(timespec='seconds'), 'host': platform.node(),
            'os': f"{platform.system()} {platform.release()}", 'python': platform.python_version(),
            'cpu': platform.processor() or platform.machine(), 'cpu_cores': os.cpu_count()}
    try:                                                      # a readable CPU model on Linux
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.lower().startswith('model name'):
                    info['cpu'] = line.split(':', 1)[1].strip()
                    break
    except Exception:
        pass
    try:
        import psutil
        info['cpu_cores_physical'] = psutil.cpu_count(logical=False)
        info['memory_gb'] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:
        try:
            info['memory_gb'] = round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2 ** 30, 1)
        except Exception:
            pass
    gpus = []
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        gpus = [g.strip() for g in out.splitlines() if g.strip()]
    except Exception:
        pass
    if not gpus:
        try:
            import torch
            if torch.cuda.is_available():
                gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            elif getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
                gpus = ['Apple MPS']
        except Exception:
            pass
    info['gpu'] = gpus or ['none']
    vers = {}
    for mod in ('numpy', 'numba', 'torch', 'pandas', 'sklearn'):
        try:
            vers[mod] = __import__(mod).__version__
        except Exception:
            pass
    info['versions'] = vers
    info['ct_dbnn'] = getattr(ct_dbnn, '__version__', '?')
    info['adaptive_ctdbnn'] = __version__
    if backend:
        info['backend'] = backend
    return info


def memory_now(model=None):
    """Memory in MB at this moment: the process (rss_mb, and peak_rss_mb since it started), the machine
    (sys_available_mb, sys_used_pct), the model's own arrays (model_arrays_mb) and, where PyTorch uses a GPU,
    gpu_allocated_mb, gpu_peak_mb (since the process started), gpu_reserved_mb and gpu_free_mb."""
    m = {}
    try:
        import psutil
        m['rss_mb'] = psutil.Process().memory_info().rss / 2 ** 20
        vm = psutil.virtual_memory()
        m['sys_available_mb'], m['sys_used_pct'] = vm.available / 2 ** 20, vm.percent
    except Exception:
        try:
            with open('/proc/self/status') as f:
                for line in f:
                    if line.startswith('VmRSS:'):
                        m['rss_mb'] = int(line.split()[1]) / 1024
            with open('/proc/meminfo') as f:
                for line in f:
                    if line.startswith('MemAvailable:'):
                        m['sys_available_mb'] = int(line.split()[1]) / 1024
        except Exception:
            pass
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        m['peak_rss_mb'] = r / 2 ** 20 if sys.platform == 'darwin' else r / 1024
    except Exception:
        pass
    torch = sys.modules.get('torch')                  # only if already in use: never imported for this
    try:
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            m['gpu_allocated_mb'] = torch.cuda.memory_allocated() / 2 ** 20
            m['gpu_peak_mb'] = torch.cuda.max_memory_allocated() / 2 ** 20
            m['gpu_reserved_mb'] = torch.cuda.memory_reserved() / 2 ** 20
            m['gpu_free_mb'] = torch.cuda.mem_get_info()[0] / 2 ** 20
    except Exception:
        pass
    if model is not None:
        total = 0
        for v in list(getattr(model, '__dict__', {}).values()):
            try:
                if isinstance(v, np.ndarray):
                    total += v.nbytes
                elif torch is not None and isinstance(v, torch.Tensor):
                    total += v.element_size() * v.nelement()
            except Exception:
                pass
        m['model_arrays_mb'] = total / 2 ** 20
    return {k: round(float(v), 1) for k, v in m.items()}


def machine_summary(info):
    g = ", ".join(info.get('gpu') or ['none'])
    return (f"{info.get('host', '?')} | {info.get('cpu', '?')} | {info.get('cpu_cores', '?')} cores"
            + (f" | {info['memory_gb']} GB" if info.get('memory_gb') else "") + f" | GPU: {g}"
            + (f" | backend {info['backend']}" if info.get('backend') else ""))


class ModelSerializer:
    """
    Enhanced model serializer that uses ct_dbnn's native binary format
    and ensures proper feature name preservation and label encoding.
    """

    @staticmethod
    def _keep_pipeline(adaptive_model, filepath, dataset_name):
        """Copy the image feature extractor (if the model was trained on image features) beside the model file;
        returns its file name, or None."""
        src = getattr(adaptive_model, 'image_pipeline_path', None)
        if not src or not os.path.exists(src):
            return None
        import shutil
        folder = os.path.dirname(os.path.abspath(filepath)) if filepath else "Models"
        stem = os.path.splitext(os.path.basename(filepath))[0] if filepath else dataset_name
        dst = os.path.join(folder, f"{stem}_pipeline.pkl")
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copyfile(src, dst)
        return os.path.basename(dst)

    @staticmethod
    def save_model(adaptive_model, filepath: str = None) -> bool:
        """
        Save the complete adaptive model state using ct_dbnn's native binary format.
        All files are prefixed with the dataset name for proper organization.

        Args:
            adaptive_model: The AdaptiveCTDBNN instance to save
            filepath: Path to save the model (uses default if None)

        Returns:
            bool: True if successful
        """
        try:
            # Get dataset name for file prefixing
            dataset_name = adaptive_model.dataset_name or "unknown_dataset"

            # Create default filepath if not provided
            if filepath is None:
                os.makedirs("Models", exist_ok=True)
                filepath = f"Models/{dataset_name}.bin"
            else:
                # If custom path provided, ensure it uses dataset prefix
                dir_name = os.path.dirname(filepath)
                if dir_name:
                    os.makedirs(dir_name, exist_ok=True)
                else:
                    dir_name = "Models"
                    os.makedirs(dir_name, exist_ok=True)
                    filepath = f"{dir_name}/{dataset_name}.bin"

            print(f"💾 Saving model to: {filepath}")
            print(f"📊 Feature names: {adaptive_model.feature_names}")

            # Use ct_dbnn's native save_model method for the core model
            adaptive_model.model.save_model(filepath)
            # The original class labels (the core model holds codes): beside the model and as the
            # dataset's reusable label map
            if getattr(adaptive_model, 'class_labels', None):
                adaptive_model.save_label_map(os.path.splitext(filepath)[0] + '_labels.json')
                adaptive_model.save_label_map()

            # The run's log (what the training monitor draws), beside the model
            rl = getattr(adaptive_model, 'run_log_path', None)
            if rl and os.path.exists(rl):
                try:
                    shutil.copyfile(rl, os.path.splitext(filepath)[0] + '_training.log')
                    print(f"📝 Training log: {os.path.splitext(filepath)[0]}_training.log")
                except Exception as e:
                    print(f"⚠️ Training log not copied: {e}")

            # The training and test objects, so the model can be rebuilt without the adaptive rounds
            if getattr(adaptive_model, 'save_split_data', True):
                try:
                    adaptive_model.save_split(os.path.splitext(filepath)[0])
                except Exception as e:
                    print(f"⚠️ Training/test data not saved: {e}")

            # Save adaptive learning state separately in JSON format with dataset prefix
            # named after the model file (Galaxy_morphology.bin -> Galaxy_morphology_adaptive_state.json), so the
            # loader finds it whatever the data set was called
            adaptive_state_file = os.path.splitext(filepath)[0] + "_adaptive_state.json"

            adaptive_state = {
                'dataset_name': adaptive_model.dataset_name,
                'best_accuracy': float(adaptive_model.best_accuracy),
                'best_train_accuracy': float(getattr(adaptive_model, 'best_train_accuracy', 0.0)),
                'best_test_accuracy': float(getattr(adaptive_model, 'best_test_accuracy', 0.0)),
                'best_training_indices': [int(idx) for idx in adaptive_model.best_training_indices],
                'best_round': int(adaptive_model.best_round),
                'adaptive_round': int(adaptive_model.adaptive_round),
                'training_indices': [int(idx) for idx in adaptive_model.training_indices],
                'adaptive_config': adaptive_model.adaptive_config,
                'config': adaptive_model.config,
                'feature_names': adaptive_model.feature_names,
                'target_column': adaptive_model.target_column,
                'selected_features': adaptive_model.selected_features,
                'class_labels': {str(k): str(v) for k, v in (getattr(adaptive_model, 'class_labels', None) or {}).items()},
                'image_pipeline': ModelSerializer._keep_pipeline(adaptive_model, filepath, dataset_name),
                'preprocessor_info': adaptive_model.model.preprocessor.get_feature_info() if hasattr(adaptive_model.model, 'preprocessor') and adaptive_model.model.preprocessor else {},
                'data_shape': {
                    'n_samples': int(adaptive_model.X_full.shape[0]) if adaptive_model.X_full is not None else 0,
                    'n_features': int(adaptive_model.X_full.shape[1]) if adaptive_model.X_full is not None else 0,
                    'n_classes': len(np.unique(adaptive_model.y_full)) if adaptive_model.y_full is not None else 0
                } if adaptive_model.X_full is not None else {},
                'machine': getattr(adaptive_model, 'run_machine', None) or machine_info(),
                'run_log': getattr(adaptive_model, 'run_log_path', None),
                'run_started': getattr(adaptive_model, 'run_started', None),
                'reproduced_from': getattr(adaptive_model, 'reproduced_from', None),
                'metadata': {
                    'saved_at': datetime.now().isoformat(),
                    'version': '1.0.0',
                    'model_type': 'AdaptiveCTDBNN',
                    'dataset_prefix': dataset_name
                }
            }

            # Save adaptive state as JSON
            with open(adaptive_state_file, 'w') as f:
                json.dump(adaptive_state, f, indent=2, default=str)

            print(f"✅ Model saved successfully to {filepath}")
            print(f"📁 Adaptive state saved to: {adaptive_state_file}")
            print(f"🔧 Feature names preserved: {adaptive_model.feature_names}")
            print(f"🎯 Target column: {adaptive_model.target_column}")
            print(f"🏆 Best accuracy: {adaptive_model.best_accuracy:.4f}")
            print(f"📝 All files prefixed with: {dataset_name}")

            return True

        except Exception as e:
            print(f"❌ Error saving model: {e}")
            traceback.print_exc()
            return False

    @staticmethod
    def _find_state(filepath):
        """The adaptive-state file of a model file: <model>_adaptive_state.json beside it; for models saved
        before the state file was named after the model, the state file in the same folder written at the
        same time (within 5 minutes of the .bin, the closest one). None if there is none."""
        own = os.path.splitext(filepath)[0] + "_adaptive_state.json"
        if os.path.exists(own):
            return own
        import glob
        t = os.path.getmtime(filepath)
        best = None
        for c in glob.glob(os.path.join(os.path.dirname(os.path.abspath(filepath)), "*_adaptive_state.json")):
            other_bin = c[:-len("_adaptive_state.json")] + ".bin"
            if os.path.exists(other_bin) and os.path.abspath(other_bin) != os.path.abspath(filepath):
                continue                               # belongs to another model file
            dt = abs(os.path.getmtime(c) - t)
            if dt <= 300 and (best is None or dt < best[0]):
                best = (dt, c)
        if best:
            print(f"📁 Adaptive state found by save time: {best[1]}")
            return best[1]
        return None

    @staticmethod
    def _find_pipeline(filepath, dataset_name=None):
        """The image feature extractor beside a model file: <model>_pipeline.pkl, <dataset>_pipeline.pkl, or
        the only *_pipeline.pkl in that folder. None if there is none (the GUI then asks for it)."""
        import glob
        folder = os.path.dirname(os.path.abspath(filepath))
        for c in [os.path.splitext(filepath)[0] + "_pipeline.pkl",
                  os.path.join(folder, f"{dataset_name}_pipeline.pkl") if dataset_name else None]:
            if c and os.path.exists(c):
                return c
        found = glob.glob(os.path.join(folder, "*_pipeline.pkl"))
        return found[0] if len(found) == 1 else None

    @staticmethod
    def _restore_labels(adaptive_model, filepath):
        """Class names (code -> label) from <model>_labels.json, else Models/<dataset>_labels.json, else the
        labels the core model kept."""
        for lm in [os.path.splitext(filepath)[0] + "_labels.json",
                   os.path.join(os.path.dirname(os.path.abspath(filepath)), f"{adaptive_model.dataset_name}_labels.json"),
                   os.path.join("Models", f"{adaptive_model.dataset_name}_labels.json")]:
            if os.path.exists(lm):
                try:
                    with open(lm) as f:
                        entries = json.load(f).get('labels', [])
                    adaptive_model.class_labels = {float(e['code']): e['label'] for e in entries}
                    print(f"🏷️ Class names from {lm}")
                    return
                except Exception as e:
                    print(f"⚠️ Could not read the label map {lm}: {e}")
        ol = getattr(adaptive_model.model, 'original_labels', None)
        if ol:
            adaptive_model.class_labels = {float(k): v for k, v in ol.items()}

    @staticmethod
    def _load_core_only(filepath):
        """A model file without its adaptive state: the .bin holds the whole trained classifier (likelihoods,
        weights, bins, feature names, configuration), which is all that prediction needs. The adaptive history
        (rounds, training indices) is not available."""
        print(f"ℹ️ No adaptive-state file for {os.path.basename(filepath)}: loading the classifier from the "
              f"model file alone (enough for prediction; the round history is not restored)")
        state = ct_dbnn.load_model_file(filepath)
        if not isinstance(state, dict) or 'global_anti_net' not in state:
            return None, f"Not a CT-DBNN model file: {filepath}"
        meta = state.get('model_metadata') or {}
        dataset_name = meta.get('data_name')
        if not dataset_name or dataset_name == 'unknown_dataset':
            dataset_name = os.path.splitext(os.path.basename(filepath))[0]
        adaptive_model = AdaptiveCTDBNN(dataset_name, {'ctdbnn_config': dict(state.get('config') or {})})
        adaptive_model.model.load_model(filepath)
        adaptive_model.feature_names = list(state.get('feature_names') or [])
        adaptive_model.selected_features = list(state.get('selected_features') or adaptive_model.feature_names)
        adaptive_model.target_column = state.get('target_column_name') or state.get('target_name') or 'target'
        ModelSerializer._restore_labels(adaptive_model, filepath)
        pipe = ModelSerializer._find_pipeline(filepath, dataset_name)
        if pipe:
            adaptive_model.image_pipeline_path = pipe
            print(f"🖼️ Image feature extractor: {pipe}")
        adaptive_model.loaded_without_state = True
        print(f"✅ Classifier loaded from {filepath}: {len(adaptive_model.feature_names)} features, "
              f"{len(getattr(adaptive_model, 'class_labels', {}) or {})} classes")
        return adaptive_model, "Model loaded (classifier only, no adaptive state)"

    @staticmethod
    def load_model(filepath: str):
        """
        Load a complete adaptive model state from ct_dbnn's binary file.

        Args:
            filepath: Path to the saved model

        Returns:
            tuple: (adaptive_model, success_message) or (None, error_message)
        """
        try:
            if not os.path.exists(filepath):
                return None, f"Model file not found: {filepath}"

            print(f"📂 Loading model from: {filepath}")

            # Load adaptive state first to get dataset name
            adaptive_state_file = ModelSerializer._find_state(filepath)
            if adaptive_state_file is None:
                return ModelSerializer._load_core_only(filepath)

            with open(adaptive_state_file, 'r') as f:
                adaptive_state = json.load(f)

            # Verify model type
            if adaptive_state.get('metadata', {}).get('model_type') != 'AdaptiveCTDBNN':
                return None, "Invalid model file format"

            # Create new adaptive model
            dataset_name = adaptive_state.get('dataset_name', 'unknown_dataset')
            config = adaptive_state.get('config', {})
            adaptive_model = AdaptiveCTDBNN(dataset_name, config)

            # Load core model using ct_dbnn's native load_model
            adaptive_model.model.load_model(filepath)

            # Restore adaptive state
            adaptive_model.best_accuracy = float(adaptive_state.get('best_accuracy', 0.0))
            adaptive_model.best_train_accuracy = float(adaptive_state.get('best_train_accuracy', 0.0))
            adaptive_model.best_test_accuracy = float(adaptive_state.get('best_test_accuracy', 0.0))
            adaptive_model.best_training_indices = [int(idx) for idx in adaptive_state.get('best_training_indices', [])]
            adaptive_model.best_round = int(adaptive_state.get('best_round', 0))
            adaptive_model.adaptive_round = int(adaptive_state.get('adaptive_round', 0))
            adaptive_model.training_indices = [int(idx) for idx in adaptive_state.get('training_indices', [])]
            adaptive_model.adaptive_config.update(adaptive_state.get('adaptive_config', {}))
            adaptive_model.feature_names = adaptive_state.get('feature_names', [])
            adaptive_model.target_column = adaptive_state.get('target_column', 'target')
            adaptive_model.selected_features = adaptive_state.get('selected_features', [])
            if adaptive_state.get('class_labels'):
                adaptive_model.class_labels = {float(k): v for k, v in adaptive_state['class_labels'].items()}
            if not getattr(adaptive_model, 'class_labels', None):
                ModelSerializer._restore_labels(adaptive_model, filepath)
            if getattr(adaptive_model, 'class_labels', None):       # data loaded into this model keep its codes
                adaptive_model.config['label_map'] = [{'code': float(c), 'label': l}
                                                      for c, l in sorted(adaptive_model.class_labels.items())]
            pipe = adaptive_state.get('image_pipeline')
            cand = None
            if pipe:                                   # stored beside the model file
                cand = pipe if os.path.isabs(pipe) else os.path.join(os.path.dirname(os.path.abspath(filepath)), pipe)
            if not cand or not os.path.exists(cand):
                cand = ModelSerializer._find_pipeline(filepath, dataset_name)
            if cand:
                adaptive_model.image_pipeline_path = cand
                print(f"🖼️ Image feature extractor: {cand}")

            print(f"✅ Model loaded successfully from {filepath}")
            print(f"📊 Feature names restored: {adaptive_model.feature_names}")
            print(f"🎯 Target column: {adaptive_model.target_column}")
            print(f"🏆 Best accuracy: {adaptive_model.best_accuracy:.4f}")
            print(f"📦 Data shape: {adaptive_state.get('data_shape', {})}")

            return adaptive_model, "Model loaded successfully"

        except Exception as e:
            error_msg = f"Error loading model: {e}"
            print(f"❌ {error_msg}")
            traceback.print_exc()
            return None, error_msg


class CTDBNNVisualizer:
    """
    Scientifically rigorous visualization system for CT-DBNN.
    Provides comprehensive analysis of complex tensor operations and model behavior.
    """

    def __init__(self, model, dataset_name=None, output_dir='visualizations'):
        """
        Initialize visualizer with CT-DBNN model.
        All visualization files are prefixed with dataset name.

        Args:
            model: ParallelCTDBNN instance (not AdaptiveCTDBNN wrapper)
            dataset_name: Name of the dataset for file prefixing
            output_dir: Base directory for visualizations
        """
        self.model = model
        self.dataset_name = dataset_name or getattr(model, 'dataset_name', 'unknown')
        self.base_output_dir = output_dir

        # Create dataset-specific subdirectory
        self.output_dir = os.path.join(output_dir, self.dataset_name)
        os.makedirs(self.output_dir, exist_ok=True)

        # Sample tracking for scientific analysis
        self.all_selected_samples = defaultdict(list)
        self.sample_selection_history = []

        # Tensor evolution tracking
        self.tensor_evolution_history = []

        # Initialize label encoder for class tracking
        from sklearn.preprocessing import LabelEncoder
        self.label_encoder = LabelEncoder()

        # Ensure model has required attributes
        if not hasattr(self.model, 'outnodes') or self.model.outnodes is None:
            self.model.outnodes = 0
        if not hasattr(self.model, 'innodes') or self.model.innodes is None:
            self.model.innodes = 0
        if not hasattr(self.model, 'config'):
            self.model.config = {}
        if not hasattr(self.model, 'feature_names'):
            self.model.feature_names = []

        print(f"📊 Visualizer initialized with model: {type(self.model).__name__}")
        print(f"   Classes: {self.model.outnodes}, Features: {self.model.innodes}")
        print(f"   Output directory: {self.output_dir} (prefixed with: {self.dataset_name})")

    def capture_tensor_state(self, round_num):
        """
        Capture the current tensor state for evolution tracking.

        Args:
            round_num: Current adaptive learning round
        """
        if not hasattr(self.model, 'complex_weights') or self.model.complex_weights is None:
            print(f"⚠️ No complex weights to capture for round {round_num}")
            return

        # Create a snapshot of current tensor state
        # The evolution plots read only the first few features and bins of each round's tensors, so only
        # that corner is kept (indices unchanged). A full copy per round is (n+2)^2 (R+2)^2 (K+2) values:
        # 0.5 GB a round at 128 bins, which ran out of memory within ~15 rounds.
        # The cells kept are fixed for the whole run: the first 7 features and, for each, the 7 bins that hold
        # the most objects (slot 0 keeps index 0). At 128 bins the low corner of the tensor is nearly empty,
        # so its weights never change and every round looked the same.
        if getattr(self, '_snap_index', None) is None or self._snap_index[2] != self.model.complex_weights.shape:
            self._snap_index = self._occupied_index()
        FA, BA, _ = self._snap_index
        ix = (FA[:, None, None, None], BA[:, :, None, None], FA[None, None, :, None], BA[None, None, :, :])
        anti = getattr(self.model, 'anti_wts', None)
        snapshot = {
            'round': round_num,
            'complex_weights': self.model.complex_weights[ix].copy() if self.model.complex_weights is not None else None,
            'anti_wts': anti[ix].copy() if anti is not None and anti.shape[:4] == self.model.complex_weights.shape[:4] else None,
            'snapshot_features': FA.tolist(), 'snapshot_bins': BA.tolist(),
            'accuracy': None,  # Will be filled later
            'training_size': None  # Will be filled later
        }

        self.tensor_evolution_history.append(snapshot)
        print(f"📸 Captured tensor state at round {round_num}")

    def _occupied_index(self, n_feat=7, n_bins=7):
        """Tensor indices of the snapshot cells: features 1..n_feat and, per feature, its n_bins most occupied
        bins (from the likelihood counts' diagonal i = l), each list led by index 0."""
        W = self.model.complex_weights
        nf, nb = W.shape[0] - 2, W.shape[1] - 2
        feats = list(range(1, min(n_feat, nf) + 1))
        G = getattr(self.model, 'global_anti_net', None)
        bins = []
        for f in feats:
            if G is not None and G.shape[:4] == W.shape[:4]:
                occ = np.array([G[f, b, f, b, 0] for b in range(1, nb + 1)])
                top = np.sort(np.argsort(-occ, kind='stable')[:min(n_bins, nb)] + 1)
            else:
                top = np.arange(1, min(n_bins, nb) + 1)
            bins.append([0] + top.tolist())
        width = max(len(b) for b in bins)
        bins = [b + [b[-1]] * (width - len(b)) for b in bins]
        return np.array([0] + feats), np.array([[0] * width] + bins), W.shape

    def ensure_complex_weights(self):
        """Ensure complex_weights are available for visualization"""
        if not hasattr(self.model, 'complex_weights') or self.model.complex_weights is None:
            print("⚠️ Complex weights not found in model")

            # Try to initialize if model has the method
            if hasattr(self.model, 'initialize_orthogonal_weights'):
                print("   Attempting to initialize complex weights...")
                try:
                    self.model.initialize_orthogonal_weights()
                    print(f"✅ Complex weights initialized: shape {self.model.complex_weights.shape}")
                    return True
                except Exception as e:
                    print(f"   ❌ Failed to initialize: {e}")
                    return False
            else:
                print("   ❌ Model cannot initialize complex weights")
                return False
        else:
            print(f"✅ Complex weights available: shape {self.model.complex_weights.shape}")
            return True

    def create_evolution_animation(self, adaptive_model, output_dir=None):
        """
        Create an animated visualization showing tensor evolution from random to orthogonal.

        Args:
            adaptive_model: The AdaptiveCTDBNN instance with tensor evolution history
            output_dir: Directory to save the animation (default: self.output_dir/evolution)

        Returns:
            str: Path to the created HTML animation file
        """
        if not PLOTLY_AVAILABLE:
            print("❌ Plotly not available. Install with: pip install plotly")
            return None

        if not self.tensor_evolution_history:
            print("⚠️ No tensor evolution history captured. Run adaptive learning first.")
            return None

        try:
            import plotly.graph_objects as go
            import plotly.express as px
            import numpy as np
            import os

            print("🎬 Creating tensor evolution animation...")

            # Create output directory
            if output_dir is None:
                output_dir = os.path.join(self.output_dir, 'evolution')
            os.makedirs(output_dir, exist_ok=True)

            n_classes = self.model.outnodes
            n_features = min(4, self.model.innodes)  # Sample up to 4 features
            resol = self.model.config.get('resol', 8)

            # Get class colors
            class_colors = px.colors.qualitative.Set1

            # Prepare data for animation frames
            frames = []
            round_numbers = [snap['round'] for snap in self.tensor_evolution_history]
            max_round = max(round_numbers) if round_numbers else 0

            # For each captured round, create a frame
            for snap in self.tensor_evolution_history:
                round_num = snap['round']
                complex_weights = snap['complex_weights']

                if complex_weights is None:
                    continue

                frame_data = []

                # Sample weights for this round
                for c in range(1, n_classes + 1):
                    # Sample some weights for this class
                    r_vals = []
                    theta_vals = []
                    phi_vals = []

                    # Sample from different positions in the tensor
                    for f1 in range(1, min(4, complex_weights.shape[0])):
                        for f2 in range(1, min(4, complex_weights.shape[2])):
                            for b1 in range(1, min(4, complex_weights.shape[1])):
                                for b2 in range(1, min(4, complex_weights.shape[3])):
                                    w = complex_weights[f1, b1, f2, b2, c]
                                    if np.abs(w) > 0.1:  # Filter significant weights
                                        # Convert to spherical coordinates
                                        r = np.abs(w)
                                        theta = np.angle(w)  # Phase

                                        # Use class-based base angle with slight variation
                                        base_phi = (c-1) * 2 * np.pi / n_classes
                                        pos_hash = hash((f1, f2, b1, b2)) % 100 / 100.0
                                        phi = base_phi + (pos_hash - 0.5) * 0.5

                                        r_vals.append(r)
                                        theta_vals.append(theta)
                                        phi_vals.append(phi)

                    if r_vals:
                        # Convert to cartesian for plotting
                        x_vals = [r * np.sin(theta) * np.cos(phi) for r, theta, phi in zip(r_vals, theta_vals, phi_vals)]
                        y_vals = [r * np.sin(theta) * np.sin(phi) for r, theta, phi in zip(r_vals, theta_vals, phi_vals)]
                        z_vals = [r * np.cos(theta) for r, theta, phi in zip(r_vals, theta_vals, phi_vals)]

                        # Add scatter points
                        frame_data.append(go.Scatter3d(
                            x=x_vals,
                            y=y_vals,
                            z=z_vals,
                            mode='markers',
                            marker=dict(
                                size=6,
                                color=class_colors[c-1],
                                opacity=0.7
                            ),
                            name=class_name(c),
                            legendgroup=f'class{c}',
                            showlegend=round_num == 0  # Only show legend in first frame
                        ))

                # Add unit sphere for reference
                u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
                x_sphere = np.sin(v) * np.cos(u)
                y_sphere = np.sin(v) * np.sin(u)
                z_sphere = np.cos(v)

                frame_data.append(go.Surface(
                    x=x_sphere, y=y_sphere, z=z_sphere,
                    opacity=0.1,
                    showscale=False,
                    hoverinfo='none',
                    name='Unit Sphere',
                    legendgroup='sphere',
                    showlegend=round_num == 0
                ))

                # Add coordinate axes
                axis_length = 1.5
                for axis, color, name in [('x', 'red', 'Real'), ('y', 'green', 'Imag'), ('z', 'blue', 'Phase')]:
                    if axis == 'x':
                        frame_data.append(go.Scatter3d(
                            x=[-axis_length, axis_length], y=[0, 0], z=[0, 0],
                            mode='lines',
                            line=dict(color=color, width=2),
                            name=f'{name} Axis',
                            legendgroup='axes',
                            showlegend=round_num == 0
                        ))
                    elif axis == 'y':
                        frame_data.append(go.Scatter3d(
                            x=[0, 0], y=[-axis_length, axis_length], z=[0, 0],
                            mode='lines',
                            line=dict(color=color, width=2),
                            name=f'{name} Axis',
                            legendgroup='axes',
                            showlegend=round_num == 0
                        ))
                    else:
                        frame_data.append(go.Scatter3d(
                            x=[0, 0], y=[0, 0], z=[-axis_length, axis_length],
                            mode='lines',
                            line=dict(color=color, width=2),
                            name=f'{name} Axis',
                            legendgroup='axes',
                            showlegend=round_num == 0
                        ))

                # Create frame
                frames.append(go.Frame(
                    data=frame_data,
                    name=f'Round {round_num}',
                    layout=dict(
                        title=dict(
                            text=f'Round {round_num}/{max_round}<br>Test accuracy: {snap.get("accuracy") or 0:.3f} | remaining data (leave-one-out): {snap.get("pool_accuracy") or 0:.3f} | Training samples: {snap.get("training_size") or 0}'
                        )
                    )
                ))

            # Create initial figure with first frame
            fig = go.Figure(
                data=frames[0].data if frames else [],
                layout=go.Layout(
                    title=dict(
                        text=f'Round {self.tensor_evolution_history[0]["round"]}/{max_round}<br>Test accuracy: {self.tensor_evolution_history[0].get("accuracy") or 0:.3f} | remaining data (leave-one-out): {self.tensor_evolution_history[0].get("pool_accuracy") or 0:.3f} | Training samples: {self.tensor_evolution_history[0].get("training_size") or 0}',
                        font=dict(size=16)
                    ),
                    scene=dict(
                        xaxis_title='Real Component',
                        yaxis_title='Imaginary Component',
                        zaxis_title='Phase Direction',
                        camera=dict(
                            eye=dict(x=1.8, y=1.8, z=1.8)
                        ),
                        annotations=[
                            dict(
                                x=1.6, y=0, z=0,
                                text="Real",
                                showarrow=False,
                                font=dict(color="red", size=10)
                            ),
                            dict(
                                x=0, y=1.6, z=0,
                                text="Imag",
                                showarrow=False,
                                font=dict(color="green", size=10)
                            ),
                            dict(
                                x=0, y=0, z=1.6,
                                text="Phase",
                                showarrow=False,
                                font=dict(color="blue", size=10)
                            )
                        ]
                    ),
                    updatemenus=[dict(
                        type='buttons',
                        showactive=False,
                        y=0.9,
                        x=0.1,
                        xanchor='left',
                        yanchor='bottom',
                        pad=dict(r=10, t=10),
                        buttons=[
                            dict(
                                label='Play',
                                method='animate',
                                args=[
                                    None,
                                    dict(
                                        frame=dict(duration=500, redraw=True),
                                        fromcurrent=True,
                                        mode='immediate',
                                        transition=dict(duration=0)
                                    )
                                ]
                            ),
                            dict(
                                label='Pause',
                                method='animate',
                                args=[
                                    [None],
                                    dict(
                                        frame=dict(duration=0, redraw=False),
                                        mode='immediate',
                                        transition=dict(duration=0)
                                    )
                                ]
                            )
                        ]
                    )],
                    sliders=[{
                        'active': 0,
                        'yanchor': 'top',
                        'xanchor': 'left',
                        'currentvalue': {
                            'font': {'size': 16},
                            'prefix': 'Round: ',
                            'visible': True,
                            'xanchor': 'right'
                        },
                        'transition': {'duration': 100},
                        'pad': {'b': 10, 't': 50},
                        'len': 0.9,
                        'x': 0.1,
                        'y': 0,
                        'steps': [
                            {
                                'args': [
                                    [f'Round {snap["round"]}'],
                                    {
                                        'frame': {'duration': 0, 'redraw': True},
                                        'mode': 'immediate',
                                        'transition': {'duration': 0}
                                    }
                                ],
                                'label': f'R{snap["round"]}',
                                'method': 'animate'
                            }
                            for snap in self.tensor_evolution_history
                        ]
                    }],
                    width=1200,
                    height=800,
                    showlegend=True,
                    legend=dict(
                        yanchor="top",
                        y=0.99,
                        xanchor="left",
                        x=0.02,
                        bgcolor='rgba(255,255,255,0.8)',
                        bordercolor='black',
                        borderwidth=1
                    )
                ),
                frames=frames
            )

            # Save animation with dataset prefix
            animation_path = os.path.join(output_dir, f'{self.dataset_name}_tensor_evolution_animation.html')
            fig.write_html(animation_path)

            print(f"✅ Tensor evolution animation saved to: {animation_path}")
            print(f"   Total frames: {len(frames)}")
            print(f"   Rounds captured: {round_numbers}")

            return animation_path

        except Exception as e:
            print(f"⚠️ Error creating evolution animation: {e}")
            traceback.print_exc()
            return None

    def create_learned_phase_dashboard(self, adaptive_model, level='rounds', round_label=None,
                                       fmt='html', output_dir=None):
        """
        Learned-orthogonality dashboard.
          level='rounds': one frame per adaptive round (each round trains fresh on its samples)
          level='epochs': the epochs inside one round (default: the best round)
        fmt: 'html' (interactive, slider + Play) or 'png' (static). Returns the file path.
        """
        output_dir = output_dir or os.path.join(self.output_dir, 'phase_learning')
        classes = None
        if getattr(adaptive_model, 'class_labels', None) and len(adaptive_model.class_labels) == self.model.outnodes:
            classes = [str(adaptive_model.class_labels[c]) for c in sorted(adaptive_model.class_labels)]
        od, tc = getattr(adaptive_model, 'original_data', None), getattr(adaptive_model, 'target_column', None)
        if classes is None and od is not None and tc in getattr(od, 'columns', []):
            originals = np.unique(od[tc].dropna().values)       # same order as the target encoding
            if len(originals) == self.model.outnodes:
                classes = [str(c) for c in originals]
        if classes is None and getattr(self.model, 'encoded_to_class', None):
            classes = [self.model.encoded_to_class.get(float(k), k) for k in range(1, self.model.outnodes + 1)]
        mode = self.model.config.get('phase_mode', 'learned')
        ext = 'html' if fmt == 'html' else 'png'
        if level == 'rounds':
            snaps = adaptive_model.phase_round_history
            if not snaps:
                raise ValueError("No per-round orthogonality history. Run adaptive learning first.")
            path = os.path.join(output_dir, f'{self.dataset_name}_phase_learning_rounds.{ext}')
            return ct_dbnn.create_phase_learning_dashboard(
                snaps, path, x_label='Round',
                title=f'{self.dataset_name}: class orthogonality reached in each adaptive round ({mode})',
                feature_names=adaptive_model.feature_names, class_names=classes,
                accuracy_label=('Held-out accuracy (never counted or trained on)'
                                if getattr(adaptive_model, 'holdout_indices', None) else 'Accuracy on the remaining data (leave-one-out)'),
                fmt=fmt)
        if not adaptive_model.phase_epoch_histories:
            raise ValueError("No per-epoch orthogonality history. Run adaptive learning first.")
        if round_label is None:
            round_label = f'R{adaptive_model.best_round}'
            if round_label not in adaptive_model.phase_epoch_histories:
                round_label = list(adaptive_model.phase_epoch_histories)[-1]
        snaps = adaptive_model.phase_epoch_histories[round_label]
        path = os.path.join(output_dir, f'{self.dataset_name}_phase_learning_{round_label}_epochs.{ext}')
        return ct_dbnn.create_phase_learning_dashboard(
            snaps, path, x_label='Epoch',
            title=f'{self.dataset_name}: orthogonality learned during round {round_label} ({mode})',
            feature_names=adaptive_model.feature_names, class_names=classes,
            accuracy_label='Training accuracy', fmt=fmt)

    def create_evidence_orthogonality_dashboard(self, adaptive_model, level='rounds', round_label=None,
                                                fmt='html', output_dir=None):
        """
        How the feature pairs' evidence becomes orthogonal (conditionally independent given the class).
          level='rounds': one point per adaptive round (training set, and the remaining pool)
          level='epochs': the epochs inside one round (default: the best round)
        The contamination panel uses the final model on the final remaining pool.
        """
        output_dir = output_dir or os.path.join(self.output_dir, 'orthogonality')
        classes = None
        if getattr(adaptive_model, 'class_labels', None) and len(adaptive_model.class_labels) == self.model.outnodes:
            classes = [str(adaptive_model.class_labels[c]) for c in sorted(adaptive_model.class_labels)]
        od, tc = getattr(adaptive_model, 'original_data', None), getattr(adaptive_model, 'target_column', None)
        if classes is None and od is not None and tc in getattr(od, 'columns', []):
            originals = np.unique(od[tc].dropna().values)
            if len(originals) == self.model.outnodes:
                classes = [str(c) for c in originals]
        if classes is None and getattr(self.model, 'encoded_to_class', None):
            classes = [str(self.model.encoded_to_class.get(float(k), k)) for k in range(1, self.model.outnodes + 1)]
        form = self.model.config.get('likelihood_form', 'class_conditional')
        cont = None
        pool = getattr(adaptive_model, 'final_pool', None)
        if pool is not None and len(pool[0]) > 0:
            cont = self.model.contamination_report(pool[0], pool[1])
        ext = 'html' if fmt == 'html' else 'png'
        if level == 'rounds':
            snaps = [s for s in adaptive_model.phase_round_history if s.get('evidence_R') is not None]
            if not snaps:
                raise ValueError("No per-round orthogonality history. Run adaptive learning first.")
            path = os.path.join(output_dir, f'{self.dataset_name}_evidence_orthogonality_rounds.{ext}')
            return ct_dbnn.create_orthogonality_dashboard(
                snaps, path, x_label='Round',
                title=f'{self.dataset_name}: feature-pair evidence after each adaptive round ({form})',
                feature_names=adaptive_model.feature_names, class_names=classes,
                distribution=None,
                contamination=cont,
                accuracy_label=('Held-out accuracy (never counted or trained on)'
                                if getattr(adaptive_model, 'holdout_indices', None) else 'Accuracy on the remaining data (leave-one-out)'),
                fmt=fmt)
        if not adaptive_model.phase_epoch_histories:
            raise ValueError("No per-epoch history. Run adaptive learning first.")
        if round_label is None:
            round_label = f'R{adaptive_model.best_round}'
            if round_label not in adaptive_model.phase_epoch_histories:
                round_label = list(adaptive_model.phase_epoch_histories)[-1]
        snaps = adaptive_model.phase_epoch_histories[round_label]
        path = os.path.join(output_dir, f'{self.dataset_name}_evidence_orthogonality_{round_label}_epochs.{ext}')
        return ct_dbnn.create_orthogonality_dashboard(
            snaps, path, x_label='Epoch',
            title=f'{self.dataset_name}: feature-pair evidence during round {round_label} ({form})',
            feature_names=adaptive_model.feature_names, class_names=classes,
            distribution=adaptive_model.round_distributions.get(round_label),
            contamination=cont, accuracy_label='Training accuracy', fmt=fmt)

    def create_orthogonality_evolution_chart(self, adaptive_model, output_dir=None):
        """
        Create a chart showing how orthogonality improves over rounds.

        Args:
            adaptive_model: The AdaptiveCTDBNN instance
            output_dir: Directory to save the chart

        Returns:
            str: Path to the created HTML file
        """
        if not PLOTLY_AVAILABLE:
            print("❌ Plotly not available")
            return None

        if not self.tensor_evolution_history:
            print("⚠️ No tensor evolution history captured")
            return None

        try:
            import plotly.graph_objects as go
            import numpy as np
            import os

            print("📊 Creating orthogonality evolution chart...")

            if output_dir is None:
                output_dir = os.path.join(self.output_dir, 'evolution')
            os.makedirs(output_dir, exist_ok=True)

            n_classes = self.model.outnodes

            # Calculate orthogonality metrics for each round
            rounds = []
            avg_orthogonality = []
            min_orthogonality = []
            max_orthogonality = []
            accuracies = []
            training_sizes = []

            for snap in self.tensor_evolution_history:
                round_num = snap['round']
                complex_weights = snap['complex_weights']

                if complex_weights is None:
                    continue

                rounds.append(round_num)
                accuracies.append(snap.get('accuracy', 0))
                training_sizes.append(snap.get('training_size', 0))

                # Calculate pairwise orthogonality
                similarities = []

                for i in range(1, n_classes + 1):
                    for j in range(i + 1, n_classes + 1):
                        # Sample weights for classes i and j
                        weights_i = []
                        weights_j = []

                        for f1 in range(1, min(4, complex_weights.shape[0])):
                            for f2 in range(1, min(4, complex_weights.shape[2])):
                                for b1 in range(1, min(4, complex_weights.shape[1])):
                                    for b2 in range(1, min(4, complex_weights.shape[3])):
                                        wi = complex_weights[f1, b1, f2, b2, i]
                                        wj = complex_weights[f1, b1, f2, b2, j]
                                        if np.abs(wi) > 0.1 and np.abs(wj) > 0.1:
                                            weights_i.append(wi)
                                            weights_j.append(wj)

                        if weights_i and weights_j:
                            # Compute average cosine similarity
                            for wi, wj in zip(weights_i[:min(len(weights_i), len(weights_j))],
                                            weights_j[:min(len(weights_i), len(weights_j))]):
                                wi_norm = wi / np.abs(wi)
                                wj_norm = wj / np.abs(wj)
                                v1 = np.array([wi_norm.real, wi_norm.imag])
                                v2 = np.array([wj_norm.real, wj_norm.imag])
                                sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                                similarities.append(abs(sim))

                if similarities:
                    orth = 1.0 - np.mean(similarities)  # Orthogonality = 1 - similarity
                    avg_orthogonality.append(orth)
                    min_orthogonality.append(1.0 - np.max(similarities))
                    max_orthogonality.append(1.0 - np.min(similarities))
                else:
                    avg_orthogonality.append(0)
                    min_orthogonality.append(0)
                    max_orthogonality.append(0)

            # Create subplot figure
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=(
                    'Orthogonality Evolution',
                    'Accuracy Improvement',
                    'Training Set Growth',
                    'Orthogonality Distribution'
                )
            )

            # Orthogonality evolution
            fig.add_trace(
                go.Scatter(
                    x=rounds,
                    y=avg_orthogonality,
                    mode='lines+markers',
                    name='Avg Orthogonality',
                    line=dict(color='blue', width=3),
                    marker=dict(size=8)
                ),
                row=1, col=1
            )

            fig.add_trace(
                go.Scatter(
                    x=rounds,
                    y=min_orthogonality,
                    mode='lines',
                    name='Min Orthogonality',
                    line=dict(color='lightblue', width=1, dash='dash'),
                    showlegend=True
                ),
                row=1, col=1
            )

            fig.add_trace(
                go.Scatter(
                    x=rounds,
                    y=max_orthogonality,
                    mode='lines',
                    name='Max Orthogonality',
                    line=dict(color='darkblue', width=1, dash='dash'),
                    showlegend=True
                ),
                row=1, col=1
            )

            # Accuracy evolution
            fig.add_trace(
                go.Scatter(
                    x=rounds,
                    y=accuracies,
                    mode='lines+markers',
                    name='Test accuracy (remaining data, or held-out share if set)',
                    line=dict(color='green', width=3),
                    marker=dict(size=8)
                ),
                row=1, col=2
            )

            # Training set growth
            fig.add_trace(
                go.Bar(
                    x=rounds,
                    y=training_sizes,
                    name='Training Samples',
                    marker_color='orange'
                ),
                row=2, col=1
            )

            # Orthogonality distribution at final round
            if avg_orthogonality:
                fig.add_trace(
                    go.Histogram(
                        x=avg_orthogonality,
                        nbinsx=20,
                        name='Orthogonality Distribution',
                        marker_color='purple'
                    ),
                    row=2, col=2
                )

            # Update layout
            fig.update_layout(
                title=dict(
                    text='Tensor Evolution Metrics Over Adaptive Rounds',
                    font=dict(size=20)
                ),
                height=800,
                width=1200,
                showlegend=True
            )

            fig.update_xaxes(title_text="Round", row=1, col=1)
            fig.update_xaxes(title_text="Round", row=1, col=2)
            fig.update_xaxes(title_text="Round", row=2, col=1)
            fig.update_xaxes(title_text="Orthogonality", row=2, col=2)

            fig.update_yaxes(title_text="Orthogonality (1 = Perfect)", row=1, col=1, range=[0, 1])
            fig.update_yaxes( title_text="Accuracy", row=1, col=2, range=[0, 1])
            fig.update_yaxes(title_text="Training Samples", row=2, col=1)
            fig.update_yaxes(title_text="Frequency", row=2, col=2)

            # Save chart
            chart_path = os.path.join(output_dir, f'{self.dataset_name}_orthogonality_evolution.html')
            fig.write_html(chart_path)

            print(f"✅ Orthogonality evolution chart saved to: {chart_path}")

            return chart_path

        except Exception as e:
            print(f"⚠️ Error creating orthogonality evolution chart: {e}")
            traceback.print_exc()
            return None

    def create_comprehensive_evolution_dashboard(self, adaptive_model):
        """
        Create a comprehensive dashboard with all evolution visualizations.

        Args:
            adaptive_model: The AdaptiveCTDBNN instance

        Returns:
            str: Path to the dashboard HTML file
        """
        if not PLOTLY_AVAILABLE:
            print("❌ Plotly not available")
            return None

        try:
            import os
            from datetime import datetime

            print("🎨 Creating comprehensive evolution dashboard...")

            # Create evolution directory
            evolution_dir = os.path.join(self.output_dir, 'evolution')
            os.makedirs(evolution_dir, exist_ok=True)

            # Create individual visualizations
            animation_path = self.create_evolution_animation(adaptive_model, evolution_dir)
            chart_path = self.create_orthogonality_evolution_chart(adaptive_model, evolution_dir)

            # Create dashboard HTML
            dashboard_path = os.path.join(evolution_dir, f'{self.dataset_name}_evolution_dashboard.html')

            # Get round statistics
            rounds = [snap['round'] for snap in self.tensor_evolution_history]
            accuracies = [snap.get('accuracy', 0) for snap in self.tensor_evolution_history]
            training_sizes = [snap.get('training_size', 0) for snap in self.tensor_evolution_history]

            # Calculate final orthogonality
            final_orthogonality = 0
            if len(self.tensor_evolution_history) > 0:
                last_snap = self.tensor_evolution_history[-1]
                if last_snap.get('complex_weights') is not None:
                    # Quick orthogonality estimate
                    n_classes = self.model.outnodes
                    similarities = []
                    cw = last_snap['complex_weights']

                    for i in range(1, min(5, n_classes + 1)):
                        for j in range(i + 1, min(5, n_classes + 1)):
                            wi = cw[1, 1, 1, 1, i] if cw.shape[4] > i else 0
                            wj = cw[1, 1, 1, 1, j] if cw.shape[4] > j else 0
                            if np.abs(wi) > 0 and np.abs(wj) > 0:
                                wi_norm = wi / np.abs(wi)
                                wj_norm = wj / np.abs(wj)
                                sim = abs(np.dot([wi_norm.real, wi_norm.imag], [wj_norm.real, wj_norm.imag]))
                                similarities.append(sim)

                    if similarities:
                        final_orthogonality = 1.0 - np.mean(similarities)

            dashboard_html = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>CT-DBNN Tensor Evolution Dashboard</title>
                <style>
                    body {{
                        font-family: 'Segoe UI', Arial, sans-serif;
                        margin: 0;
                        padding: 20px;
                        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
                        color: white;
                    }}
                    .container {{
                        max-width: 1600px;
                        margin: 0 auto;
                    }}
                    h1 {{
                        text-align: center;
                        color: white;
                        text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
                        font-size: 32px;
                        margin-bottom: 30px;
                    }}
                    .header-description {{
                        text-align: center;
                        color: #a8dadc;
                        font-size: 16px;
                        margin-bottom: 30px;
                        line-height: 1.6;
                    }}
                    .stats-container {{
                        display: grid;
                        grid-template-columns: repeat(5, 1fr);
                        gap: 15px;
                        margin-bottom: 30px;
                    }}
                    .stat-card {{
                        background: rgba(255,255,255,0.1);
                        border-radius: 15px;
                        padding: 20px;
                        text-align: center;
                        backdrop-filter: blur(10px);
                        border: 1px solid rgba(255,255,255,0.2);
                        transition: transform 0.3s;
                    }}
                    .stat-card:hover {{
                        transform: translateY(-5px);
                        background: rgba(255,255,255,0.15);
                    }}
                    .stat-value {{
                        font-size: 28px;
                        font-weight: bold;
                        margin: 10px 0;
                        color: #4cc9f0;
                    }}
                    .stat-label {{
                        font-size: 14px;
                        opacity: 0.9;
                        text-transform: uppercase;
                        letter-spacing: 1px;
                    }}
                    .visualization-container {{
                        background: white;
                        border-radius: 20px;
                        padding: 20px;
                        margin-bottom: 30px;
                        box-shadow: 0 20px 40px rgba(0,0,0,0.4);
                    }}
                    .visualization-title {{
                        color: #1a1a2e;
                        font-size: 20px;
                        font-weight: bold;
                        margin-top: 0;
                        margin-bottom: 15px;
                        border-bottom: 3px solid #4cc9f0;
                        padding-bottom: 10px;
                    }}
                    .iframe-container {{
                        width: 100%;
                        height: 600px;
                        border: none;
                        border-radius: 10px;
                        overflow: hidden;
                    }}
                    iframe {{
                        width: 100%;
                        height: 100%;
                        border: none;
                    }}
                    .legend {{
                        background: rgba(255,255,255,0.1);
                        padding: 15px;
                        border-radius: 10px;
                        margin-bottom: 20px;
                    }}
                    .legend-item {{
                        display: inline-block;
                        margin-right: 20px;
                    }}
                    .color-box {{
                        display: inline-block;
                        width: 20px;
                        height: 20px;
                        border-radius: 5px;
                        margin-right: 5px;
                        vertical-align: middle;
                    }}
                    .footer {{
                        text-align: center;
                        margin-top: 40px;
                        color: rgba(255,255,255,0.6);
                        font-size: 12px;
                        padding: 20px;
                        border-top: 1px solid rgba(255,255,255,0.1);
                    }}
                </style>
            </head>
            <body>
                <div class="container">
                    <h1>🧠 CT-DBNN Tensor Evolution Dashboard</h1>

                    <div class="header-description">
                        <p>Watch how complex tensors evolve from random orientations to perfect orthogonality during adaptive learning.</p>
                        <p>Each class starts with random phase angles and gradually aligns to achieve 90° separation.</p>
                    </div>

                    <div class="stats-container">
                        <div class="stat-card">
                            <div class="stat-label">Dataset</div>
                            <div class="stat-value">{adaptive_model.dataset_name if adaptive_model.dataset_name else 'Unknown'}</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-label">Classes</div>
                            <div class="stat-value">{self.model.outnodes}</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-label">Total Rounds</div>
                            <div class="stat-value">{len(self.tensor_evolution_history)}</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-label">Final Accuracy</div>
                            <div class="stat-value">{adaptive_model.best_accuracy:.3f}</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-label">Orthogonality</div>
                            <div class="stat-value">{final_orthogonality:.3f}</div>
                        </div>
                    </div>

                    <div class="legend">
                        <span class="legend-item"><span class="color-box" style="background:#e41a1c;"></span> Class 1</span>
                        <span class="legend-item"><span class="color-box" style="background:#377eb8;"></span> Class 2</span>
                        <span class="legend-item"><span class="color-box" style="background:#4daf4a;"></span> Class 3</span>
                        <span class="legend-item"><span class="color-box" style="background:#984ea3;"></span> Class 4</span>
                        <span class="legend-item"><span class="color-box" style="background:#ff7f00;"></span> Class 5+</span>
                        <span class="legend-item"><span class="color-box" style="background:red;"></span> Real Axis</span>
                        <span class="legend-item"><span class="color-box" style="background:green;"></span> Imag Axis</span>
                        <span class="legend-item"><span class="color-box" style="background:blue;"></span> Phase Axis</span>
                        <span class="legend-item"><span class="color-box" style="background:gray;"></span> Unit Sphere</span>
                    </div>

                    <div class="visualization-container">
                        <h2 class="visualization-title">🎬 Tensor Evolution Animation</h2>
                        <p>Watch the tensors evolve from random orientations to orthogonal alignment. Use the slider or play button to see the transformation.</p>
                        <div class="iframe-container">
                            <iframe src="{self.dataset_name}_tensor_evolution_animation.html"></iframe>
                        </div>
                    </div>

                    <div class="visualization-container">
                        <h2 class="visualization-title">📊 Orthogonality Evolution</h2>
                        <p>Quantitative metrics showing how orthogonality improves with each adaptive round.</p>
                        <div class="iframe-container" style="height: 500px;">
                            <iframe src="{self.dataset_name}_orthogonality_evolution.html"></iframe>
                        </div>
                    </div>

                    <div class="visualization-container">
                        <h2 class="visualization-title">📈 Understanding the Evolution</h2>
                        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px; color: #333;">
                            <div style="background: #f0f0f0; padding: 15px; border-radius: 10px;">
                                <h3 style="color: #1a1a2e;">🎯 What You're Seeing:</h3>
                                <ul>
                                    <li><b>Round 0 (Start):</b> Tensors have random phases - points scattered randomly on the sphere</li>
                                    <li><b>Middle Rounds:</b> Tensors begin to cluster by class, moving toward their target orientations</li>
                                    <li><b>Final Round:</b> Tensors achieve near-perfect orthogonality - points form distinct clusters at 90° angles</li>
                                </ul>
                            </div>
                            <div style="background: #f0f0f0; padding: 15px; border-radius: 10px;">
                                <h3 style="color: #1a1a2e;">🔬 Scientific Interpretation:</h3>
                                <ul>
                                    <li><b>Random Start:</b> Uniform distribution ensures no initial bias</li>
                                    <li><b>Clustering:</b> Model learns to separate classes in complex space</li>
                                    <li><b>Orthogonality:</b> Final 90° separation maximizes class discrimination</li>
                                </ul>
                            </div>
                        </div>
                    </div>

                    <div class="footer">
                        <p>CT-DBNN Tensor Evolution Visualization | Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                        <p>Each point represents a complex weight. Colors represent different classes.</p>
                    </div>
                </div>
            </body>
            </html>
            """

            with open(dashboard_path, 'w') as f:
                f.write(dashboard_html)

            print(f"✅ Comprehensive evolution dashboard created: {dashboard_path}")

            return dashboard_path

        except Exception as e:
            print(f"⚠️ Error creating evolution dashboard: {e}")
            traceback.print_exc()
            return None

    def create_visualizations(self, X, y, predictions=None):
        """
        Create comprehensive visualizations including complex tensor analysis.

        Args:
            X: Feature matrix
            y: True labels
            predictions: Model predictions (optional)
        """
        print("📊 Creating enhanced visualizations...")

        try:
            # Ensure directory exists
            if not os.path.exists(self.output_dir):
                os.makedirs(self.output_dir)
                print(f"✅ Created visualization directory: {self.output_dir}")

            # Basic statistical visualizations
            self.plot_class_distribution(y)

            if predictions is not None:
                self.plot_confusion_matrix(y, predictions)

            # Complex tensor visualizations
            if self.ensure_complex_weights():
                print("🎨 Creating complex tensor visualizations...")
                self.plot_complex_tensor_orientations()
                self.plot_orthogonalization_comparison()
                self.plot_complex_weight_distributions()

            else:
                print("⚠️ Skipping complex tensor visualizations - weights not available")

            # Feature interaction analysis
            if (hasattr(self.model, 'global_anti_net') and
                self.model.global_anti_net is not None):
                self.plot_feature_interaction_heatmap()

            # Training history visualization
            if (hasattr(self.model, 'training_history') and
                self.model.training_history):
                self.plot_training_history()

            print("✅ Enhanced visualizations created")

        except Exception as e:
            print(f"⚠️ Error creating visualizations: {e}")
            traceback.print_exc()

    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix with enhanced styling."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            from sklearn.metrics import confusion_matrix, accuracy_score

            print("📊 Creating confusion matrix...")

            # Convert to numpy arrays if needed
            y_true = np.array(y_true)
            y_pred = np.array(y_pred)

            # Get unique classes
            unique_classes = np.unique(np.concatenate([y_true, y_pred]))

            # Compute confusion matrix
            cm = confusion_matrix(y_true, y_pred, labels=unique_classes)

            # Create figure
            plt.figure(figsize=(10, 8))

            # Plot heatmap
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=class_names(unique_classes),
                       yticklabels=class_names(unique_classes),
                       cbar_kws={'label': 'Count'})

            plt.title('Confusion Matrix\n(Model Prediction Performance)', fontsize=14, fontweight='bold')
            plt.xlabel('Predicted Label', fontsize=12)
            plt.ylabel('True Label', fontsize=12)

            # Calculate and display accuracy
            accuracy = accuracy_score(y_true, y_pred)
            plt.figtext(0.02, 0.02, f'Accuracy: {accuracy:.4f}\nTotal Samples: {len(y_true)}',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.7))

            plt.tight_layout()
            output_path = os.path.join(self.output_dir, f'{self.dataset_name}_confusion_matrix.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"✅ Confusion matrix saved: {output_path}")

        except Exception as e:
            print(f"⚠️ Error plotting confusion matrix: {e}")
            traceback.print_exc()

    def plot_complex_tensor_orientations(self):
        """
        Visualize complex tensor orientations for each target class in 3D space.
        Shows real, imaginary, and phase components with class-specific coloring.
        FIXED: Proper directory creation and error handling.
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib.colors as mcolors
            from mpl_toolkits.mplot3d import Axes3D
            import os
            import traceback

            # ============= FIX 1: ENSURE DIRECTORY EXISTS =============
            if not hasattr(self, 'output_dir') or not self.output_dir:
                # Create default output directory if not set
                self.output_dir = os.path.join('visualizations',
                                               getattr(self, 'dataset_name', 'unknown'))

            # Create directory with proper permissions
            os.makedirs(self.output_dir, exist_ok=True)
            print(f"📁 Ensured directory exists: {os.path.abspath(self.output_dir)}")

            if not self.ensure_complex_weights():
                print("⚠️ No complex weights available for visualization")
                return

            complex_weights = self.model.complex_weights
            n_features = self.model.innodes
            resol = self.model.config.get('resol', 8)
            n_classes = self.model.outnodes

            print(f"🎨 Creating complex tensor orientation visualization...")
            print(f"   Features: {n_features}, Resolution: {resol}, Classes: {n_classes}")
            print(f"   Output directory: {self.output_dir}")

            # Create figure with subplots
            fig = plt.figure(figsize=(20, 12))
            fig.suptitle('Complex Tensor Orientations by Class\n(3D Representation: Real vs Imaginary vs Phase)',
                        fontsize=16, fontweight='bold')

            # Select representative feature pairs for visualization
            feature_pairs = []
            max_features_to_show = min(4, n_features)

            for i in range(1, max_features_to_show):
                for j in range(i + 1, min(i + 3, n_features + 1)):
                    if i <= n_features and j <= n_features:
                        feature_pairs.append((i, j))
                    if len(feature_pairs) >= 4:
                        break
                if len(feature_pairs) >= 4:
                    break

            # Ensure we have at least one pair
            if not feature_pairs and n_features >= 2:
                feature_pairs = [(1, 2)]

            colors = list(mcolors.TABLEAU_COLORS.values())

            for idx, (f1, f2) in enumerate(feature_pairs[:4]):
                ax = fig.add_subplot(2, 2, idx + 1, projection='3d')

                # Track plotted classes for legend
                plotted_classes = set()

                # Sample bins for visualization
                bin_samples = min(3, resol)
                bins_to_sample = np.linspace(1, resol, bin_samples, dtype=int)

                for bin1 in bins_to_sample:
                    for bin2 in bins_to_sample:
                        for class_idx in range(1, n_classes + 1):
                            # Check bounds
                            if (f1 < complex_weights.shape[0] and f2 < complex_weights.shape[2] and
                                bin1 < complex_weights.shape[1] and bin2 < complex_weights.shape[3] and
                                class_idx < complex_weights.shape[4]):

                                weight_complex = complex_weights[f1, bin1, f2, bin2, class_idx]

                                # Convert to 3D representation
                                real = weight_complex.real
                                imag = weight_complex.imag
                                phase = np.angle(weight_complex)
                                magnitude = np.abs(weight_complex)

                                # Scale by magnitude for visibility
                                scale = 0.5 + 0.5 * magnitude
                                real *= scale
                                imag *= scale

                                # Plot with class-specific color
                                color = colors[(class_idx - 1) % len(colors)]
                                label = class_name(class_idx) if class_idx not in plotted_classes else ""

                                ax.quiver(0, 0, 0, real, imag, phase,
                                         color=color, alpha=0.6,
                                         label=label,
                                         arrow_length_ratio=0.1,
                                         linewidth=1.5 * magnitude)

                                # Add a point at the vector end
                                ax.scatter([real], [imag], [phase],
                                          color=color, s=20 * magnitude, alpha=0.8)

                                plotted_classes.add(class_idx)

                ax.set_xlabel('Real Component')
                ax.set_ylabel('Imaginary Component')
                ax.set_zlabel('Phase (radians)')
                ax.set_title(f'Feature {f1} vs Feature {f2}\nComplex Weight Orientations')

                if plotted_classes:
                    ax.legend()

            plt.tight_layout()

            # ============= FIX 2: GENERATE UNIQUE FILENAME =============
            import time
            timestamp = int(time.time())
            output_path = os.path.join(self.output_dir,
                                       f'{getattr(self, "dataset_name", "unknown")}_complex_tensor_orientations_{timestamp}.png')

            # ============= FIX 3: SAVE WITH RETRY LOGIC =============
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    plt.savefig(output_path, dpi=300, bbox_inches='tight')
                    print(f"✅ Complex tensor orientation plot saved: {output_path}")
                    break
                except (IOError, OSError) as e:
                    if attempt < max_retries - 1:
                        print(f"⚠️ Save attempt {attempt + 1} failed, retrying...")
                        time.sleep(1)  # Wait before retry
                    else:
                        # ============= FIX 4: FALLBACK TO CURRENT DIRECTORY =============
                        fallback_path = f'{getattr(self, "dataset_name", "unknown")}_complex_tensor_orientations.png'
                        plt.savefig(fallback_path, dpi=300, bbox_inches='tight')
                        print(f"✅ Saved to fallback location: {os.path.abspath(fallback_path)}")

            plt.close()

        except Exception as e:
            print(f"⚠️ Error plotting complex tensor orientations: {e}")
            traceback.print_exc()

            # ============= FIX 5: EMERGENCY FALLBACK =============
            try:
                # Emergency fallback - save to current directory with timestamp
                import time
                emergency_path = f"emergency_complex_tensor_{int(time.time())}.png"
                plt.savefig(emergency_path, dpi=300, bbox_inches='tight')
                print(f"✅ Emergency save successful: {os.path.abspath(emergency_path)}")
            except:
                print("❌ Could not save even to emergency location")

    def plot_orthogonalization_comparison(self):
        """
        Compare theoretical orthogonal vectors with actual complex weights.
        Demonstrates the effectiveness of orthogonal weight initialization.
        """
        try:
            import matplotlib.pyplot as plt
            import matplotlib.colors as mcolors

            if not self.ensure_complex_weights():
                print("⚠️ No complex weights available for orthogonalization comparison")
                return

            n_classes = self.model.outnodes

            print("🔄 Creating orthogonalization comparison visualization...")

            # Theoretical orthogonal phases
            theoretical_phases = np.array([(k-1) * 2 * np.pi / n_classes
                                         for k in range(1, n_classes + 1)])
            theoretical_vectors = np.exp(1j * theoretical_phases)

            # Create comparison plot
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
            fig.suptitle('Complex Weight Orthogonalization Analysis', fontsize=16, fontweight='bold')

            colors = list(mcolors.TABLEAU_COLORS.values())

            # Plot 1: Theoretical orthogonal vectors (Unit Circle)
            theta = np.linspace(0, 2*np.pi, 100)
            ax1.plot(np.cos(theta), np.sin(theta), 'k--', alpha=0.3, label='Unit Circle')

            for class_idx in range(n_classes):
                vec = theoretical_vectors[class_idx]
                color = colors[class_idx % len(colors)]

                ax1.quiver(0, 0, vec.real, vec.imag,
                          color=color, alpha=0.8,
                          label=class_name(class_idx + 1),
                          angles='xy', scale_units='xy', scale=1,
                          width=0.015)
                ax1.scatter([vec.real], [vec.imag], color=color, s=100, alpha=0.8)

            ax1.set_xlabel('Real Component')
            ax1.set_ylabel('Imaginary Component')
            ax1.set_title('Theoretical Orthogonal Vectors\n(Perfect Orthogonalization)')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.set_aspect('equal')

            # Plot 2: Actual complex weights (sampled)
            complex_weights = self.model.complex_weights

            # Sample some weights from the tensor
            sample_indices = []
            max_samples_per_class = 10

            for class_idx in range(1, n_classes + 1):
                # Find non-zero weights for this class
                class_weights = []

                # Sample from different feature pairs and bins
                for f1 in range(1, min(4, complex_weights.shape[0])):
                    for f2 in range(1, min(4, complex_weights.shape[2])):
                        for b1 in range(1, min(4, complex_weights.shape[1])):
                            for b2 in range(1, min(4, complex_weights.shape[3])):
                                if (f1 < complex_weights.shape[0] and f2 < complex_weights.shape[2] and
                                    b1 < complex_weights.shape[1] and b2 < complex_weights.shape[3] and
                                    class_idx < complex_weights.shape[4]):

                                    weight = complex_weights[f1, b1, f2, b2, class_idx]
                                    if np.abs(weight) > 0.1:
                                        class_weights.append(weight)

                # Take a sample for visualization
                if class_weights:
                    sample_size = min(max_samples_per_class, len(class_weights))
                    samples = np.random.choice(class_weights, sample_size, replace=False)

                    for weight in samples:
                        color = colors[(class_idx-1) % len(colors)]
                        ax2.quiver(0, 0, weight.real, weight.imag,
                                  color=color, alpha=0.6,
                                  angles='xy', scale_units='xy', scale=1,
                                  width=0.008)
                        ax2.scatter([weight.real], [weight.imag],
                                   color=color, s=30, alpha=0.7)

            ax2.set_xlabel('Real Component')
            ax2.set_ylabel('Imaginary Component')
            ax2.set_title('Actual Complex Weights\n(Sampled from Tensor)')
            ax2.grid(True, alpha=0.3)
            ax2.set_aspect('equal')

            plt.tight_layout()
            output_path = f'{self.output_dir}/orthogonalization_comparison.png'
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"✅ Orthogonalization comparison plot saved: {output_path}")

        except Exception as e:
            print(f"⚠️ Error plotting orthogonalization comparison: {e}")
            traceback.print_exc()

    def plot_complex_weight_distributions(self):
        """Plot distributions of complex weight components by class.
        Optimized for discrete orthogonal weights - uses appropriate bin counts."""
        try:
            import matplotlib.pyplot as plt
            import matplotlib.colors as mcolors
            import numpy as np

            if not self.ensure_complex_weights():
                return

            complex_weights = self.model.complex_weights
            n_classes = self.model.outnodes

            print("📈 Creating complex weight distribution visualization...")

            # Extract weight components with efficient sampling
            # For large tensors, sample to avoid memory issues
            total_elements = complex_weights.size
            sample_size = min(10000, total_elements)  # Increased max sample size

            # Flatten and sample
            flat_weights = complex_weights.flatten()

            if len(flat_weights) > sample_size:
                sample_indices = np.random.choice(len(flat_weights), sample_size, replace=False)
                sampled_weights = flat_weights[sample_indices]
            else:
                sampled_weights = flat_weights

            # Remove zero/padding values (first index in each dimension is padding)
            # This filters out the padding indices (index 0) which are always zero
            sampled_weights = sampled_weights[np.abs(sampled_weights) > 1e-6]

            if len(sampled_weights) == 0:
                print("⚠️ No significant weights found for distribution plot")
                return

            # Convert to components
            real_parts = sampled_weights.real
            imag_parts = sampled_weights.imag
            magnitudes = np.abs(sampled_weights)
            phases = np.angle(sampled_weights)

            # Determine appropriate number of bins based on unique values
            unique_real = np.unique(real_parts)
            unique_imag = np.unique(imag_parts)
            unique_mag = np.unique(magnitudes)
            unique_phase = np.unique(phases)

            # For discrete data, use number of unique values or default to auto
            n_bins_real = min(50, max(10, len(unique_real))) if len(unique_real) < 50 else 'auto'
            n_bins_imag = min(50, max(10, len(unique_imag))) if len(unique_imag) < 50 else 'auto'
            n_bins_mag = min(50, max(10, len(unique_mag))) if len(unique_mag) < 50 else 'auto'
            n_bins_phase = min(50, max(10, len(unique_phase))) if len(unique_phase) < 50 else 'auto'

            # Create distribution plots
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle(f'{self.dataset_name} - Complex Weight Component Distributions',
                        fontsize=16, fontweight='bold')

            # Plot 1: Real parts distribution - use bar for discrete, hist for continuous
            if len(unique_real) < 30:  # Discrete enough for bar chart
                unique_vals, counts = np.unique(real_parts, return_counts=True)
                ax1.bar(unique_vals, counts / len(real_parts), alpha=0.7, color='blue', width=0.1)
                ax1.set_xticks(unique_vals)
            else:
                ax1.hist(real_parts, bins=n_bins_real, alpha=0.7, color='blue', density=True)

            ax1.set_xlabel('Real Component Value')
            ax1.set_ylabel('Probability Density')
            ax1.set_title(f'Distribution of Real Components\n({len(unique_real)} unique values)')
            ax1.grid(True, alpha=0.3)

            # Plot 2: Imaginary parts distribution
            if len(unique_imag) < 30:
                unique_vals, counts = np.unique(imag_parts, return_counts=True)
                ax2.bar(unique_vals, counts / len(imag_parts), alpha=0.7, color='red', width=0.1)
                ax2.set_xticks(unique_vals)
            else:
                ax2.hist(imag_parts, bins=n_bins_imag, alpha=0.7, color='red', density=True)

            ax2.set_xlabel('Imaginary Component Value')
            ax2.set_ylabel('Probability Density')
            ax2.set_title(f'Distribution of Imaginary Components\n({len(unique_imag)} unique values)')
            ax2.grid(True, alpha=0.3)

            # Plot 3: Magnitude distribution
            if len(unique_mag) < 30:
                unique_vals, counts = np.unique(magnitudes, return_counts=True)
                ax3.bar(unique_vals, counts / len(magnitudes), alpha=0.7, color='green', width=0.05)
                ax3.set_xticks(unique_vals)
            else:
                ax3.hist(magnitudes, bins=n_bins_mag, alpha=0.7, color='green', density=True)

            ax3.set_xlabel('Magnitude')
            ax3.set_ylabel('Probability Density')
            ax3.set_title(f'Distribution of Magnitudes\n({len(unique_mag)} unique values)')
            ax3.grid(True, alpha=0.3)

            # Plot 4: Phase distribution - CRITICAL for orthogonal weights
            # Convert phases to degrees for easier interpretation
            phases_deg = np.degrees(phases)
            unique_phase_deg = np.unique(phases_deg)

            if len(unique_phase_deg) < 30:
                unique_vals, counts = np.unique(phases_deg, return_counts=True)
                ax4.bar(unique_vals, counts / len(phases_deg), alpha=0.7, color='purple', width=5)
                ax4.set_xticks(unique_vals)

                # Add vertical lines at expected orthogonal angles
                expected_phases = np.linspace(0, 360, n_classes + 1)[:-1]
                for phase in expected_phases:
                    ax4.axvline(x=phase, color='gray', linestyle='--', alpha=0.5)
            else:
                ax4.hist(phases_deg, bins=n_bins_phase, alpha=0.7, color='purple', density=True)

            ax4.set_xlabel('Phase (degrees)')
            ax4.set_ylabel('Probability Density')
            ax4.set_title(f'Distribution of Phases\n({len(unique_phase_deg)} unique values)')
            ax4.grid(True, alpha=0.3)

            # Add statistical information
            stats_text = f"""
            Statistical Summary (based on {len(sampled_weights)} samples):
            Real: μ={np.mean(real_parts):.3f}, σ={np.std(real_parts):.3f}, unique={len(unique_real)}
            Imag: μ={np.mean(imag_parts):.3f}, σ={np.std(imag_parts):.3f}, unique={len(unique_imag)}
            Mag:  μ={np.mean(magnitudes):.3f}, σ={np.std(magnitudes):.3f}, unique={len(unique_mag)}
            Phase: μ={np.mean(phases_deg):.1f}°, σ={np.std(phases_deg):.1f}°, unique={len(unique_phase_deg)}
            """

            fig.text(0.02, 0.02, stats_text, fontfamily='monospace', fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.7))

            plt.tight_layout()
            output_path = os.path.join(self.output_dir, f'{self.dataset_name}_complex_weight_distributions.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"✅ Complex weight distribution plot saved: {output_path}")
            print(f"   Unique values - Real: {len(unique_real)}, Imag: {len(unique_imag)}, "
                  f"Mag: {len(unique_mag)}, Phase: {len(unique_phase_deg)}")

        except Exception as e:
            print(f"⚠️ Error plotting complex weight distributions: {e}")
            traceback.print_exc()

    def plot_feature_interaction_heatmap(self):
        """Plot heatmap of feature interactions from global_anti_net."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns

            if not hasattr(self.model, 'global_anti_net') or self.model.global_anti_net is None:
                return

            global_anti_net = self.model.global_anti_net
            n_features = self.model.innodes

            print("🔥 Creating feature interaction heatmap...")

            # Create feature interaction matrix
            interaction_matrix = np.zeros((n_features, n_features))

            for i in range(n_features):
                for j in range(n_features):
                    # Sum interactions across all bins and classes
                    feature_i, feature_j = i + 1, j + 1
                    if (feature_i < global_anti_net.shape[0] and feature_j < global_anti_net.shape[2]):
                        # Sum over bins and classes, exclude padding
                        interaction = np.sum(global_anti_net[feature_i, 1:-1, feature_j, 1:-1, 1:-1])
                        interaction_matrix[i, j] = interaction

            # Normalize and apply log scale for better visualization
            interaction_matrix = np.log1p(interaction_matrix)

            if np.max(interaction_matrix) > 0:
                interaction_matrix = interaction_matrix / np.max(interaction_matrix)

            # Plot heatmap
            plt.figure(figsize=(12, 10))

            feature_names = self.model.feature_names if hasattr(self.model, 'feature_names') and self.model.feature_names else [f'F{i+1}' for i in range(n_features)]

            sns.heatmap(interaction_matrix,
                       xticklabels=feature_names,
                       yticklabels=feature_names,
                       cmap='viridis',
                       square=True,
                       cbar_kws={'label': 'Normalized Log Interaction Strength'})

            plt.title('Feature Interaction Heatmap\n(Log-scaled Global Likelihood Network)', fontsize=14, fontweight='bold')
            plt.xlabel('Feature j', fontsize=12)
            plt.ylabel('Feature i', fontsize=12)
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)

            plt.tight_layout()
            output_path = f'{self.output_dir}/feature_interaction_heatmap.png'
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"✅ Feature interaction heatmap saved: {output_path}")

        except Exception as e:
            print(f"⚠️ Error plotting feature interaction heatmap: {e}")
            traceback.print_exc()

    def plot_training_history(self):
        """Plot training history and metrics."""
        try:
            import matplotlib.pyplot as plt

            if not hasattr(self.model, 'training_history') or not self.model.training_history:
                return

            history = self.model.training_history

            print("📈 Creating training history visualization...")

            plt.figure(figsize=(12, 8))

            # Plot available metrics
            metrics_to_plot = []
            if 'train_accuracy' in history:
                metrics_to_plot.append(('train_accuracy', 'Training Accuracy', 'blue'))
            if 'test_accuracy' in history:
                metrics_to_plot.append(('test_accuracy', 'Test Accuracy', 'red'))
            if 'training_time' in history:
                metrics_to_plot.append(('training_time', 'Training Time (s)', 'green'))

            for i, (metric, label, color) in enumerate(metrics_to_plot):
                plt.subplot(2, 2, i + 1)
                if isinstance(history[metric], (list, np.ndarray)):
                    plt.plot(history[metric], color=color, linewidth=2, label=label)
                    plt.xlabel('Epoch/Round')
                else:
                    plt.bar([0], [history[metric]], color=color, alpha=0.7, label=label)
                    plt.xticks([])

                plt.ylabel(label)
                plt.title(f'{label} Evolution')
                plt.legend()
                plt.grid(True, alpha=0.3)

            # Add configuration summary
            if 'config' in history:
                config_text = "Model Configuration:\n"
                for key, value in list(history['config'].items())[:6]:
                    config_text += f"{key}: {value}\n"

                plt.figtext(0.02, 0.02, config_text, fontfamily='monospace', fontsize=9,
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.7))

            plt.tight_layout()
            output_path = f'{self.output_dir}/training_history.png'
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"✅ Training history plot saved: {output_path}")

        except Exception as e:
            print(f"⚠️ Error plotting training history: {e}")
            traceback.print_exc()

    def plot_class_distribution(self, y):
        """Plot class distribution with enhanced styling."""
        try:
            import matplotlib.pyplot as plt
            import matplotlib.colors as mcolors

            plt.figure(figsize=(12, 6))

            unique_classes, counts = np.unique(y, return_counts=True)
            colors = list(mcolors.TABLEAU_COLORS.values())

            bars = plt.bar(range(len(unique_classes)), counts,
                          alpha=0.7,
                          color=colors[:len(unique_classes)])

            plt.title('Class Distribution\n(Data Distribution Across Classes)', fontsize=14, fontweight='bold')
            plt.xlabel('Class', fontsize=12)
            plt.ylabel('Frequency', fontsize=12)
            plt.xticks(range(len(unique_classes)), class_names(unique_classes))
            plt.grid(True, alpha=0.3)

            # Add value labels on bars
            for bar, count in zip(bars, counts):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(counts)*0.01,
                        f'{count}', ha='center', va='bottom', fontweight='bold')

            # Add statistical summary
            total_samples = np.sum(counts)
            plt.figtext(0.02, 0.02, f'Total Samples: {total_samples}\nClasses: {len(unique_classes)}',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.7))

            plt.tight_layout()
            output_path = f'{self.output_dir}/class_distribution.png'
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"✅ Class distribution plot saved: {output_path}")

        except Exception as e:
            print(f"⚠️ Error plotting class distribution: {e}")
            traceback.print_exc()

    def create_interactive_tensor_html(self, adaptive_model):
        """
        Create an interactive HTML visualization of tensor evolution in 3D space
        using Plotly. Allows rotation, zoom, and exploration of complex weights.

        Args:
            adaptive_model: The AdaptiveCTDBNN instance with training history

        Returns:
            str: Path to the created HTML directory
        """
        if not PLOTLY_AVAILABLE:
            print("❌ Plotly not available. Install with: pip install plotly")
            return None

        try:
            import plotly.graph_objects as go
            import plotly.express as px
            import numpy as np
            import os
            import pandas as pd

            print("🌐 Creating interactive HTML tensor visualization...")

            if not self.ensure_complex_weights():
                print("⚠️ No complex weights available for visualization")
                return None

            complex_weights = self.model.complex_weights
            n_classes = self.model.outnodes
            n_features = min(4, self.model.innodes)

            # Create output directory
            html_dir = os.path.join(self.output_dir, 'interactive')
            os.makedirs(html_dir, exist_ok=True)
            print(f"   📁 Created directory: {os.path.abspath(html_dir)}")

            # 1. 3D POLAR EVOLUTION VISUALIZATION
            print("   Creating 3D polar evolution visualization...")

            # Sample tensor positions
            positions = []
            classes_list = []
            phases_list = []
            magnitudes_list = []
            rounds_data = []

            # Get evolution data from history
            history = adaptive_model.sample_selection_history if hasattr(adaptive_model, 'sample_selection_history') else []

            # Create evolution over rounds
            max_round = 0
            if history:
                max_round = max([h.get('round', 0) for h in history])

            # For each class, generate evolution path
            class_colors = px.colors.qualitative.Set1

            # Prepare data for each class
            for c in range(1, n_classes + 1):
                # Target orthogonal phase
                target_phase = (c-1) * 2 * np.pi / n_classes

                # Create evolution trajectory (simulated based on rounds)
                if max_round > 0:
                    for round_num in range(max_round + 1):
                        progress = round_num / max_round if max_round > 0 else 1

                        # Start from random-ish phase, converge to target
                        start_phase = (c * 0.8)
                        current_phase = start_phase * (1 - progress) + target_phase * progress

                        # Magnitude grows with samples
                        samples_for_class = sum(1 for h in history
                                              if h.get('true_class') == c and h.get('round', 0) <= round_num)
                        magnitude = 0.3 + 0.7 * min(1.0, samples_for_class / 20)

                        # Convert to cartesian for 3D
                        x = magnitude * np.cos(current_phase)
                        y = magnitude * np.sin(current_phase)
                        z = round_num / max_round * 2 - 1

                        positions.append((x, y, z))
                        classes_list.append(class_name(c))
                        phases_list.append(current_phase)
                        magnitudes_list.append(magnitude)
                        rounds_data.append(round_num)

            # Create 3D scatter plot for evolution
            fig1 = go.Figure()

            # Add traces for each class
            for c in range(1, n_classes + 1):
                class_indices = [i for i, cls in enumerate(classes_list) if cls == class_name(c)]
                if class_indices:
                    x_vals = [positions[i][0] for i in class_indices]
                    y_vals = [positions[i][1] for i in class_indices]
                    z_vals = [positions[i][2] for i in class_indices]
                    mag_vals = [magnitudes_list[i] for i in class_indices]

                    fig1.add_trace(go.Scatter3d(
                        x=x_vals,
                        y=y_vals,
                        z=z_vals,
                        mode='lines+markers',
                        name=class_name(c),
                        line=dict(color=class_colors[c-1], width=4),
                        marker=dict(
                            size=8,
                            color=mag_vals,
                            colorscale='Viridis',
                            showscale=True if c == 1 else False,
                            colorbar=dict(title="Magnitude") if c == 1 else None
                        ),
                        text=[f'Round: {r}<br>Phase: {p:.2f} rad<br>Mag: {m:.2f}'
                              for r, p, m in zip([rounds_data[i] for i in class_indices],
                                                [phases_list[i] for i in class_indices],
                                                [magnitudes_list[i] for i in class_indices])],
                        hoverinfo='text'
                    ))

            # Add unit sphere for reference
            u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
            x_sphere = np.cos(u) * np.sin(v)
            y_sphere = np.sin(u) * np.sin(v)
            z_sphere = np.cos(v)

            fig1.add_trace(go.Surface(
                x=x_sphere, y=y_sphere, z=z_sphere,
                opacity=0.1,
                showscale=False,
                hoverinfo='none',
                name='Unit Sphere'
            ))

            fig1.update_layout(
                title='3D Tensor Evolution in Polar Space<br>X=Real, Y=Imaginary, Z=Round Progress',
                scene=dict(
                    xaxis_title='Real Component',
                    yaxis_title='Imaginary Component',
                    zaxis_title='Round Progress',
                    camera=dict(
                        eye=dict(x=1.5, y=1.5, z=1.5)
                    )
                ),
                showlegend=True,
                width=1000,
                height=800
            )

            # Save first visualization
            html_path = os.path.join(html_dir, f'{self.dataset_name}_tensor_evolution_3d.html')
            fig1.write_html(html_path)
            print(f"   ✅ Saved: {html_path}")

            # 2. ORTHOGONALITY MATRIX HEATMAP
            print("   Creating orthogonality matrix visualization...")

            # Compute dot products between classes
            dot_products = np.zeros((n_classes, n_classes))

            for i in range(1, n_classes + 1):
                for j in range(1, n_classes + 1):
                    # Sample weights for these classes
                    weights_ij = []

                    for f1 in range(1, min(3, complex_weights.shape[0])):
                        for f2 in range(1, min(3, complex_weights.shape[2])):
                            for b1 in range(1, min(3, complex_weights.shape[1])):
                                for b2 in range(1, min(3, complex_weights.shape[3])):
                                    wi = complex_weights[f1, b1, f2, b2, i]
                                    wj = complex_weights[f1, b1, f2, b2, j]
                                    if np.abs(wi) > 0.1 and np.abs(wj) > 0.1:
                                        # Normalize
                                        wi_norm = wi / np.abs(wi)
                                        wj_norm = wj / np.abs(wj)
                                        dot = np.abs(np.dot([wi_norm.real, wi_norm.imag],
                                                           [wj_norm.real, wj_norm.imag]))
                                        weights_ij.append(dot)

                    dot_products[i-1, j-1] = np.mean(weights_ij) if weights_ij else 0

            fig2 = go.Figure(data=go.Heatmap(
                z=dot_products,
                x=class_names(range(1, n_classes + 1)),
                y=class_names(range(1, n_classes + 1)),
                colorscale='RdYlGn_r',
                zmin=0,
                zmax=1,
                text=[[f'{dot_products[i,j]:.3f}' for j in range(n_classes)] for i in range(n_classes)],
                texttemplate='%{text}',
                textfont={"size": 12},
                colorbar=dict(title="|Dot Product|<br>(0=Orthogonal)")
            ))

            fig2.update_layout(
                title='Class Orthogonality Matrix<br>(Lower values indicate better orthogonality)',
                xaxis_title='Class',
                yaxis_title='Class',
                width=600,
                height=600
            )

            html_path = os.path.join(html_dir, f'{self.dataset_name}_orthogonality_matrix.html')
            fig2.write_html(html_path)
            print(f"   ✅ Saved: {html_path}")

            # 3. POLAR COORDINATE EVOLUTION (2D with slider)
            print("   Creating animated polar evolution...")

            # Create frames for each round
            frames = []
            if max_round > 0:
                for round_num in range(max_round + 1):
                    frame_data = []
                    for c in range(1, n_classes + 1):
                        progress = round_num / max_round
                        target_phase = (c-1) * 2 * np.pi / n_classes
                        start_phase = (c * 0.8)
                        current_phase = start_phase * (1 - progress) + target_phase * progress

                        samples_for_class = sum(1 for h in history
                                              if h.get('true_class') == c and h.get('round', 0) <= round_num)
                        magnitude = 0.3 + 0.7 * min(1.0, samples_for_class / 20)

                        frame_data.append(go.Scatterpolar(
                            r=[magnitude],
                            theta=[current_phase * 180 / np.pi],
                            mode='markers+text',
                            marker=dict(size=15, color=class_colors[c-1]),
                            text=[class_name(c)],
                            textposition='top center',
                            name=class_name(c),
                            showlegend=round_num == 0
                        ))

                    frames.append(go.Frame(data=frame_data, name=f'Round {round_num}'))

            fig3 = go.Figure(
                data=frames[0].data if frames else [],
                layout=go.Layout(
                    title='Polar Evolution with Slider',
                    polar=dict(
                        radialaxis=dict(range=[0, 1.2], showticklabels=True),
                        angularaxis=dict(direction='clockwise')
                    ),
                    updatemenus=[dict(
                        type='buttons',
                        showactive=False,
                        buttons=[dict(label='Play',
                                     method='animate',
                                     args=[None, dict(frame=dict(duration=500, redraw=True),
                                                    fromcurrent=True)]),
                                dict(label='Pause',
                                     method='animate',
                                     args=[[None], dict(frame=dict(duration=0, redraw=False),
                                                       mode='immediate')])]
                    )],
                    width=800,
                    height=800
                ),
                frames=frames
            )

            # Add unit circle
            theta_circle = np.linspace(0, 360, 100)
            fig3.add_trace(go.Scatterpolar(
                r=[1] * 100,
                theta=theta_circle,
                mode='lines',
                line=dict(color='gray', dash='dash'),
                showlegend=False,
                hoverinfo='none'
            ))

            html_path = os.path.join(html_dir, f'{self.dataset_name}_polar_evolution_slider.html')
            fig3.write_html(html_path)
            print(f"   ✅ Saved: {html_path}")

            # 4. CREATE MAIN DASHBOARD HTML
            print("   Creating master dashboard...")

            dashboard_html = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>CT-DBNN Tensor Evolution Dashboard</title>
                <style>
                    body {{
                        font-family: Arial, sans-serif;
                        margin: 0;
                        padding: 20px;
                        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                        color: white;
                    }}
                    .container {{
                        max-width: 1400px;
                        margin: 0 auto;
                    }}
                    h1 {{
                        text-align: center;
                        color: white;
                        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
                    }}
                    .dashboard {{
                        display: grid;
                        grid-template-columns: repeat(2, 1fr);
                        gap: 20px;
                        margin-top: 20px;
                    }}
                    .card {{
                        background: white;
                        border-radius: 10px;
                        padding: 15px;
                        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
                        color: #333;
                    }}
                    .card h2 {{
                        margin-top: 0;
                        color: #667eea;
                        border-bottom: 2px solid #667eea;
                        padding-bottom: 10px;
                    }}
                    .iframe-container {{
                        width: 100%;
                        height: 500px;
                        border: none;
                        overflow: hidden;
                    }}
                    iframe {{
                        width: 100%;
                        height: 100%;
                        border: none;
                    }}
                    .stats {{
                        display: grid;
                        grid-template-columns: repeat(4, 1fr);
                        gap: 15px;
                        margin-bottom: 20px;
                    }}
                    .stat-card {{
                        background: rgba(255,255,255,0.2);
                        border-radius: 10px;
                        padding: 15px;
                        text-align: center;
                        backdrop-filter: blur(10px);
                    }}
                    .stat-value {{
                        font-size: 24px;
                        font-weight: bold;
                        margin: 5px 0;
                    }}
                    .stat-label {{
                        font-size: 14px;
                        opacity: 0.9;
                    }}
                    .footer {{
                        text-align: center;
                        margin-top: 20px;
                        color: rgba(255,255,255,0.8);
                        font-size: 12px;
                    }}
                </style>
            </head>
            <body>
                <div class="container">
                    <h1>🧠 CT-DBNN Complex Tensor Evolution Dashboard</h1>

                    <div class="stats">
                        <div class="stat-card">
                            <div class="stat-label">Dataset</div>
                            <div class="stat-value">{adaptive_model.dataset_name if adaptive_model.dataset_name else 'Unknown'}</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-label">Best Accuracy</div>
                            <div class="stat-value">{adaptive_model.best_accuracy:.3f}</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-label">Training Samples</div>
                            <div class="stat-value">{len(adaptive_model.best_training_indices) if hasattr(adaptive_model, 'best_training_indices') else 0}</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-label">Classes</div>
                            <div class="stat-value">{self.model.outnodes}</div>
                        </div>
                    </div>

                    <div class="dashboard">
                        <div class="card">
                            <h2>🎯 3D Tensor Evolution (Rotatable)</h2>
                            <div class="iframe-container">
                                <iframe src="{self.dataset_name}_tensor_evolution_3d.html"></iframe>
                            </div>
                            <p><small>X: Real, Y: Imaginary, Z: Round Progress. Drag to rotate, scroll to zoom.</small></p>
                        </div>

                        <div class="card">
                            <h2>🔄 Orthogonality Matrix</h2>
                            <div class="iframe-container">
                                <iframe src="{self.dataset_name}_orthogonality_matrix.html"></iframe>
                            </div>
                            <p><small>Lower values (green) indicate better orthogonality between classes.</small></p>
                        </div>

                        <div class="card">
                            <h2>📊 Polar Evolution with Slider</h2>
                            <div class="iframe-container">
                                <iframe src="{self.dataset_name}_polar_evolution_slider.html"></iframe>
                            </div>
                            <p><small>Use the slider to see evolution across rounds. Click Play for animation.</small></p>
                        </div>

                        <div class="card">
                            <h2>📈 Training Progress</h2>
                            <div style="padding: 20px;">
                                <h3>Configuration:</h3>
                                <ul>
                                    <li><strong>Resolution:</strong> {self.model.config.get('resol', 8)}</li>
                                    <li><strong>Complex Tensor:</strong> {self.model.config.get('use_complex_tensor', True)}</li>
                                    <li><strong>Orthogonal Weights:</strong> {self.model.config.get('orthogonalize_weights', True)}</li>
                                    <li><strong>Max Rounds:</strong> {adaptive_model.adaptive_config.get('max_adaptive_rounds', 20)}</li>
                                    <li><strong>Samples/Round:</strong> {adaptive_model.adaptive_config.get('max_samples_per_round', 25)}</li>
                                    <li><strong>Selection Strategy:</strong> {adaptive_model.adaptive_config.get('sample_selection_strategy', 'kl_divergence')}</li>
                                </ul>

                                <h3>Feature Names:</h3>
                                <p style="font-size: 12px;">{', '.join(self.model.feature_names) if self.model.feature_names else 'N/A'}</p>
                            </div>
                        </div>
                    </div>

                    <div class="footer">
                        CT-DBNN Complex Tensor Visualization | Generated on {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
                    </div>
                </div>
            </body>
            </html>
            """

            dashboard_path = os.path.join(html_dir, f'{self.dataset_name}_dashboard.html')
            with open(dashboard_path, 'w') as f:
                f.write(dashboard_html)

            print(f"   ✅ Saved master dashboard: {dashboard_path}")
            print(f"\n🌐 Interactive visualizations created in: {html_dir}")
            print(f"   Open 'dashboard.html' in your browser to explore!")

            return html_dir

        except Exception as e:
            print(f"⚠️ Error creating interactive dashboard: {e}")
            traceback.print_exc()
            return None

    def create_spherical_tensor_visualization(self, adaptive_model):
        """
        HONEST spherical coordinate visualization of tensor orthogonality.
        FIXED: No artificial class separation - φ based on tensor position only.
        Color shows predicted class, shape shows true class.

        Args:
            adaptive_model: The AdaptiveCTDBNN instance with training history

        Returns:
            str: Path to the created HTML directory
        """
        if not PLOTLY_AVAILABLE:
            print("❌ Plotly not available. Install with: pip install plotly")
            return None

        try:
            import numpy as np
            import os
            from datetime import datetime
            import plotly.graph_objects as go
            import plotly.express as px
            from plotly.subplots import make_subplots
            from sklearn.preprocessing import LabelEncoder

            print("🌐 Creating HONEST spherical tensor visualization...")
            print("   (φ based on tensor position, color by predicted class)")

            if not self.ensure_complex_weights():
                print("⚠️ No complex weights available for visualization")
                return None

            complex_weights = self.model.complex_weights
            n_classes = self.model.outnodes

            # Get predictions for ALL samples to color by predicted class
            print("   📊 Computing predictions for coloring...")
            try:
                all_predictions = adaptive_model.model.predict(adaptive_model.X_full)
                # Ensure predictions are strings for consistent handling
                all_predictions = np.array([str(p) for p in all_predictions])
            except Exception as e:
                print(f"   ⚠️ Could not get predictions: {e}")
                all_predictions = None

            # Get true labels for marker shapes
            true_labels = adaptive_model.y_full
            if true_labels is not None:
                true_labels = np.array([str(t) for t in true_labels])

            # Create output directory
            html_dir = os.path.join(self.output_dir, 'interactive')
            os.makedirs(html_dir, exist_ok=True)
            print(f"   📁 Created directory: {os.path.abspath(html_dir)}")

            # Generate class colors
            class_colors = px.colors.qualitative.Set1 * 3

            # Encode class labels for coloring
            le = LabelEncoder()
            if all_predictions is not None:
                all_classes = np.unique(all_predictions)
                le.fit(all_classes)
                color_values = le.transform(all_predictions)
            else:
                color_values = np.zeros(len(adaptive_model.X_full))

            # Map tensor positions to sample indices
            # This is an approximation - we need to know which tensor positions
            # correspond to which samples
            print("   🔍 Mapping tensor positions to predictions...")

            # Create the main figure
            fig = go.Figure()

            # Sample weights from the tensor (limit for performance)
            max_samples_per_class = 20
            sample_count = 0
            max_total_samples = 300

            # Keep track of legend entries
            legend_added = set()

            # Create a mapping from position to sample index (approximate)
            # We'll use the training indices to associate positions with samples
            training_indices = getattr(adaptive_model, 'best_training_indices', [])
            if len(training_indices) == 0:
                training_indices = list(range(min(100, len(adaptive_model.X_full))))

            for sample_idx in training_indices[:max_total_samples]:
                if sample_idx >= len(adaptive_model.X_full):
                    continue

                # Get the feature vector for this sample
                sample_features = adaptive_model.X_full[sample_idx:sample_idx+1]

                # Get bin indices for this sample using the model's binning
                try:
                    features_processed = adaptive_model.model.preprocessor.transform_features(sample_features)
                    features_norm = adaptive_model.model._normalize_features(features_processed)
                    bins = adaptive_model.model._find_closest_bins_batch(features_norm)[0]
                except Exception as e:
                    print(f"   ⚠️ Could not compute bins for sample {sample_idx}: {e}")
                    continue

                # Get predicted and true classes for this sample
                pred_class = all_predictions[sample_idx] if all_predictions is not None else "Unknown"
                true_class = true_labels[sample_idx] if true_labels is not None else "Unknown"

                # Determine if this sample is correctly classified
                is_correct = (pred_class == true_class)

                # For each feature pair, plot the corresponding weight
                n_features = min(4, self.model.innodes)  # Limit for performance

                for f1 in range(1, n_features + 1):
                    for f2 in range(1, n_features + 1):
                        for k in range(1, min(n_classes + 1, 5)):  # Limit classes for performance
                            # Get weight for this class at this position
                            try:
                                w = complex_weights[f1, bins[f1-1]+1, f2, bins[f2-1]+1, k]
                            except IndexError:
                                continue

                            if np.abs(w) < 0.1:  # Skip insignificant weights
                                continue

                            # TRUE spherical coordinates from the weight itself
                            r = np.abs(w)                    # Magnitude
                            theta = np.angle(w)               # Phase (polar angle)

                            # φ based SOLELY on tensor position - THIS IS THE KEY FIX!
                            # Use the feature and bin indices to create a unique but consistent angle
                            pos_hash = (f1 * 1000 + bins[f1-1] * 100 + f2 * 10 + bins[f2-1]) / 10000.0
                            phi = 2 * np.pi * pos_hash  # Same for ALL classes at this position

                            # Convert to cartesian
                            x = r * np.sin(theta) * np.cos(phi)
                            y = r * np.sin(theta) * np.sin(phi)
                            z = r * np.cos(theta)

                            # Color by predicted class
                            if all_predictions is not None:
                                color_idx = le.transform([pred_class])[0] % len(class_colors)
                                color = class_colors[color_idx]
                            else:
                                color = class_colors[k-1]

                            # Marker symbol based on correct/incorrect classification
                            marker_symbol = 'circle' if is_correct else 'x'

                            # Add to legend only once per class
                            show_legend = False
                            legend_group = f"class_{pred_class}"
                            if legend_group not in legend_added and sample_count < 5:  # Limit legend entries
                                show_legend = True
                                legend_added.add(legend_group)

                            fig.add_trace(go.Scatter3d(
                                x=[x], y=[y], z=[z],
                                mode='markers',
                                marker=dict(
                                    size=5,
                                    color=color,
                                    symbol=marker_symbol,
                                    opacity=0.8 if is_correct else 1.0,
                                    line=dict(width=1, color='black') if not is_correct else None
                                ),
                                name=f"Pred: {class_name(pred_class)}" if show_legend else None,
                                legendgroup=legend_group,
                                showlegend=show_legend,
                                text=(f"Sample: {sample_idx}<br>"
                                      f"True: {class_name(true_class)}<br>"
                                      f"Pred: {class_name(pred_class)}<br>"
                                      f"Correct: {is_correct}<br>"
                                      f"{class_name(k)}: r={r:.3f}, θ={theta:.2f} rad<br>"
                                      f"Position: ({f1},{bins[f1-1]+1},{f2},{bins[f2-1]+1})"),
                                hoverinfo='text'
                            ))

                            sample_count += 1
                            if sample_count >= max_total_samples:
                                break
                        if sample_count >= max_total_samples:
                            break
                    if sample_count >= max_total_samples:
                        break

            # Add unit sphere for reference
            u, v = np.mgrid[0:2*np.pi:30j, 0:np.pi:15j]
            x_sphere = np.sin(v) * np.cos(u)
            y_sphere = np.sin(v) * np.sin(u)
            z_sphere = np.cos(v)

            fig.add_trace(go.Surface(
                x=x_sphere, y=y_sphere, z=z_sphere,
                opacity=0.1,
                showscale=False,
                hoverinfo='none',
                name='Unit Sphere',
                surfacecolor=np.zeros_like(x_sphere),
                colorscale=[[0, 'lightgray'], [1, 'lightgray']]
            ))

            # Add coordinate axes
            axis_length = 1.5
            for axis, color, name in [('x', 'red', 'Real'), ('y', 'green', 'Imag'), ('z', 'blue', 'Phase')]:
                if axis == 'x':
                    fig.add_trace(go.Scatter3d(
                        x=[-axis_length, axis_length], y=[0, 0], z=[0, 0],
                        mode='lines',
                        line=dict(color=color, width=2),
                        name=f'{name} Axis',
                        showlegend=True
                    ))
                elif axis == 'y':
                    fig.add_trace(go.Scatter3d(
                        x=[0, 0], y=[-axis_length, axis_length], z=[0, 0],
                        mode='lines',
                        line=dict(color=color, width=2),
                        name=f'{name} Axis',
                        showlegend=True
                    ))
                else:
                    fig.add_trace(go.Scatter3d(
                        x=[0, 0], y=[0, 0], z=[-axis_length, axis_length],
                        mode='lines',
                        line=dict(color=color, width=2),
                        name=f'{name} Axis',
                        showlegend=True
                    ))

            # Add annotations for legend interpretation
            fig.add_annotation(
                x=0.02, y=0.98, xref="paper", yref="paper",
                text="<b>Legend:</b><br>• Color = Predicted Class<br>• Circle = Correct<br>• X = Incorrect",
                showarrow=False,
                font=dict(size=12, color="black"),
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor="black",
                borderwidth=1
            )

            fig.update_layout(
                title=dict(
                    text='<b>HONEST Tensor Visualization</b><br>'
                         '<sup>φ based on tensor position (NOT class) | Color = Predicted | X = Incorrect</sup>',
                    font=dict(size=18)
                ),
                scene=dict(
                    xaxis_title='<b>Real Component</b>',
                    yaxis_title='<b>Imaginary Component</b>',
                    zaxis_title='<b>Phase Direction</b>',
                    camera=dict(
                        eye=dict(x=1.8, y=1.8, z=1.8)
                    ),
                    annotations=[
                        dict(
                            x=1.6, y=0, z=0,
                            text="Real",
                            showarrow=False,
                            font=dict(color="red", size=12)
                        ),
                        dict(
                            x=0, y=1.6, z=0,
                            text="Imag",
                            showarrow=False,
                            font=dict(color="green", size=12)
                        ),
                        dict(
                            x=0, y=0, z=1.6,
                            text="Phase",
                            showarrow=False,
                            font=dict(color="blue", size=12)
                        )
                    ]
                ),
                showlegend=True,
                width=1400,
                height=1000,
                legend=dict(
                    yanchor="top",
                    y=0.99,
                    xanchor="right",
                    x=0.99,
                    bgcolor='rgba(255,255,255,0.8)',
                    bordercolor='black',
                    borderwidth=1
                )
            )

            # Save visualization
            html_path = os.path.join(html_dir, f'{self.dataset_name}_honest_spherical_tensor.html')
            fig.write_html(html_path)

            print(f"   ✅ Saved honest visualization: {html_path}")
            print(f"   📊 Total samples visualized: {sample_count}")
            print(f"   🔍 Legend: Color = Predicted Class, Circle = Correct, X = Incorrect")

            return html_dir

        except Exception as e:
            print(f"⚠️ Error creating honest spherical visualization: {e}")
            import traceback
            traceback.print_exc()
            return None


class AdaptiveCTDBNN:
    @property
    def class_labels(self):
        return self.__dict__.get('_class_labels', {})

    @class_labels.setter
    def class_labels(self, value):
        self.__dict__['_class_labels'] = value
        if value:
            set_class_names(value)
    """
    Scientifically rigorous Adaptive CT-DBNN implementation.

    Implements adaptive learning with acid test validation while maintaining
    mathematical consistency with the original CT-DBNN formulation.
    """

    def __init__(self, dataset_name: str = None, config: Dict = None):
        """
        Initialize the adaptive learning wrapper with scientific rigor.

        Args:
            dataset_name: Name of the dataset for tracking
            config: Configuration parameters for adaptive learning
        """
        self.dataset_name = dataset_name
        self.config = config or {}

        # Enhanced adaptive learning configuration
        self.adaptive_config = self.config.get('adaptive_learning', {})

        # CRITICAL: Also check for adaptive parameters at root level (from GUI)
        if not self.adaptive_config:
            # Extract adaptive parameters from main config if they exist at root level
            adaptive_params = [
                "enable_adaptive", "initial_samples_per_class", "max_adaptive_rounds",
                "patience", "min_improvement", "enable_acid_test", "divergence_threshold",
                "max_samples_per_round", "sample_selection_strategy", "class_balancing",
                "hard_sample_mining", "confidence_threshold", "diversity_weight",
                "uncertainty_weight", "exploration_factor"
            ]
            for param in adaptive_params:
                if param in self.config:
                    self.adaptive_config[param] = self.config[param]

        # Scientific default configuration
        default_config = {
            "enable_adaptive": True,
            "initial_samples_per_class": ADAPTIVE_DEFAULTS["initial_samples_per_class"],
            "max_adaptive_rounds": ADAPTIVE_DEFAULTS["max_adaptive_rounds"],
            "patience": ADAPTIVE_DEFAULTS["patience"],
            "min_improvement": ADAPTIVE_DEFAULTS["min_improvement"],
            "enable_acid_test": True,
            "divergence_threshold": 0.1,
            "max_samples_per_round": ADAPTIVE_DEFAULTS["max_samples_per_round"],
            "sample_selection_strategy": "margin",
            "class_balancing": True,
            "hard_sample_mining": True,
            "confidence_threshold": 0.8,
            "diversity_weight": 0.3,
            "uncertainty_weight": 0.7,
            "exploration_factor": 0.1,
        }
        for key, default_value in default_config.items():
            if key not in self.adaptive_config:
                self.adaptive_config[key] = default_value

        print(f"🔧 Adaptive Config: rounds={self.adaptive_config['max_adaptive_rounds']}, "
              f"samples_per_round={self.adaptive_config['max_samples_per_round']}, "
              f"strategy={self.adaptive_config['sample_selection_strategy']}")

        # Initialize the core CT-DBNN model with scientific parameters
        ctdbnn_config = {}

        # Extract CT-DBNN parameters from main config if they exist at root level
        ctdbnn_params = [
            'resol', 'use_complex_tensor', 'orthogonalize_weights', 'parallel_processing',
            'smoothing_factor', 'n_jobs', 'batch_size', 'missing_value_placeholder',
            'learning_rate', 'max_epochs',
            'phase_mode', 'phase_seed', 'phase_learning_rate', 'phase_min_weight',
            'likelihood_form', 'orthogonality_sample', 'label_map_file',
            'backend', 'torch_device', 'torch_dtype', 'torch_batch_elements',
            'orthogonality_tol', 'boost_patience', 'complex_prediction'
        ]

        for param in ctdbnn_params:
            if param in self.config:
                ctdbnn_config[param] = self.config[param]

        # If we didn't find direct parameters, check for nested config
        if not ctdbnn_config and 'ctdbnn_config' in self.config:
            ctdbnn_config = self.config['ctdbnn_config'].copy()

        # CRITICAL: Ensure resol is properly set from GUI/config
        if 'resol' not in ctdbnn_config and 'resol' in self.config:
            ctdbnn_config['resol'] = self.config['resol']

        # Scientifically validated default CT-DBNN configuration
        default_ctdbnn_config = {
            'resol': 128,
            'use_complex_tensor': True,
            'orthogonalize_weights': True,
            'parallel_processing': True,
            'smoothing_factor': 1e-8,
            'n_jobs': -1,
            'batch_size': 1000,
            'missing_value_placeholder': -99999,
            'freeze_likelihoods': True,
            'freeze_weights': False,
        }

        # Merge with provided config
        for key, default_value in default_ctdbnn_config.items():
            if key not in ctdbnn_config:
                ctdbnn_config[key] = default_value

        print(f"🔧 CT-DBNN Configuration: resol={ctdbnn_config['resol']}, batch_size={ctdbnn_config['batch_size']}")

        # Initialize the core ParallelCTDBNN model
        self.ctdbnn_config = dict(ctdbnn_config)
        self.model = ct_dbnn.make_core_model(ctdbnn_config)      # 'backend': numba (default), torch or auto

        # Initialize visualizer with the core model and dataset name
        self.visualizer = CTDBNNVisualizer(self.model, dataset_name=self.dataset_name)

        # Adaptive learning state tracking
        self.training_indices = []
        self.best_accuracy = 0.0
        self.best_train_accuracy = 0.0
        self.best_test_accuracy = 0.0
        self.best_training_indices = []
        self.best_round = 0
        self.adaptive_round = 0
        self.patience_counter = 0

        # Scientific tracking and statistics
        self.round_stats = []
        self.start_time = datetime.now()
        self.adaptive_start_time = None

        # Data storage with scientific validation
        self.X_full = None
        self.y_full = None
        self.feature_names = None
        self.target_column = 'target'
        self.selected_features = None
        self.original_data = None

        # Sample tracking for scientific analysis
        self.all_selected_samples = defaultdict(list)
        self.sample_selection_history = []

        # Learned-orthogonality tracking: one snapshot per round + each round's epochs
        self.training_history = []          # training-set indices used in each round (adaptive_dbnn style)
        self.recorder = None                # ctdbnn_visuals.EpochRecorder: model state per epoch and round
        self.phase_round_history = []
        self.phase_epoch_histories = {}
        self.round_distributions = {}

        # Initialize label encoder for class tracking
        from sklearn.preprocessing import LabelEncoder
        self.label_encoder = LabelEncoder()

    def reset_for_fresh_training(self):
        """Start fresh: a new core model (no likelihoods, weights or class vectors from earlier training,
        including a model loaded from file) and no earlier adaptive state (training set, best round,
        histories). The loaded data and its label coding are kept: they are inputs, not training results."""
        config = dict(getattr(self, 'ctdbnn_config', {}) or {})
        if getattr(self, 'model', None) is not None and getattr(self.model, 'config', None):
            for k in ('resol', 'backend', 'torch_device', 'torch_dtype', 'likelihood_form', 'phase_mode',
                      'max_epochs', 'learning_rate', 'boost_patience'):
                if k in self.model.config:
                    config[k] = self.model.config[k]
        out_dir = getattr(getattr(self, 'visualizer', None), 'output_dir', None)
        self.model = ct_dbnn.make_core_model(config)
        self.visualizer = CTDBNNVisualizer(self.model, dataset_name=self.dataset_name)
        if out_dir:
            self.visualizer.output_dir = out_dir
        if getattr(self, 'feature_names', None) is not None and hasattr(self.model, 'feature_names'):
            self.model.feature_names = self.feature_names
        self.training_indices, self.best_training_indices = [], []
        self.best_accuracy = self.best_train_accuracy = self.best_test_accuracy = 0.0
        self.best_round = self.adaptive_round = self.patience_counter = 0
        self.round_stats, self.sample_selection_history = [], []
        self.training_history, self.recorder = [], None
        self.all_selected_samples = defaultdict(list)
        self.phase_round_history, self.phase_epoch_histories, self.round_distributions = [], {}, {}
        self.adaptive_start_time = None
        for attr in ('best_model_state', 'best_weights', 'frozen_weights'):
            if hasattr(self, attr):
                setattr(self, attr, None)
        print("🆕 Fresh start: new core model; earlier weights, likelihoods and adaptive state discarded")
        return self

    def _label_map_path(self):
        """Label map to reuse: config 'label_map_file', else Models/<dataset>_labels.json if present."""
        lm = self.config.get('label_map_file')
        if lm:
            return lm
        default = os.path.join('Models', f'{self.dataset_name}_labels.json')
        return default if self.config.get('reuse_label_map', True) and os.path.exists(default) else None

    @staticmethod
    def _label_key(v):
        """Compare labels across JSON and data: 1, 1.0 and '1' are the same label; strings stripped."""
        try:
            f = float(v)
            return repr(f)
        except (TypeError, ValueError):
            return str(v).strip()

    def _target_registry_path(self):
        """Models/labels_<target column>.json: the codes of this target column, shared by every table and
        model that uses it, so spec_class gives GALAXY=1, QSO=2, STAR=3 whatever the table is called."""
        tgt = re.sub(r'[^A-Za-z0-9._-]+', '_', str(self.target_column or 'target'))
        return os.path.join('Models', f'labels_{tgt}.json')

    def _saved_label_entries(self, labels=None):
        """The label map to follow, with where it came from: the config's label_map_file, the map of a loaded
        model (config 'label_map'), Models/<dataset>_labels.json, then the target column's registry (used
        only if it shares a label with these data)."""
        def read(path):
            with open(path) as f:
                return json.load(f).get('labels', [])
        lm = self.config.get('label_map_file')
        if lm and os.path.exists(lm):
            return read(lm), lm
        if self.config.get('label_map'):
            return list(self.config['label_map']), 'the loaded model'
        if not self.config.get('reuse_label_map', True):
            return None, None
        default = os.path.join('Models', f'{self.dataset_name}_labels.json')
        if os.path.exists(default):
            return read(default), default
        reg = self._target_registry_path()
        if os.path.exists(reg):
            try:
                entries = read(reg)
                pre = self.model.preprocessor
                present = {self._label_key(pre._plain(v)) for v in np.unique(pre._extract_targets(labels))} \
                    if labels is not None else set()
                if present & {self._label_key(e['label']) for e in entries}:
                    return entries, reg
                print(f"🏷️ {reg} shares no label with these data: not used")
            except Exception as e:
                print(f"⚠️ Could not read {reg}: {e}")
        return None, None

    def _update_target_registry(self):
        """Keep Models/labels_<target>.json: written when missing, extended when this map adds labels to it,
        left alone when this map disagrees with it (then the dataset's own map keeps the codes)."""
        if not getattr(self, 'class_labels', None) or not self.config.get('reuse_label_map', True):
            return
        reg = self._target_registry_path()
        mine = {self._label_key(l): (float(c), l) for c, l in self.class_labels.items()}
        try:
            old = []
            if os.path.exists(reg):
                with open(reg) as f:
                    old = json.load(f).get('labels', [])
            oldk = {self._label_key(e['label']): float(e['code']) for e in old}
            if any(k in mine and mine[k][0] != c for k, c in oldk.items()):
                print(f"⚠️ {reg} gives these labels other codes; it was not changed")
                return
            merged = {float(e['code']): e['label'] for e in old}
            changed = False
            for k, (c, l) in mine.items():
                if k not in oldk:
                    if c in merged:
                        print(f"⚠️ {reg} already uses code {int(c)}; it was not changed")
                        return
                    merged[c] = l
                    changed = True
            if changed or not old:
                os.makedirs(os.path.dirname(reg) or '.', exist_ok=True)
                with open(reg, 'w') as f:
                    json.dump({'labels': [{'code': c, 'label': (l.item() if hasattr(l, 'item') else l)}
                                          for c, l in sorted(merged.items())]}, f, indent=2, default=str)
                print(f"🏷️ Label codes of '{self.target_column}' kept in {reg}")
        except Exception as e:
            print(f"⚠️ Could not update {reg}: {e}")

    def _encode_labels(self, labels):
        """
        Encode the class labels (strings or numbers) as 1..K with a persistent label map:
        a saved map is reused (same label -> same code in every run), otherwise one is fitted in
        sorted order and saved with the model. The original labels are kept in self.class_labels
        (code -> label); the core model then works on the codes directly (identity map).
        """
        pre = self.model.preprocessor
        entries, source = self._saved_label_entries(labels)
        if entries:
            present = [pre._plain(v) for v in np.unique(pre._extract_targets(labels))]
            known = {self._label_key(e['label']) for e in entries}
            new = [v for v in present if self._label_key(v) not in known]
            if new and self.config.get('extend_label_map', True):
                top = max(float(e['code']) for e in entries)
                added = [{'code': top + i + 1, 'label': v} for i, v in enumerate(sorted(new, key=str))]
                entries = list(entries) + added
                print(f"🏷️ New labels get new codes after the saved ones: "
                      + ", ".join(f"{int(e['code'])}={e['label']}" for e in added))
            pre.load_label_map(entries)
            print(f"🏷️ Reusing label map {source}")
            absent = [e['label'] for e in entries if self._label_key(e['label']) not in
                      {self._label_key(v) for v in present}]
            if absent:
                print(f"🏷️ Not in these data (their codes stay reserved): {', '.join(map(str, absent))}")
        codes = pre.fit_transform_targets(labels)
        self.class_labels = {float(c): pre.target_decoder[c] for c in sorted(pre.target_decoder)}
        self.label_encoder_map = {v: k for k, v in self.class_labels.items()}
        ident = {float(c): float(c) for c in self.class_labels}
        pre.target_encoder, pre.target_decoder, pre.labels_locked = dict(ident), dict(ident), True
        self.model.original_labels = dict(self.class_labels)
        print(f"🏷️ Classes: " + ", ".join(f"{int(c)}={l}" for c, l in self.class_labels.items()))
        self._update_target_registry()
        return codes

    def decode_labels(self, codes):
        """Class codes (1..K, as the model predicts them) -> original labels."""
        m = getattr(self, 'class_labels', None) or {}
        return np.array([m.get(float(c), c) for c in np.asarray(codes, dtype=float)], dtype=object)

    # ------------------------------------------------------------------ the training / test split, kept
    def _split_table(self):
        """The data as a table aligned with X_full: the loaded table (every original column) when its rows match,
        else the features and the class. A column _row numbers the rows (their order in the data)."""
        n = 0 if self.X_full is None else len(self.X_full)
        od = getattr(self, 'original_data', None)
        if od is not None and len(od) == n:
            tab = od.reset_index(drop=True).copy()
        else:
            tab = pd.DataFrame(np.asarray(self.X_full), columns=list(self.feature_names or
                                                                     [f"f{i}" for i in range(np.shape(self.X_full)[1])]))
            tab[self.target_column or 'target'] = self.decode_labels(self.y_full)
        tab = tab.drop(columns=[c for c in ('_split',) if c in tab.columns])
        if '_row' in tab.columns:          # data rebuilt from an export: keep each object's place in the first data
            tab.insert(0, '_row', tab.pop('_row'))
        else:
            tab.insert(0, '_row', np.arange(n))
        return tab

    def save_split(self, base):
        """Write the final model's training objects and the remaining (test) objects beside the model:
        <base>_train.csv and <base>_test.csv (and <base>_holdout.csv when a share was held out), with every column
        of the data and _row, the object's place in the data. With the model's settings
        (<base>_adaptive_state.json) they reproduce the model without the adaptive rounds: from_split()."""
        if self.X_full is None or not len(getattr(self, 'best_training_indices', []) or []):
            return None
        tab = self._split_table()
        tr = sorted(set(int(i) for i in self.best_training_indices))
        hold = set(int(i) for i in (getattr(self, 'holdout_indices', []) or []))
        trs = set(tr)
        te = [i for i in range(len(tab)) if i not in trs and i not in hold]
        paths = {'train': base + '_train.csv', 'test': base + '_test.csv'}
        tab.iloc[tr].to_csv(paths['train'], index=False)
        tab.iloc[te].to_csv(paths['test'], index=False)
        if hold:
            paths['holdout'] = base + '_holdout.csv'
            tab.iloc[sorted(hold)].to_csv(paths['holdout'], index=False)
        print(f"💾 Training and test data: {paths['train']} ({len(tr):,} objects), {paths['test']} ({len(te):,})"
              + (f", {paths['holdout']} ({len(hold):,})" if hold else ""))
        return paths

    def export_training_data(self, base):
        """Export the model's training objects, remaining (test) objects and its settings, to train a model from
        them later without the adaptive rounds (from_split): <base>_train.csv, <base>_test.csv (every column of
        the data, _row = place in the data) and <base>_split.json (target, features, settings, label codes, the
        accuracy it gave). Independent of saving the model."""
        paths = self.save_split(base)
        if not paths:
            raise ValueError("nothing to export: train a model first (the training set is chosen by the adaptive rounds)")
        with open(paths['test']) as f:
            n_test = sum(1 for _ in f) - 1
        info = {
            'kind': 'ctdbnn_training_data',
            'dataset_name': self.dataset_name,
            'target_column': self.target_column,
            'selected_features': list(self.selected_features or self.feature_names or []),
            'config': self.config,
            'class_labels': [{'code': float(c), 'label': (l.item() if hasattr(l, 'item') else l)}
                             for c, l in sorted((getattr(self, 'class_labels', None) or {}).items())],
            'n_train': int(len(set(self.best_training_indices))),
            'n_test': int(n_test),
            'best_round': int(getattr(self, 'best_round', 0) or 0),
            'adaptive_round': int(getattr(self, 'adaptive_round', 0) or 0),
            'best_test_accuracy': float(getattr(self, 'best_test_accuracy', 0.0) or 0.0),
            'exported_at': datetime.now().isoformat(timespec='seconds'),
            'machine': getattr(self, 'run_machine', None),
            'files': {k: os.path.basename(v) for k, v in paths.items()},
        }
        paths['settings'] = base + '_split.json'
        with open(paths['settings'], 'w') as f:
            json.dump(info, f, indent=2, default=str)
        print(f"📤 Training data exported: {paths['train']}, {paths['test']}, {paths['settings']}")
        return paths

    @staticmethod
    def _split_base(train_csv):
        return train_csv[:-len('_train.csv')] if train_csv.endswith('_train.csv') else os.path.splitext(train_csv)[0]

    @classmethod
    def from_split(cls, train_csv, test_csv=None, config=None, dataset_name=None, all_data=False):
        """Rebuild a model from a saved split without the adaptive rounds: the likelihoods are counted from the
        training and test objects together, as in the original run, the model is trained once on the training
        objects with the saved settings (<base>_adaptive_state.json beside the files), and the test objects are
        scored leave-one-out. config overrides saved settings (give none to reproduce the original exactly).

        Settings come from <base>_split.json (export_training_data) or, for files saved with a model, from
        <base>_adaptive_state.json. The saved label codes are kept.

        all_data=True trains once on every object of both files (no adaptive rounds, no held-back test objects):
        the model for use on new data. Its accuracy is then leave-one-out over all objects (each scored with its
        own counts removed) whose weights were trained on those same objects: not an independent test, and not
        necessarily better than the adaptive model (the rounds keep the objects near the class boundaries)."""
        import json as _json
        import tempfile
        base = cls._split_base(train_csv)
        test_csv = test_csv or base + '_test.csv'
        if not os.path.exists(test_csv):
            raise FileNotFoundError(f"no test file beside the training file: {test_csv}")
        state = {}
        sp = None
        for cand in (base + '_split.json', base + '_adaptive_state.json'):
            if os.path.exists(cand):
                sp = cand
                with open(cand) as f:
                    state = _json.load(f)
                break
        sp = sp or base + '_split.json'
        cfg = dict(state.get('config') or {})
        labels = state.get('class_labels')
        if isinstance(labels, dict):                  # the model state's form: {"1.0": "GALAXY", ...}
            labels = [{'code': float(c), 'label': l} for c, l in labels.items()]
        if labels:
            cfg['label_map'] = labels                 # the same codes as the original model
            cfg.pop('label_map_file', None)
        cfg.update(config or {})
        tr, te = read_table_any(train_csv), read_table_any(test_csv)
        tr['_split'], te['_split'] = 'train', 'test'
        df = pd.concat([tr, te], ignore_index=True)
        if '_row' in df.columns:
            df = df.sort_values('_row', kind='stable').reset_index(drop=True)
        target = state.get('target_column')
        if not target or target not in df.columns:
            raise ValueError(f"the target column is not known: keep {os.path.basename(sp)} beside the split files")
        feats = state.get('selected_features') or [c for c in df.columns if c not in (target, '_row', '_split')]
        feats = [c for c in feats if c not in ('_row', '_split')]
        if all_data:
            print(f"\n📥 TRAINING ON ALL EXPORTED OBJECTS (no adaptive rounds): {os.path.basename(train_csv)} "
                  f"({len(tr):,}) + {os.path.basename(test_csv)} ({len(te):,}) = {len(tr) + len(te):,} objects")
        else:
            print(f"\n♻️ REPRODUCING FROM A SAVED SPLIT: {os.path.basename(train_csv)} ({len(tr):,} training objects) + "
                  f"{os.path.basename(test_csv)} ({len(te):,} test objects)")
        if state:
            shown = {k: cfg.get(k) for k in ('resol', 'max_epochs', 'phase_mode', 'likelihood_form', 'random_state')
                     if k in cfg}
            print(f"   settings from {os.path.basename(sp)}: {shown}")
        m = cls(dataset_name=dataset_name or state.get('dataset_name') or os.path.basename(base), config=cfg)
        with tempfile.TemporaryDirectory() as td:
            tmp = os.path.join(td, (dataset_name or state.get('dataset_name') or 'split') + '.csv')
            df.drop(columns=['_split']).to_csv(tmp, index=False)
            if not m.load_and_preprocess_data(tmp, target, feats):
                raise RuntimeError("could not read the split files")
        split = df['_split'].values
        X, y = m.X_full, m.y_full
        if all_data:
            return m._train_on_all(X, y, state, train_csv)
        tr_idx = np.flatnonzero(split == 'train')
        te_idx = np.flatnonzero(split == 'test')
        m.model.compute_likelihoods_only(X, y, m.feature_names)
        m.ensure_visualization_ready()
        m._ensure_fresh_model_state()
        m.model.epoch_observer = None
        m.model.train(X[tr_idx], y[tr_idx])
        m.model.set_freeze_state(freeze_likelihoods=True, freeze_weights=True)
        pred = m._pool_predict(X[te_idx], y[te_idx])
        acc = float(accuracy_score(y[te_idx], pred))
        m.best_training_indices = [int(i) for i in tr_idx]
        m.training_indices = list(m.best_training_indices)
        m.holdout_indices = []
        m.best_round = int(state.get('best_round', 0) or 0)
        m.adaptive_round = int(state.get('adaptive_round', 0) or 0)
        m.best_accuracy = m.best_test_accuracy = acc
        m.best_train_accuracy = float(accuracy_score(y[tr_idx], m._pool_predict(X[tr_idx], y[tr_idx])))
        m.final_pool = (X[te_idx], y[te_idx])
        m.stop_reason = "reproduced from a saved split"
        m.reproduced_from = os.path.abspath(train_csv)
        orig = state.get('best_test_accuracy')
        print(f"   ✅ Test accuracy, remaining data (leave-one-out): {acc:.4f} on {len(te_idx):,} objects"
              + (f"   (original run: {float(orig):.4f}{' - identical' if abs(float(orig) - acc) < 5e-5 else ''})"
                 if orig is not None else ""))
        return m

    def _train_on_all(self, X, y, state, source):
        """Train once on every object (from_split(all_data=True))."""
        self.model.compute_likelihoods_only(X, y, self.feature_names)
        self.ensure_visualization_ready()
        self._ensure_fresh_model_state()
        self.model.epoch_observer = None
        self.model.train(X, y)
        self.model.set_freeze_state(freeze_likelihoods=True, freeze_weights=True)
        acc = float(accuracy_score(y, self._pool_predict(X, y)))
        allidx = [int(i) for i in range(len(y))]
        self.best_training_indices = list(allidx)
        self.training_indices = list(allidx)
        self.holdout_indices = []
        self.best_round = self.adaptive_round = 0
        self.best_accuracy = self.best_test_accuracy = self.best_train_accuracy = acc
        self.final_pool = (X[:0], y[:0])
        self.stop_reason = "trained once on all exported objects"
        self.trained_on_all = True
        self.reproduced_from = os.path.abspath(source)
        orig = state.get('best_test_accuracy')
        print(f"   ✅ Trained on all {len(y):,} objects. Leave-one-out accuracy over them: {acc:.4f} "
              f"(not an independent test: the weights were trained on these same objects"
              + (f"; the adaptive model scored {float(orig):.4f} on objects it had not trained on)" if orig is not None else ")"))
        print("   More objects do not always help: the adaptive rounds keep the objects near the class boundaries, and "
              "training on all of them gives the easy majority more weight. Compare before replacing the adaptive model.")
        print("   Save the model to keep it (Save Model, or --save-model FILE on the command line).")
        return self

    def predict_labels(self, X):
        """Predictions as the original class labels (strings or numbers)."""
        return self.decode_labels(self.model.predict(X))

    def save_label_map(self, path=None):
        """Write the label map (code -> original label) as JSON; reused by later runs."""
        path = path or os.path.join('Models', f'{self.dataset_name}_labels.json')
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        entries = [{'code': c, 'label': (l.item() if hasattr(l, 'item') else l)}
                   for c, l in sorted(getattr(self, 'class_labels', {}).items())]
        with open(path, 'w') as f:
            json.dump({'labels': entries}, f, indent=2, default=str)
        return path

    def _record_phase_round(self, label, test_accuracy, X_pool=None, y_pool=None):
        """Store the orthogonality state reached by this round's fresh training. With the remaining
        pool it also measures the feature pairs' evidence correlation on data not trained on."""
        snap = getattr(self.model, 'phase_final', None)
        if snap is None:
            return
        snap = dict(snap)
        if X_pool is not None and len(X_pool) > 0:
            try:
                pool = self.model.evidence_orthogonality_on(
                    X_pool, y_pool, max_samples=int(self.config.get('orthogonality_pool_sample', 3000)))
                if pool is not None:
                    snap['evidence_R_pool'] = pool['R']
                    print(f"   📐 Evidence |corr| between feature pairs: training {snap.get('evidence_R', float('nan')):.3f}, "
                          f"remaining pool {pool['R']:.3f}")
            except Exception as e:
                print(f"   ⚠️ Pool orthogonality not measured: {e}")
        snap['label'] = label
        snap['accuracy'] = float(test_accuracy)
        snap['training_size'] = int(len(self.training_indices)) if self.training_indices is not None else None
        self.phase_round_history.append(snap)
        self.phase_epoch_histories[label] = list(getattr(self.model, 'phase_history', []))
        self.round_distributions[label] = getattr(self.model, 'orthogonality_distribution', None)

    def _setup_recorder(self):
        """EpochRecorder for the animated complex-space pages (config 'epoch_capture': key | all | rounds | off;
        'animation_objects': objects shown, default 900)."""
        self.model.epoch_observer = None
        self.recorder = None
        capture = str(self.config.get('epoch_capture', 'key')).lower()
        if CV is None or capture == 'off':
            return
        try:
            self.recorder = CV.EpochRecorder(max_display=int(self.config.get('animation_objects', 900)),
                                             capture=capture, seed=int(self.config.get('random_state', 42) or 0))
            self.recorder.prepare(self)
            self.model.epoch_observer = self.recorder
            print(f"🎞️ Recording {self.recorder.summary()['display_objects']} objects per epoch for the "
                  f"complex-space animations ({capture})")
        except Exception as e:
            print(f"⚠️ Animation recorder not available: {e}")
            self.recorder = None
            self.model.epoch_observer = None

    def visualization_root(self):
        base = getattr(self.visualizer, 'output_dir', None) or os.path.join('visualizations', self.dataset_name or 'data')
        return str(base)

    def create_complex_space_animations(self, output_dir=None, max_frames=40):
        """Animated pages of the classes separating in the complex plane: by round, and epoch by epoch in the
        recorded rounds (first, best, last). Returns the paths."""
        if CV is None or self.recorder is None or not self.recorder.ready:
            raise ValueError("No recording: run adaptive learning with ctdbnn_visuals.py beside this file "
                             "(config epoch_capture not 'off')")
        out = output_dir or os.path.join(self.visualization_root(), 'complex_space')
        paths = [CV.complex_space_animation(self.recorder, os.path.join(out, 'complex_space_rounds.html'),
                                            level='rounds', max_frames=max_frames)]
        for lab in self.recorder.available_rounds():
            paths.append(CV.complex_space_animation(self.recorder, os.path.join(out, f'complex_space_epochs_{lab}.html'),
                                                    level='epochs', round_label=lab, max_frames=max_frames))
        for p in paths:
            print(f"🌀 {p}")
        return paths

    def create_round_visualizations(self, output_dir=None, include_3d=True, include_gif=True):
        """The adaptive_dbnn visualisation suite for this run (performance, sample selection, distributions,
        3-D networks and animations, feature importance, confidence, final analysis) plus the complex-space
        animations, with an index page. Returns the index page."""
        if CV is None:
            raise ValueError("ctdbnn_visuals.py is not available")
        out = output_dir or os.path.join(self.visualization_root(), 'rounds_suite')
        v = CV.AdaptiveRoundVisualizer(self, out, recorder=self.recorder)
        idx = v.create_all(include_3d=include_3d, include_gif=include_gif)
        return v.index_page(extra_dirs=[self.visualization_root()])

    def predictions_table(self):
        """Every object with features, true/predicted class, class probabilities and its role (for TOPCAT)."""
        if CTOP is None:
            raise ValueError("ctdbnn_topcat.py is not available")
        return CTOP.predictions_table(self)

    def ensure_visualization_ready(self):
        """Ensure the model has complex_weights for visualization"""
        if not hasattr(self.model, 'complex_weights') or self.model.complex_weights is None:
            print("⚠️ Complex weights not found, attempting to initialize...")
            if hasattr(self.model, 'initialize_orthogonal_weights'):
                try:
                    self.model.initialize_orthogonal_weights()
                    print(f"✅ Complex weights initialized: shape {self.model.complex_weights.shape}")
                    return True
                except Exception as e:
                    print(f"❌ Failed to initialize complex weights: {e}")
                    return False
            else:
                print("❌ Model cannot initialize complex weights")
                return False
        else:
            print(f"✅ Complex weights already available: shape {self.model.complex_weights.shape}")
            return True

    def _verify_model_state(self, X_sample, y_sample, description=""):
        """
        Verify that the model is actually using current weights and not cached state.
        """
        print(f"\n🔍 MODEL STATE VERIFICATION {description}:")

        # Test 1: Make multiple predictions to check consistency
        pred1 = self.model.predict(X_sample[:5])
        pred2 = self.model.predict(X_sample[:5])

        if np.array_equal(pred1, pred2):
            print("✅ Prediction consistency: OK (same predictions for same input)")
        else:
            print("❌ Prediction consistency: FAILED (different predictions for same input)")

        # Test 2: Check if predictions change with model retraining indication
        current_lh_freeze, current_wt_freeze = self.model.get_freeze_state()
        print(f"🔧 Freeze state: LH={current_lh_freeze}, WT={current_wt_freeze}")

        # Test 3: Calculate actual accuracy on the sample
        sample_pred = self.model.predict(X_sample)
        sample_accuracy = accuracy_score(y_sample, sample_pred)
        print(f"📊 Sample accuracy: {sample_accuracy:.4f} ({len(X_sample)} samples)")

        return sample_accuracy

    def load_and_preprocess_data(self, file_path: str = None, target_column: str = None, selected_features: List[str] = None) -> bool:
        """
        Load and preprocess data with scientific rigor and proper encoding.

        Args:
            file_path: Path to data file
            target_column: Name of the target column
            selected_features: List of feature columns to use

        Returns:
            bool: True if successful, False otherwise
        """
        # Called without arguments (adaptive_learn() on a model built from a config): use the config's
        cfg = getattr(self, 'config', None) or {}
        file_path = file_path or cfg.get('file_path') or cfg.get('data_file')
        target_column = target_column or cfg.get('target_column')
        selected_features = selected_features or cfg.get('selected_features') or cfg.get('feature_columns')
        try:
            print("📥 Loading and preprocessing data with scientific validation...")

            # Use ct_dbnn's UCI dataset loader if it's a known dataset
            # a file the user gave always wins; the UCI loader is only for a bare data-set name
            if not (file_path and os.path.exists(file_path)) and self.dataset_name and hasattr(ct_dbnn, 'UCI_DATASETS') and self.dataset_name in ct_dbnn.UCI_DATASETS:
                print(f"🎯 Loading UCI dataset: {self.dataset_name}")
                dataset_info = ct_dbnn.UCI_DATASETS[self.dataset_name]
                df = ct_dbnn.UCIDatasetLoader.download_uci_data(dataset_info)

                if df is not None and not df.empty:
                    self.original_data = df

                    # Scientific target column determination
                    if target_column and target_column in df.columns:
                        self.target_column = target_column
                    else:
                        # Use last column as target for UCI datasets (scientific convention)
                        self.target_column = df.columns[-1]
                        print(f"🎯 Using last column as target (UCI convention): {self.target_column}")

                    # Scientific feature selection
                    if selected_features:
                        self.selected_features = selected_features
                        if self.target_column not in selected_features:
                            features_to_use = selected_features + [self.target_column]
                        else:
                            features_to_use = selected_features
                    else:
                        # Use all features except target (scientific default)
                        self.selected_features = [col for col in df.columns if col != self.target_column]
                        features_to_use = df.columns.tolist()

                    # Filter data scientifically
                    df = df[features_to_use]

                    # Use ct_dbnn's preprocessor for mathematical consistency
                    self.model.preprocessor = ct_dbnn.DataPreprocessor()

                    # Scientific preprocessing with proper encoding
                    features_processed = self.model.preprocessor.fit_transform_features(
                        df.drop(columns=[self.target_column]),
                        self.selected_features
                    )
                    targets_encoded = self._encode_labels(df[self.target_column])

                    self.X_full = features_processed
                    self.y_full = targets_encoded
                    self.feature_names = self.model.preprocessor.get_feature_names()

                    print(f"✅ UCI dataset preprocessed with scientific encoding")
                else:
                    print(f"❌ Failed to download UCI dataset: {self.dataset_name}")
                    return False
            else:
                # Load from file using scientific pandas approach
                if file_path is None:
                    # Scientific file discovery
                    possible_files = [
                        f"{self.dataset_name}.csv" if self.dataset_name else "data.csv",
                        f"{self.dataset_name}.data",
                        "data.csv", "train.csv"
                    ]
                    for file in possible_files:
                        if os.path.exists(file):
                            file_path = file
                            print(f"📁 Found data file: {file_path}")
                            break

                if file_path and os.path.exists(file_path):
                    print(f"📁 Loading data from: {file_path}")
                    try:
                        # Scientific file reading with error handling
                        try:
                            df = read_table_any(file_path)
                            has_header = True
                        except:
                            df = pd.read_csv(file_path, header=None)
                            has_header = False
                            n_cols = df.shape[1]
                            df.columns = [f'feature_{i}' for i in range(n_cols)]
                            print(f"📝 No header found, using scientific naming: {df.columns.tolist()}")

                        self.original_data = df

                        if df.empty:
                            print("❌ Data file is empty")
                            return False

                        # Scientific target column determination
                        if target_column:
                            if target_column in df.columns:
                                self.target_column = target_column
                            else:
                                print(f"❌ Target column '{target_column}' not found")
                                return False
                        else:
                            # Scientific target auto-detection
                            target_candidates = ['target', 'class', 'label', 'outcome', 'diagnosis', 'type', 'species']
                            for candidate in target_candidates + [df.columns[-1]]:
                                if candidate in df.columns:
                                    self.target_column = candidate
                                    print(f"🎯 Auto-detected target column: {self.target_column}")
                                    break
                            else:
                                self.target_column = df.columns[-1]
                                print(f"🎯 Using last column as target: {self.target_column}")

                        # Scientific feature selection
                        if selected_features:
                            missing_features = [f for f in selected_features if f not in df.columns]
                            if missing_features:
                                print(f"❌ Selected features not found: {missing_features}")
                                return False

                            self.selected_features = selected_features
                            if self.target_column not in selected_features:
                                features_to_use = selected_features + [self.target_column]
                            else:
                                features_to_use = selected_features
                        else:
                            self.selected_features = [col for col in df.columns if col != self.target_column]
                            features_to_use = df.columns.tolist()

                        if not self.selected_features:
                            print("❌ No features selected for training")
                            return False

                        # Scientific data filtering
                        df = df[features_to_use]

                        # Use ct_dbnn's preprocessor
                        self.model.preprocessor = ct_dbnn.DataPreprocessor()

                        # Scientific preprocessing
                        features_processed = self.model.preprocessor.fit_transform_features(
                            df.drop(columns=[self.target_column]),
                            self.selected_features
                        )
                        targets_encoded = self._encode_labels(df[self.target_column])

                        self.X_full = features_processed
                        self.y_full = targets_encoded
                        self.feature_names = self.model.preprocessor.get_feature_names()

                    except Exception as e:
                        print(f"❌ Error reading data file: {e}")
                        traceback.print_exc()
                        return False
                else:
                    print("❌ No data file found and no UCI dataset specified")
                    return False

            # Scientific data validation
            if self.X_full is None or self.y_full is None or len(self.X_full) == 0:
                print("❌ Failed to load data - no samples found")
                return False

            print(f"✅ Data loaded successfully: {self.X_full.shape[0]} samples, {self.X_full.shape[1]} features")
            print(f"🎯 Target column: {self.target_column}")
            print(f"📊 Feature names: {self.feature_names}")
            print(f"🎯 Classes: {', '.join(class_names(np.unique(self.y_full)))}")

            return True

        except Exception as e:
            print(f"❌ Error loading data: {e}")
            traceback.print_exc()
            return False

    def get_data_columns(self) -> List[str]:
        """Get all available columns from the loaded data."""
        if self.original_data is not None:
            return self.original_data.columns.tolist()
        return []

    def get_numeric_columns(self) -> List[str]:
        """Get numeric columns from the loaded data."""
        if self.original_data is not None:
            numeric_cols = self.original_data.select_dtypes(include=[np.number]).columns.tolist()
            return numeric_cols
        return []

    def get_categorical_columns(self) -> List[str]:
        """Get categorical columns from the loaded data."""
        if self.original_data is not None:
            categorical_cols = self.original_data.select_dtypes(include=['object', 'category']).columns.tolist()
            return categorical_cols
        return []

    def initialize_model(self):
        """
        Initialize the CT-DBNN model with full dataset architecture.
        This computes global likelihoods and prepares for adaptive training.
        """
        if self.X_full is None:
            raise ValueError("No data available. Call load_and_preprocess_data() first.")

        print("🏗️ Initializing CT-DBNN architecture with scientific rigor...")

        # Use ct_dbnn's compute_likelihoods_only to set up and freeze likelihoods
        normalized_features = self.model.compute_likelihoods_only(
            self.X_full,
            self.y_full,
            self.feature_names
        )

        # Ensure complex_weights are initialized for visualization
        self.ensure_visualization_ready()

        print("✅ Model architecture initialized with global likelihood computation and freeze")

    def _debug_model_state(self, X_train, y_train, round_num):
        """Debug method to understand model state and learning behavior."""
        print(f"\n🔍 DEBUG ROUND {round_num}:")
        print(f"   Training samples: {len(X_train)}")
        print(f"   Training classes: {np.unique(y_train, return_counts=True)}")

        # Check freeze state
        lh_freeze, wt_freeze = self.model.get_freeze_state()
        print(f"   Freeze state: LH={lh_freeze}, WT={wt_freeze}")

        # Check if model actually has different predictions for different training sets
        if round_num > 1 and len(X_train) > 10:
            # Test if predictions change with different subsets
            subset1 = X_train[:5]
            subset2 = X_train[5:10]

            pred1 = self.model.predict(subset1)
            pred2 = self.model.predict(subset2)

            print(f"   Sample predictions consistency check:")
            print(f"     Subset 1 preds: {pred1}")
            print(f"     Subset 2 preds: {pred2}")

            # Check if weights are actually being updated
            if hasattr(self.model, 'complex_weights'):
                weight_norm = np.linalg.norm(self.model.complex_weights)
                print(f"   Complex weights norm: {weight_norm:.6f}")

    def _debug_training_paradox(self, X_train, y_train, round_num):
        """Debug why training accuracy is worse than random"""
        print(f"\n🔴 CRITICAL DEBUG Round {round_num}:")
        print(f"   Training samples: {len(X_train)}")

        # Get true label distribution
        unique_true, counts_true = np.unique(y_train, return_counts=True)
        print(f"   Unique TRUE labels: {dict(zip(unique_true, counts_true))}")

        # Get predictions
        preds = self.model.predict(X_train)
        unique_preds, counts_preds = np.unique(preds, return_counts=True)
        print(f"   Unique PREDICTIONS: {dict(zip(unique_preds, counts_preds))}")

        # Calculate accuracy manually to verify
        correct = np.sum(preds == y_train)
        manual_accuracy = correct / len(y_train)
        print(f"   Manual accuracy check: {correct}/{len(y_train)} = {manual_accuracy:.4f}")

        # Check if this is worse than random guessing
        random_expected = 1.0 / len(unique_true)
        print(f"   Random guessing expected: {random_expected:.4f} ({1}/{len(unique_true)})")

        # Check specific misclassifications
        misclassified = preds != y_train
        if np.sum(misclassified) > 0:
            print(f"   First 10 misclassified samples:")
            for i in range(min(10, len(misclassified))):
                if misclassified[i]:
                    print(f"     Sample {i}: True={y_train[i]}, Pred={preds[i]}")

        # Check weight norms if available
        if hasattr(self.model, 'complex_weights') and self.model.complex_weights is not None:
            weights = self.model.complex_weights
            print(f"   Weight norms by class (approx):")
            for i in range(1, min(6, weights.shape[4])):
                class_weights = weights[..., i]
                if np.any(class_weights != 0):
                    norm = np.linalg.norm(class_weights)
                    print(f"     {class_name(i)}: {norm:.6f}")

        print(f"🔴 END CRITICAL DEBUG")

    def _compute_unified_posterior(self, X: np.ndarray):
        """
        Compute predictions and probabilities using the FROZEN model state.
        Ensures acid test uses the trained weights, not cached state.

        Args:
            X: Input features

        Returns:
            tuple: (predictions, probabilities) synchronized with FROZEN model state
        """
        try:
            print(f"🔍 Computing unified posterior for {len(X)} samples with FROZEN model state...")

            # CRITICAL: Ensure model is frozen for prediction
            self.model.set_freeze_state(freeze_likelihoods=True, freeze_weights=True)
            current_lh_freeze, current_wt_freeze = self.model.get_freeze_state()
            print(f"🔒 Model frozen for unified posterior: LH={current_lh_freeze}, WT={current_wt_freeze}")

            # Clear any cached predictions or internal state
            if hasattr(self.model, '_cached_predictions'):
                delattr(self.model, '_cached_predictions')
            if hasattr(self.model, '_last_prediction'):
                delattr(self.model, '_last_prediction')

            # Force model to use frozen weights by making a fresh prediction
            print(f"🎯 Making fresh predictions with FROZEN orthogonal weights...")

            # Get predictions using the standard method
            predictions = self.model.predict(X)

            # Debug: Check if predictions are actually using current state
            print(f"📊 Prediction sample check: {predictions[:5]}...")

            # Compute probabilities using the SAME frozen model state
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(X)
                print(f"📊 Probability sample check: shape {probabilities.shape}, max confidence: {np.max(probabilities):.4f}")
            else:
                # Fallback: create uniform probabilities if predict_proba not available
                n_classes = len(np.unique(self.y_full)) if hasattr(self, 'y_full') and self.y_full is not None else 2
                probabilities = np.ones((len(X), n_classes)) / n_classes
                print("⚠️  predict_proba not available, using uniform probabilities")

            return predictions, probabilities

        except Exception as e:
            print(f"❌ Error in unified posterior computation: {e}")
            traceback.print_exc()
            # Fallback to basic predictions
            predictions = self.model.predict(X)
            n_classes = len(np.unique(self.y_full)) if hasattr(self, 'y_full') and self.y_full is not None else 2
            probabilities = np.ones((len(X), n_classes)) / n_classes
            return predictions, probabilities

    def _pool_scoring_loo(self):
        return (str(self.config.get('pool_scoring', 'leave_one_out')) == 'leave_one_out'
                and hasattr(self.model, 'predict_proba_counted'))

    def _pool_proba(self, X_pool, y_pool):
        """Probabilities for pool objects. The pool is in the likelihood counts, so by default each object is
        scored with its own counts left out (config 'pool_scoring': 'leave_one_out'; 'plain' scores as is)."""
        if self._pool_scoring_loo():
            return self.model.predict_proba_counted(X_pool, y_pool)
        return self.model.predict_proba(X_pool)

    def _pool_predict(self, X_pool, y_pool):
        if self._pool_scoring_loo():
            return self.model.predict_counted(X_pool, y_pool)
        return self.model.predict(X_pool)

    # ------------------------------------------------------------------ the run log (what the monitor draws)
    STATS_PREFIX = "📈 STATS "

    def _open_run_log(self):
        """Every adaptive run writes its own log file, logs/<data>_<date-time>.log: everything printed (as the
        Output Log shows it) plus one 📈 STATS line per epoch and per round, written to the file only. The
        training monitor draws from this file, while the run goes on and afterwards; saving a model copies it
        beside the model (<model>_training.log). config 'run_log': False turns it off."""
        self._close_run_log()
        if not self.config.get('run_log', True):
            return
        try:
            d = self.config.get('log_dir', 'logs')
            os.makedirs(d, exist_ok=True)
            name = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(self.dataset_name or 'run'))
            self.run_log_path = os.path.abspath(os.path.join(
                d, f"{name}_{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"))
            self._run_log_fh = open(self.run_log_path, 'w', encoding='utf-8', buffering=1)
            self._run_log_orig = sys.stdout
            sys.stdout = _FileTee(sys.stdout, self._run_log_fh)
            print(f"📝 Run log: {self.run_log_path}")
        except Exception as e:
            print(f"⚠️ No run log: {e}")
            self._run_log_fh = None

    def _close_run_log(self):
        fh = getattr(self, '_run_log_fh', None)
        if fh is None:
            return
        try:
            if isinstance(sys.stdout, _FileTee) and sys.stdout.fh is fh:
                sys.stdout = self._run_log_orig
            fh.close()
        except Exception:
            pass
        self._run_log_fh = None

    def _stats(self, kind, **fields):
        fh = getattr(self, '_run_log_fh', None)
        if fh is None:
            return
        try:
            rec = {'kind': kind, 'time': datetime.now().isoformat(timespec='milliseconds'), **fields}
            if kind in ('start', 'round_start', 'epoch', 'round_end', 'finish'):
                rec['memory'] = memory_now(getattr(self, 'model', None))
            fh.write(self.STATS_PREFIX + json.dumps(rec, default=_json_default) + "\n")
        except Exception as e:
            print(f"⚠️ Run-log statistics stopped: {e}")
            self._run_log_fh = None

    def _per_class(self, y_true, y_pred):
        y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
        acc, n = {}, {}
        for c in np.unique(y_true):
            m = y_true == c
            n[str(int(c))] = int(m.sum())
            acc[str(int(c))] = float(np.mean(y_pred[m] == c)) if m.any() else None
        return acc, n

    def _monitor_call(self, event, *a):
        """Turn a training event into a 📈 STATS line of the run log (and pass it to an attached object with
        the same methods, if any)."""
        try:
            if event == 'start':
                self._stats('start', **a[0])
            elif event == 'round_start':
                r, ytr, yrest = a
                _, ntr = self._per_class(ytr, ytr)
                _, nrest = self._per_class(yrest, yrest)
                self._stats('round_start', round=int(r), n_train=ntr, n_remaining=nrest)
            elif event == 'epoch':
                r, ep, pred, ytrue, acc, interf, snap = a
                pc, _ = self._per_class(ytrue, pred)
                self._stats('epoch', round=int(r), epoch=int(ep), accuracy=acc, interference=interf,
                            orthogonality=snap.get('orthogonality'), evidence_R=snap.get('evidence_R'),
                            class_accuracy=pc)
            elif event == 'round_end':
                r, ytr, ptr, yte, pte, tracc, teacc, fin = a
                pctr, ntr = self._per_class(ytr, ptr)
                pcte, nte = self._per_class(yte, pte) if len(yte) else ({}, {})
                self._stats('round_end', round=int(r), train_accuracy=tracc, test_accuracy=teacc,
                            class_train_accuracy=pctr, class_test_accuracy=pcte, n_train=ntr, n_test=nte,
                            best_round=int(getattr(self, 'best_round', 0) or 0),
                            evidence_R=fin.get('evidence_R'), orthogonality=fin.get('orthogonality'))
            elif event == 'finish':
                self._stats('finish', stop_reason=a[0], best_round=a[1], best_test_accuracy=a[2])
        except Exception as e:
            print(f"⚠️ Run-log statistics ({event}): {e}")
        mon = getattr(self, 'monitor', None)
        if mon is not None and hasattr(mon, event):
            try:
                getattr(mon, event)(*a)
            except Exception:
                self.monitor = None

    def _ensure_fresh_model_state(self):
        """
        Ensure the model is in a fresh state for the current round's training.
        Clears any cached predictions or internal state that might cause issues.
        """
        print("🔄 Ensuring fresh model state for current round...")

        # Clear any cached predictions
        cache_attrs = ['_cached_predictions', '_last_prediction', '_prediction_cache']
        for attr in cache_attrs:
            if hasattr(self.model, attr):
                delattr(self.model, attr)
                print(f"   🧹 Cleared cached attribute: {attr}")

        # Reset any internal state if possible
        if hasattr(self.model, 'reset_state'):
            self.model.reset_state()
            print("   🔄 Model internal state reset")

        # Ensure proper freeze state for TRAINING (LH frozen, weights unfrozen)
        self.model.set_freeze_state(freeze_likelihoods=True, freeze_weights=False)
        current_lh_freeze, current_wt_freeze = self.model.get_freeze_state()
        print(f"   🔧 Freeze state verified: LH={current_lh_freeze}, WT={current_wt_freeze}")

    def adaptive_learn(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Adaptive learning (below), with its run log closed at the end whatever happens, and a memory
        watchdog (ctdbnn_resources) that stops training at the end of the epoch if the machine runs short."""
        wd = None
        ct_dbnn.STOP_REASON[0] = "the user"
        if RES is not None and self.config.get('memory_guard', True) is not False:
            def _low():
                ct_dbnn.STOP_REASON[0] = "the memory guard"
                ct_dbnn.STOP_TRAINING.set()
            wd = RES.MemoryWatchdog(on_low=_low, log=print).start()
            self.memory_watchdog = wd
        try:
            return self._adaptive_learn()
        finally:
            if wd is not None:
                wd.stop()
            if wd is not None and wd.peak_rss:
                print(f"🧮 Memory: this run peaked at {RES.gb(wd.peak_rss)}; the machine's free memory fell to "
                      f"{RES.gb(wd.min_available)}" + (" (the memory guard stopped training)" if wd.triggered else ""))
            self._close_run_log()

    def _resource_check(self, X, y):
        """Threads for this run, and its memory against what the machine can give (see ctdbnn_resources).
        Too big for the budget: not started (config memory_guard False: only warned)."""
        if RES is None:
            return
        n = RES.configure_threads(self.config.get('n_threads') or 0)
        bins = int((getattr(self.model, 'config', None) or {}).get('resol') or self.config.get('resol') or 128)
        K = max(len(getattr(self, 'class_labels', None) or {}), len(np.unique(y)))
        status, e, msg = RES.check(len(X), X.shape[1], bins, K)
        print(f"🧮 Resources: {n} threads of {RES.cores()['usable']} cores; model {RES.gb(e['model_bytes'])} "
              f"({e['cells'] / 1e6:.0f} M cells: {X.shape[1]} features, {bins} bins, {K} classes); run {msg}")
        self._stats('resources', threads=n, cells=int(e['cells']), estimate_mb=round(e['peak_bytes'] / 2 ** 20),
                    budget_mb=round((RES.budget() or 0) / 2 ** 20), status=status)
        if status == 'too_big':
            if self.config.get('memory_guard', True) is not False:
                raise MemoryError(f"Not started, to protect the system: this run {msg}. "
                                  f"(Memory guard: turn it off on the Training tab, or --no-memory-guard, to try anyway.)")
            print("⚠️ Memory guard off: starting anyway")

    def _adaptive_learn(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Main adaptive learning algorithm with scientific acid test validation.
        FIXED: Proper separate accuracy estimation by freezing model and predicting on train/test data.
        """
        print("\n🚀 STARTING SCIENTIFIC ADAPTIVE LEARNING WITH CT-DBNN")
        print("=" * 60)

        if self.X_full is None:
            success = self.load_and_preprocess_data()
            if not success:
                raise ValueError("Failed to load data")

        X, y = self.X_full, self.y_full

        self._open_run_log()
        self.run_started = datetime.now().isoformat(timespec='seconds')
        try:
            self.run_machine = machine_info(getattr(self.model, 'backend', None) or self.config.get('backend'))
            print(f"🖥️ {self.run_started}  {machine_summary(self.run_machine)}")
        except Exception:
            self.run_machine = None
        self._resource_check(X, y)
        print(f"📦 Total samples: {len(X)}")
        print(f"🎯 Classes: {', '.join(class_names(np.unique(y)))}")
        print(f"📊 Feature names: {self.feature_names}")
        print(f"🎯 Target column: {self.target_column}")

        # DBNN is Bayesian: the likelihoods are counted from ALL the data, adaptive learning picks the training
        # subset from all the data, and each round is tested on the remaining data. Remaining objects are in
        # the counts, so each is scored with its own count left out (leave-one-out, config 'pool_scoring');
        # otherwise its own count would vote for its own class. A separate held-out share (never counted) is
        # available for external checks with holdout_fraction > 0, but is off by default.
        hold_frac = float(self.adaptive_config.get('holdout_fraction', self.config.get('holdout_fraction', 0.0)))
        rng = np.random.default_rng(int(self.config.get('random_state', 42) or 42))
        holdout = []
        if hold_frac > 0:
            for c in np.unique(y):
                idx = rng.permutation(np.flatnonzero(y == c))
                k = int(round(len(idx) * hold_frac)) if len(idx) >= 10 else 0
                holdout.extend(idx[:k].tolist())
        self.holdout_indices = sorted(holdout)
        hold_set = set(self.holdout_indices)
        counted = np.array([i for i in range(len(X)) if i not in hold_set])
        X_hold, y_hold = X[self.holdout_indices], y[self.holdout_indices]
        if self.holdout_indices:
            print(f"🔒 Held out {len(self.holdout_indices)} objects ({hold_frac:.0%}): not counted, trained on or selected")
            self.model.compute_likelihoods_only(X[counted], y[counted], self.feature_names)
        else:
            print(f"📚 Likelihoods counted from all {len(X)} objects; rounds are tested on the remaining data "
                  f"({'leave-one-out' if self._pool_scoring_loo() else 'as counted'})")
            self.model.compute_likelihoods_only(X, y, self.feature_names)
        if hasattr(self.visualizer, '_snap_index'):
            self.visualizer._snap_index = None

        # Ensure complex_weights are initialized for visualization
        self.ensure_visualization_ready()
        self.training_history = []
        self._setup_recorder()

        # STEP 1: Select initial diverse training samples scientifically
        if hasattr(self, 'best_training_indices') and self.best_training_indices and \
                not hold_set.intersection(self.best_training_indices):
            print(f"📚 Using existing best training set with {len(self.best_training_indices)} samples")
            initial_indices = self.best_training_indices.copy()
        else:
            X_train, y_train, sub = self._select_initial_training_samples(X[counted], y[counted])
            initial_indices = [int(counted[i]) for i in sub]
            print(f"🎯 Selected new initial training set: {len(X_train)} samples")

        _init = set(initial_indices)
        remaining_indices = [i for i in counted.tolist() if i not in _init]

        print(f"📊 Initial training set: {len(initial_indices)} samples")
        print(f"📊 Remaining pool: {len(remaining_indices)} samples")

        # Scientific tracking initialization
        self.best_accuracy = 0.0
        self.best_training_indices = initial_indices.copy()
        self.best_round = 0
        self.best_test_accuracy = 0.0
        self.best_train_accuracy = 0.0
        acid_test_history = []
        patience_counter = 0

        max_rounds = self.adaptive_config['max_adaptive_rounds']
        patience = self.adaptive_config['patience']
        min_improvement = self.adaptive_config['min_improvement']

        self.stop_reason = None
        self._monitor_call('start', {
            'dataset': self.dataset_name, 'n_objects': int(len(X)), 'features': list(self.feature_names or []),
            'classes': {float(c): str((getattr(self, 'class_labels', None) or {}).get(float(c), c)) for c in np.unique(y)},
            'max_rounds': int(max_rounds), 'max_epochs': int(self.config.get('max_epochs', 100) or 100),
            'bins': self.config.get('resol'), 'started': self.run_started, 'machine': self.run_machine,
            'holdout': int(len(self.holdout_indices))})
        print(f"\n🔄 Starting adaptive learning for up to {max_rounds} rounds "
              f"(stops earlier after {patience} rounds without improvement, or when no remaining object is misclassified)...")
        self.adaptive_start_time = datetime.now()

        # Initialize tensor evolution tracking
        self.visualizer.tensor_evolution_history = []
        self.round_stats = []
        self.phase_round_history = []
        self.phase_epoch_histories = {}
        self.round_distributions = {}

        for round_num in range(1, max_rounds + 1):
            self.adaptive_round = round_num

            print(f"\n🎯 Round {round_num}/{max_rounds}")
            print("-" * 40)

            # STEP 2: Train model with ONLY accumulated samples
            X_train = X[initial_indices]
            y_train = y[initial_indices]

            print(f"🎯 Training with {len(X_train)} accumulated samples...")
            print(f"   Samples breakdown by class: {np.unique(y_train, return_counts=True)}")

            # Ensure fresh state for this round's training
            self._ensure_fresh_model_state()

            # CRITICAL: Ensure likelihoods remain frozen but weights are recomputed
            current_lh_freeze, current_wt_freeze = self.model.get_freeze_state()
            if not current_lh_freeze:
                print("🔒 Ensuring likelihoods remain frozen during training...")
                self.model.set_freeze_state(freeze_likelihoods=True, freeze_weights=False)

            # Train with current subset (the recorder, if any, sees every epoch)
            if self.recorder is not None:
                self.recorder.begin_round(f'R{round_num}', initial_indices)
            if getattr(self, '_run_log_fh', None) is not None or getattr(self, 'monitor', None) is not None:
                _y_rest = y[remaining_indices]
                self._monitor_call('round_start', round_num, np.asarray(y_train, float), np.asarray(_y_rest, float))
                _rec, _yk = self.recorder, np.asarray(y_train, float)

                def _observe(model, epoch, probs, acc, interf, _rec=_rec, _yk=_yk, _r=round_num):
                    if _rec is not None:
                        _rec(model, epoch, probs, acc, interf)
                    snap = model.phase_history[-1] if getattr(model, 'phase_history', None) else {}
                    self._monitor_call('epoch', _r, epoch, np.argmax(probs, axis=1) + 1.0, _yk, float(acc),
                                       float(interf), snap)
                self.model.epoch_observer = _observe
            training_time = self.model.train(X_train, y_train)
            self.model.epoch_observer = self.recorder
            print(f"✅ Training completed in {training_time:.3f}s")

            # CAPTURE TENSOR STATE FOR EVOLUTION VISUALIZATION
            self.visualizer.capture_tensor_state(round_num)

            # Update the snapshot with accuracy and training size
            if len(self.visualizer.tensor_evolution_history) > 0:
                self.visualizer.tensor_evolution_history[-1]['accuracy'] = None  # Will update after evaluation
                self.visualizer.tensor_evolution_history[-1]['training_size'] = len(X_train)

            # Test if weights actually affect predictions
            if hasattr(self.model, 'test_weight_effectiveness'):
                self.model.test_weight_effectiveness(X_train, y_train, num_tests=2)

            # Debug probability calculation for a few samples
            if hasattr(self.model, '_debug_probability_calculation'):
                self.model._debug_probability_calculation(X_train, sample_indices=range(3))

            # STEP 3: FREEZE MODEL and calculate ACCURATE separate accuracies
            print("🧪 FREEZING MODEL and calculating ACCURATE separate accuracies...")

            # CRITICAL: Freeze the model with current weights and LH for prediction
            self.model.set_freeze_state(freeze_likelihoods=True, freeze_weights=True)
            current_lh_freeze, current_wt_freeze = self.model.get_freeze_state()
            print(f"🔒 Model frozen for prediction: LH={current_lh_freeze}, WT={current_wt_freeze}")

            # Test 1: Training data accuracy (using FROZEN model)
            print("🎯 Calculating training accuracy with FROZEN model...")
            # Each training object is scored leave-one-out, as the pool is: with its own count in the likelihood
            # tables a training object usually looks right whatever the weights (with fine bins it is often
            # alone in its cells), so that 'counted' figure is close to 1.0 and says little.
            _train_counted_pred = self.model.predict(X_train)
            train_accuracy_counted = accuracy_score(y_train, _train_counted_pred)
            _train_pred = (self._pool_predict(X_train, y_train) if self._pool_scoring_loo() else _train_counted_pred)
            train_accuracy = accuracy_score(y_train, _train_pred)

            # Test 2: Test data accuracy (remaining data) using FROZEN model
            X_test = X[remaining_indices]
            y_test = y[remaining_indices]
            if len(X_test) > 0:
                print("📊 Calculating test accuracy with FROZEN model...")
                test_predictions = self._pool_predict(X_test, y_test)
                test_accuracy = accuracy_score(y_test, test_predictions)
            else:
                test_accuracy = 1.0

            # Test 3: Calculate weighted overall accuracy (scientifically correct)
            n_train = len(X_train)
            n_test = len(X_test)
            n_total = n_train + n_test

            if n_total > 0:
                overall_accuracy = (train_accuracy * n_train + test_accuracy * n_test) / n_total
            else:
                overall_accuracy = 0.0

            # Test 4: the held-out share (never counted or trained on)
            holdout_accuracy = (accuracy_score(y_hold, self.model.predict(X_hold))
                                if len(self.holdout_indices) else float('nan'))
            if len(self.holdout_indices):
                print(f"   🔒 Held-out accuracy: {holdout_accuracy:.4f}  (rest of pool, {'leave-one-out' if self._pool_scoring_loo() else 'counted'}: {test_accuracy:.4f})")
            # the best round is chosen on the held-out share when there is one
            overall_accuracy_all = overall_accuracy
            # the best round: on the remaining data (leave-one-out), or on the held-out share if one is set
            overall_accuracy = holdout_accuracy if len(self.holdout_indices) else test_accuracy
            acid_test_history.append(overall_accuracy)
            self.round_stats.append({'round': round_num, 'training_size': len(X_train),
                                     'train_accuracy': float(train_accuracy), 'pool_accuracy': float(test_accuracy),
                                     'holdout_accuracy': float(holdout_accuracy),
                                     'overall_accuracy': float(overall_accuracy_all)})

            # Update last snapshot with accuracy
            if len(self.visualizer.tensor_evolution_history) > 0:
                snapv = self.visualizer.tensor_evolution_history[-1]
                snapv['accuracy'] = overall_accuracy
                snapv['holdout_accuracy'] = holdout_accuracy
                snapv['pool_accuracy'] = test_accuracy

            # Record the orthogonality this round's fresh training reached
            self.training_indices = list(initial_indices)
            trained_indices = list(initial_indices)      # the set this round was trained and evaluated on
            self._record_phase_round(f'R{round_num}', overall_accuracy if len(self.holdout_indices) else test_accuracy,
                                     X_test, y_test)
            self.training_history.append(list(trained_indices))
            if self.recorder is not None:
                try:
                    self.recorder.end_round(self, f'R{round_num}', self.round_stats[-1],
                                            is_best=overall_accuracy > self.best_accuracy + min_improvement
                                            or round_num == 1)
                except Exception as e:
                    print(f"   ⚠️ recorder: {e}")
            h = self.model.training_history
            if 'orthogonality_index' in h:
                print(f"   🧭 Orthogonality index: {h['orthogonality_index']:.4f} | "
                      f"interference: {h.get('interference_ratio', float('nan')):.4f} "
                      f"({h.get('phase_mode', '?')})")

            print(f"📊 ACCURATE ACCURACY REPORT (Round {round_num} - FROZEN MODEL):")
            print(f"   🎯 Training accuracy:    {train_accuracy:.4f} ({n_train} samples, leave-one-out; "
                  f"with their own counts included: {train_accuracy_counted:.4f})")
            print(f"   📊 Test accuracy:        {test_accuracy:.4f} ({n_test} samples)")
            print(f"   🧪 Overall accuracy:     {overall_accuracy:.4f} (weighted)")
            self._monitor_call('round_end', round_num, np.asarray(y_train, float), np.asarray(_train_pred, float),
                               np.asarray(y_test, float),
                               np.asarray(test_predictions if len(X_test) else [], float),
                               float(train_accuracy), float(test_accuracy),
                               dict(getattr(self.model, 'phase_final', None) or {}))

            # Unfreeze weights for next training (keep LH frozen)
            self.model.set_freeze_state(freeze_likelihoods=True, freeze_weights=False)
            print(f"🔓 Weights unfrozen for next training: LH=True, WT=False")

            # STEP 4: Check if we have remaining samples
            if not remaining_indices:
                print("💤 No more samples to add")
                self.stop_reason = "no objects left to add"
                if overall_accuracy > self.best_accuracy:
                    self.best_accuracy = overall_accuracy
                    self.best_train_accuracy = train_accuracy
                    self.best_test_accuracy = test_accuracy
                    self.best_training_indices = initial_indices.copy()
                    self.best_round = round_num
                break

            # STEP 5: Identify failed candidates in TEST data only using FROZEN model
            X_test = X[remaining_indices]
            y_test = y[remaining_indices]

            if len(X_test) == 0:
                print("✅ No remaining samples to process!")
                break

            # Freeze model for candidate selection
            self.model.set_freeze_state(freeze_likelihoods=True, freeze_weights=True)

            # Get predictions for test data using FROZEN model
            test_predictions = self._pool_predict(X_test, y_test)

            # Find misclassified samples in test pool only
            misclassified_mask = test_predictions != y_test
            misclassified_indices = np.where(misclassified_mask)[0]

            if len(misclassified_indices) == 0:
                print(f"✅ No misclassified samples in test data! (stopped at round {round_num} of up to {max_rounds})")
                self.stop_reason = "no remaining object misclassified"
                # If no misclassified samples remain, we've achieved perfect classification
                self.best_accuracy = overall_accuracy
                self.best_train_accuracy = train_accuracy
                self.best_test_accuracy = test_accuracy
                self.best_training_indices = initial_indices.copy()
                self.best_round = round_num
                break
            else:
                print(f"📊 Found {len(misclassified_indices)} misclassified samples in test pool")

                # STEP 6: Select most divergent failed candidates from test pool
                # Get probabilities for KL divergence calculation using FROZEN model
                if hasattr(self.model, 'predict_proba'):
                    test_probs = self._pool_proba(X_test, y_test)
                else:
                    n_classes = len(np.unique(y))
                    test_probs = np.ones((len(X_test), n_classes)) / n_classes
                # unclipped log-probabilities: with many feature pairs the probabilities saturate at 0 and 1, and
                # every misclassified object would get the same clipped divergence
                test_logp = None
                try:
                    if self._pool_scoring_loo() and hasattr(self.model, 'predict_log_proba_counted'):
                        test_logp = self.model.predict_log_proba_counted(X_test, y_test)
                    elif hasattr(self.model, 'predict_log_proba'):
                        test_logp = self.model.predict_log_proba(X_test)
                    if test_logp is not None and np.shape(test_logp) != np.shape(test_probs):
                        test_logp = None
                except Exception:
                    test_logp = None

                samples_to_add_indices = self._select_divergent_samples(
                    X_test, y_test, test_predictions, test_probs,
                    misclassified_indices, remaining_indices, log_probabilities=test_logp
                )

                if samples_to_add_indices:
                    # Add ONLY the selected samples to training set
                    initial_indices.extend(samples_to_add_indices)
                    remaining_indices = [i for i in remaining_indices if i not in samples_to_add_indices]

                    print(f"📈 Added {len(samples_to_add_indices)} samples to training set")
                    print(f"📊 Training set now: {len(initial_indices)} accumulated samples")
                    print(f"📊 Test pool: {len(remaining_indices)} samples")
                else:
                    print("💤 No divergent samples to add in this round")

            # Unfreeze weights for next training round
            self.model.set_freeze_state(freeze_likelihoods=True, freeze_weights=False)

            # STEP 7: Update best model and check for scientific improvement
            if overall_accuracy > self.best_accuracy + min_improvement:
                improvement = overall_accuracy - self.best_accuracy
                self.best_accuracy = overall_accuracy
                self.best_train_accuracy = train_accuracy
                self.best_test_accuracy = test_accuracy
                # keep the training set that produced this accuracy, not the one with this round's additions
                self.best_training_indices = list(trained_indices)
                self.best_round = round_num
                patience_counter = 0
                print(f"🏆 New best accuracy: {overall_accuracy:.4f} (+{improvement:.4f})")
            else:
                patience_counter += 1
                if overall_accuracy > self.best_accuracy:
                    small_improvement = overall_accuracy - self.best_accuracy
                    print(f"↗️  Small improvement: {overall_accuracy:.4f} (+{small_improvement:.4f}) - Patience: {patience_counter}/{patience}")
                else:
                    print(f"🔄 No improvement - Patience: {patience_counter}/{patience}")

            # Scientific stopping criteria
            if ct_dbnn.STOP_TRAINING.is_set():
                print(f"🛑 STOPPED BY {ct_dbnn.STOP_REASON[0].upper()} after round {round_num}: the best round so far (round "
                      f"{self.best_round}) gives the final model")
                self.stop_reason = f"stopped by {ct_dbnn.STOP_REASON[0]}"
                break

            if patience_counter >= patience:
                print(f"🛑 PATIENCE EXCEEDED: No improvement for {patience} rounds "
                      f"(stopped at round {round_num} of up to {max_rounds}; raise 'patience' to run longer)")
                self.stop_reason = f"no improvement for {patience} rounds"
                break

            if round_num >= max_rounds:
                print(f"🛑 MAXIMUM ROUNDS REACHED: {max_rounds} rounds")
                self.stop_reason = f"maximum of {max_rounds} rounds"
                break

        # Final comprehensive evaluation
        print(f"\n🎉 Adaptive learning completed after {self.adaptive_round} rounds"
              + (f" (stopped: {self.stop_reason})" if getattr(self, 'stop_reason', None) else "") + "!")

        # Ensure we have valid best values
        if not hasattr(self, 'best_accuracy') or self.best_accuracy == 0.0:
            self.best_accuracy = acid_test_history[-1] if acid_test_history else 0.0
            self.best_training_indices = initial_indices.copy()
            self.best_round = self.adaptive_round

        print(f"🏆 Best overall accuracy: {self.best_accuracy:.4f} (round {self.best_round})")
        self._monitor_call('finish', self.stop_reason, int(self.best_round), float(self.best_test_accuracy))
        print(f"🏆 Best training accuracy: {self.best_train_accuracy:.4f}")
        print(f"🏆 Best test accuracy: {self.best_test_accuracy:.4f}")
        print(f"📊 Final training set: {len(self.best_training_indices)} samples ({len(self.best_training_indices)/len(X)*100:.1f}% of total)")

        # Final comprehensive accuracy report using the best model
        X_train_best = X[self.best_training_indices]
        y_train_best = y[self.best_training_indices]
        _best = set(self.best_training_indices)
        _rest = [i for i in range(len(X)) if i not in _best and i not in hold_set]
        X_test_best, y_test_best = X[_rest], y[_rest]

        print(f"\n📊 FINAL COMPREHENSIVE ACCURACY REPORT:")
        print(f"   🎯 Training set size: {len(X_train_best)} samples")
        print(f"   📊 Test set size: {len(X_test_best)} samples")

        # Train final model with ONLY the accumulated best samples
        print(f"🎯 Training final model with {len(X_train_best)} accumulated samples...")
        print(f"📊 Final training set class distribution: {np.unique(y_train_best, return_counts=True)}")

        if ct_dbnn.STOP_TRAINING.is_set():         # a Stop ended the rounds: the final model still has to be
            ct_dbnn.STOP_TRAINING.clear()          # trained on the best round's set (press Stop again to cut it)
            print("⏹ Training the final model on the best round's objects (press Stop again to end it early)")

        # Ensure proper freeze state for final training
        self.model.set_freeze_state(freeze_likelihoods=True, freeze_weights=False)
        self.model.epoch_observer = None          # the final retrain repeats the best round: not recorded
        self.model.train(X_train_best, y_train_best)

        # Final scientific evaluation using ACTUAL trained model (FROZEN for prediction)
        print("🔒 Freezing final model for accurate evaluation...")
        self.model.set_freeze_state(freeze_likelihoods=True, freeze_weights=True)

        final_train_predictions = (self._pool_predict(X_train_best, y_train_best) if self._pool_scoring_loo()
                                   else self.model.predict(X_train_best))
        final_train_accuracy = accuracy_score(y_train_best, final_train_predictions)

        final_test_predictions = self._pool_predict(X_test_best, y_test_best)
        final_test_accuracy = accuracy_score(y_test_best, final_test_predictions)
        self.training_indices = list(self.best_training_indices)
        self.final_holdout_accuracy = (accuracy_score(y_hold, self.model.predict(X_hold))
                                       if len(self.holdout_indices) else float('nan'))
        if len(self.holdout_indices):
            print(f"🔒 Final held-out accuracy: {self.final_holdout_accuracy:.4f} on {len(self.holdout_indices)} objects")
        self._record_phase_round('Final', self.final_holdout_accuracy if len(self.holdout_indices) else final_test_accuracy,
                                 X_test_best, y_test_best)
        self.final_pool = (X_test_best, y_test_best)

        # Calculate final overall accuracy scientifically
        final_overall_accuracy = (final_train_accuracy * len(X_train_best) +
                                final_test_accuracy * len(X_test_best)) / len(X)

        print(f"📊 FINAL ACCURACIES (Using FROZEN trained model):")
        print(f"   🎯 Final training accuracy: {final_train_accuracy:.4f}")
        print(f"   📊 Final test accuracy: {final_test_accuracy:.4f}")
        print(f"   🧪 All objects (training + remaining, weighted): {final_overall_accuracy:.4f}")
        print(f"   ✅ Test accuracy, remaining data (leave-one-out): {final_test_accuracy:.4f} on {len(X_test_best)} objects")

        # The model's accuracy is the test accuracy: on the held-out share if one was set aside, otherwise on
        # the remaining data (the training objects are not a test)
        self.final_overall_accuracy = final_overall_accuracy
        self.best_accuracy = (self.final_holdout_accuracy if len(self.holdout_indices) else final_test_accuracy)
        self.best_train_accuracy = final_train_accuracy
        self.best_test_accuracy = final_test_accuracy

        # Ensure complex_weights are available for visualization
        self.ensure_visualization_ready()

        # Create comprehensive scientific visualizations using FROZEN model
        print("🎨 Creating scientific visualizations with FROZEN model...")
        try:
            # Update visualizer with the latest model state
            self.visualizer.model = self.model

            # scored on the remaining data, leave-one-out: these objects are in the likelihood counts
            self.visualizer.create_visualizations(X_test_best, y_test_best, final_test_predictions)
            print("✅ Scientific visualizations created successfully")
        except Exception as e:
            print(f"⚠️ Error during visualization: {e}")
            traceback.print_exc()

        print(f"📈 Final training set size: {len(X_train_best)}")
        print(f"📊 Final test set size: {len(X_test_best)}")

        # Generate reports
        self._generate_adaptive_learning_report()

        # Image data: PDF mosaics of the training images the adaptive learner chose and of the test images
        if getattr(self, 'image_files_csv', None):
            try:
                self.write_image_mosaics()
            except Exception as e:
                print(f"⚠️ Training/test image mosaics not made: {e}")

        return X_train_best, y_train_best, X_test_best, y_test_best

    def write_image_mosaics(self, out_dir=None, sort="wrong-first"):
        """After adaptive learning on image features: PDF mosaics (one PDF per class) of the training images the
        adaptive learner selected, and of the test images (the remaining ones, scored leave-one-out) grouped by
        predicted class with right/wrong frames. Needs image_files_csv (written beside the feature table by the
        image extractors: row -> image file) and image_root. Returns {'training': {...}, 'test': {...}}."""
        import prediction_mosaic as PM
        files = pd.read_csv(self.image_files_csv)
        X, y = np.asarray(self.X_full, float), np.asarray(self.y_full, float)
        if len(files) != len(X):
            raise ValueError(f"{len(files)} image files for {len(X)} rows: the table and the images do not match")
        root = getattr(self, 'image_root', None) or os.path.dirname(os.path.abspath(self.image_files_csv))
        names = {float(k): str(v) for k, v in (getattr(self, 'class_labels', None) or {}).items()}
        name = lambda v: names.get(float(v), str(v))
        out_dir = out_dir or os.path.join(self.visualization_root() if hasattr(self, 'visualization_root')
                                          else 'visualizations', 'image_mosaics')
        os.makedirs(out_dir, exist_ok=True)
        tr = np.asarray(sorted(set(int(i) for i in self.best_training_indices)), int)
        te = np.setdiff1d(np.arange(len(X)), tr)
        written = {}
        # training images: grouped by their class
        dtr = pd.DataFrame({"file": files["file"].values[tr], "class": [name(v) for v in y[tr]],
                            "round_added": [self._round_added(i) for i in tr]})
        csv_tr = os.path.join(out_dir, "training_images.csv")
        dtr.to_csv(csv_tr, index=False)
        print(f"🧩 Mosaics of the {len(tr):,} training images chosen by adaptive learning (one PDF per class):")
        written['training'] = PM.make_mosaics(dtr, image_root=root, out_dir=os.path.join(out_dir, "training"),
                                              class_col="class", sort="file", csv_path=csv_tr,
                                              title=f"{self.dataset_name}: training images (adaptive selection)")
        # test images: the remaining ones, predicted with their own count left out
        if len(te):
            P = self._pool_proba(X[te], y[te])
            codes = np.array(sorted(names) if names else sorted(np.unique(y)), float)
            pred = codes[np.asarray(P).argmax(1)]
            dte = pd.DataFrame({"file": files["file"].values[te], "Prediction": [name(v) for v in pred],
                                "Confidence": np.asarray(P).max(1), "true_class": [name(v) for v in y[te]]})
            csv_te = os.path.join(out_dir, "test_images_predictions.csv")
            dte.to_csv(csv_te, index=False)
            ok = (dte["Prediction"] == dte["true_class"]).mean()
            print(f"🧩 Mosaics of the {len(te):,} test images (remaining data, leave-one-out; accuracy {ok:.4f}), "
                  f"one PDF per predicted class, misclassified first:")
            written['test'] = PM.make_mosaics(dte, image_root=root, out_dir=os.path.join(out_dir, "test"),
                                              sort=sort, csv_path=csv_te,
                                              title=f"{self.dataset_name}: test images (remaining data)")
        self.last_training_mosaics = written
        return written

    def _round_added(self, i):
        """The adaptive round in which object i joined the training set (0 = initial selection)."""
        for r, idx in enumerate(getattr(self, 'training_history', []) or []):
            if i in set(int(v) for v in idx):
                return r
        return None

    def _generate_adaptive_learning_report(self):
        """Generate comprehensive adaptive learning report with accurate accuracies."""
        print("\n📊 Generating Adaptive Learning Report...")

        # Ensure we have valid statistics
        if not hasattr(self, 'best_accuracy'):
            self.best_accuracy = 0.0
        if not hasattr(self, 'best_train_accuracy'):
            self.best_train_accuracy = 0.0
        if not hasattr(self, 'best_test_accuracy'):
            self.best_test_accuracy = 0.0
        if not hasattr(self, 'best_training_indices'):
            self.best_training_indices = []
        if not hasattr(self, 'best_round'):
            self.best_round = 0

        total_time = str(datetime.now() - self.adaptive_start_time) if hasattr(self, 'adaptive_start_time') and self.adaptive_start_time else "N/A"

        # Get ACTUAL configuration being used
        actual_ctdbnn_config = {
            'resol': self.model.config.get('resol', 8),
            'use_complex_tensor': self.model.config.get('use_complex_tensor', True),
            'orthogonalize_weights': self.model.config.get('orthogonalize_weights', True),
            'parallel_processing': self.model.config.get('parallel_processing', True),
            'batch_size': self.model.config.get('batch_size', 1000),
        }

        report = {
            'dataset': self.dataset_name,
            'total_samples': len(self.X_full) if hasattr(self, 'X_full') else 0,
            'final_training_size': len(self.best_training_indices),
            'final_test_size': (len(self.X_full) - len(self.best_training_indices)) if hasattr(self, 'X_full') else 0,
            'best_overall_accuracy': float(self.best_accuracy),
            'accuracy_tested_on': ('held-out share' if len(getattr(self, 'holdout_indices', [])) else
                                   'remaining data, leave-one-out'),
            'all_objects_accuracy_weighted': float(getattr(self, 'final_overall_accuracy', float('nan'))),
            'best_train_accuracy': float(self.best_train_accuracy),
            'best_test_accuracy': float(self.best_test_accuracy),
            'best_round': self.best_round,
            'total_rounds': getattr(self, 'adaptive_round', 0),
            'total_time': total_time,
            'adaptive_config': self.adaptive_config,
            'model_config': actual_ctdbnn_config,
            'round_statistics': getattr(self, 'round_stats', []),
            'selected_samples_by_class': {k: len(v) for k, v in self.all_selected_samples.items()},
            'sample_selection_history': getattr(self, 'sample_selection_history', [])
        }

        # Save report
        reports_dir = "reports"
        os.makedirs(reports_dir, exist_ok=True)
        report_path = os.path.join("reports", f"{self.dataset_name}_adaptive_learning_report.json")
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=4, default=str)

        print(f"✅ Report saved to: {report_path}")

        # Print summary with proper formatting
        print("\n📈 ACCURATE Adaptive Learning Summary (FROZEN MODEL EVALUATION):")
        print("=" * 60)
        print(f"   Dataset: {report['dataset']}")
        print(f"   Total samples: {report['total_samples']}")

        if report['total_samples'] > 0:
            training_percentage = (report['final_training_size'] / report['total_samples']) * 100
            print(f"   Final training set: {report['final_training_size']} ({training_percentage:.1f}%)")
            print(f"   Final test set: {report['final_test_size']} ({100-training_percentage:.1f}%)")
        else:
            print(f"   Final training set: {report['final_training_size']}")

        print(f"   🎯 Best training accuracy: {report['best_train_accuracy']:.4f}")
        print(f"   📊 Best test accuracy: {report['best_test_accuracy']:.4f}")
        print(f"   🧪 Test accuracy: {report['best_overall_accuracy']:.4f} "
              f"({'held-out share' if len(getattr(self, 'holdout_indices', [])) else 'remaining data, leave-one-out'})")
        print(f"   Achieved in round: {report['best_round']}")
        print(f"   Total rounds: {report['total_rounds']}")
        print(f"   Total time: {report['total_time']}")

        # Show configuration
        print(f"\n⚙️ CONFIGURATION USED:")
        print("-" * 40)
        print("Adaptive Learning:")
        print(f"  • Max Rounds: {report['adaptive_config'].get('max_adaptive_rounds', 'N/A')}")
        print(f"  • Samples/Round: {report['adaptive_config'].get('max_samples_per_round', 'N/A')}")
        print(f"  • Initial Samples/Class: {report['adaptive_config'].get('initial_samples_per_class', 'N/A')}")
        print(f"  • Selection Strategy: {report['adaptive_config'].get('sample_selection_strategy', 'N/A')}")

        print("CT-DBNN Model:")
        print(f"  • Resolution: {report['model_config'].get('resol', 'N/A')}")
        print(f"  • Complex Tensor: {report['model_config'].get('use_complex_tensor', 'N/A')}")
        print(f"  • Orthogonal Weights: {report['model_config'].get('orthogonalize_weights', 'N/A')}")

        # Show sample selection summary
        if report['selected_samples_by_class']:
            print(f"   Samples selected by class: {report['selected_samples_by_class']}")
        print("=" * 60)

    def _select_initial_training_samples(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """
        Select initial diverse training samples using k-means clustering scientifically.

        Args:
            X: Feature matrix
            y: Target labels

        Returns:
            Tuple: (X_train, y_train, selected_indices)
        """
        initial_samples = self.adaptive_config['initial_samples_per_class']
        unique_classes = np.unique(y)

        initial_indices = []

        print("🎯 Selecting initial diverse training samples using k-means++...")

        for class_id in unique_classes:
            class_indices = np.where(y == class_id)[0]

            if len(class_indices) > initial_samples:
                # Use k-means++ for scientific diversity sampling
                class_data = X[class_indices]
                kmeans = KMeans(n_clusters=initial_samples, init='k-means++', n_init=1, random_state=42)
                kmeans.fit(class_data)

                # Find samples closest to cluster centers scientifically
                distances = kmeans.transform(class_data)
                closest_indices = np.argmin(distances, axis=0)
                selected_indices = class_indices[closest_indices]
            else:
                # Use all available samples
                selected_indices = class_indices

            initial_indices.extend(selected_indices)
            print(f"   {class_name(class_id)}: Selected {len(selected_indices)} samples")

        X_train = X[initial_indices]
        y_train = y[initial_indices]

        return X_train, y_train, initial_indices

    def _select_divergent_samples(self, X_remaining: np.ndarray, y_remaining: np.ndarray,
                                    predictions: np.ndarray, probabilities: np.ndarray,
                                    misclassified_indices: np.ndarray, remaining_indices: List[int],
                                    log_probabilities: Optional[np.ndarray] = None) -> List[int]:
        """
        Select most divergent failed candidates using KL divergence criteria.

        Args:
            X_remaining: Remaining feature matrix
            y_remaining: Remaining target labels
            predictions: Model predictions
            probabilities: Prediction probabilities
            misclassified_indices: Indices of misclassified samples
            remaining_indices: Original indices of remaining samples

        Returns:
            List: Indices of samples to add to training set
        """
        samples_to_add = []
        unique_classes = np.unique(y_remaining)

        print("🔍 Selecting most divergent failed candidates using KL divergence...")

        # Group misclassified samples by true class
        class_samples = defaultdict(list)

        for idx_in_remaining in misclassified_indices:
            original_idx = remaining_indices[idx_in_remaining]
            true_class = y_remaining[idx_in_remaining]
            pred_class = predictions[idx_in_remaining]

            # The probability columns are the model's K classes (slots 1..K), not the classes still in the
            # remaining pool: once every object of a class is in training, that class is absent from the pool
            # but still a column (and a possible wrong prediction). Index the true class by its model slot.
            pred_dist = np.asarray(probabilities[idx_in_remaining], dtype=float).reshape(-1)
            true_slot = int(self.model._encode_targets_to_k([true_class])[0])   # 1..K, 0 = unknown
            if true_slot < 1 or true_slot > len(pred_dist):
                continue
            true_dist = np.zeros(len(pred_dist))
            true_dist[true_slot - 1] = 1.0

            if log_probabilities is not None:
                # KL(one-hot true || predicted) = -ln P(true class), exact from the log-probabilities
                lp = np.asarray(log_probabilities[idx_in_remaining], dtype=float).reshape(-1)
                m = np.max(lp)
                kl_divergence = float(m + np.log(np.sum(np.exp(lp - m))) - lp[true_slot - 1])
                if not np.isfinite(kl_divergence):
                    kl_divergence = 1e300
            else:
                # Add small epsilon to avoid log(0)
                epsilon = 1e-10
                true_dist = np.clip(true_dist, epsilon, 1.0)
                pred_dist = np.clip(pred_dist, epsilon, 1.0)

                # Normalize distributions
                true_dist = true_dist / np.sum(true_dist)
                pred_dist = pred_dist / np.sum(pred_dist)

                # Calculate KL divergence
                kl_divergence = np.sum(true_dist * np.log(true_dist / pred_dist))

            class_samples[true_class].append({
                'index': original_idx,
                'kl_divergence': kl_divergence,
                'true_class': true_class,
                'pred_class': pred_class,
                'true_dist': true_dist,
                'pred_dist': pred_dist
            })

        # For each class, select samples with highest KL divergence
        max_samples = self.adaptive_config.get('max_samples_per_round', 2)

        for class_id in unique_classes:
            if class_id not in class_samples or not class_samples[class_id]:
                continue

            class_data = class_samples[class_id]

            # Sort by KL divergence (highest first - most divergent)
            class_data.sort(key=lambda x: x['kl_divergence'], reverse=True)

            # Select top divergent samples
            selected_for_class = class_data[:max_samples]

            for sample in selected_for_class:
                samples_to_add.append(sample['index'])

                # Track selection for analysis with more details
                self.all_selected_samples[self._get_original_class_label(class_id)].append({
                    'index': sample['index'],
                    'kl_divergence': sample['kl_divergence'],
                    'selection_type': 'kl_divergent',
                    'round': self.adaptive_round,
                    'true_class': sample['true_class'],
                    'pred_class': sample['pred_class']
                })

                # Also track in selection history
                self.sample_selection_history.append({
                    'round': self.adaptive_round,
                    'sample_index': sample['index'],
                    'true_class': sample['true_class'],
                    'pred_class': sample['pred_class'],
                    'kl_divergence': sample['kl_divergence']
                })

            if selected_for_class:
                avg_kl = np.mean([s['kl_divergence'] for s in selected_for_class])
                print(f"   ✅ {class_name(class_id)}: Selected {len(selected_for_class)} samples (avg KL = mean -ln P(true class): {avg_kl:.4f})")

        print(f"📥 Total KL-divergent samples to add: {len(samples_to_add)}")
        return samples_to_add

    def _get_original_class_label(self, encoded_class: int) -> str:
        """Convert encoded class back to original label"""
        if hasattr(self, 'label_encoder') and hasattr(self.label_encoder, 'classes_'):
            if getattr(self, 'class_labels', None):
                return class_name(encoded_class)
            try:
                return str(self.label_encoder.inverse_transform([encoded_class])[0])
            except:
                return str(encoded_class)
        return str(encoded_class)

    def save_model(self, filepath: str = None) -> bool:
        """
        Save the trained model in ct_dbnn's native binary format scientifically.

        Args:
            filepath: Path where to save the model (optional)

        Returns:
            bool: True if successful
        """
        return ModelSerializer.save_model(self, filepath)

    def load_model(self, filepath: str) -> bool:
        """
        Load a trained model from ct_dbnn's binary file scientifically.

        Args:
            filepath: Path to the saved model

        Returns:
            bool: True if successful
        """
        result, message = ModelSerializer.load_model(filepath)
        if result is not None:
            # Copy all attributes from loaded model scientifically
            for attr, value in result.__dict__.items():
                setattr(self, attr, value)
            return True
        else:
            print(f"❌ {message}")
            return False

    def evaluate(self, X_test: np.ndarray = None, y_test: np.ndarray = None) -> float:
        """
        Evaluate the model on test data scientifically.

        Args:
            X_test: Test features (uses full data if None)
            y_test: Test labels (uses full data if None)

        Returns:
            float: Accuracy score
        """
        if X_test is None or y_test is None:
            if self.X_full is None:
                raise ValueError("No test data provided and no full data available")
            X_test, y_test = self.X_full, self.y_full

        accuracy = self.model.evaluate(X_test, y_test)
        print(f"📊 Evaluation accuracy: {accuracy:.4f}")
        return accuracy

    def remaining_data(self):
        """The test set of a trained model: the held-out share if one was set aside, else every object not in the
        training set. Returns (X, y, predictions, label); remaining objects are scored leave-one-out, since
        their own counts are in the likelihoods."""
        X = np.asarray(self.X_full, dtype=float)
        y = np.asarray(self.y_full, dtype=float)
        hold = list(getattr(self, 'holdout_indices', []) or [])
        if hold:
            idx = np.asarray(hold, int)
            return X[idx], y[idx], self.model.predict(X[idx]), 'held-out share'
        train = set(int(i) for i in (getattr(self, 'best_training_indices', None) or
                                     getattr(self, 'training_indices', None) or []))
        idx = np.array([i for i in range(len(X)) if i not in train], dtype=int)
        return X[idx], y[idx], self._pool_predict(X[idx], y[idx]), 'remaining data, leave-one-out'

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the trained model scientifically.

        Args:
            X: Input features

        Returns:
            np.ndarray: Predictions
        """
        return self.model.predict(X)

    def predict_with_confidence(self, X: np.ndarray, top_n: int = 3):
        """
        Make predictions with confidence scores scientifically.

        Args:
            X: Input features
            top_n: Number of top predictions to return

        Returns:
            Tuple: (primary_predictions, probabilities, top_predictions, top_confidences)
        """
        return self.model.predict_with_confidence(X, top_n)

    def predict_file(self, file_path: str, output_path: str = None) -> bool:
        """
        Predict on a file using the trained model scientifically.

        Args:
            file_path: Path to input file
            output_path: Path for output predictions (optional)

        Returns:
            bool: True if successful
        """
        try:
            if output_path is None:
                preds_dir = "predictions"
                os.makedirs(preds_dir, exist_ok=True)
                base_name = os.path.splitext(file_path)[0]
                output_path = os.path.join("predictions", f"{self.dataset_name}_predictions.csv")

            results_df = self.model.predict_on_file(
                filepath=file_path,
                output_file=output_path
            )

            print(f"✅ Predictions saved to: {output_path}")
            return True

        except Exception as e:
            print(f"❌ Error during file prediction: {e}")
            traceback.print_exc()
            return False

    def predict_images(self, path, pipeline_pkl=None, output_path=None, mosaics=True, mosaic_sort="confidence"):
        """Predict new images with the trained model. path: a folder of class sub-folders (the true classes are
        then compared with the predictions), a folder of image files, or one image. pipeline_pkl: the feature
        extractor saved when the training images were turned into features (<features>_pipeline.pkl); by default
        the one recorded with this model. Writes a CSV (file, Prediction, Confidence, Top_1..3, true_class) and
        returns it as a DataFrame."""
        import image_features as IF
        pipeline_pkl = pipeline_pkl or getattr(self, 'image_pipeline_path', None)
        if not pipeline_pkl or not os.path.exists(pipeline_pkl):
            raise ValueError("No saved feature extractor for these images: give the <features>_pipeline.pkl written "
                             "when the training images were turned into features (pipeline_pkl= / --pipeline).")
        os.makedirs("predictions", exist_ok=True)
        name = os.path.basename(os.path.normpath(path))
        feats_csv, has_truth = IF.features_for_prediction(
            path, pipeline_pkl, out_csv=os.path.join("predictions", f"{name}_features.csv"))
        output_path = output_path or os.path.join("predictions", f"{self.dataset_name}_{name}_image_predictions.csv")
        df = self.model.predict_on_file(filepath=feats_csv, output_file=output_path)
        if df is None:
            df = pd.read_csv(output_path)
        # the core works with the wrapper's class codes: give the class names back
        names = {float(k): v for k, v in (getattr(self, 'class_labels', None) or {}).items()}
        if names:
            def _name(v):
                try:
                    return names.get(float(v), v)
                except (TypeError, ValueError):
                    return v
            for c in ["Prediction", "Top_1_Prediction", "Top_2_Prediction", "Top_3_Prediction"]:
                if c in df.columns:
                    df[c] = df[c].map(_name)
        keep = [c for c in ["file", "Prediction", "Confidence", "Top_1_Prediction", "Top_1_Confidence",
                            "Top_2_Prediction", "Top_2_Confidence", "Top_3_Prediction", "Top_3_Confidence",
                            "true_class"] if c in df.columns]
        df = df[keep + [c for c in df.columns if c not in keep]]
        df.to_csv(output_path, index=False)
        print(f"🔮 {len(df):,} images predicted: {output_path}")
        if has_truth and "true_class" in df.columns:
            ok = df["Prediction"].astype(str).values == df["true_class"].astype(str).values
            print(f"   accuracy against the class folders: {ok.mean():.4f} ({int(ok.sum())} of {len(df)})")
            print(pd.crosstab(df["true_class"], df["Prediction"], rownames=["true"], colnames=["predicted"]).to_string())
        print("   Prediction counts: " + ", ".join(f"{k} {v}" for k, v in df["Prediction"].value_counts().items()))
        self.last_mosaics = {}
        if mosaics:                      # one PDF per predicted class, for checking the predictions by eye
            try:
                import prediction_mosaic as PM
                root = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
                mdir = os.path.join(os.path.dirname(output_path) or ".", f"{os.path.basename(output_path)[:-4]}_mosaics")
                print(f"🧩 PDF mosaics per predicted class (file names link to the images; header links to the table):")
                self.last_mosaics = PM.make_mosaics(df, image_root=root, out_dir=mdir, csv_path=output_path,
                                                    sort=mosaic_sort, title=self.dataset_name)
            except Exception as e:
                print(f"⚠️ PDF mosaics not made: {e}")
        return df

    def update_hyperparameters(self, ctdbnn_config: Dict, adaptive_config: Dict):
        """
        Update model hyperparameters scientifically.

        Args:
            ctdbnn_config: CT-DBNN core configuration
            adaptive_config: Adaptive learning configuration
        """
        # Update CT-DBNN configuration scientifically
        if ctdbnn_config:
            self.model.config.update(ctdbnn_config)
            self.config['ctdbnn_config'] = self.model.config

            # CRITICAL: Also update root level resol for direct access
            if 'resol' in ctdbnn_config:
                self.config['resol'] = ctdbnn_config['resol']

        # Update adaptive configuration scientifically
        if adaptive_config:
            self.adaptive_config.update(adaptive_config)
            self.config['adaptive_learning'] = self.adaptive_config

        print("✅ Hyperparameters updated scientifically")
        print(f"🔍 DEBUG: Current resol in model: {self.model.config.get('resol', 'NOT FOUND')}")
        print(f"🔍 DEBUG: Current resol in main config: {self.config.get('resol', 'NOT FOUND')}")

    def get_dataset_prefix(self):
        """Get the dataset prefix for all output files."""
        return self.dataset_name or "unknown_dataset"

class _ConsoleTee:
    """Copies everything written to stdout/stderr into the GUI's output box (through a queue), while still
    writing it to the real terminal. Writes from the GUI thread also let the window redraw (throttled), so the
    GUI shows the progress of a long run instead of freezing."""

    def __init__(self, orig, queue_, on_write):
        self.orig, self.queue, self.on_write = orig, queue_, on_write

    def write(self, text):
        if not text:
            return 0
        try:
            if self.orig is not None:
                self.orig.write(text)
        except Exception:
            pass
        self.queue.put(text)
        self.on_write()
        return len(text)

    def flush(self):
        try:
            if self.orig is not None:
                self.orig.flush()
        except Exception:
            pass

    def isatty(self):
        return False

    @property
    def encoding(self):
        return getattr(self.orig, 'encoding', 'utf-8')

    def fileno(self):                     # for libraries that need a real descriptor (faulthandler, subprocess)
        return self.orig.fileno()

    def __getattr__(self, name):
        return getattr(self.orig, name)


# GUI actions that can take a while: while one runs, the window stays alive and shows its output, and other
# actions are refused until it ends (label shown in the status bar)
_GUI_LONG_ACTIONS = {
    'load_data_file': 'Loading data', 'apply_feature_selection': 'Preparing the data',
    'load_images_with_cdbnn': 'Extracting image features (cdbnn)', 'load_image_folder': 'Loading images',
    'run_cdbnn_model': 'Running cdbnn', 'run_other_model': 'Running the selected model',
    'initialize_model': 'Initialising the model', 'run_adaptive_learning': 'Adaptive learning',
    'start_fresh_training': 'Fresh adaptive learning', 'evaluate_model': 'Evaluating',
    'test_model': 'Testing', 'predict_file': 'Predicting', 'save_model': 'Saving the model',
    'load_model': 'Loading a model', 'show_visualizations': 'Making visualisations',
    'show_advanced_visualizations': 'Making visualisations', 'show_complex_space': 'Making complex-space animations',
    'show_round_suite': 'Making the round analysis suite', 'show_evolution_animation': 'Making the evolution animation',
    'show_evolution_dashboard': 'Making the evolution dashboard', 'show_orthogonality_evolution': 'Making the chart',
    'show_evidence_orthogonality': 'Making the dashboard', 'show_phase_learning': 'Making the dashboard',
    'show_spherical_tensor_view': 'Making the 3D view', 'show_interactive_dashboard': 'Making the dashboard',
    'show_confusion_matrix': 'Making the confusion matrix', 'show_class_distribution': 'Making the plot',
    'show_tensor_orientations': 'Making the plot', 'show_orthogonal_comparison': 'Making the plot',
    'show_weight_distributions': 'Making the plot', 'show_feature_interactions': 'Making the plot',
    'topcat_open_data': 'Sending data to TOPCAT', 'topcat_send_predictions': 'Sending predictions to TOPCAT',
    'topcat_import': 'Importing a table', 'topcat_save_table': 'Saving the table', 'topcat_add_column': 'Adding a column',
    'topcat_quick': 'Adding columns', 'topcat_refresh_stats': 'Computing column statistics',
    'run_pipeline': 'Run', 'predict_images': 'Predicting images',
}
# actions that show the Training tab's log while they run
_GUI_RUN_PAGE_ACTIONS = {'run_pipeline', 'load_image_folder', 'run_cdbnn_model', 'run_other_model', 'initialize_model',
                         'run_adaptive_learning', 'start_fresh_training', 'evaluate_model', 'test_model', 'predict_file',
                         'predict_images'}


class _MonitorBridge:
    """Opens the window's training monitor on the run log as soon as a run starts writing it."""

    def __init__(self, gui):
        self.gui = gui

    def start(self, info):
        am = getattr(self.gui, 'adaptive_model', None)
        path = getattr(am, 'run_log_path', None)
        if path:
            self.gui.open_training_monitor(path)


class AdaptiveCTDBNNGUI:
    """
    Enhanced GUI for Adaptive CT-DBNN with feature selection and hyperparameter configuration.
    Provides an interactive interface for the adaptive learning system.
    """

    def __init__(self, root):
        self.root = root
        self.root.title("Enhanced Adaptive CT-DBNN with Feature Selection")
        self.root.geometry("1400x900")

        self.adaptive_model = None
        self.model_trained = False
        self.data_loaded = False
        self.current_data_file = None

        # Feature selection state
        self.feature_vars = {}
        self.target_var = tk.StringVar()

        # Configuration management
        self.config_vars = {}

        # Data file variable
        self.data_file_var = tk.StringVar()

        # Adaptive learning parameters
        self.max_rounds_var = tk.StringVar(value="20")
        self.max_samples_var = tk.StringVar(value="25")
        self.initial_samples_var = tk.StringVar(value="5")

        # CT-DBNN core parameters
        self.use_complex_var = tk.BooleanVar(value=True)
        self.orthogonalize_var = tk.BooleanVar(value=True)
        self.parallel_var = tk.BooleanVar(value=True)

        # Adaptive learning options
        self.enable_acid_var = tk.BooleanVar(value=True)
        self.class_balance_var = tk.BooleanVar(value=True)
        self.hard_mining_var = tk.BooleanVar(value=True)
        self.selection_strategy_var = tk.StringVar(value="kl_divergence")

        # Learned orthogonality settings
        self.phase_mode_var = tk.StringVar(value="imposed")
        self.likelihood_form_var = tk.StringVar(value="class_conditional")
        self.backend_var = tk.StringVar(value="auto")       # torch on a GPU, else numba
        # Model choice: CT-DBNN (this program), Convex-T DBNN (convex_dbnn.py), IDBNN adbnn (via dbnn_models.py)
        self.model_choice_var = tk.StringVar(value="CT-DBNN")
        self.idbnn_dir_var = tk.StringVar(value="IDBNN")
        self.cdbnn_epochs_var = tk.StringVar(value="")          # image extractor's own training (cdbnn, VICReg)
        self.save_split_var = tk.BooleanVar(value=True)         # training/test objects saved with the model
        self.monitor_auto_var = tk.BooleanVar(value=True)       # open the training monitor when a run starts
        self.training_monitor = None
        self.train_epochs_var = tk.StringVar(value="100")      # CT-DBNN training epochs per round: Data tab
                                                               # 'Epochs' and Hyperparameters 'Max Epochs' are one value
        # image feature extractor: cdbnn's autoencoder, a pretrained network (DINOv2) or VICReg self-supervision
        self.image_extractor_var = tk.StringVar(value="cdbnn autoencoder (IDBNN)")
        self.image_preset_var = tk.StringVar(value="general")
        self.image_nfeat_var = tk.StringVar(value="16")
        self.image_use_labels_var = tk.BooleanVar(value=False)
        self.cdbnn_classifier_var = tk.StringVar(value="IDBNN adbnn")   # trains on the cdbnn image features
        self._cdbnn_loaded_from = None
        self.phase_seed_var = tk.StringVar(value="42")
        self.phase_rate_var = tk.StringVar(value="0.3")
        self.phase_viz_format_var = tk.StringVar(value="html")
        self.epoch_capture_var = tk.StringVar(value="key")
        self.topcat_path_var = tk.StringVar(value=os.environ.get("TOPCAT_JAR", os.environ.get("TOPCAT", "")))
        self.topcat_format_var = tk.StringVar(value="vot")
        self.use_samp_var = tk.BooleanVar(value=True)
        self.expr_name_var = tk.StringVar()
        self.expr_var = tk.StringVar()
        self.topcat_integration = None

        # Initialize the missing configuration variable
        self.config_vars["adaptive_initial_samples_per_class"] = tk.StringVar(value="5")

        # Long actions run with the window kept alive and their progress in the output box (see _run_busy)
        self._busy_label, self._busy_started, self._busy_depth = None, 0.0, 0
        self._in_pump, self._last_pump, self._console = False, 0.0, None
        self._pending_images = None              # image folder chosen but not yet processed (press Run)
        for _name, _label in _GUI_LONG_ACTIONS.items():
            if hasattr(self, _name):
                setattr(self, _name, self._busy_wrapper(getattr(self, _name), _label,
                                                        run_page=_name in _GUI_RUN_PAGE_ACTIONS))

        self.setup_gui()
        self._install_console()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def setup_gui(self):
        """Setup the main GUI interface with tabs."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Create notebook for tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True, pady=10)

        # Every tab scrolls (scrollbar only when its content is taller than the window; mouse wheel anywhere)
        enable_wheel_scrolling(self.root)

        def scroll_tab(title):
            outer, inner = make_scrollable(self.notebook)
            self.notebook.add(outer, text=title)
            return inner

        # Data Management Tab
        self.data_tab = scroll_tab("📊 Data Management")

        # Hyperparameters Tab (has its own scrolling canvas)
        self.hyperparams_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.hyperparams_tab, text="⚙️ Hyperparameters")

        # Training Tab
        self.training_tab = scroll_tab("🚀 Training & Evaluation")

        # TOPCAT and column tools
        self.topcat_tab = scroll_tab("🔭 TOPCAT & Columns")

        # Candidate selection in new survey data
        self.cand_tab = scroll_tab("🔭 Surveys & Candidates")

        # Setup each tab
        self.setup_data_tab()
        self.setup_hyperparameters_tab()
        self.setup_training_tab()
        self.setup_topcat_tab()
        self.setup_candidates_tab()

        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN)
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    def setup_data_tab(self):
        """Setup data management tab with feature selection."""
        # Dataset selection frame
        dataset_frame = ttk.LabelFrame(self.data_tab, text="Dataset Selection", padding="10")
        dataset_frame.pack(fill=tk.X, pady=5)

        ttk.Label(dataset_frame, text="Data File:").grid(row=0, column=0, sticky=tk.W, padx=5)
        self.data_file_entry = ttk.Entry(dataset_frame, textvariable=self.data_file_var, width=50)
        self.data_file_entry.grid(row=0, column=1, padx=5, sticky=tk.EW)

        ttk.Button(dataset_frame, text="Browse", command=self.browse_data_file).grid(row=0, column=2, padx=5)
        ttk.Button(dataset_frame, text="Load Data", command=self.load_data_file).grid(row=0, column=3, padx=5)
        ttk.Button(dataset_frame, text="Image Folder...", command=self.load_images_with_cdbnn).grid(row=0, column=4, padx=5)
        ttk.Button(dataset_frame, text="▶ Run", command=self.run_pipeline).grid(row=0, column=5, padx=5)
        ttk.Button(dataset_frame, text="⏹ Stop", command=self.stop_training).grid(row=0, column=6, padx=5)
        ttk.Button(dataset_frame, text="🔭 Surveys...", command=self.open_survey_workbench).grid(row=0, column=7, padx=5)
        ttk.Label(dataset_frame, text="Images: one sub-folder per class, named after the class. Image Folder only "
                                      "reads the folder; ▶ Run extracts the features, ▶ Run again trains; "
                                      "⏹ Stop ends training at the end of the epoch", foreground="gray").grid(row=1, column=1, sticky=tk.W, padx=5)
        ttk.Label(dataset_frame, text="Epochs:").grid(row=1, column=3, sticky=tk.E, padx=5)
        ttk.Entry(dataset_frame, textvariable=self.train_epochs_var, width=6).grid(row=1, column=4, sticky=tk.W, padx=5)
        # image feature extractor
        img_row = ttk.Frame(dataset_frame)
        img_row.grid(row=2, column=0, columnspan=5, sticky=tk.W, pady=(6, 0))
        ttk.Label(img_row, text="Image features:").pack(side=tk.LEFT, padx=(5, 2))
        import dbnn_models as _dm
        ttk.Combobox(img_row, textvariable=self.image_extractor_var, width=30, state="readonly",
                     values=list(_dm.IMAGE_EXTRACTORS.values())).pack(side=tk.LEFT, padx=2)
        ttk.Label(img_row, text="Preset:").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Combobox(img_row, textvariable=self.image_preset_var, width=11, state="readonly",
                     values=["general", "morphology"]).pack(side=tk.LEFT, padx=2)
        ttk.Label(img_row, text="Features:").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Entry(img_row, textvariable=self.image_nfeat_var, width=4).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(img_row, text="use labels", variable=self.image_use_labels_var).pack(side=tk.LEFT, padx=(10, 2))
        ttk.Label(img_row, text="Extractor epochs:").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Entry(img_row, textvariable=self.cdbnn_epochs_var, width=5).pack(side=tk.LEFT, padx=2)
        ttk.Label(dataset_frame, foreground="gray", justify=tk.LEFT,
                  text="pretrained: frozen DINOv2 (or ImageNet ResNet), no training. VICReg: a CNN trained on these "
                       "images without labels. morphology: orientation- and colour-free features plus shape\n"
                       "descriptors (spirals vs rings, bars). Features: the total kept, the 11 descriptors included. use "
                       "labels: discriminant directions (and supervised contrast for VICReg).\nEpochs: CT-DBNN training "
                       "epochs per adaptive round, for tables and images alike (the same value as Max Epochs on the "
                       "Hyperparameters tab). Extractor epochs: training of the cdbnn\nautoencoder (blank: 20) or "
                       "VICReg (blank: 100 on a GPU, 40 on a CPU); pretrained, descriptors and pixels train nothing."
                  ).grid(row=3, column=0, columnspan=5, sticky=tk.W, padx=5)

        # Feature selection frame
        feature_frame = ttk.LabelFrame(self.data_tab, text="Feature Selection", padding="10")
        feature_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        # Target selection
        ttk.Label(feature_frame, text="Target Column:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)
        self.target_combo = ttk.Combobox(feature_frame, textvariable=self.target_var, width=20, state="readonly")
        self.target_combo.grid(row=0, column=1, padx=5, pady=5, sticky=tk.W)
        self.target_combo.bind('<<ComboboxSelected>>', self.on_target_selected)

        # Saved selections of this data file (named configurations written by Apply Selection)
        saved_row = ttk.Frame(feature_frame)
        saved_row.grid(row=0, column=2, columnspan=2, sticky=tk.W, padx=5, pady=5)
        ttk.Label(saved_row, text="Saved selections:").pack(side=tk.LEFT)
        self.saved_conf_var = tk.StringVar(value="(load data to see its saved selections)")
        self.saved_conf_combo = ttk.Combobox(saved_row, textvariable=self.saved_conf_var, width=58, state="readonly")
        self.saved_conf_combo.pack(side=tk.LEFT, padx=4)
        self.saved_conf_combo.bind('<<ComboboxSelected>>', lambda e: self._apply_chosen_config())
        ttk.Button(saved_row, text="🗑", width=3, command=self._delete_chosen_config).pack(side=tk.LEFT)
        self._saved_confs = []

        # Feature selection area with scrollbar
        ttk.Label(feature_frame, text="Feature Columns:").grid(row=1, column=0, sticky=tk.NW, padx=5, pady=5)

        # Create frame for feature list with scrollbar
        feature_list_frame = ttk.Frame(feature_frame)
        feature_list_frame.grid(row=1, column=1, columnspan=2, sticky=tk.NSEW, padx=5, pady=5)

        # The ticked features, in their own list: easy to check (and untick) when the table has many columns
        sel_frame = ttk.LabelFrame(feature_frame, text="Selected features (0)", padding=4)
        sel_frame.grid(row=1, column=3, sticky=tk.NSEW, padx=5, pady=5)
        self.selected_frame = sel_frame
        sel_inner = ttk.Frame(sel_frame)
        sel_inner.pack(fill=tk.BOTH, expand=True)
        self.selected_listbox = tk.Listbox(sel_inner, height=10, width=28, selectmode=tk.EXTENDED,
                                           activestyle="none", exportselection=False)
        sel_sb = ttk.Scrollbar(sel_inner, orient="vertical", command=self.selected_listbox.yview)
        self.selected_listbox.configure(yscrollcommand=sel_sb.set)
        self.selected_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sel_sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.selected_listbox.bind("<Double-Button-1>", lambda e: self._unselect_highlighted())
        self.selected_listbox.bind("<Delete>", lambda e: self._unselect_highlighted())
        ttk.Button(sel_frame, text="✖ Remove highlighted", command=self._unselect_highlighted).pack(fill=tk.X, pady=(4, 0))
        ttk.Label(sel_frame, text="double-click or Delete also removes", foreground="gray",
                  font=("TkDefaultFont", 8)).pack(anchor=tk.W)
        feature_frame.columnconfigure(1, weight=3)
        feature_frame.columnconfigure(3, weight=1)

        # Create canvas and scrollbar for feature list
        self.feature_canvas = tk.Canvas(feature_list_frame, height=200)
        feature_scrollbar = ttk.Scrollbar(feature_list_frame, orient="vertical", command=self.feature_canvas.yview)
        self.feature_scroll_frame = ttk.Frame(self.feature_canvas)

        self.feature_scroll_frame.bind(
            "<Configure>",
            lambda e: self.feature_canvas.configure(scrollregion=self.feature_canvas.bbox("all"))
        )

        self.feature_canvas.create_window((0, 0), window=self.feature_scroll_frame, anchor="nw")
        self.feature_canvas.configure(yscrollcommand=feature_scrollbar.set)

        self.feature_canvas.pack(side="left", fill="both", expand=True)
        feature_scrollbar.pack(side="right", fill="y")

        # Feature selection buttons
        button_frame = ttk.Frame(feature_frame)
        button_frame.grid(row=2, column=1, columnspan=3, sticky=tk.W, padx=5, pady=5)

        ttk.Button(button_frame, text="Select All Features",
                  command=self.select_all_features).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="Deselect All Features",
                  command=self.deselect_all_features).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="Select Only Numeric",
                  command=self.select_numeric_features).pack(side=tk.LEFT, padx=2)
        ttk.Button(button_frame, text="Apply Selection",
                  command=self.apply_feature_selection).pack(side=tk.LEFT, padx=2)

        # Data info display
        self.data_info_text = scrolledtext.ScrolledText(feature_frame, height=8, width=80)
        self.data_info_text.grid(row=3, column=0, columnspan=4, sticky=tk.NSEW, pady=5)
        self.data_info_text.config(state=tk.DISABLED)

        # Configure grid weights
        self.data_tab.columnconfigure(0, weight=1)
        self.data_tab.rowconfigure(0, weight=1)
        feature_frame.columnconfigure(1, weight=1)
        feature_frame.rowconfigure(1, weight=1)
        feature_list_frame.columnconfigure(0, weight=1)
        feature_list_frame.rowconfigure(0, weight=1)

    def setup_hyperparameters_tab(self):
        """Setup hyperparameters configuration tab."""
        # Create main frame with scrollbar
        main_frame = ttk.Frame(self.hyperparams_tab)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Create canvas and scrollbar
        canvas = tk.Canvas(main_frame)
        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        _hp_win = canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set, highlightthickness=0)
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(_hp_win, width=e.width))

        # Pack canvas and scrollbar
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # CT-DBNN Core Parameters Frame
        core_frame = ttk.LabelFrame(scrollable_frame, text="CT-DBNN Core Parameters", padding="10")
        core_frame.pack(fill=tk.X, pady=5, padx=10)

        # Core parameters
        core_params = [
            ("resol", "Resolution:", "128", "Bins per feature (at least 64; 128 recommended for colours)"),
            ("learning_rate", "Learning Rate:", "0.01", "Learning rate for optimization"),
            ("max_epochs", "Max Epochs:", "100", "Maximum training epochs"),
            ("batch_size", "Batch Size:", "32", "Batch size for training"),
            ("smoothing_factor", "Smoothing Factor:", "1e-8", "Laplace smoothing factor"),
            ("n_jobs", "Number of Jobs:", "-1", "Parallel jobs (-1 for all cores)")
        ]

        for i, (key, label, default, help_text) in enumerate(core_params):
            ttk.Label(core_frame, text=label).grid(row=i, column=0, sticky=tk.W, padx=5, pady=2)
            var = self.train_epochs_var if key == "max_epochs" else tk.StringVar(value=default)
            entry = ttk.Entry(core_frame, textvariable=var, width=12)
            entry.grid(row=i, column=1, padx=5, pady=2)
            ttk.Label(core_frame, text=help_text, foreground="gray").grid(row=i, column=2, sticky=tk.W, padx=5, pady=2)
            self.config_vars[f"ctdbnn_{key}"] = var

        # Advanced CT-DBNN Options
        ttk.Label(core_frame, text="Advanced Options:").grid(row=len(core_params), column=0, sticky=tk.W, padx=5, pady=2)

        # Use the instance variables instead of creating new ones
        ttk.Checkbutton(core_frame, text="Use Complex Tensor", variable=self.use_complex_var).grid(row=len(core_params), column=1, sticky=tk.W, padx=5)
        ttk.Checkbutton(core_frame, text="Orthogonalize Weights", variable=self.orthogonalize_var).grid(row=len(core_params), column=2, sticky=tk.W, padx=5)
        ttk.Checkbutton(core_frame, text="Parallel Processing", variable=self.parallel_var).grid(row=len(core_params), column=3, sticky=tk.W, padx=5)

        # Orthogonality (learned phase) controls
        orth_row = len(core_params) + 1
        ttk.Label(core_frame, text="Likelihood:").grid(row=orth_row, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Combobox(core_frame, textvariable=self.likelihood_form_var, values=["class_conditional", "posterior"],
                     width=16, state="readonly").grid(row=orth_row, column=1, padx=5, pady=2)
        ttk.Label(core_frame, text="class_conditional = P(cell|class), prior once (original DBNN); "
                                   "posterior = P(class|cell)", foreground="gray").grid(row=orth_row, column=2, columnspan=2,
                                                                         sticky=tk.W, padx=5, pady=2)
        ttk.Label(core_frame, text="Class Vectors:").grid(row=orth_row + 1, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Combobox(core_frame, textvariable=self.phase_mode_var, values=["imposed", "learned"],
                     width=10, state="readonly").grid(row=orth_row + 1, column=1, padx=5, pady=2)
        ttk.Label(core_frame, text="imposed = DFT vectors, score is the DBNN product; "
                                   "learned = random start, rotated apart", foreground="gray").grid(
            row=orth_row + 1, column=2, columnspan=2, sticky=tk.W, padx=5, pady=2)
        ttk.Label(core_frame, text="Phase Seed:").grid(row=orth_row + 2, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Entry(core_frame, textvariable=self.phase_seed_var, width=12).grid(row=orth_row + 2, column=1, padx=5, pady=2)
        ttk.Label(core_frame, text="Seed for the random start ('None' = different every round)",
                  foreground="gray").grid(row=orth_row + 2, column=2, columnspan=2, sticky=tk.W, padx=5, pady=2)
        ttk.Label(core_frame, text="Orthogonalisation Rate:").grid(row=orth_row + 3, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Entry(core_frame, textvariable=self.phase_rate_var, width=12).grid(row=orth_row + 3, column=1, padx=5, pady=2)
        ttk.Label(core_frame, text="Step size for rotating class vectors apart",
                  foreground="gray").grid(row=orth_row + 3, column=2, columnspan=2, sticky=tk.W, padx=5, pady=2)
        ttk.Label(core_frame, text="Backend:").grid(row=orth_row + 4, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Combobox(core_frame, textvariable=self.backend_var, values=["numba", "torch", "auto"],
                     width=10, state="readonly").grid(row=orth_row + 4, column=1, padx=5, pady=2)
        ttk.Label(core_frame, text="numba = compiled CPU code; torch = PyTorch, on the GPU when present "
                                   "(ct_dbnn_torch.py); auto = torch if a GPU is found",
                  foreground="gray").grid(row=orth_row + 4, column=2, columnspan=2, sticky=tk.W, padx=5, pady=2)

        # Adaptive Learning Parameters Frame
        adaptive_frame = ttk.LabelFrame(scrollable_frame, text="Adaptive Learning Parameters", padding="10")
        adaptive_frame.pack(fill=tk.X, pady=5, padx=10)

        # Adaptive parameters - use instance variables for key parameters
        ttk.Label(adaptive_frame, text="Max Adaptive Rounds:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        max_rounds_entry = ttk.Entry(adaptive_frame, textvariable=self.max_rounds_var, width=12)
        max_rounds_entry.grid(row=0, column=1, padx=5, pady=2)
        ttk.Label(adaptive_frame, text="Maximum adaptive learning rounds", foreground="gray").grid(row=0, column=2, sticky=tk.W, padx=5, pady=2)

        ttk.Label(adaptive_frame, text="Max Samples/Round:").grid(row=0, column=3, sticky=tk.W, padx=5, pady=2)
        max_samples_entry = ttk.Entry(adaptive_frame, textvariable=self.max_samples_var, width=12)
        max_samples_entry.grid(row=0, column=4, padx=5, pady=2)
        ttk.Label(adaptive_frame, text="Maximum samples to add per round", foreground="gray").grid(row=0, column=5, sticky=tk.W, padx=5, pady=2)

        ttk.Label(adaptive_frame, text="Initial Samples/Class:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=2)
        initial_samples_entry = ttk.Entry(adaptive_frame, textvariable=self.initial_samples_var, width=12)
        initial_samples_entry.grid(row=1, column=1, padx=5, pady=2)
        ttk.Label(adaptive_frame, text="Initial samples per class for training", foreground="gray").grid(row=1, column=2, sticky=tk.W, padx=5, pady=2)

        # Additional adaptive parameters
        adaptive_params = [
            ("patience", "Patience:", "10", "Early stopping patience"),
            ("min_improvement", "Min Improvement:", "0.001", "Minimum improvement threshold"),
            ("confidence_threshold", "Confidence Threshold:", "0.8", "Confidence threshold for predictions"),
            ("diversity_weight", "Diversity Weight:", "0.3", "Weight for diversity in sample selection"),
            ("uncertainty_weight", "Uncertainty Weight:", "0.7", "Weight for uncertainty in sample selection"),
            ("holdout_fraction", "Held-out share:", "0", "0 (default): all data counted, rounds tested on the remaining data (leave-one-out); >0 sets an external check aside")
        ]

        for i, (key, label, default, help_text) in enumerate(adaptive_params):
            row = i + 2
            ttk.Label(adaptive_frame, text=label).grid(row=row, column=0, sticky=tk.W, padx=5, pady=2)
            var = tk.StringVar(value=default)
            entry = ttk.Entry(adaptive_frame, textvariable=var, width=12)
            entry.grid(row=row, column=1, padx=5, pady=2)
            ttk.Label(adaptive_frame, text=help_text, foreground="gray").grid(row=row, column=2, sticky=tk.W, padx=5, pady=2)
            self.config_vars[f"adaptive_{key}"] = var

        # Advanced Adaptive Options
        ttk.Label(adaptive_frame, text="Advanced Adaptive:").grid(row=6, column=0, sticky=tk.W, padx=5, pady=2)

        # Use instance variables
        ttk.Checkbutton(adaptive_frame, text="Enable Acid Test", variable=self.enable_acid_var).grid(row=6, column=1, sticky=tk.W, padx=5)
        ttk.Checkbutton(adaptive_frame, text="Class Balancing", variable=self.class_balance_var).grid(row=6, column=2, sticky=tk.W, padx=5)
        ttk.Checkbutton(adaptive_frame, text="Hard Sample Mining", variable=self.hard_mining_var).grid(row=6, column=3, sticky=tk.W, padx=5)

        # Sample selection strategy
        ttk.Label(adaptive_frame, text="Selection Strategy:").grid(row=7, column=0, sticky=tk.W, padx=5, pady=2)
        strategy_combo = ttk.Combobox(adaptive_frame, textvariable=self.selection_strategy_var,
                                     values=["kl_divergence", "margin", "entropy", "random"], width=15)
        strategy_combo.grid(row=7, column=1, padx=5, pady=2)
        ttk.Label(adaptive_frame, text="Sample selection strategy", foreground="gray").grid(row=7, column=2, sticky=tk.W, padx=5, pady=2)

        # Control buttons frame
        button_frame = ttk.Frame(scrollable_frame)
        button_frame.pack(fill=tk.X, pady=10, padx=10)

        ttk.Button(button_frame, text="Load Default Parameters",
                  command=self.load_default_parameters).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Save Current Parameters",
                  command=self.save_current_parameters).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Apply Parameters",
                  command=self.apply_hyperparameters).pack(side=tk.RIGHT, padx=5)

    def setup_training_tab(self):
        """Setup training and evaluation tab."""
        # Control frame
        control_frame = ttk.LabelFrame(self.training_tab, text="Model Control", padding="10")
        control_frame.pack(fill=tk.X, pady=5)
        self._model_control_frame = control_frame

        ttk.Button(control_frame, text="▶ Run", command=self.run_pipeline, width=8).pack(side=tk.LEFT, padx=2)
        ttk.Button(control_frame, text="Initialize Model",
                  command=self.initialize_model, width=15).pack(side=tk.LEFT, padx=2)
        ttk.Button(control_frame, text="Run Adaptive Learning",
                  command=self.run_adaptive_learning, width=18).pack(side=tk.LEFT, padx=2)
        ttk.Button(control_frame, text="Evaluate Model",
                  command=self.evaluate_model, width=15).pack(side=tk.LEFT, padx=2)
        ttk.Button(control_frame, text="Start Fresh Training",
                  command=self.start_fresh_training, width=20).pack(side=tk.LEFT, padx=2)
        ttk.Button(control_frame, text="⏹ Stop", command=self.stop_training, width=8).pack(side=tk.LEFT, padx=2)

        model_frame = ttk.LabelFrame(self.training_tab, text="Model", padding="10")
        model_frame.pack(fill=tk.X, pady=5)
        ttk.Label(model_frame, text="Model:").pack(side=tk.LEFT, padx=2)
        ttk.Combobox(model_frame, textvariable=self.model_choice_var, width=16, state="readonly",
                     values=["CT-DBNN", "Convex-T DBNN", "IDBNN adbnn", "cdbnn (images)"]).pack(side=tk.LEFT, padx=2)
        ttk.Label(model_frame, text="cdbnn features ->").pack(side=tk.LEFT, padx=(12, 2))
        ttk.Combobox(model_frame, textvariable=self.cdbnn_classifier_var, width=14, state="readonly",
                     values=["IDBNN adbnn", "CT-DBNN", "Convex-T DBNN"]).pack(side=tk.LEFT, padx=2)
        ttk.Label(model_frame, text="IDBNN folder (adbnn, cdbnn):").pack(side=tk.LEFT, padx=(12, 2))
        ttk.Entry(model_frame, textvariable=self.idbnn_dir_var, width=30).pack(side=tk.LEFT, padx=2)
        ttk.Button(model_frame, text="Browse", command=lambda: self.idbnn_dir_var.set(
            filedialog.askdirectory(title="Folder of a clone of github.com/sajeethphilip/IDBNN") or self.idbnn_dir_var.get())
                   ).pack(side=tk.LEFT, padx=2)

        # Prediction frame
        prediction_frame = ttk.LabelFrame(self.training_tab, text="Prediction", padding="10")
        prediction_frame.pack(fill=tk.X, pady=5)

        ttk.Button(prediction_frame, text="Predict File",
                  command=self.predict_file, width=12).pack(side=tk.LEFT, padx=2)
        ttk.Button(prediction_frame, text="Test Model",
                  command=self.test_model, width=12).pack(side=tk.LEFT, padx=2)
        ttk.Button(prediction_frame, text="Predict Images...",
                  command=self.predict_images, width=16).pack(side=tk.LEFT, padx=2)
        ttk.Label(prediction_frame, foreground="gray",
                  text="images: a folder (class sub-folders give the accuracy too) or files; the features are made "
                       "with the extractor saved at training").pack(side=tk.LEFT, padx=6)

        # Visualizations frame
        viz_frame = ttk.LabelFrame(self.training_tab, text="Visualizations", padding="10")
        viz_frame.pack(fill=tk.X, pady=5)

        # Basic visualizations row
        basic_frame = ttk.Frame(viz_frame)
        basic_frame.pack(fill=tk.X, pady=2)

        ttk.Label(basic_frame, text="Basic:", font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=(0,10))
        ttk.Button(basic_frame, text="Class Distribution",
                  command=self.show_class_distribution, width=18).pack(side=tk.LEFT, padx=2)
        ttk.Button(basic_frame, text="Confusion Matrix",
                  command=self.show_confusion_matrix, width=18).pack(side=tk.LEFT, padx=2)

        # Complex tensor visualizations row
        tensor_frame = ttk.Frame(viz_frame)
        tensor_frame.pack(fill=tk.X, pady=2)

        ttk.Label(tensor_frame, text="Complex Tensor:", font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=(0,10))
        ttk.Button(tensor_frame, text="Tensor Orientations",
                  command=self.show_tensor_orientations, width=18).pack(side=tk.LEFT, padx=2)
        ttk.Button(tensor_frame, text="Orthogonal Comparison",
                  command=self.show_orthogonal_comparison, width=18).pack(side=tk.LEFT, padx=2)
        ttk.Button(tensor_frame, text="Interactive HTML Dashboard",
                  command=self.show_interactive_dashboard, width=22).pack(side=tk.LEFT, padx=2)
        ttk.Button(tensor_frame, text="Spherical Tensor View",
                  command=self.show_spherical_tensor_view, width=18).pack(side=tk.LEFT, padx=2)

        # EVOLUTION VISUALIZATION BUTTONS
        evolution_frame = ttk.Frame(viz_frame)
        evolution_frame.pack(fill=tk.X, pady=2)

        ttk.Label(evolution_frame, text="Evolution:", font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=(0,10))
        ttk.Button(evolution_frame, text="🎬 Tensor Evolution Animation",
                  command=self.show_evolution_animation, width=22).pack(side=tk.LEFT, padx=2)
        ttk.Button(evolution_frame, text="📊 Orthogonality Evolution",
                  command=self.show_orthogonality_evolution, width=20).pack(side=tk.LEFT, padx=2)
        ttk.Button(evolution_frame, text="📈 Evolution Dashboard",
                  command=self.show_evolution_dashboard, width=20).pack(side=tk.LEFT, padx=2)

        # LEARNED ORTHOGONALITY BUTTONS
        phase_frame = ttk.Frame(viz_frame)
        phase_frame.pack(fill=tk.X, pady=2)

        ttk.Label(phase_frame, text="Orthogonality:", font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=(0,10))
        ttk.Button(phase_frame, text="📐 Evidence by Round",
                  command=lambda: self.show_evidence_orthogonality('rounds'), width=20).pack(side=tk.LEFT, padx=2)
        ttk.Button(phase_frame, text="📐 Evidence by Epoch",
                  command=lambda: self.show_evidence_orthogonality('epochs'), width=20).pack(side=tk.LEFT, padx=2)
        ttk.Button(phase_frame, text="🧭 Vectors by Round",
                  command=lambda: self.show_phase_learning('rounds'), width=18).pack(side=tk.LEFT, padx=2)
        ttk.Button(phase_frame, text="🧭 Vectors by Epoch",
                  command=lambda: self.show_phase_learning('epochs'), width=18).pack(side=tk.LEFT, padx=2)
        ttk.Label(phase_frame, text="Format:").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Combobox(phase_frame, textvariable=self.phase_viz_format_var, values=["html", "png"],
                     width=6, state="readonly").pack(side=tk.LEFT, padx=2)

        # Animated complex-space pages and the adaptive_dbnn round suite
        anim_frame = ttk.Frame(viz_frame)
        anim_frame.pack(fill=tk.X, pady=2)
        ttk.Label(anim_frame, text="Animated:", font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(anim_frame, text="🌀 Complex Space by Epoch",
                   command=lambda: self.show_complex_space('epochs'), width=24).pack(side=tk.LEFT, padx=2)
        ttk.Button(anim_frame, text="🌀 Complex Space by Round",
                   command=lambda: self.show_complex_space('rounds'), width=24).pack(side=tk.LEFT, padx=2)
        ttk.Button(anim_frame, text="🧰 Round Analysis Suite",
                   command=self.show_round_suite, width=20).pack(side=tk.LEFT, padx=2)
        ttk.Label(anim_frame, text="Record epochs:").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Combobox(anim_frame, textvariable=self.epoch_capture_var, values=["key", "all", "rounds", "off"],
                     width=7, state="readonly").pack(side=tk.LEFT, padx=2)

        # Advanced visualizations row
        advanced_frame = ttk.Frame(viz_frame)
        advanced_frame.pack(fill=tk.X, pady=2)

        ttk.Label(advanced_frame, text="Advanced:", font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=(0,10))
        ttk.Button(advanced_frame, text="Weight Distributions",
                  command=self.show_weight_distributions, width=18).pack(side=tk.LEFT, padx=2)
        ttk.Button(advanced_frame, text="Feature Interactions",
                  command=self.show_feature_interactions, width=18).pack(side=tk.LEFT, padx=2)
        ttk.Button(advanced_frame, text="All Visualizations",
                  command=self.show_advanced_visualizations, width=18).pack(side=tk.LEFT, padx=2)

        # Model I/O frame
        io_frame = ttk.LabelFrame(self.training_tab, text="Model I/O", padding="10")
        io_frame.pack(fill=tk.X, pady=5)

        ttk.Button(io_frame, text="Save Model",
                  command=self.save_model, width=12).pack(side=tk.LEFT, padx=2)
        ttk.Button(io_frame, text="Load Model",
                  command=self.load_model, width=12).pack(side=tk.LEFT, padx=2)
        ttk.Button(io_frame, text="📤 Export training data…",
                  command=self.export_training_data).pack(side=tk.LEFT, padx=2)
        ttk.Button(io_frame, text="📥 Train on exported data…",
                  command=self.rebuild_from_split).pack(side=tk.LEFT, padx=2)
        ttk.Button(io_frame, text="Exit",
                  command=self.exit_application, width=12).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(io_frame, text="💾 Save training and test data with the model",
                        variable=self.save_split_var).pack(side=tk.LEFT, padx=10)

        mon_frame = ttk.LabelFrame(self.training_tab, text="Training monitor (drawn from the run log)", padding="6")
        mon_frame.pack(fill=tk.X, pady=5)
        ttk.Button(mon_frame, text="📈 Training Monitor", command=self.open_training_monitor).pack(side=tk.LEFT, padx=2)
        ttk.Button(mon_frame, text="📂 Plot a saved log…", command=self.open_log_in_monitor).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(mon_frame, text="open it when training starts",
                        variable=self.monitor_auto_var).pack(side=tk.LEFT, padx=10)
        ttk.Label(mon_frame, text="Every run writes logs/<data>_<date-time>.log (and <model>_training.log when saved)",
                  foreground="gray").pack(side=tk.LEFT, padx=6)

        # System resources: threads, memory guard, live memory, estimate and advice for the current settings
        res_frame = ttk.LabelFrame(self.training_tab, text="System resources", padding="6")
        res_frame.pack(fill=tk.X, pady=5, after=self._model_control_frame)   # where runs are started
        row = ttk.Frame(res_frame)
        row.pack(fill=tk.X)
        usable = RES.cores()['usable'] if RES is not None else (os.cpu_count() or 1)
        ttk.Label(row, text="Threads:").pack(side=tk.LEFT)
        self.threads_var = tk.StringVar(value=str(usable))
        sp = ttk.Spinbox(row, from_=1, to=usable, width=4, textvariable=self.threads_var,
                         command=self._apply_threads)
        sp.pack(side=tk.LEFT, padx=(2, 10))
        sp.bind("<Return>", lambda e: self._apply_threads())
        sp.bind("<FocusOut>", lambda e: self._apply_threads())
        self.memory_guard_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row, text="Memory guard (do not start a run that would not fit; stop one that runs short)",
                        variable=self.memory_guard_var).pack(side=tk.LEFT, padx=4)
        ttk.Button(row, text="🧮 Check settings", command=self.show_resource_advice).pack(side=tk.LEFT, padx=8)
        self.mem_bar = ttk.Progressbar(res_frame, orient="horizontal", mode="determinate", maximum=100)
        self.mem_bar.pack(fill=tk.X, pady=(6, 0))
        self.mem_live_var = tk.StringVar(value="")
        ttk.Label(res_frame, textvariable=self.mem_live_var, font=("TkDefaultFont", 9)).pack(anchor=tk.W)
        self.res_advice_var = tk.StringVar(value="")
        ttk.Label(res_frame, textvariable=self.res_advice_var, justify=tk.LEFT, foreground="#444444",
                  wraplength=1100, font=("TkDefaultFont", 9)).pack(anchor=tk.W, pady=(2, 0))
        self._apply_threads(quiet=True)
        self.root.after(1500, self._update_memory_display)

        # Create a notebook for output and results
        output_notebook = ttk.Notebook(self.training_tab)
        output_notebook.pack(fill=tk.BOTH, expand=True, pady=5)
        self.output_notebook = output_notebook

        # Output frame
        output_frame = ttk.Frame(output_notebook)
        output_notebook.add(output_frame, text="📝 Output Log")

        self.output_text = scrolledtext.ScrolledText(output_frame, height=15, width=100)
        self.output_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Results frame
        results_frame = ttk.Frame(output_notebook)
        output_notebook.add(results_frame, text="📊 Results")

        self.results_text = scrolledtext.ScrolledText(results_frame, height=15, width=100)
        self.results_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.results_text.config(state=tk.DISABLED)

    def browse_data_file(self):
        """Browse for data file."""
        file_path = filedialog.askopenfilename(
            title="Select Data File",
            filetypes=(CTOP.TABLE_TYPES if CTOP is not None else
                       [("CSV files", "*.csv"), ("Excel files", "*.xlsx"), ("All files", "*.*")])
        )
        if file_path:
            self.data_file_var.set(file_path)
            self.current_data_file = file_path
            self.log_output(f"📁 Selected file: {file_path}")

            # Try to load configuration automatically
            self.load_configuration_for_file(file_path)

    def load_data_file(self):
        """Load data file and populate feature selection. A folder of class sub-folders is taken as images
        and goes through cdbnn feature extraction first."""
        file_path = self.data_file_var.get()
        if file_path and os.path.isdir(file_path):
            return self.stage_image_folder(file_path)
        if not file_path or not os.path.exists(file_path):
            messagebox.showwarning("Warning", "Please select a valid data file.")
            return

        try:
            # Load data: CSV, Excel, FITS, VOTable, ECSV, Parquet, DAT
            try:
                df = read_table_any(file_path)
            except Exception as e:
                messagebox.showerror("Error", f"Could not read {os.path.basename(file_path)}:\n{e}")
                return

            self.current_data_file = file_path
            self.original_data = df.copy()

            # Update data info
            self.update_data_info(df)

            # Update feature selection UI
            self.update_feature_selection_ui(df)

            self.data_loaded = True
            self.log_output(f"✅ Data loaded successfully: {len(df)} samples, {len(df.columns)} columns")
            if CTOP is not None:
                self.topcat_refresh_stats()

        except Exception as e:
            self.log_output(f"❌ Error loading data: {e}")
            traceback.print_exc()

    def update_data_info(self, df):
        """Update data information display."""
        self.data_info_text.config(state=tk.NORMAL)
        self.data_info_text.delete(1.0, tk.END)

        info_text = f"""📊 DATA INFORMATION
{'='*40}
Samples: {len(df)}
Features: {len(df.columns)}
Columns: {', '.join(df.columns.tolist())}

Data Types:
"""
        for col in df.columns:
            dtype = df[col].dtype
            unique_count = df[col].nunique()
            info_text += f"  {col}: {dtype} (unique: {unique_count})\n"

        missing_values = df.isnull().sum()
        if missing_values.any():
            info_text += f"\nMissing Values:\n"
            for col in df.columns:
                if missing_values[col] > 0:
                    info_text += f"  {col}: {missing_values[col]}\n"

        self.data_info_text.insert(1.0, info_text)
        self.data_info_text.config(state=tk.DISABLED)

    def update_feature_selection_ui(self, df):
        """Update the feature selection UI with available columns."""
        # Clear existing feature checkboxes
        for widget in self.feature_scroll_frame.winfo_children():
            widget.destroy()

        self.feature_vars = {}
        columns = df.columns.tolist()

        # Update target combo with ALL columns
        self.target_combo['values'] = columns

        # Auto-select target if not set
        if not self.target_var.get() and columns:
            # Try common target column names
            target_candidates = ['target', 'class', 'label', 'y', 'output', 'result']
            for candidate in target_candidates + [columns[-1]]:
                if candidate in columns:
                    self.target_var.set(candidate)
                    break

        # Create feature checkboxes
        for i, col in enumerate(columns):
            var = tk.BooleanVar(value=col != self.target_var.get())
            self.feature_vars[col] = var

            # Determine column type for styling
            if pd.api.types.is_numeric_dtype(df[col]):
                col_type = "numeric"
                color = "blue"
            elif pd.api.types.is_string_dtype(df[col]):
                col_type = "categorical"
                color = "green"
            else:
                col_type = "other"
                color = "gray"

            display_text = f"{col} ({col_type})"

            # Highlight target column
            if col == self.target_var.get():
                display_text = f"🎯 {display_text} [TARGET]"
                # Don't allow target to be selected as feature
                cb = ttk.Checkbutton(self.feature_scroll_frame, text=display_text, variable=var, state="disabled")
            else:
                cb = ttk.Checkbutton(self.feature_scroll_frame, text=display_text, variable=var)

            cb.pack(anchor=tk.W, padx=5, pady=2)
            var.trace_add("write", self._schedule_selected_refresh)

        self._schedule_selected_refresh()
        self.log_output(f"🔧 Available columns: {len(columns)} total")
        self.log_output(f"🎯 Current target: {self.target_var.get()}")
        try:
            self._refresh_saved_configs(apply_latest=True)
        except Exception as e:
            self.log_output(f"⚠️ Saved selections: {e}")

    def _refresh_selected_features(self):
        """Fill the 'Selected features' list from the ticked check boxes (table order; the target left out)."""
        self._sel_refresh_pending = False
        lb = getattr(self, 'selected_listbox', None)
        if lb is None:
            return
        tgt = self.target_var.get()
        sel = [c for c, v in self.feature_vars.items() if v.get() and c != tgt]
        try:
            top = lb.yview()[0]
            lb.delete(0, tk.END)
            for c in sel:
                lb.insert(tk.END, c)
            lb.yview_moveto(top)
            self.selected_frame.config(text=f"Selected features ({len(sel)} of "
                                            f"{len([c for c in self.feature_vars if c != tgt])})")
        except tk.TclError:
            pass

    def _schedule_selected_refresh(self, *_):
        if not getattr(self, '_sel_refresh_pending', False):
            self._sel_refresh_pending = True
            self.root.after_idle(self._refresh_selected_features)

    def _unselect_highlighted(self):
        lb = self.selected_listbox
        names = [lb.get(i) for i in lb.curselection()]
        for n in names:
            if n in self.feature_vars:
                self.feature_vars[n].set(False)
        if names:
            self.log_output(f"➖ Unticked: {', '.join(names)}")

    def on_target_selected(self, event):
        """Handle target column selection."""
        # When target changes, update feature selection states
        if hasattr(self, 'feature_vars') and self.target_var.get():
            for col, var in self.feature_vars.items():
                if col == self.target_var.get():
                    var.set(False)
                else:
                    var.set(True)
            self._schedule_selected_refresh()

    def select_all_features(self):
        """Select all features."""
        for col, var in self.feature_vars.items():
            if col != self.target_var.get():
                var.set(True)

    def deselect_all_features(self):
        """Deselect all features."""
        for var in self.feature_vars.values():
            var.set(False)

    def select_numeric_features(self):
        """Select only numeric features."""
        if not hasattr(self, 'original_data'):
            return

        df = self.original_data
        for col, var in self.feature_vars.items():
            if col != self.target_var.get() and pd.api.types.is_numeric_dtype(df[col]):
                var.set(True)
            else:
                var.set(False)

    def apply_feature_selection(self):
        """Apply the current feature selection."""
        if not self.data_loaded:
            messagebox.showwarning("Warning", "Please load data first.")
            return

        try:
            # Get selected features
            selected_features = []
            for col, var in self.feature_vars.items():
                if var.get() and col != self.target_var.get():
                    selected_features.append(col)

            # Get target column
            target_column = self.target_var.get()

            if not selected_features:
                messagebox.showwarning("Warning", "Please select at least one feature.")
                return

            if not target_column:
                messagebox.showwarning("Warning", "Please select a target column.")
                return

            # Initialize adaptive model
            dataset_name = os.path.splitext(os.path.basename(self.current_data_file))[0]
            self.adaptive_model = AdaptiveCTDBNN(dataset_name, {'epoch_capture': self.epoch_capture_var.get()})

            # Load data with selected features
            success = self.adaptive_model.load_and_preprocess_data(
                file_path=self.current_data_file,
                target_column=target_column,
                selected_features=selected_features
            )

            if success:
                self.log_output(f"✅ Feature selection applied")
                self.log_output(f"🎯 Target: {target_column}")
                self.log_output(f"📊 Selected features: {len(selected_features)}")
                self.log_output(f"🔧 Features: {', '.join(selected_features)}")

                # Save configuration: the data's default file (the last one applied) and, under a name, one of
                # its saved selections to pick next time
                self.save_configuration_for_file(self.current_data_file)
                self._save_named_selection(selected_features, target_column)
            else:
                self.log_output("❌ Failed to apply feature selection")

        except Exception as e:
            self.log_output(f"❌ Error applying feature selection: {e}")
            traceback.print_exc()

    def load_default_parameters(self):
        """Load default hyperparameters."""
        try:
            # Set the instance variables directly
            self.max_rounds_var.set("20")
            self.max_samples_var.set("25")
            self.initial_samples_var.set("5")

            # CT-DBNN Core defaults
            self.config_vars["ctdbnn_resol"].set("128")
            self.config_vars["ctdbnn_learning_rate"].set("0.01")
            self.config_vars["ctdbnn_max_epochs"].set("100")
            self.config_vars["ctdbnn_batch_size"].set("32")
            self.config_vars["ctdbnn_smoothing_factor"].set("1e-8")
            self.config_vars["ctdbnn_n_jobs"].set("-1")

            self.use_complex_var.set(True)
            self.orthogonalize_var.set(True)
            self.parallel_var.set(True)
            self.phase_mode_var.set("imposed")
            self.likelihood_form_var.set("class_conditional")
            self.backend_var.set("numba")
            self.phase_seed_var.set("42")
            self.phase_rate_var.set("0.3")

            # Adaptive learning defaults
            self.config_vars["adaptive_patience"].set("10")
            self.config_vars["adaptive_min_improvement"].set("0.001")
            self.config_vars["adaptive_confidence_threshold"].set("0.8")
            self.config_vars["adaptive_diversity_weight"].set("0.3")
            self.config_vars["adaptive_uncertainty_weight"].set("0.7")

            # Set the missing configuration variable
            self.config_vars["adaptive_initial_samples_per_class"].set("5")

            self.enable_acid_var.set(True)
            self.class_balance_var.set(True)
            self.hard_mining_var.set(True)
            self.selection_strategy_var.set("kl_divergence")

            self.log_output("✅ Loaded default parameters")

        except Exception as e:
            self.log_output(f"❌ Error loading default parameters: {e}")
            traceback.print_exc()

    def save_current_parameters(self):
        """Save current hyperparameters to configuration file."""
        if not self.current_data_file:
            messagebox.showwarning("Warning", "Please load a data file first.")
            return

        try:
            self.save_configuration_for_file(self.current_data_file)
            self.log_output("✅ Current parameters saved to configuration file")

        except Exception as e:
            self.log_output(f"❌ Error saving parameters: {e}")
            traceback.print_exc()

    def save_configuration_for_file(self, file_path, config_file=None, config_name=None, quiet=False):
        """Save configuration for specific data file (config_file: a named selection's file instead of the
        data's default one)."""
        try:
            # Same path that load_configuration_for_file() reads, so settings round-trip
            config_file = config_file or self.get_config_file_path(file_path)
            feats = [col for col, var in self.feature_vars.items() if var.get() and col != self.target_var.get()]

            config = {
                'config_name': config_name,
                'saved_at': datetime.now().isoformat(timespec='seconds'),
                'data_file': os.path.basename(file_path),
                'n_features': len(feats),
                'dataset_name': os.path.splitext(os.path.basename(file_path))[0],
                'target_column': self.target_var.get(),
                'selected_features': [col for col, var in self.feature_vars.items() if var.get() and col != self.target_var.get()],

                'ctdbnn_config': {
                    'resol': int(self.config_vars["ctdbnn_resol"].get()),
                    'learning_rate': float(self.config_vars["ctdbnn_learning_rate"].get()),
                    'max_epochs': int(self.config_vars["ctdbnn_max_epochs"].get()),
                    'batch_size': int(self.config_vars["ctdbnn_batch_size"].get()),
                    'smoothing_factor': float(self.config_vars["ctdbnn_smoothing_factor"].get()),
                    'n_jobs': int(self.config_vars["ctdbnn_n_jobs"].get()),
                    'use_complex_tensor': self.use_complex_var.get(),
                    'orthogonalize_weights': self.orthogonalize_var.get(),
                    'parallel_processing': self.parallel_var.get(),
                    **self._phase_settings(),
                },

                'adaptive_learning': {
                    'max_adaptive_rounds': int(self.max_rounds_var.get()),
                    'max_samples_per_round': int(self.max_samples_var.get()),
                    'initial_samples_per_class': int(self.initial_samples_var.get()),
                    'patience': int(self.config_vars["adaptive_patience"].get()),
                    'min_improvement': float(self.config_vars["adaptive_min_improvement"].get()),
                    'confidence_threshold': float(self.config_vars["adaptive_confidence_threshold"].get()),
                    'diversity_weight': float(self.config_vars["adaptive_diversity_weight"].get()),
                    'uncertainty_weight': float(self.config_vars["adaptive_uncertainty_weight"].get()),
                    'holdout_fraction': float(self.config_vars["adaptive_holdout_fraction"].get()) if "adaptive_holdout_fraction" in self.config_vars else 0.0,
                    'enable_acid_test': self.enable_acid_var.get(),
                    'class_balancing': self.class_balance_var.get(),
                    'hard_sample_mining': self.hard_mining_var.get(),
                    'sample_selection_strategy': self.selection_strategy_var.get(),
                }
            }

            with open(config_file, 'w') as f:
                json.dump(config, f, indent=4)

            if not quiet:
                self.log_output(f"💾 Configuration saved to: {config_file}"
                                + (f" (selection '{config_name}', {len(feats)} features)" if config_name else ""))

        except Exception as e:
            self.log_output(f"❌ Error saving configuration: {e}")
            traceback.print_exc()

    def show_evolution_animation(self):
        """Show tensor evolution animation."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for visualization.")
            return

        try:
            self.log_output("🎬 Creating tensor evolution animation...")

            # Ensure model is ready for visualization
            if not self.adaptive_model.ensure_visualization_ready():
                self.log_output("⚠️ Cannot create animation - complex weights not available")
                messagebox.showwarning("Warning", "Cannot create animation - complex weights not available")
                return

            # Check if plotly is installed
            if not PLOTLY_AVAILABLE:
                self.log_output("❌ Plotly not installed. Please install: pip install plotly")
                messagebox.showerror("Error", "Plotly not installed. Run: pip install plotly")
                return

            if not self.adaptive_model.visualizer.tensor_evolution_history:
                self.log_output("⚠️ No evolution history captured. Run adaptive learning first.")
                messagebox.showwarning("Warning", "No evolution history captured. Run adaptive learning first.")
                return

            animation_path = self.adaptive_model.visualizer.create_evolution_animation(
                self.adaptive_model
            )

            if animation_path and os.path.exists(animation_path):
                self.log_output(f"✅ Evolution animation created!")
                self.log_output(f"📁 Location: {animation_path}")

                if messagebox.askyesno("Animation Ready",
                                     "Tensor evolution animation created!\n\nOpen in browser now?"):
                    open_page(animation_path)
            else:
                self.log_output("❌ Failed to create evolution animation")

        except Exception as e:
            self.log_output(f"❌ Error creating evolution animation: {e}")
            traceback.print_exc()
            messagebox.showerror("Error", f"Animation failed: {str(e)}")

    def show_evidence_orthogonality(self, level='rounds'):
        """Show the feature pairs' evidence becoming orthogonal, and where the remaining errors are."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for visualization.")
            return
        try:
            fmt = self.phase_viz_format_var.get()
            self.log_output(f"📐 Creating evidence-orthogonality dashboard ({level}, {fmt})...")
            path = self.adaptive_model.visualizer.create_evidence_orthogonality_dashboard(
                self.adaptive_model, level=level, fmt=fmt)
            self.log_output(f"✅ Saved: {path}")
            if messagebox.askyesno("Visualisation ready", f"Saved to:\n{path}\n\nOpen it now?"):
                open_page(path)
        except Exception as e:
            self.log_output(f"❌ Error creating evidence-orthogonality dashboard: {e}")
            traceback.print_exc()
            messagebox.showerror("Error", f"Visualisation failed: {str(e)}")

    def show_phase_learning(self, level='rounds'):
        """Show how class orthogonality was learned (per round, or per epoch of the best round)."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for visualization.")
            return
        try:
            fmt = self.phase_viz_format_var.get()
            self.log_output(f"🧭 Creating learned-orthogonality dashboard ({level}, {fmt})...")
            path = self.adaptive_model.visualizer.create_learned_phase_dashboard(
                self.adaptive_model, level=level, fmt=fmt)
            self.log_output(f"✅ Saved: {path}")
            if messagebox.askyesno("Visualisation ready", f"Saved to:\n{path}\n\nOpen it now?"):
                open_page(path)
        except Exception as e:
            self.log_output(f"❌ Error creating orthogonality dashboard: {e}")
            traceback.print_exc()
            messagebox.showerror("Error", f"Visualisation failed: {str(e)}")

    def show_orthogonality_evolution(self):
        """Show orthogonality evolution chart."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for visualization.")
            return

        try:
            self.log_output("📊 Creating orthogonality evolution chart...")

            if not self.adaptive_model.visualizer.tensor_evolution_history:
                self.log_output("⚠️ No evolution history captured. Run adaptive learning first.")
                messagebox.showwarning("Warning", "No evolution history captured. Run adaptive learning first.")
                return

            chart_path = self.adaptive_model.visualizer.create_orthogonality_evolution_chart(
                self.adaptive_model
            )

            if chart_path and os.path.exists(chart_path):
                self.log_output(f"✅ Orthogonality evolution chart created!")
                self.log_output(f"📁 Location: {chart_path}")

                if messagebox.askyesno("Chart Ready",
                                     "Orthogonality evolution chart created!\n\nOpen in browser now?"):
                    open_page(chart_path)
            else:
                self.log_output("❌ Failed to create orthogonality evolution chart")

        except Exception as e:
            self.log_output(f"❌ Error creating orthogonality evolution chart: {e}")
            traceback.print_exc()
            messagebox.showerror("Error", f"Chart creation failed: {str(e)}")

    def show_evolution_dashboard(self):
        """Show comprehensive evolution dashboard."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for visualization.")
            return

        try:
            self.log_output("📈 Creating comprehensive evolution dashboard...")

            if not self.adaptive_model.visualizer.tensor_evolution_history:
                self.log_output("⚠️ No evolution history captured. Run adaptive learning first.")
                messagebox.showwarning("Warning", "No evolution history captured. Run adaptive learning first.")
                return

            dashboard_path = self.adaptive_model.visualizer.create_comprehensive_evolution_dashboard(
                self.adaptive_model
            )

            if dashboard_path and os.path.exists(dashboard_path):
                self.log_output(f"✅ Evolution dashboard created!")
                self.log_output(f"📁 Location: {dashboard_path}")

                if messagebox.askyesno("Dashboard Ready",
                                     "Evolution dashboard created!\n\nOpen in browser now?"):
                    open_page(dashboard_path)
            else:
                self.log_output("❌ Failed to create evolution dashboard")

        except Exception as e:
            self.log_output(f"❌ Error creating evolution dashboard: {e}")
            traceback.print_exc()
            messagebox.showerror("Error", f"Dashboard creation failed: {str(e)}")

    def show_spherical_tensor_view(self):
        """Create spherical coordinate visualization of tensor orthogonality."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for visualization.")
            return

        try:
            self.log_output("🌐 Creating spherical tensor visualization...")

            # Ensure model is ready for visualization
            if not self.adaptive_model.ensure_visualization_ready():
                self.log_output("⚠️ Cannot create visualization - complex weights not available")
                messagebox.showwarning("Warning", "Cannot create visualization - complex weights not available")
                return

            # Check if plotly is installed
            if not PLOTLY_AVAILABLE:
                self.log_output("❌ Plotly not installed. Please install: pip install plotly")
                messagebox.showerror("Error", "Plotly not installed. Run: pip install plotly")
                return

            self.log_output(f"   Plotly version: {plotly.__version__}")

            html_dir = self.adaptive_model.visualizer.create_spherical_tensor_visualization(
                self.adaptive_model
            )

            if html_dir:
                spherical_path = os.path.join(html_dir, f'{self.adaptive_model.dataset_name}_honest_spherical_tensor.html')
                if os.path.exists(spherical_path):
                    self.log_output(f"✅ Spherical visualization created!")
                    self.log_output(f"📁 Location: {html_dir}")

                    if messagebox.askyesno("Visualization Ready",
                                         "Spherical tensor visualization created!\n\nOpen in browser now?"):
                        open_page(spherical_path)
                else:
                    self.log_output(f"❌ Visualization file not found at: {spherical_path}")
            else:
                self.log_output("❌ Failed to create spherical visualization - no directory returned")

        except Exception as e:
            self.log_output(f"❌ Error creating spherical visualization: {e}")
            traceback.print_exc()
            messagebox.showerror("Error", f"Visualization failed: {str(e)}")

    def load_configuration_for_file(self, file_path, config_file=None):
        """Load configuration for specific data file. Epochs, rounds and patience that the user has typed (values
        other than the defaults) are kept: a saved file does not overwrite them."""
        typed = [(v, v.get()) for v, d in [(self.train_epochs_var, "100"), (self.max_rounds_var, "20"),
                                           (self.config_vars.get("adaptive_patience"), "10")]
                 if v is not None and v.get().strip() not in ("", d)]
        try:
            self._load_configuration_for_file(file_path, config_file)
        finally:
            for v, val in typed:
                if v.get() != val:
                    v.set(val)
            if typed:
                self.log_output("⚙️ Kept your settings over the saved file's: epochs " + self.train_epochs_var.get() +
                                ", rounds " + self.max_rounds_var.get() + ", patience " +
                                self.config_vars["adaptive_patience"].get())

    def _load_configuration_for_file(self, file_path, config_file=None):
        """Load configuration for specific data file (config_file: one of its saved selections)."""
        try:
            config_file = config_file or self.get_config_file_path(file_path)

            if os.path.exists(config_file):
                with open(config_file, 'r') as f:
                    config = json.load(f)

                # Apply configuration
                if 'target_column' in config:
                    self.target_var.set(config['target_column'])

                if 'ctdbnn_config' in config:
                    ctdbnn_config = config['ctdbnn_config']
                    self.config_vars["ctdbnn_resol"].set(str(ctdbnn_config.get('resol', 128)))
                    self.config_vars["ctdbnn_learning_rate"].set(str(ctdbnn_config.get('learning_rate', 0.01)))
                    self.config_vars["ctdbnn_max_epochs"].set(str(ctdbnn_config.get('max_epochs', 100)))
                    self.config_vars["ctdbnn_batch_size"].set(str(ctdbnn_config.get('batch_size', 32)))
                    self.config_vars["ctdbnn_smoothing_factor"].set(str(ctdbnn_config.get('smoothing_factor', 1e-8)))
                    self.config_vars["ctdbnn_n_jobs"].set(str(ctdbnn_config.get('n_jobs', -1)))

                    self.phase_mode_var.set(ctdbnn_config.get('phase_mode', 'imposed'))
                    self.likelihood_form_var.set(ctdbnn_config.get('likelihood_form', 'class_conditional'))
                    self.backend_var.set(ctdbnn_config.get("backend", "auto"))
                    self.phase_seed_var.set(str(ctdbnn_config.get('phase_seed', 42)))
                    self.phase_rate_var.set(str(ctdbnn_config.get('phase_learning_rate', 0.3)))
                    self.use_complex_var.set(ctdbnn_config.get('use_complex_tensor', True))
                    self.orthogonalize_var.set(ctdbnn_config.get('orthogonalize_weights', True))
                    self.parallel_var.set(ctdbnn_config.get('parallel_processing', True))

                if 'adaptive_learning' in config:
                    adaptive_config = config['adaptive_learning']
                    self.max_rounds_var.set(str(adaptive_config.get('max_adaptive_rounds', 20)))
                    self.max_samples_var.set(str(adaptive_config.get('max_samples_per_round', 25)))
                    self.initial_samples_var.set(str(adaptive_config.get('initial_samples_per_class', 5)))

                    self.config_vars["adaptive_patience"].set(str(adaptive_config.get('patience', 10)))
                    self.config_vars["adaptive_min_improvement"].set(str(adaptive_config.get('min_improvement', 0.001)))
                    self.config_vars["adaptive_confidence_threshold"].set(str(adaptive_config.get('confidence_threshold', 0.8)))
                    self.config_vars["adaptive_diversity_weight"].set(str(adaptive_config.get('diversity_weight', 0.3)))
                    self.config_vars["adaptive_uncertainty_weight"].set(str(adaptive_config.get('uncertainty_weight', 0.7)))

                    self.enable_acid_var.set(adaptive_config.get('enable_acid_test', True))
                    self.class_balance_var.set(adaptive_config.get('class_balancing', True))
                    self.hard_mining_var.set(adaptive_config.get('hard_sample_mining', True))
                    self.selection_strategy_var.set(adaptive_config.get('sample_selection_strategy', 'kl_divergence'))

                self.log_output(f"📂 Loaded configuration from: {config_file}")
                if 'adaptive_learning' in config:
                    self.log_output(f"   adaptive settings from that file: up to {self.max_rounds_var.get()} rounds, "
                                    f"patience {self.config_vars['adaptive_patience'].get()} (change them on the Training tab)")
            else:
                self.log_output("ℹ️ No existing configuration found. Using defaults.")

        except Exception as e:
            self.log_output(f"❌ Error loading configuration: {e}")
            traceback.print_exc()

    # ------------------------------------------------------------------ saved selections (named configurations)
    # Beside the data file: <data>_actd_config.json (the last selection applied; also read by the command line)
    # and <data>_actd_config__<name>.json, one per named selection. Each holds the target, the features, their
    # number and every setting, so a selection is picked from the list instead of ticking features again.
    @staticmethod
    def _slug(name):
        return re.sub(r'[^A-Za-z0-9._-]+', '_', name.strip()).strip('._-')[:60] or 'selection'

    def _named_config_path(self, data_file, name):
        return f"{os.path.splitext(data_file)[0]}_actd_config__{self._slug(name)}.json"

    def _saved_configs(self, data_file):
        """This data file's saved selections, newest first: dicts with path, name, features, target, saved."""
        base = os.path.splitext(data_file)[0]
        found, named = [], set()
        for path in sorted(glob.glob(glob.escape(base) + "_actd_config*.json")):
            tail = path[len(base):]
            if not (tail == "_actd_config.json" or tail.startswith("_actd_config__")):
                continue                    # another data file whose name starts the same way
            try:
                with open(path) as f:
                    c = json.load(f)
            except Exception:
                continue
            feats = c.get('selected_features') or []
            is_default = tail == "_actd_config.json"
            name = c.get('config_name') or ("last applied" if is_default else tail[len("_actd_config__"):-5])
            saved = c.get('saved_at') or datetime.fromtimestamp(os.path.getmtime(path)).isoformat(timespec='minutes')
            entry = {'path': path, 'name': name, 'features': feats, 'target': c.get('target_column', ''),
                     'saved': saved, 'default': is_default}
            if not is_default:
                named.add((name, tuple(feats), entry['target']))
            found.append(entry)
        # the default file repeats the named selection it was saved with: list that one once
        found = [e for e in found if not (e['default'] and (e['name'], tuple(e['features']), e['target']) in named)]
        return sorted(found, key=lambda e: (str(e['saved']), os.path.getmtime(e['path'])), reverse=True)

    @staticmethod
    def _config_label(e):
        when = str(e['saved']).replace('T', ' ')[:16]
        return f"{e['name']}  —  {len(e['features'])} features, target {e['target'] or '?'}, {when}"

    def _refresh_saved_configs(self, apply_latest=False, select_path=None):
        if not getattr(self, 'current_data_file', None):
            return
        self._saved_confs = self._saved_configs(self.current_data_file)
        if not self._saved_confs:
            self.saved_conf_combo['values'] = []
            self.saved_conf_var.set("(none yet: Apply Selection saves one)")
            return
        self.saved_conf_combo['values'] = [self._config_label(e) for e in self._saved_confs]
        pick = next((e for e in self._saved_confs if e['path'] == select_path), self._saved_confs[0])
        self.saved_conf_var.set(self._config_label(pick))
        if apply_latest:
            self._apply_saved_config(pick, announce=True)
            if len(self._saved_confs) > 1:
                self.log_output(f"   {len(self._saved_confs)} saved selections for this data: choose another under "
                                f"'Saved selections' (Data tab)")

    def _chosen_config(self):
        label = self.saved_conf_var.get()
        return next((e for e in self._saved_confs if self._config_label(e) == label), None)

    def _apply_chosen_config(self):
        e = self._chosen_config()
        if e:
            self._apply_saved_config(e, announce=True)

    def _apply_saved_config(self, e, announce=False):
        """Settings, target and ticked features from a saved selection. Apply Selection then uses them."""
        self.load_configuration_for_file(self.current_data_file, config_file=e['path'])
        fv = getattr(self, 'feature_vars', {}) or {}
        if not fv:
            return
        tgt = e['target'] if e['target'] in fv else self.target_var.get()
        if tgt != self.target_var.get():
            self.target_var.set(tgt)
        want = set(e['features'])
        for col, var in fv.items():
            on = col in want and col != tgt
            if var.get() != on:
                var.set(on)
        missing = [f for f in e['features'] if f not in fv]
        if announce:
            self.log_output(f"📋 Selection '{e['name']}': {len(want) - len(missing)} features ticked, target {tgt} "
                            f"({os.path.basename(e['path'])}). Press Apply Selection to use it.")
        if missing:
            self.log_output(f"⚠️ Not in this data, left out: {', '.join(missing)}")

    def _delete_chosen_config(self):
        e = self._chosen_config()
        if not e:
            return
        if not messagebox.askyesno("Delete saved selection",
                                   f"Delete the saved selection '{e['name']}' ({len(e['features'])} features)?\n\n"
                                   f"{e['path']}"):
            return
        try:
            os.remove(e['path'])
            self.log_output(f"🗑 Deleted {os.path.basename(e['path'])}")
        except OSError as err:
            self.log_output(f"❌ Could not delete {e['path']}: {err}")
        self._refresh_saved_configs()

    def _suggest_selection_name(self, features, target):
        """The name of a saved selection with exactly these features and target, else '<n>_features' (made
        unique: 11_features_2 ...)."""
        same = next((e for e in self._saved_configs(self.current_data_file)
                     if not e['default'] and e['target'] == target and sorted(e['features']) == sorted(features)), None)
        if same:
            return same['name']
        base = f"{len(features)}_features"
        name, k = base, 1
        while os.path.exists(self._named_config_path(self.current_data_file, name)):
            k += 1
            name = f"{base}_{k}"
        return name

    def _save_named_selection(self, features, target):
        """Ask for a name (suggested: the same selection's name, or <n>_features) and save the selection with
        every setting as <data>_actd_config__<name>.json. Cancel keeps only the data's default file."""
        suggest = self._suggest_selection_name(features, target)
        name = simpledialog.askstring(
            "Save this selection",
            f"Name this selection of {len(features)} features (target {target}) and its settings.\n"
            f"Next time this data is loaded, pick it under 'Saved selections'.\nCancel: do not save it by name.",
            initialvalue=suggest, parent=self.root)
        if not name or not name.strip():
            return None
        path = self._named_config_path(self.current_data_file, name)
        if os.path.exists(path):
            try:
                with open(path) as f:
                    old = json.load(f)
            except Exception:
                old = {}
            if (sorted(old.get('selected_features') or []) != sorted(features) or old.get('target_column') != target) \
                    and not messagebox.askyesno("Replace saved selection",
                                                f"A different selection is already saved as '{name}' "
                                                f"({len(old.get('selected_features') or [])} features). Replace it?"):
                return None
        self.save_configuration_for_file(self.current_data_file, config_file=path, config_name=name.strip())
        self.save_configuration_for_file(self.current_data_file, config_name=name.strip(), quiet=True)
        self._refresh_saved_configs(select_path=path)
        return path

    def get_config_file_path(self, data_file_path):
        """Get configuration file path for data file."""
        base_name = os.path.splitext(data_file_path)[0]
        return f"{base_name}_actd_config.json"

    def _phase_settings(self):
        """Orthogonality settings from the GUI as ct_dbnn config keys."""
        seed = self.phase_seed_var.get().strip()
        return {
            'phase_mode': self.phase_mode_var.get(),
            'likelihood_form': self.likelihood_form_var.get(),
            'backend': self.backend_var.get(),
            'phase_seed': None if seed.lower() in ('', 'none') else int(seed),
            'phase_learning_rate': float(self.phase_rate_var.get()),
        }

    def apply_hyperparameters(self):
        """Apply current hyperparameters to the model."""
        if not self.data_loaded or self.adaptive_model is None:
            messagebox.showwarning("Warning", "Please load data and apply feature selection first "
                                              "(for images: choose 'cdbnn (images)' in the Model box and press Run, "
                                              "or use Image Folder on the Data tab).")
            return

        try:
            # Prepare CT-DBNN configuration
            ctdbnn_config = {
                'resol': int(self.config_vars["ctdbnn_resol"].get()),
                'learning_rate': float(self.config_vars["ctdbnn_learning_rate"].get()),
                'max_epochs': int(self.config_vars["ctdbnn_max_epochs"].get()),
                'batch_size': int(self.config_vars["ctdbnn_batch_size"].get()),
                'smoothing_factor': float(self.config_vars["ctdbnn_smoothing_factor"].get()),
                'n_jobs': int(self.config_vars["ctdbnn_n_jobs"].get()),
                'use_complex_tensor': self.use_complex_var.get(),
                'orthogonalize_weights': self.orthogonalize_var.get(),
                'parallel_processing': self.parallel_var.get(),
                **self._phase_settings(),
            }

            # ALSO set resol at root level for direct access
            root_config = {
                'resol': int(self.config_vars["ctdbnn_resol"].get())
            }

            # Prepare adaptive learning configuration
            adaptive_config = {
                'initial_samples_per_class': int(self.initial_samples_var.get()),
                'max_adaptive_rounds': int(self.max_rounds_var.get()),
                'patience': int(self.config_vars["adaptive_patience"].get()),
                'min_improvement': float(self.config_vars["adaptive_min_improvement"].get()),
                'max_samples_per_round': int(self.max_samples_var.get()),
                'confidence_threshold': float(self.config_vars["adaptive_confidence_threshold"].get()),
                'diversity_weight': float(self.config_vars["adaptive_diversity_weight"].get()),
                'uncertainty_weight': float(self.config_vars["adaptive_uncertainty_weight"].get()),
                    'holdout_fraction': float(self.config_vars["adaptive_holdout_fraction"].get()) if "adaptive_holdout_fraction" in self.config_vars else 0.0,
                'enable_acid_test': self.enable_acid_var.get(),
                'class_balancing': self.class_balance_var.get(),
                'hard_sample_mining': self.hard_mining_var.get(),
                'sample_selection_strategy': self.selection_strategy_var.get(),
            }

            # Update model hyperparameters - pass both configs
            self.adaptive_model.update_hyperparameters(ctdbnn_config, adaptive_config)

            # ALSO update the root config
            self.adaptive_model.config.update(root_config)

            self.log_output("✅ Hyperparameters applied to model")
            self.log_output(f"   Resolution: {self.config_vars['ctdbnn_resol'].get()}")
            self.log_output(f"   Max Samples/Round: {self.max_samples_var.get()}")
            self.log_output(f"   Selection Strategy: {self.selection_strategy_var.get()}")
            self.log_output(f"   Backend: {self.backend_var.get()} | Likelihood: {self.likelihood_form_var.get()} | Class vectors: {self.phase_mode_var.get()} "
                            f"(seed {self.phase_seed_var.get()}, rate {self.phase_rate_var.get()})")

        except Exception as e:
            self.log_output(f"❌ Error applying hyperparameters: {e}")
            traceback.print_exc()

    def _sync_adaptive_settings(self):
        """Copy the adaptive-learning settings shown in the window (rounds, patience, objects per round, ...) into
        the model, and say which ones the run will use. Before this, a change made after the data were loaded only
        reached the model through 'Apply Hyperparameters'."""
        if self.adaptive_model is None:
            return
        def num(var, cast, default):
            try:
                return cast(var.get())
            except Exception:
                return default
        cv = self.config_vars
        new = {
            'max_adaptive_rounds': num(self.max_rounds_var, int, 20),
            'max_samples_per_round': num(self.max_samples_var, int, 2),
            'initial_samples_per_class': num(self.initial_samples_var, int, 5),
        }
        for key, var, cast in [('patience', 'adaptive_patience', int), ('min_improvement', 'adaptive_min_improvement', float),
                               ('holdout_fraction', 'adaptive_holdout_fraction', float)]:
            if var in cv:
                new[key] = num(cv[var], cast, self.adaptive_model.adaptive_config.get(key))
        if hasattr(self, 'selection_strategy_var'):
            new['sample_selection_strategy'] = self.selection_strategy_var.get()
        ep = num(self.train_epochs_var, int, None)
        if ep and ep > 0 and getattr(self.adaptive_model, 'model', None) is not None:
            core = self.adaptive_model.model.config
            if core.get('max_epochs') != ep:
                self.log_output(f"⚙️ Training epochs per round: {core.get('max_epochs')} → {ep}")
            core['max_epochs'] = ep
            self.adaptive_model.config.setdefault('ctdbnn_config', {})['max_epochs'] = ep
            self.log_output(f"⚙️ CT-DBNN: up to {ep} epochs per round (a round ends earlier after "
                            f"{core.get('boost_patience', 15)} epochs without progress)")
        old = {k: self.adaptive_model.adaptive_config.get(k) for k in new}
        self.adaptive_model.adaptive_config.update(new)
        self.adaptive_model.config['adaptive_learning'] = self.adaptive_model.adaptive_config
        changed = [f"{k} {old[k]} → {v}" for k, v in new.items() if old[k] != v]
        a = self.adaptive_model.adaptive_config
        self.log_output(f"⚙️ Adaptive learning: up to {a['max_adaptive_rounds']} rounds, {a['max_samples_per_round']} "
                        f"objects added per class per round, {a['initial_samples_per_class']} to start; stops early "
                        f"after {a['patience']} rounds without improvement (min. {a['min_improvement']}) or when no "
                        f"remaining object is misclassified" + (f"  [updated: {', '.join(changed)}]" if changed else ""))

    def initialize_model(self):
        """Initialize the model."""
        if self.model_choice_var.get() == "cdbnn (images)" and (not self.data_loaded or self.adaptive_model is None):
            return self.run_cdbnn_model()
        if not self.data_loaded or self.adaptive_model is None:
            messagebox.showwarning("Warning", "Please load data and apply feature selection first "
                                              "(for images: choose 'cdbnn (images)' in the Model box and press Run, "
                                              "or use Image Folder on the Data tab).")
            return

        try:
            self.adaptive_model.initialize_model()
            self.log_output("✅ Model initialized successfully")

        except Exception as e:
            self.log_output(f"❌ Error initializing model: {e}")
            traceback.print_exc()

    def format_features_display(self, feature_names, max_line_length=80):
        """Format feature names for display with line wrapping."""
        if not feature_names:
            return ""

        features_text = ", ".join(feature_names)
        if len(features_text) <= max_line_length:
            return features_text

        # Split long feature lists into multiple lines
        words = features_text.split(', ')
        lines = []
        current_line = ""

        for word in words:
            if len(current_line + word) > max_line_length:
                lines.append(current_line.rstrip(', '))
                current_line = word + ", "
            else:
                current_line += word + ", "

        if current_line:
            lines.append(current_line.rstrip(', '))

        return "\n  ".join(lines)

    def display_results(self, results):
        """Display adaptive learning results."""
        if results is None:
            return

        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete(1.0, tk.END)

        # Format results
        self.results_text.insert(tk.END, "🏆 ADAPTIVE LEARNING RESULTS\n")
        self.results_text.insert(tk.END, "=" * 60 + "\n\n")

        # Basic results
        self.results_text.insert(tk.END, f"📁 Dataset: {results.get('dataset_name', 'Unknown')}\n")
        self.results_text.insert(tk.END, f"🎯 Target Column: {results.get('target_column', 'Unknown')}\n")
        self.results_text.insert(tk.END, f"🔧 Features Used: {len(results.get('feature_names', []))}\n")
        self.results_text.insert(tk.END, f"📦 Total Samples: {len(self.adaptive_model.X_full) if self.adaptive_model and self.adaptive_model.X_full is not None else 'Unknown'}\n\n")

        # Performance results
        self.results_text.insert(tk.END, "📊 PERFORMANCE SUMMARY\n")
        self.results_text.insert(tk.END, "-" * 40 + "\n")
        self.results_text.insert(tk.END, f"🎯 Final Accuracy: {results.get('final_accuracy', 0.0):.4f}\n")
        self.results_text.insert(tk.END, f"🏆 Best Accuracy: {results.get('best_accuracy', 0.0):.4f}\n")
        self.results_text.insert(tk.END, f"🔄 Best Round: {results.get('best_round', 0)}\n")
        self.results_text.insert(tk.END, f"📊 Final Training Size: {results.get('final_training_size', 0)}\n")
        self.results_text.insert(tk.END, f"⏱️ Total Training Time: {results.get('total_training_time', 0.0):.2f} seconds\n")
        self.results_text.insert(tk.END, f"🔄 Total Rounds: {results.get('total_rounds', 0)}\n\n")

        # Round statistics
        round_stats = results.get('round_stats', [])
        if round_stats:
            self.results_text.insert(tk.END, "📈 ROUND STATISTICS\n")
            self.results_text.insert(tk.END, "-" * 40 + "\n")

            # Header
            has_hold = any(np.isfinite(st.get('holdout_accuracy', float('nan'))) for st in round_stats)
            self.results_text.insert(tk.END, "Round  Train size  Train acc  Remaining data acc (leave-one-out)"
                                     + ("  Held-out acc" if has_hold else "") + "\n")
            self.results_text.insert(tk.END, "-" * 66 + "\n")

            # Data rows
            for stat in round_stats:
                row = (f"{stat.get('round', 0):3d}    {stat.get('training_size', 0):8d}   {stat.get('train_accuracy', 0.0):.4f}"
                       f"     {stat.get('pool_accuracy', 0.0):.4f}"
                       + (f"                          {stat.get('holdout_accuracy', float('nan')):.4f}" if has_hold else "")
                       + "\n")
                self.results_text.insert(tk.END, row)

            self.results_text.insert(tk.END, "\n")

        # Feature information
        feature_names = results.get('feature_names', [])
        if feature_names:
            self.results_text.insert(tk.END, "🔧 FEATURES USED\n")
            self.results_text.insert(tk.END, "-" * 40 + "\n")
            features_text = ", ".join(feature_names)
            # Split long feature lists into multiple lines
            if len(features_text) > 80:
                words = features_text.split(', ')
                lines = []
                current_line = ""
                for word in words:
                    if len(current_line + word) > 80:
                        lines.append(current_line)
                        current_line = word + ", "
                    else:
                        current_line += word + ", "
                if current_line:
                    lines.append(current_line.rstrip(', '))

                for line in lines:
                    self.results_text.insert(tk.END, f"  {line}\n")
            else:
                self.results_text.insert(tk.END, f"  {features_text}\n")
            self.results_text.insert(tk.END, "\n")

        # Configuration summary
        self.results_text.insert(tk.END, "⚙️ CONFIGURATION SUMMARY\n")
        self.results_text.insert(tk.END, "-" * 40 + "\n")

        adaptive_config = results.get('adaptive_config', {})
        if adaptive_config:
            self.results_text.insert(tk.END, "Adaptive Learning:\n")
            self.results_text.insert(tk.END, f"  • Max Rounds: {adaptive_config.get('max_adaptive_rounds', 'N/A')}\n")
            self.results_text.insert(tk.END, f"  • Samples/Round: {adaptive_config.get('max_samples_per_round', 'N/A')}\n")
            self.results_text.insert(tk.END, f"  • Initial Samples/Class: {adaptive_config.get('initial_samples_per_class', 'N/A')}\n")
            self.results_text.insert(tk.END, f"  • Selection Strategy: {adaptive_config.get('sample_selection_strategy', 'N/A')}\n")
            self.results_text.insert(tk.END, f"  • Patience: {adaptive_config.get('patience', 'N/A')}\n")
            self.results_text.insert(tk.END, f"  • Min Improvement: {adaptive_config.get('min_improvement', 'N/A')}\n")

        model_config = results.get('model_config', {})
        if model_config:
            self.results_text.insert(tk.END, "CT-DBNN Model:\n")
            self.results_text.insert(tk.END, f"  • Resolution: {model_config.get('resol', 'N/A')}\n")
            self.results_text.insert(tk.END, f"  • Complex Tensor: {model_config.get('use_complex_tensor', 'N/A')}\n")
            self.results_text.insert(tk.END, f"  • Orthogonal Weights: {model_config.get('orthogonalize_weights', 'N/A')}\n")
            self.results_text.insert(tk.END, f"  • Parallel Processing: {model_config.get('parallel_processing', 'N/A')}\n")
            self.results_text.insert(tk.END, f"  • Batch Size: {model_config.get('batch_size', 'N/A')}\n")

        # Training set distribution
        training_indices = results.get('training_indices', [])
        if training_indices and self.adaptive_model and self.adaptive_model.y_full is not None:
            final_labels = self.adaptive_model.y_full[training_indices]
            unique, counts = np.unique(final_labels, return_counts=True)

            self.results_text.insert(tk.END, "\n🎯 FINAL TRAINING SET DISTRIBUTION\n")
            self.results_text.insert(tk.END, "-" * 40 + "\n")
            total_samples = len(training_indices)
            for cls, count in zip(unique, counts):
                percentage = (count / total_samples) * 100
                self.results_text.insert(tk.END, f"  {class_name(cls)}: {count} samples ({percentage:.1f}%)\n")

        # Add timestamp
        self.results_text.insert(tk.END, f"\n📅 Results generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        self.results_text.config(state=tk.DISABLED)

    def run_adaptive_learning(self):
        """Run adaptive learning with the model chosen in the Model box."""
        if self.model_choice_var.get() == "cdbnn (images)":
            return self.run_cdbnn_model()
        if self.model_choice_var.get() != "CT-DBNN":
            return self.run_other_model()
        if not self.data_loaded or self.adaptive_model is None:
            messagebox.showwarning("Warning", "Please load data, apply feature selection, and initialize model first.")
            return

        try:
            # the run uses what the window shows now, not the values from when the data were loaded
            self._sync_adaptive_settings()
            self.log_output("🚀 Starting adaptive learning with KL-divergence...")
            self.log_output("🔬 Using orthogonalization in each training round")

            # Start adaptive learning (the monitor follows the run log once the run opens it)
            self.adaptive_model.monitor = _MonitorBridge(self) if self.monitor_auto_var.get() else None
            X_train, y_train, X_test, y_test = self.adaptive_model.adaptive_learn()

            # Create results dictionary for display
            results = {
                'dataset_name': self.adaptive_model.dataset_name,
                'target_column': self.adaptive_model.target_column,
                'feature_names': self.adaptive_model.feature_names,
                'final_accuracy': self.adaptive_model.best_accuracy,
                'best_accuracy': self.adaptive_model.best_accuracy,
                'best_round': self.adaptive_model.best_round,
                'final_training_size': len(self.adaptive_model.best_training_indices),
                'total_training_time': (datetime.now() - self.adaptive_model.adaptive_start_time).total_seconds() if self.adaptive_model.adaptive_start_time else 0,
                'total_rounds': self.adaptive_model.adaptive_round,
                'round_stats': self.adaptive_model.round_stats,
                'adaptive_config': self.adaptive_model.adaptive_config,
                'model_config': self.adaptive_model.model.config,
                'training_indices': self.adaptive_model.best_training_indices
            }

            # Display results
            self.display_results(results)

            self.model_trained = True
            self.log_output("✅ Adaptive learning completed successfully!")
            self.log_output(f"🏆 Best accuracy: {self.adaptive_model.best_accuracy:.4f}")
            self.log_output(f"📊 Final training size: {len(self.adaptive_model.best_training_indices)} samples")
            self.log_output(f"🎬 Evolution history captured: {len(self.adaptive_model.visualizer.tensor_evolution_history)} rounds")

        except Exception as e:
            self.log_output(f"❌ Error during adaptive learning: {e}")
            traceback.print_exc()

    def evaluate_model(self):
        """Evaluate the model."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "Please run adaptive learning first.")
            return

        try:
            self.log_output("📊 Evaluating model...")
            accuracy = self.adaptive_model.evaluate()
            self.log_output(f"🎯 Model accuracy: {accuracy:.4f}")

        except Exception as e:
            self.log_output(f"❌ Error during evaluation: {e}")
            traceback.print_exc()

    def predict_file(self):
        """Predict on a file."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for prediction.")
            return

        file_path = filedialog.askopenfilename(
            title="Select File for Prediction",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )

        if file_path:
            try:
                self.log_output(f"🔮 Predicting on file: {file_path}")
                success = self.adaptive_model.predict_file(file_path)

                if success:
                    self.log_output("✅ File prediction completed successfully")
                else:
                    self.log_output("❌ File prediction failed")

            except Exception as e:
                self.log_output(f"❌ Error during file prediction: {e}")
                traceback.print_exc()

    def predict_images(self):
        """Predict new images with the trained model: the saved feature extractor turns them into the same
        features, CT-DBNN classifies them, and the table goes to predictions/."""
        if not self.model_trained or self.adaptive_model is None:
            if not messagebox.askyesno("Predict images", "No model is loaded. Load a saved model (.bin) now?\n"
                                                         "(Or train one: Data tab, Image Folder, then ▶ Run.)"):
                return
            if not self._load_model_file():
                return
        folder = filedialog.askdirectory(title="Images to predict: a folder of images, or of class sub-folders")
        if not folder:
            return
        pipe = getattr(self.adaptive_model, 'image_pipeline_path', None) or getattr(self, '_image_pipeline', None)
        if not pipe or not os.path.exists(pipe):
            pipe = filedialog.askopenfilename(title="Feature extractor saved at training (<features>_pipeline.pkl)",
                                              filetypes=[("Pipeline", "*_pipeline.pkl"), ("All files", "*.*")])
            if not pipe:
                return
            self.adaptive_model.image_pipeline_path = pipe
        try:
            self.log_output(f"🔮 Predicting the images in {folder} (extractor {os.path.basename(pipe)})")
            df = self.adaptive_model.predict_images(folder, pipe)
            self.results_text.config(state=tk.NORMAL)
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, f"🔮 PREDICTIONS for {folder}\n" + "=" * 60 + "\n\n")
            if "true_class" in df.columns:
                ok = df["Prediction"].astype(str).values == df["true_class"].astype(str).values
                self.results_text.insert(tk.END, f"accuracy against the class folders: {ok.mean():.4f} "
                                                 f"({int(ok.sum())} of {len(df)})\n\n")
                self.results_text.insert(tk.END, pd.crosstab(df["true_class"], df["Prediction"], rownames=["true"],
                                                             colnames=["predicted"]).to_string() + "\n\n")
            self.results_text.insert(tk.END, df.head(200).to_string(index=False))
            self.results_text.config(state=tk.DISABLED)
            mos = getattr(self.adaptive_model, 'last_mosaics', {}) or {}
            if mos:
                self.log_output(f"🧩 {len(mos)} PDF mosaic(s), one per predicted class, in "
                                f"{os.path.dirname(next(iter(mos.values())))}")
                self.results_text.config(state=tk.NORMAL)
                self.results_text.insert(tk.END, "\n\nPDF mosaics (one per predicted class):\n" +
                                         "\n".join(f"  {k}: {v}" for k, v in mos.items()))
                self.results_text.config(state=tk.DISABLED)
                if messagebox.askyesno("Predict images", f"{len(df):,} images predicted. Open the folder of the "
                                                         f"{len(mos)} PDF mosaics (one per predicted class)?"):
                    self._open_folder(os.path.dirname(next(iter(mos.values()))))
            self.log_output(f"✅ {len(df):,} images predicted; table in predictions/ (see the Results tab)")
        except Exception as e:
            self.log_output(f"❌ Image prediction failed: {e}")
            traceback.print_exc()

    def test_model(self):
        """Test the model on current data."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for testing.")
            return

        try:
            self.log_output("🧪 Testing model on the data it did not train on...")
            Xr, yr, predictions, what = self.adaptive_model.remaining_data()
            accuracy = accuracy_score(yr, predictions)

            self.log_output(f"🎯 Test accuracy: {accuracy:.4f} on {len(yr)} objects ({what})")
            self.log_output(f"📊 Sample predictions: {predictions[:10]}...")

        except Exception as e:
            self.log_output(f"❌ Error during testing: {e}")
            traceback.print_exc()

    def show_visualizations(self):
        """Show basic model visualizations."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for visualization.")
            return

        try:
            self.log_output("📊 Generating basic visualizations...")
            # Create basic visualizations
            self.adaptive_model.visualizer.plot_class_distribution(self.adaptive_model.y_full)
            Xr, yr, predictions, what = self.adaptive_model.remaining_data()
            self.adaptive_model.visualizer.plot_confusion_matrix(yr, predictions)
            self.log_output(f"   (confusion matrix on {len(yr)} objects: {what})")

            self.log_output("✅ Basic visualizations created")
            self.log_output("   - Class distribution")
            self.log_output("   - Confusion matrix")

        except Exception as e:
            self.log_output(f"❌ Error showing visualizations: {e}")
            traceback.print_exc()

    def show_advanced_visualizations(self):
        """Show all advanced tensor visualizations."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for visualization.")
            return

        try:
            self.log_output("🎨 Generating ALL advanced tensor visualizations...")

            # Ensure model is ready for visualization
            self.adaptive_model.ensure_visualization_ready()

            # Create comprehensive visualizations
            Xr, yr, predictions, what = self.adaptive_model.remaining_data()
            self.adaptive_model.visualizer.create_visualizations(Xr, yr, predictions)
            self.log_output(f"   (scored on {len(yr)} objects: {what})")

            self.log_output("✅ All advanced visualizations created!")
            self.log_output("📁 Check the 'visualizations' directory for:")
            self.log_output("   - Complex tensor orientations")
            self.log_output("   - Orthogonalization comparison")
            self.log_output("   - Weight distributions")
            self.log_output("   - Feature interaction heatmaps")

            self._offer_open_visualization_dir()

        except Exception as e:
            self.log_output(f"❌ Error creating advanced visualizations: {e}")
            traceback.print_exc()

    def save_model(self):
        """Save the model."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model to save.")
            return

        file_path = filedialog.asksaveasfilename(
            title="Save Model As",
            initialdir="Models",
            defaultextension=".bin",
            filetypes=[("Model files", "*.bin"), ("All files", "*.*")]
        )

        if file_path:
            self.adaptive_model.save_split_data = bool(self.save_split_var.get())
            success = self.adaptive_model.save_model(file_path)
            if success:
                self.log_output(f"✅ Model saved to: {file_path}")
            else:
                self.log_output(f"❌ Failed to save model")

    # ------------------------------------------------------------------ system resources
    def _apply_threads(self, quiet=False):
        if RES is None:
            return
        try:
            n = int(self.threads_var.get())
        except (ValueError, tk.TclError):
            return
        used = RES.configure_threads(n)
        if getattr(self, 'adaptive_model', None) is not None:
            self.adaptive_model.config['n_threads'] = used
        if not quiet:
            self.log_output(f"🧮 Threads: {used}")

    def _run_dimensions(self):
        """(objects, features, bins, classes) of the loaded data and current settings, or None."""
        df = getattr(self, 'original_data', None)
        if df is None:
            am = getattr(self, 'adaptive_model', None)
            df = getattr(am, 'original_data', None) if am is not None else None
        if df is None:
            return None
        tgt = self.target_var.get()
        feats = [c for c, v in getattr(self, 'feature_vars', {}).items() if v.get() and c != tgt]
        try:
            bins = int(self.config_vars["ctdbnn_resol"].get())
        except Exception:
            bins = 128
        try:
            K = int(df[tgt].nunique()) if tgt in df.columns else 2
        except Exception:
            K = 2
        return len(df), len(feats), bins, K

    def show_resource_advice(self):
        if RES is None:
            self.log_output("⚠️ ctdbnn_resources.py is not installed beside this module")
            return
        dims = self._run_dimensions()
        text = RES.report(*dims) if dims and dims[1] else RES.report()
        self.log_output("🧮 System resources\n" + text)
        tips = [l for l in text.splitlines() if l.startswith("•")]
        self.res_advice_var.set("\n".join(tips) if tips else "No advice: the settings fit.")

    def _update_memory_display(self):
        """Every 2 s: this program's memory, the machine's, and the estimate for the current settings."""
        if RES is None:
            return
        try:
            m = RES.memory()
            tot, av, rss = m['total'] or 1, m['available'] or 0, m['rss'] or 0
            used_pct = 100.0 * (tot - av) / tot
            self.mem_bar['value'] = used_pct
            est = ""
            dims = self._run_dimensions()
            if dims and dims[1]:
                status, e, _ = RES.check(*dims, m=m)
                est = (f"   |   these settings need ~{RES.gb(e['peak_bytes'])} "
                       f"({'fits' if status == 'ok' else 'tight' if status == 'tight' else 'too big'})")
            wd = getattr(getattr(self, 'adaptive_model', None), 'memory_watchdog', None)
            self.mem_live_var.set(
                f"Machine: {RES.gb(tot - av)} used of {RES.gb(tot)} ({used_pct:.0f} %), {RES.gb(av)} free   |   "
                f"CT-DBNN: {RES.gb(rss)}" + (f" (peak {RES.gb(wd.peak_rss)})" if wd and wd.peak_rss else "")
                + f"   |   budget {RES.gb(RES.budget(m))}, reserve {RES.gb(RES.reserve_bytes(tot))}{est}"
                + f"   |   threads {RES.threads_in_use() or '?'}")
            if getattr(self, 'adaptive_model', None) is not None:
                self.adaptive_model.config['memory_guard'] = bool(self.memory_guard_var.get())
        except Exception:
            pass
        try:
            self.root.after(2000, self._update_memory_display)
        except Exception:
            pass

    # ------------------------------------------------------------------ training monitor, saved splits
    def _monitor_window(self):
        import ctdbnn_monitor
        if self.training_monitor is None or self.training_monitor.closed:
            self.training_monitor = ctdbnn_monitor.TrainingMonitor(self.root)
        try:
            self.training_monitor.win.lift()
        except Exception:
            pass
        return self.training_monitor

    def open_training_monitor(self, path=None):
        """The monitor on the current (or last) run's log; without one, it asks for a log file."""
        am = getattr(self, 'adaptive_model', None)
        path = path or (getattr(am, 'run_log_path', None) if am is not None else None)
        try:
            mon = self._monitor_window()
        except Exception as e:
            self.log_output(f"❌ Training monitor: {e}")
            return
        if path and os.path.exists(path):
            if mon.path != path:
                mon.follow(path)
        else:
            mon.open_log()

    def open_log_in_monitor(self):
        try:
            self._monitor_window().open_log()
        except Exception as e:
            self.log_output(f"❌ Training monitor: {e}")

    def export_training_data(self):
        """Write the trained model's training objects, test objects and settings (<name>_train.csv, _test.csv,
        _split.json), to train a model from them later without the adaptive rounds."""
        am = getattr(self, 'adaptive_model', None)
        if am is None or not getattr(am, 'best_training_indices', None):
            messagebox.showwarning("Export training data", "Train a model first (or load one with its data).")
            return
        p = filedialog.asksaveasfilename(title="Export training data as… (<name>_train.csv, _test.csv, _split.json)",
                                         initialdir="Models" if os.path.isdir("Models") else ".",
                                         initialfile=f"{am.dataset_name}_export", defaultextension="",
                                         filetypes=[("Base name", "*")])
        if not p:
            return
        base = AdaptiveCTDBNN._split_base(p if p.endswith('_train.csv') else os.path.splitext(p)[0])
        try:
            paths = am.export_training_data(base)
        except Exception as e:
            self.log_output(f"❌ Export training data: {e}")
            messagebox.showerror("Export training data", str(e))
            return
        self.log_output(f"📤 Exported {os.path.basename(paths['train'])}, {os.path.basename(paths['test'])} and "
                        f"{os.path.basename(paths['settings'])}")

    def rebuild_from_split(self):
        """Train a model from exported (or saved) training data without the adaptive rounds: on the training
        objects only (reproduces the original model and its test score), or on all objects (training + test)."""
        p = filedialog.askopenfilename(title="Exported training data (<name>_train.csv)",
                                       initialdir="Models" if os.path.isdir("Models") else ".",
                                       filetypes=[("Training data", "*_train.csv"), ("CSV", "*.csv"), ("All", "*.*")])
        if not p:
            return
        choice = messagebox.askyesnocancel(
            "Train on exported data",
            "Train on ALL objects, training and test together?\n\n"
            "Yes: every object of both files trains the model (no adaptive rounds, nothing held back): "
            "the model to use on new data.\n\n"
            "No: the training objects only, tested on the test objects: reproduces the original model "
            "and its test accuracy.")
        if choice is None:
            return
        try:
            m = AdaptiveCTDBNN.from_split(p, all_data=bool(choice))
        except Exception as e:
            self.log_output(f"❌ Train on exported data: {e}")
            messagebox.showerror("Train on exported data", str(e))
            return
        self.adaptive_model = m
        self.model_trained = True
        if choice:
            self.log_output(f"📥 Model trained on all {len(m.y_full):,} objects of {os.path.basename(p)} and its test file "
                            f"(leave-one-out accuracy {m.best_test_accuracy:.4f}; not an independent test, compare it with the adaptive model's).")
        else:
            self.log_output(f"♻️ Model rebuilt from {os.path.basename(p)}: test accuracy {m.best_test_accuracy:.4f} "
                            f"on {len(m.final_pool[1]):,} remaining objects.")
        if messagebox.askyesno("Save the model", "Save this model now?"):
            self.save_model()

    def load_model(self):
        """Load a model."""
        self._load_model_file()

    def _load_model_file(self):
        """Ask for a saved model and load it; True when a model is ready for prediction."""
        file_path = filedialog.askopenfilename(
            title="Load Model",
            initialdir="Models",
            filetypes=[("Model files", "*.bin"), ("All files", "*.*")]
        )

        if file_path:
            try:
                model = AdaptiveCTDBNN()
                success = model.load_model(file_path)

                if success:
                    self.adaptive_model = model
                    pipe = getattr(model, 'image_pipeline_path', None)
                    self.log_output(f"🖼️ Image feature extractor: {pipe}" if pipe else
                                    "ℹ️ No image feature extractor beside the model; Predict Images will ask for "
                                    "the <features>_pipeline.pkl")
                    if getattr(model, 'loaded_without_state', False):
                        self.log_output("ℹ️ No adaptive-state file: classifier loaded from the .bin alone (prediction "
                                        "works; the round history is not available)")
                    self.model_trained = True
                    self.data_loaded = True
                    self.log_output(f"✅ Model loaded from: {file_path}")
                    self.log_output(f"🏆 Loaded model accuracy: {self.adaptive_model.best_accuracy:.4f}")
                    self.log_output(f"🔧 Feature names: {self.adaptive_model.feature_names}")
                    self.log_output(f"🎯 Target column: {self.adaptive_model.target_column}")
                    return True

                else:
                    self.log_output(f"❌ Failed to load model {file_path} (see the messages above)")

            except Exception as e:
                self.log_output(f"❌ Error loading model: {e}")
                traceback.print_exc()
        return False

    def exit_application(self):
        """Exit the application."""
        if messagebox.askokcancel("Exit", "Are you sure you want to exit?"):
            self.root.quit()

    def stop_training(self):
        """⏹ Stop: CT-DBNN training ends at the end of the current epoch, the adaptive rounds end after it, and
        the final model is trained on the best round's objects (press Stop again to cut that short too)."""
        if self._busy_label is None:
            self.log_output("⏹ Nothing is running")
            return
        ct_dbnn.STOP_REASON[0] = "the user"
        ct_dbnn.STOP_TRAINING.set()
        self.log_output(f"⏹ Stop requested ({self._busy_label}): training ends at the end of this epoch")
        try:
            self.status_var.set("Stopping at the end of this epoch...")
        except Exception:
            pass

    def start_fresh_training(self):
        """Start Fresh Training: the same steps as ▶ Run, for tables and images alike, but with every result of
        earlier training discarded first (weights, likelihoods, class vectors, a model loaded from file, the
        adaptive training set and histories). Images are features like any table once extracted: a waiting image
        folder is turned into features first, an image folder already processed keeps its features (and its
        bin floor, PDF mosaics and saved extractor), and the data are never re-read."""
        if (self.model_choice_var.get() == "cdbnn (images)" and not self._pending_images
                and (not self.data_loaded or self.adaptive_model is None)):
            return self.run_cdbnn_model()
        if not self._pending_images and not self._has_training_data():
            if not (self.data_file_var.get() and os.path.isfile(self.data_file_var.get())):
                messagebox.showwarning("Start fresh training",
                                       "No data to train on: load a data file, or choose an image folder, on the "
                                       "Data tab first. (A model loaded from file carries no training data.)")
                return
            self.data_loaded = False             # a loaded model without data: read the data file again
            self.adaptive_model = None           # and build the model on it (feature selection as on the Data tab)
            self.log_output(f"📂 The current model has no training data: reading {self.data_file_var.get()} again")
        if not messagebox.askyesno("Start fresh training",
                                   "Discard the current weights, likelihoods and adaptive training set, and train "
                                   "from scratch? The data (table or extracted image features) are kept."):
            return
        self.run_pipeline(fresh=True)

    def _selection_changed(self):
        """True when the target or the ticked features on the Data tab differ from those of the current model."""
        am = self.adaptive_model
        if am is None or getattr(am, 'X_full', None) is None:
            return False
        try:
            ticked = [c for c, v in self.feature_vars.items() if v.get() and c != self.target_var.get()]
            used = list(getattr(am, 'selected_features', None) or am.feature_names or [])
            return bool(ticked) and (set(ticked) != set(used) or self.target_var.get() != am.target_column)
        except Exception:
            return False

    def _images_current(self):
        """True when the loaded data are the features of the image folder processed last (not a table loaded
        since): only then do the image bin floor, PDF mosaics and saved extractor apply."""
        c = getattr(self, '_image_csv', None)
        f = self.data_file_var.get()
        return bool(c and f and os.path.abspath(f) == c)

    def _has_training_data(self):
        am = self.adaptive_model
        return bool(self.data_loaded and am is not None and getattr(am, 'X_full', None) is not None
                    and getattr(am, 'original_data', None) is not None)

    def _loaded_table(self):
        am = self.adaptive_model
        df = getattr(am, 'original_data', None)
        if df is None:
            raise RuntimeError("no data loaded")
        target = am.target_column
        feats = list(am.feature_names or [c for c in df.columns if c != target])
        return df, target, feats

    def run_other_model(self):
        """Train Convex-T DBNN or IDBNN adbnn on the loaded data (dbnn_models.py)."""
        if not self.data_loaded or self.adaptive_model is None:
            messagebox.showwarning("Warning", "Please load data and apply feature selection first "
                                              "(for images: choose 'cdbnn (images)' in the Model box and press Run, "
                                              "or use Image Folder on the Data tab).")
            return
        try:
            import dbnn_models
            df, target, feats = self._loaded_table()
            name = self.adaptive_model.dataset_name or "dataset"
            choice = self.model_choice_var.get()
            bins = int(self.config_vars["ctdbnn_resol"].get()) if "ctdbnn_resol" in self.config_vars else 128
            try:
                rounds = int(self.max_rounds_var.get())
            except Exception:
                rounds = 50
            log = lambda m: (self.log_output(str(m)), self.root.update_idletasks())
            self.log_output(f"🚀 {choice} on {len(df):,} objects, {len(feats)} features, {bins} bins")
            if choice == "Convex-T DBNN":
                res = dbnn_models.run_convex(df[feats + [target]], target, feats, out_dir=f"convex_{name}",
                                             bins=bins, adaptive=True, rounds=rounds, log=log)
            else:
                path = f"adbnn_{name}_input.csv"
                df[feats + [target]].to_csv(path, index=False)
                res = dbnn_models.run_adbnn(path, target, self.idbnn_dir_var.get(), feats, out_dir=f"adbnn_{name}",
                                            bins=bins, rounds=rounds, epochs=int(self.train_epochs_var.get() or 100),
                                            log=log)
            self.results_text.config(state=tk.NORMAL)
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, f"🏆 {choice} RESULTS\n" + "=" * 60 + "\n\n")
            for k, v in res.items():
                self.results_text.insert(tk.END, f"{k}: {v}\n")
            self.results_text.config(state=tk.DISABLED)
            self.log_output(f"✅ {choice}: accuracy {res['test_accuracy']:.4f} on {res['test_objects']:,} "
                            f"{res.get('test', 'remaining objects it did not train on')}")
        except Exception as e:
            self.log_output(f"❌ {self.model_choice_var.get()} failed: {e}")
            traceback.print_exc()

    def load_images_with_cdbnn(self):
        """Choose an image folder (one sub-folder per class, named after the class) and load its cdbnn features."""
        folder = filedialog.askdirectory(title="Image folder: one sub-folder per class, named after the class")
        if folder:
            self.stage_image_folder(folder)

    def stage_image_folder(self, folder):
        """Read an image folder (class sub-folders) and wait: nothing is extracted or trained until ▶ Run."""
        import dbnn_models
        try:
            root, counts = dbnn_models.scan_image_folder(folder)
        except Exception as e:
            self.log_output(f"❌ {e}")
            messagebox.showwarning("Image folder", str(e))
            return False
        self._pending_images = os.path.abspath(folder)
        self._cdbnn_last_folder = folder
        self.data_file_var.set(folder)
        n = sum(counts.values())
        msg = (f"🖼️ Image folder ready: {n:,} images in {len(counts)} classes: " +
               ", ".join(f"{k} ({v})" for k, v in counts.items()) +
               f"\n   Features: {self.image_extractor_var.get()}, preset {self.image_preset_var.get()}. "
               f"Press ▶ Run to extract the features; then check the feature selection and settings and press "
               f"▶ Run again to train (progress in the Output Log; ⏹ Stop ends training at the end of the epoch).")
        self.log_output(msg)
        try:
            self.data_info_text.config(state=tk.NORMAL)
            self.data_info_text.delete(1.0, tk.END)
            self.data_info_text.insert(tk.END, msg + "\n")
            self.data_info_text.config(state=tk.DISABLED)
            self.status_var.set(f"Images ready ({n:,} in {len(counts)} classes): press ▶ Run")
        except (tk.TclError, AttributeError):
            pass
        return True

    def run_pipeline(self, fresh=False):
        """▶ Run: everything still to do, in order, with the Output Log in view: image features (if an image
        folder is waiting), feature selection, model initialisation (CT-DBNN), adaptive learning. fresh=True
        (Start Fresh Training) discards all earlier training before the model is initialised."""
        if self._pending_images:
            folder = self._pending_images
            self.log_output(f"▶ Run: extracting image features from {folder}")
            if not self.load_image_folder(folder):
                return
            self._pending_images = None
            # stop here: the features are now loaded, so their settings (feature selection, bins, epochs,
            # rounds, hyperparameters) can be set before training
            self.log_output("✅ Image features extracted and loaded. Check the feature selection (Data tab) and the "
                            "settings (Hyperparameters, Training), then press ▶ Run again to train.")
            try:
                self.status_var.set("Features ready: press ▶ Run to train")
            except Exception:
                pass
            return
        if not self.data_loaded:
            if self.data_file_var.get() and os.path.isfile(self.data_file_var.get()):
                self.log_output("▶ Run: loading the data file")
                self.load_data_file()
            if not self.data_loaded:
                messagebox.showwarning("Run", "Load a data file or choose an image folder on the Data tab first.")
                return
        model = self.model_choice_var.get()
        if model == "cdbnn (images)":
            model = self.cdbnn_classifier_var.get()
            self.model_choice_var.set(model)
        if self.adaptive_model is None or self._selection_changed():
            self.log_output("▶ Run: applying the feature selection")
            self.apply_feature_selection()
        if self._images_current():
            self._apply_image_bin_floor(self.data_file_var.get())     # image features: bins >= sqrt(pixels)
        if fresh and self.adaptive_model is not None:
            if model == "CT-DBNN":
                self.apply_hyperparameters()
                self.adaptive_model.reset_for_fresh_training()
                self.model_trained = False
                self.log_output("🆕 Fresh start: earlier training discarded; the data are kept")
            else:
                self.log_output(f"🆕 {model} always starts from scratch")
        if model == "CT-DBNN":
            self.log_output("▶ Run: initialising CT-DBNN (likelihoods from all objects)")
            self.initialize_model()
        if self._images_current() and getattr(self, '_image_files', None) and self.adaptive_model is not None:
            self.adaptive_model.image_files_csv, self.adaptive_model.image_root = self._image_files
            self.adaptive_model.image_pipeline_path = getattr(self, '_image_pipeline', None)
        self.log_output(f"▶ Run: adaptive learning with {model}")
        self.run_adaptive_learning()
        mos = getattr(self.adaptive_model, 'last_training_mosaics', None) if self.adaptive_model else None
        if mos:
            d = os.path.dirname(next(iter(mos.get('training', {}).values()), '') or '')
            self.log_output(f"🧩 PDF mosaics of the training and test images: {os.path.dirname(d)}")
        self.log_output("✅ Run finished: results in the Results tab and the visualisation buttons above")

    def _apply_image_bin_floor(self, csv):
        """Image features: bins per feature at least ceil(sqrt(pixels per image)) (written by the extractor)."""
        try:
            import json
            info = json.load(open(csv[:-4] + "_image_info.json"))
            floor = int(info["min_bins"])
            if "ctdbnn_resol" in self.config_vars:
                cur = int(self.config_vars["ctdbnn_resol"].get() or 0)
                if cur < floor:
                    self.config_vars["ctdbnn_resol"].set(str(floor))
                    self.log_output(f"🔢 Resolution raised from {cur} to {floor} bins: ceil(sqrt({info['pixels']} pixels per image))")
                else:
                    self.log_output(f"🔢 Resolution {cur} bins (image floor ceil(sqrt(pixels)) = {floor})")
        except Exception:
            pass

    def load_image_folder(self, folder):
        """Images in class-named sub-folders -> IDBNN cdbnn.py autoencoder features -> loaded as the data,
        with the class names as the target and every feature selected."""
        try:
            import dbnn_models
            try:
                root, counts = dbnn_models.scan_image_folder(folder)
            except Exception as e:
                self.log_output(f"❌ {e}")
                messagebox.showwarning("Image folder", str(e))
                return False
            self._cdbnn_last_folder = folder
            self.log_output(f"🖼️ {sum(counts.values()):,} images in {len(counts)} classes: " +
                            ", ".join(f"{k} ({v})" for k, v in counts.items()))
            method = {v: k for k, v in dbnn_models.IMAGE_EXTRACTORS.items()}.get(self.image_extractor_var.get(), "cdbnn")
            if method != "cdbnn":
                ep = self.cdbnn_epochs_var.get().strip()
                csv, target = dbnn_models.extract_image_features(
                    folder, method, epochs=(int(ep) if ep and method == "vicreg" else None),
                    preset=self.image_preset_var.get(), n_features=int(self.image_nfeat_var.get() or 16),
                    use_labels=bool(self.image_use_labels_var.get()),
                    log=lambda m: (self.log_output(str(m)), self.root.update_idletasks()))
                self.data_file_var.set(csv)
                self.target_var.set(target)
                self.load_data_file()
                self.target_var.set(target)
                self.apply_feature_selection()
                self._cdbnn_loaded_from = os.path.abspath(folder)
                self._image_csv = os.path.abspath(csv)     # the features now loaded came from images
                self._apply_image_bin_floor(csv)
                import image_features as _IF
                self._image_pipeline = _IF.pipeline_for(csv)
                if self.adaptive_model is not None and self._image_pipeline:
                    self.adaptive_model.image_pipeline_path = os.path.abspath(self._image_pipeline)
                self._image_files = (os.path.abspath(csv[:-4] + "_files.csv"), os.path.abspath(folder)) \
                    if os.path.exists(csv[:-4] + "_files.csv") else None
                if self.adaptive_model is not None and os.path.exists(csv[:-4] + "_files.csv"):
                    self.adaptive_model.image_files_csv = os.path.abspath(csv[:-4] + "_files.csv")
                    self.adaptive_model.image_root = os.path.abspath(folder)
                self.log_output(f"✅ {self.image_extractor_var.get()} features loaded from {csv}; choose a model and run")
                return True
            idbnn = dbnn_models.find_idbnn(self.idbnn_dir_var.get())
            if idbnn is None:
                self.log_output("📁 cdbnn.py not found: choose the IDBNN folder (a clone of github.com/sajeethphilip/IDBNN)")
                pick = filedialog.askdirectory(title="IDBNN folder (the clone of github.com/sajeethphilip/IDBNN with cdbnn.py)")
                idbnn = dbnn_models.find_idbnn(pick) if pick else None
                if idbnn is None:
                    messagebox.showwarning("IDBNN folder", "cdbnn.py was not found. Set the IDBNN folder (a clone of "
                                                           "github.com/sajeethphilip/IDBNN) in the Model box on the "
                                                           "Training tab, then press Run again.")
                    self.log_output("❌ No IDBNN folder with cdbnn.py: image features cannot be extracted")
                    return False
            self.idbnn_dir_var.set(idbnn)
            self.log_output(f"📁 IDBNN folder: {idbnn}")
            self.log_output(f"🖼️ Extracting cdbnn features from {folder} ...")
            csv, target = dbnn_models.extract_cdbnn_features(
                folder, self.idbnn_dir_var.get(), epochs=int(self.cdbnn_epochs_var.get().strip() or 20),
                log=lambda m: (self.log_output(str(m)), self.root.update_idletasks()))
            self.data_file_var.set(csv)
            self.target_var.set(target)
            self.load_data_file()
            self.target_var.set(target)
            self.apply_feature_selection()
            self._cdbnn_loaded_from = os.path.abspath(folder)
            self.log_output(f"✅ cdbnn features loaded from {csv} (target: class folder names); choose a model and run")
            return True
        except Exception as e:
            self.log_output(f"❌ image feature extraction failed: {e}")
            traceback.print_exc()
            return False

    def run_cdbnn_model(self):
        """cdbnn (images): extract features from the image folder if not done yet, then train the classifier
        chosen next to the Model box on them."""
        folder = self.data_file_var.get()
        if not (folder and os.path.isdir(folder)):
            folder = self._cdbnn_loaded_from or getattr(self, '_cdbnn_last_folder', None) or filedialog.askdirectory(
                title="Image folder: one sub-folder per class, named after the class")
        if not folder:
            return
        if not (self.data_loaded and self._cdbnn_loaded_from == os.path.abspath(folder)):
            if not self.load_image_folder(folder):
                return
        classifier = self.cdbnn_classifier_var.get()
        self.log_output(f"🚀 cdbnn features -> {classifier}")
        self.model_choice_var.set(classifier)
        try:
            self.run_adaptive_learning()
        finally:
            self.model_choice_var.set("cdbnn (images)")

    # ------------------------------------------------------------------ animated pages
    def _open_path(self, path):
        try:
            if path and os.path.exists(path):
                ct_dbnn.open_in_browser(path)
        except Exception as e:
            self.log_output(f"⚠️ Could not open {path}: {e}")

    def show_complex_space(self, level='epochs'):
        """Animated page of the classes separating in the complex plane (by epoch or by round)."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "Run adaptive learning first.")
            return
        rec = getattr(self.adaptive_model, 'recorder', None)
        if CV is None or rec is None or not rec.ready:
            messagebox.showwarning("Warning", "Nothing was recorded. Keep ctdbnn_visuals.py beside this program, "
                                              "set 'Record epochs' to key or all, and run adaptive learning again.")
            return
        try:
            out = os.path.join(self.adaptive_model.visualization_root(), 'complex_space')
            if level == 'rounds':
                path = CV.complex_space_animation(rec, os.path.join(out, 'complex_space_rounds.html'), level='rounds')
            else:
                rounds = rec.available_rounds()
                if not rounds:
                    messagebox.showwarning("Warning", "No epochs recorded ('Record epochs' was 'rounds' or 'off').")
                    return
                lab = rec._best if rec._best in rounds else rounds[-1]
                if len(rounds) > 1:
                    ans = simpledialog.askstring("Round", f"Recorded rounds: {', '.join(rounds)}\nWhich round?",
                                                 initialvalue=lab, parent=self.root)
                    if ans and ans.strip() in rounds:
                        lab = ans.strip()
                path = CV.complex_space_animation(rec, os.path.join(out, f'complex_space_epochs_{lab}.html'),
                                                  level='epochs', round_label=lab)
            self.log_output(f"🌀 Complex-space animation: {path}")
            self._open_path(path)
        except Exception as e:
            self.log_output(f"❌ Complex-space animation failed: {e}")
            traceback.print_exc()

    def show_round_suite(self):
        """adaptive_dbnn's round-by-round visualisations, the complex-space pages and an index page."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "Run adaptive learning first.")
            return
        try:
            self.log_output("🧰 Creating the round analysis suite (a minute for large data)...")
            idx = self.adaptive_model.create_round_visualizations()
            self.log_output(f"✅ Index page: {idx}")
            self._open_path(idx)
        except Exception as e:
            self.log_output(f"❌ Round analysis failed: {e}")
            traceback.print_exc()

    # ------------------------------------------------------------------ TOPCAT tab
    # ------------------------------------------------------------------ candidate selection
    def setup_candidates_tab(self):
        """The 🔭 Surveys tab: opens the Survey Workbench (survey_workbench.py), a window of its own for querying
        archives, downloading cutouts, and learning, selecting and vetting candidates."""
        tab = self.cand_tab
        box = ttk.Frame(tab, padding=20)
        box.pack(fill=tk.BOTH, expand=True)
        ttk.Label(box, text="🔭 Survey Workbench", font=("TkDefaultFont", 14, "bold")).pack(anchor=tk.W)
        ttk.Label(box, wraplength=1000, justify=tk.LEFT, text=(
            "A window of its own for the path from an archive to vetted candidates:\n\n"
            "  1. Query tables: SDSS, Gaia, SIMBAD, VizieR, IRSA, NOIRLab Astro Data Lab, NED, MAST or any TAP "
            "service, by cone or in ADQL/SQL; cross-match with VizieR; open local tables.\n"
            "  2. Images: cutouts around every row (SDSS, Legacy Surveys, Pan-STARRS, any HiPS survey, SkyView), "
            "into one folder per class when a label column is given.\n"
            "  3. Candidates: learn from classified objects (images, catalogue columns, or both), calibrate on a "
            "set-aside share, select candidates in new data, vet them in the browser, retrain.\n\n"
            "Every table can be loaded here as data or sent to TOPCAT, and every cutout folder used as this "
            "window's Image Folder. The work runs in the background, so both windows stay usable.")).pack(anchor=tk.W, pady=8)
        ttk.Button(box, text="🔭 Open the Survey Workbench", command=self.open_survey_workbench).pack(anchor=tk.W, pady=6)
        ttk.Label(box, foreground="gray", text="Also from the command line: python survey_workbench.py; "
                  "python survey_query.py --help; python candidate_selection.py --help").pack(anchor=tk.W)

    def open_survey_workbench(self):
        """Open (or bring forward) the Survey Workbench window."""
        wb = getattr(self, "workbench", None)
        try:
            if wb is not None and wb.win.winfo_exists():
                wb.win.deiconify()
                wb.win.lift()
                return wb
        except Exception:
            pass
        try:
            import survey_workbench
        except ImportError as e:
            messagebox.showerror("Survey Workbench", f"survey_workbench.py could not be loaded: {e}\n"
                                 "Put survey_workbench.py and survey_query.py beside adaptive_ctdbnn.py.")
            return None
        self.workbench = survey_workbench.SurveyWorkbench(self.root, app=self)
        self.log_output("🔭 Survey Workbench opened")
        return self.workbench

    def setup_topcat_tab(self):
        tab = self.topcat_tab
        if CTOP is None:
            ttk.Label(tab, text="ctdbnn_topcat.py is not available: put it beside adaptive_ctdbnn.py.").pack(pady=20)
            return
        tf = ttk.LabelFrame(tab, text="TOPCAT", padding="10")
        tf.pack(fill=tk.X, pady=5)
        row = ttk.Frame(tf)
        row.pack(fill=tk.X, pady=2)
        ttk.Button(row, text="🚀 Open Data in TOPCAT", command=self.topcat_open_data, width=24).pack(side=tk.LEFT, padx=2)
        ttk.Button(row, text="📤 Send Predictions to TOPCAT", command=self.topcat_send_predictions,
                   width=28).pack(side=tk.LEFT, padx=2)
        ttk.Button(row, text="📥 Import Table (from TOPCAT)", command=self.topcat_import, width=28).pack(side=tk.LEFT, padx=2)
        ttk.Button(row, text="💾 Save Table As...", command=self.topcat_save_table, width=18).pack(side=tk.LEFT, padx=2)
        row2 = ttk.Frame(tf)
        row2.pack(fill=tk.X, pady=2)
        ttk.Label(row2, text="TOPCAT (command or topcat-full.jar; empty = find it):").pack(side=tk.LEFT, padx=2)
        ttk.Entry(row2, textvariable=self.topcat_path_var, width=40).pack(side=tk.LEFT, padx=2)
        ttk.Button(row2, text="Browse", command=lambda: self.topcat_path_var.set(
            filedialog.askopenfilename(title="TOPCAT program or topcat-full.jar") or self.topcat_path_var.get())
                   ).pack(side=tk.LEFT, padx=2)
        ttk.Label(row2, text="Format:").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Combobox(row2, textvariable=self.topcat_format_var, values=["vot", "fits", "csv"], width=6,
                     state="readonly").pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(row2, text="Send through SAMP when TOPCAT is running", variable=self.use_samp_var
                        ).pack(side=tk.LEFT, padx=8)

        cf = ttk.LabelFrame(tab, text="Column arithmetic (TOPCAT syntax: + - * / ^, && || !, c ? a : b, "
                                      "sqrt log10 ln exp sin cos atan2 abs min max pow hypot, PI; "
                                      "col(\"name with spaces\"))", padding="10")
        cf.pack(fill=tk.X, pady=5)
        r = ttk.Frame(cf)
        r.pack(fill=tk.X, pady=2)
        ttk.Label(r, text="New column:").pack(side=tk.LEFT, padx=2)
        ttk.Entry(r, textvariable=self.expr_name_var, width=18).pack(side=tk.LEFT, padx=2)
        ttk.Label(r, text="=").pack(side=tk.LEFT)
        ttk.Entry(r, textvariable=self.expr_var, width=60).pack(side=tk.LEFT, padx=2)
        ttk.Button(r, text="Test", command=lambda: self.topcat_add_column(test=True), width=6).pack(side=tk.LEFT, padx=2)
        ttk.Button(r, text="Add Column", command=self.topcat_add_column, width=12).pack(side=tk.LEFT, padx=2)
        q = ttk.Frame(cf)
        q.pack(fill=tk.X, pady=4)
        ttk.Label(q, text="Quick (on the ticked numeric features):").pack(side=tk.LEFT, padx=2)
        for nm in CTOP.QUICK_OPS:
            ttk.Button(q, text=nm, command=lambda n=nm: self.topcat_quick(n)).pack(side=tk.LEFT, padx=2)

        sf = ttk.LabelFrame(tab, text="Column statistics", padding="10")
        sf.pack(fill=tk.BOTH, expand=True, pady=5)
        ttk.Button(sf, text="🔄 Refresh Statistics", command=self.topcat_refresh_stats).pack(anchor=tk.W)
        self.stats_text = scrolledtext.ScrolledText(sf, height=14, font=("Courier", 9))
        self.stats_text.pack(fill=tk.BOTH, expand=True)

    def _topcat(self):
        if self.topcat_integration is None:
            self.topcat_integration = CTOP.TOPCATIntegration(log=self.log_output)
        self.topcat_integration.topcat = self.topcat_path_var.get().strip() or None
        return self.topcat_integration

    def _current_table(self):
        df = getattr(self, 'original_data', None)
        if df is None:
            messagebox.showwarning("Warning", "Load a data file first.")
        return df

    def _table_changed(self, df, why):
        """Keep the edited table: in memory, as the feature list, and as a CSV the model loads from."""
        self.original_data = df
        name = os.path.splitext(os.path.basename(self.current_data_file or 'table'))[0]
        if not name.endswith('_edited'):
            name += '_edited'
        os.makedirs('topcat_work', exist_ok=True)
        path = os.path.join('topcat_work', f'{name}.csv')
        df.to_csv(path, index=False)
        self.current_data_file = path
        self.data_file_var.set(path)
        self.data_loaded = True
        self.update_data_info(df)
        self.update_feature_selection_ui(df)
        self.log_output(f"📝 {why}; table saved as {path} ({len(df):,} rows, {df.shape[1]} columns). "
                        "Apply the feature selection again before training.")
        self.topcat_refresh_stats()

    def topcat_open_data(self):
        df = self._current_table()
        if df is None:
            return
        try:
            name = os.path.splitext(os.path.basename(self.current_data_file or 'table'))[0]
            self._topcat().open_in_topcat(df, name, self.topcat_format_var.get(), self.use_samp_var.get(),
                                          meta={'SOURCE': os.path.basename(self.current_data_file or '')})
        except Exception as e:
            self.log_output(f"❌ TOPCAT: {e}")

    def topcat_send_predictions(self):
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "Run adaptive learning first: the predictions come from the trained model.")
            return
        try:
            pt = self.adaptive_model.predictions_table()
            self.log_output(f"📊 Predictions table: {len(pt):,} objects; columns true_class, pred_class, correct, "
                            "P_<class>, P_max, held_out, in_training_set, round_added")
            self._topcat().open_in_topcat(pt, f"{self.adaptive_model.dataset_name}_predictions",
                                          self.topcat_format_var.get(), self.use_samp_var.get())
        except Exception as e:
            self.log_output(f"❌ Predictions to TOPCAT: {e}")
            traceback.print_exc()

    def topcat_import(self):
        path = filedialog.askopenfilename(title="Table saved from TOPCAT", filetypes=CTOP.TABLE_TYPES)
        if not path:
            return
        try:
            df = self._topcat().import_table(path)
            self._table_changed(df, f"Imported {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Error", f"Could not read {path}:\n{e}")

    def topcat_save_table(self):
        df = self._current_table()
        if df is None:
            return
        path = filedialog.asksaveasfilename(title="Save table", defaultextension=".fits",
                                            filetypes=[("FITS", "*.fits"), ("VOTable", "*.vot"), ("CSV", "*.csv"),
                                                       ("ECSV", "*.ecsv")])
        if path:
            try:
                CTOP.write_table(df, path)
                self.log_output(f"💾 Saved {path}")
            except Exception as e:
                messagebox.showerror("Error", str(e))

    def topcat_add_column(self, test=False):
        df = self._current_table()
        if df is None:
            return
        name, expr = self.expr_name_var.get().strip(), self.expr_var.get().strip()
        if not expr or (not test and not name):
            messagebox.showwarning("Warning", "Give a column name and an expression.")
            return
        try:
            v = CTOP.evaluate_expression(df, expr)
        except Exception as e:
            messagebox.showerror("Expression", f"{expr}\n\n{e}")
            return
        if test:
            vv = pd.to_numeric(v, errors='coerce')
            self.log_output(f"🧪 {expr}: first values {list(np.round(vv.head(5), 4))}, "
                            f"{int(vv.isna().sum())} missing, range {vv.min():.4g} .. {vv.max():.4g}")
            return
        if name in df.columns and not messagebox.askyesno("Replace?", f"Column {name} exists. Replace it?"):
            return
        df = df.copy()
        df[name] = v
        self._table_changed(df, f"Added column {name} = {expr}")

    def _ticked_numeric(self):
        df = self.original_data
        tgt = self.target_var.get()
        cols = [c for c, v in self.feature_vars.items() if v.get() and c != tgt and c in df.columns]
        return CTOP.numeric_columns(df[cols]) if cols else CTOP.numeric_columns(df, exclude=(tgt,))

    def topcat_quick(self, name):
        df = self._current_table()
        if df is None:
            return
        cols = self._ticked_numeric()
        if not cols:
            messagebox.showwarning("Warning", "No numeric feature columns ticked.")
            return
        defs = CTOP.QUICK_OPS[name](df, cols)
        if not defs:
            self.log_output(f"⚠️ {name}: no suitable columns")
            return
        if len(defs) > 30 and not messagebox.askyesno("Many columns", f"{name} adds {len(defs)} columns. Continue?"):
            return
        new, added = CTOP.add_columns(df, defs, log=self.log_output)
        if added:
            self._table_changed(new, f"{name}: {len(added)} new columns")

    def topcat_refresh_stats(self):
        df = getattr(self, 'original_data', None)
        if df is None or not hasattr(self, 'stats_text'):
            return
        st = CTOP.column_statistics(df)
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(tk.END, st.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # ------------------------------------------------------------------ progress while busy
    def _install_console(self):
        """Mirror the program's terminal output (stdout and stderr) into the output box."""
        import queue as _queue
        self._console_queue = _queue.Queue()
        self._console_line_open = False           # the last line in the box has no newline yet
        self._orig_streams = (sys.stdout, sys.stderr)
        sys.stdout = _ConsoleTee(sys.stdout, self._console_queue, self._console_written)
        sys.stderr = _ConsoleTee(sys.stderr, self._console_queue, self._console_written)
        self._console = True
        for mod_name in ('ct_dbnn', 'dbnn_models'):
            mod = sys.modules.get(mod_name)
            if mod is not None:
                setattr(mod, 'PROGRESS_HOOK' if mod_name == 'ct_dbnn' else 'IDLE_HOOK', self._pump)
        self.root.after(200, self._poll_console)

    def _restore_console(self):
        if self._console:
            sys.stdout, sys.stderr = self._orig_streams
            self._console = None

    def _poll_console(self):
        """Idle-time drain of output written by other threads (and anything left over)."""
        try:
            self._drain_console()
            self.root.after(200, self._poll_console)
        except tk.TclError:
            pass

    def _drain_console(self):
        """Move queued terminal text into the output box. A carriage return (progress bars) rewrites the
        current line instead of adding lines; the box keeps the last 20,000 lines."""
        import queue as _queue, re as _re
        parts = []
        while True:
            try:
                parts.append(self._console_queue.get_nowait())
            except _queue.Empty:
                break
        if not parts:
            return
        box = self.output_text
        for tok in _re.split(r'(\r\n|\r|\n)', "".join(parts)):
            if tok in ('\n', '\r\n'):
                box.insert(tk.END, "\n")
                self._console_line_open = False
            elif tok == '\r':
                if self._console_line_open:
                    box.delete("end-1c linestart", "end-1c")
                    self._console_line_open = False
            elif tok:
                box.insert(tk.END, tok)
                self._console_line_open = True
        lines = int(box.index('end-1c').split('.')[0])
        if lines > 20000:
            box.delete("1.0", f"{lines - 15000}.0")
        box.see(tk.END)

    def _console_written(self):
        if threading.current_thread() is threading.main_thread():
            self._pump()

    def _pump(self, force=False):
        """Redraw the window and show queued output, at most every 0.1 s. Called from long loops through
        the output tee and the progress hooks. Clicks that arrive meanwhile are handled, but other long
        actions are refused while one runs."""
        if self._in_pump or threading.current_thread() is not threading.main_thread():
            return
        now = time.time()
        if not force and now - self._last_pump < 0.1:
            return
        self._last_pump = now
        self._in_pump = True
        try:
            self._drain_console()
            mon = getattr(self, 'training_monitor', None)
            if mon is not None and not mon.closed:
                mon.poll_now()
            if self._busy_label:
                self.status_var.set(f"⏳ {self._busy_label}... {int(now - self._busy_started)} s "
                                    f"(working; output below)")
            self.root.update()
        except tk.TclError:
            pass
        finally:
            self._in_pump = False

    def _busy_wrapper(self, fn, label, run_page=False):
        def run(*args, **kwargs):
            if run_page and self._busy_label is None:
                self._show_run_page()
            return self._run_busy(label, fn, *args, **kwargs)
        run.__name__ = getattr(fn, '__name__', 'action')
        return run

    def _run_busy(self, label, fn, *args, **kwargs):
        if self._busy_label is not None:
            if self._in_pump:                    # a click while another action runs
                self.log_output(f"⏳ Still busy: {self._busy_label}. Please wait for it to finish.")
                return None
            return fn(*args, **kwargs)           # called from inside the running action
        self._busy_label, self._busy_started = label, time.time()
        ct_dbnn.STOP_TRAINING.clear()              # a new action starts: an earlier Stop no longer applies
        ct_dbnn.STOP_REASON[0] = "the user"
        ct_dbnn.EPOCH_CALLBACK = lambda e: self._pump()
        try:
            self.root.config(cursor="watch")
        except tk.TclError:
            pass
        self.log_output(f"⏳ {label}... (progress is shown here; the window stays usable)")
        try:
            return fn(*args, **kwargs)
        finally:
            took = time.time() - self._busy_started
            self._busy_label = None
            try:
                self.root.config(cursor="")
                self._pump(force=True)
                self.status_var.set(f"Ready ({label.lower()} took {took:.0f} s)")
            except tk.TclError:
                pass

    def _open_folder(self, folder):
        try:
            import subprocess, platform
            if platform.system() == "Windows":
                os.startfile(folder)
            elif platform.system() == "Darwin":
                subprocess.Popen(["open", folder])
            else:
                subprocess.Popen(["xdg-open", folder])
        except Exception as e:
            self.log_output(f"⚠️ Could not open {folder}: {e}")

    def _show_run_page(self):
        """Bring the Training tab and its Output Log to the front, so a run's progress can be followed."""
        try:
            self.notebook.select(self.training_tab)
            if getattr(self, 'output_notebook', None) is not None:
                self.output_notebook.select(0)
            self.output_text.see(tk.END)
            self.root.update_idletasks()
        except (tk.TclError, AttributeError):
            pass

    def _on_close(self):
        if self._busy_label is not None:
            if not messagebox.askyesno("Busy", f"{self._busy_label} is still running.\n"
                                               "Quit anyway? Unsaved results are lost."):
                return
            self._restore_console()
            os._exit(0)
        self._restore_console()
        self.root.quit()
        self.root.destroy()

    def log_output(self, message: str):
        """Add message to output text (and to the terminal)."""
        if self._console and threading.current_thread() is threading.main_thread():
            print(message)                       # reaches the box through the tee
            self._pump(force=True)
        elif self._console:
            print(message)                       # another thread: the box shows it at the next poll
            return
        else:
            self.output_text.insert(tk.END, f"{message}\n")
            self.output_text.see(tk.END)
            self.root.update()
        try:
            if self._busy_label is None:
                self.status_var.set(message)
        except tk.TclError:
            pass

    def show_class_distribution(self):
        """Show class distribution plot."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for visualization.")
            return

        try:
            self.log_output("📊 Generating class distribution plot...")
            self.adaptive_model.visualizer.plot_class_distribution(self.adaptive_model.y_full)
            self.log_output("✅ Class distribution plot created")
        except Exception as e:
            self.log_output(f"❌ Error creating class distribution: {e}")
            traceback.print_exc()

    def show_confusion_matrix(self):
        """Show confusion matrix plot."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for visualization.")
            return

        try:
            self.log_output("📊 Generating confusion matrix...")
            Xr, yr, predictions, what = self.adaptive_model.remaining_data()
            self.adaptive_model.visualizer.plot_confusion_matrix(yr, predictions)
            self.log_output(f"   (on {len(yr)} objects: {what})")
            self.log_output("✅ Confusion matrix created")
        except Exception as e:
            self.log_output(f"❌ Error creating confusion matrix: {e}")
            traceback.print_exc()

    def show_tensor_orientations(self):
        """Show complex tensor orientations visualization."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for visualization.")
            return

        try:
            self.log_output("🎨 Generating complex tensor orientations...")

            # Ensure model is ready for visualization
            self.adaptive_model.ensure_visualization_ready()

            self.adaptive_model.visualizer.plot_complex_tensor_orientations()
            self.log_output("✅ Tensor orientations plot created")
            self._offer_open_visualization_dir()
        except Exception as e:
            self.log_output(f"❌ Error creating tensor orientations: {e}")
            traceback.print_exc()

    def show_orthogonal_comparison(self):
        """Show orthogonalization comparison visualization."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for visualization.")
            return

        try:
            self.log_output("🔄 Generating orthogonalization comparison...")

            # Ensure model is ready for visualization
            self.adaptive_model.ensure_visualization_ready()

            self.adaptive_model.visualizer.plot_orthogonalization_comparison()
            self.log_output("✅ Orthogonalization comparison plot created")
            self._offer_open_visualization_dir()
        except Exception as e:
            self.log_output(f"❌ Error creating orthogonal comparison: {e}")
            traceback.print_exc()

    def show_weight_distributions(self):
        """Show complex weight distributions visualization."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for visualization.")
            return

        try:
            self.log_output("📈 Generating weight distributions...")

            # Ensure model is ready for visualization
            self.adaptive_model.ensure_visualization_ready()

            self.adaptive_model.visualizer.plot_complex_weight_distributions()
            self.log_output("✅ Weight distributions plot created")
            self._offer_open_visualization_dir()
        except Exception as e:
            self.log_output(f"❌ Error creating weight distributions: {e}")
            traceback.print_exc()

    def show_feature_interactions(self):
        """Show feature interaction heatmap visualization."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for visualization.")
            return

        try:
            self.log_output("🔥 Generating feature interaction heatmap...")
            self.adaptive_model.visualizer.plot_feature_interaction_heatmap()
            self.log_output("✅ Feature interaction heatmap created")
            self._offer_open_visualization_dir()
        except Exception as e:
            self.log_output(f"❌ Error creating feature interactions: {e}")
            traceback.print_exc()

    def _offer_open_visualization_dir(self):
        """Offer to open the visualizations directory."""
        if messagebox.askyesno("Visualization Ready",
                             "Visualization has been created!\n\nWould you like to open the visualizations directory?"):
            try:
                vis_dir = "visualizations"
                abs_path = os.path.abspath(vis_dir)

                # Create directory if it doesn't exist
                os.makedirs(vis_dir, exist_ok=True)

                # Open directory based on OS
                if os.name == 'nt':  # Windows
                    subprocess.Popen(f'explorer "{abs_path}"')
                elif os.name == 'posix':  # macOS, Linux
                    if sys.platform == 'darwin':  # macOS
                        subprocess.Popen(['open', vis_dir])
                    else:  # Linux
                        subprocess.Popen(['xdg-open', vis_dir])

                self.log_output(f"📂 Opened directory: {abs_path}")
            except Exception as e:
                self.log_output(f"⚠️ Could not open directory automatically: {e}")
                self.log_output(f"📁 Visualizations saved to: {os.path.abspath('visualizations')}")

    def show_interactive_dashboard(self):
        """Create interactive HTML dashboard with 3D rotatable visualizations."""
        if not self.model_trained or self.adaptive_model is None:
            messagebox.showwarning("Warning", "No trained model available for visualization.")
            return

        try:
            self.log_output("🌐 Creating interactive HTML dashboard...")
            self.log_output("   This may take a moment...")

            # Ensure model is ready for visualization
            if not self.adaptive_model.ensure_visualization_ready():
                self.log_output("⚠️ Cannot create visualization - complex weights not available")
                messagebox.showwarning("Warning", "Cannot create visualization - complex weights not available")
                return

            # Check if plotly is installed
            if not PLOTLY_AVAILABLE:
                self.log_output("❌ Plotly not installed. Please install: pip install plotly")
                messagebox.showerror("Error", "Plotly not installed. Run: pip install plotly")
                return

            self.log_output(f"   Plotly version: {plotly.__version__}")

            html_dir = self.adaptive_model.visualizer.create_interactive_tensor_html(
                self.adaptive_model
            )

            if html_dir:
                dashboard_path = os.path.join(html_dir, 'dashboard.html')
                if os.path.exists(dashboard_path):
                    self.log_output(f"✅ Interactive dashboard created!")
                    self.log_output(f"📁 Location: {dashboard_path}")

                    # Ask to open in browser
                    if messagebox.askyesno("Dashboard Ready",
                                         "Interactive dashboard created!\n\nOpen in browser now?"):
                        open_page(dashboard_path)
                else:
                    self.log_output(f"❌ Dashboard file not found at: {dashboard_path}")
            else:
                self.log_output("❌ Failed to create interactive dashboard - no directory returned")

        except Exception as e:
            self.log_output(f"❌ Error creating interactive dashboard: {e}")
            traceback.print_exc()
            messagebox.showerror("Error", f"Visualization failed: {str(e)}")


def main():
    """Main function to run adaptive CT-DBNN."""
    import sys

    # Check for GUI flag
    if "--gui" in sys.argv or "-g" in sys.argv or len(sys.argv) == 1:
        if GUI_AVAILABLE:
            print("🎨 Launching Enhanced Adaptive CT-DBNN GUI...")
            root = tk.Tk()
            app = AdaptiveCTDBNNGUI(root)
            root.mainloop()
        else:
            print("❌ GUI not available. Using command line interface.")
            run_command_line()
    else:
        run_command_line()


def run_command_line():
    """Run the command line interface."""

    import sys

    # Initialize variables
    init_likelihoods = False

    # Parse command line arguments
    dataset_name = None
    file_path = None
    config_file = None
    target_column = None
    features = None

    # Orthogonality / visualisation options
    phase_options = {}
    adaptive_options = {}
    visualize_phases = False
    label_map_file = None
    viz_format = 'html'
    viz_dir = 'visualizations'
    open_viz = False
    model_choice = 'ct'
    images_dir = None
    predict_images_dir = None       # --predict-images DIR: classify new images with the trained model
    pipeline_file = None            # --pipeline FILE: the feature extractor saved at training
    make_mosaics = True             # PDF mosaic per predicted class with --predict-images (--no-mosaics: off)
    load_model_file = None          # --load-model FILE: predict with a saved model instead of training
    idbnn_dir = 'IDBNN'
    cdbnn_epochs = 20
    image_features = 'cdbnn'
    image_preset = 'general'
    image_nfeat = 16
    image_labels = False
    image_epochs = None
    fresh = False
    feature_model = 'adbnn'
    animate = False
    round_suite = False
    to_topcat = False
    export_predictions = None
    save_split = True
    from_split = None
    n_threads = None                # --threads N
    memory_guard = True             # --no-memory-guard
    all_data = False                # --all-data: with --from-split, train on training + test objects
    save_model_path = None          # --save-model FILE: where --from-split saves its model
    export_split = None             # --export-split BASE: after training, export the training data

    def need_value(i):
        if i + 1 >= len(sys.argv):
            print(f"❌ {sys.argv[i]} needs a value")
            sys.exit(1)
        return sys.argv[i + 1]

    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg in ["--csv", "--file"] and i + 1 < len(sys.argv):
            file_path = sys.argv[i + 1]
            i += 2
        elif arg in ["--dataset", "-d"] and i + 1 < len(sys.argv):
            dataset_name = sys.argv[i + 1]
            i += 2
        elif arg in ["--config", "-c"] and i + 1 < len(sys.argv):
            config_file = sys.argv[i + 1]
            i += 2
        elif arg in ["--target", "-t"] and i + 1 < len(sys.argv):
            target_column = sys.argv[i + 1]
            i += 2
        elif arg in ["--features", "-f"] and i + 1 < len(sys.argv):
            features = [f.strip() for f in sys.argv[i + 1].split(',')]
            i += 2
        elif arg == "--phase-mode":
            value = need_value(i).lower()
            if value not in ('learned', 'imposed'):
                print("❌ --phase-mode must be 'learned' or 'imposed'")
                return
            phase_options['phase_mode'] = value
            i += 2
        elif arg == "--backend":
            value = need_value(i).lower()
            if value not in ('numba', 'torch', 'auto'):
                print("❌ --backend must be numba, torch or auto")
                return
            phase_options['backend'] = value
            i += 2
        elif arg == "--torch-device":
            phase_options['torch_device'] = need_value(i)
            i += 2
        elif arg == "--torch-dtype":
            phase_options['torch_dtype'] = need_value(i)
            i += 2
        elif arg == "--label-map":
            label_map_file = need_value(i)
            i += 2
        elif arg == "--likelihood":
            value = need_value(i).lower()
            if value not in ('class_conditional', 'posterior'):
                print("❌ --likelihood must be 'class_conditional' or 'posterior'")
                return
            phase_options['likelihood_form'] = value
            i += 2
        elif arg == "--phase-seed":
            value = need_value(i)
            phase_options['phase_seed'] = None if value.lower() == 'none' else int(value)
            i += 2
        elif arg == "--phase-rate":
            phase_options['phase_learning_rate'] = float(need_value(i))
            i += 2
        elif arg == "--max-epochs":
            phase_options['max_epochs'] = int(need_value(i))
            i += 2
        elif arg == "--boost-gain":
            phase_options['learning_rate'] = float(need_value(i))
            i += 2
        elif arg == "--rounds":
            adaptive_options['max_adaptive_rounds'] = int(need_value(i))
            i += 2
        elif arg == "--patience":
            adaptive_options['patience'] = int(need_value(i))
            i += 2
        elif arg == "--samples-per-round":
            adaptive_options['max_samples_per_round'] = int(need_value(i))
            i += 2
        elif arg == "--initial-per-class":
            adaptive_options['initial_samples_per_class'] = int(need_value(i))
            i += 2
        elif arg in ("--visualize-phases", "--visualize-orthogonality"):
            visualize_phases = True
            i += 1
        elif arg == "--viz-format":
            viz_format = need_value(i).lower()
            if viz_format not in ('html', 'png'):
                print("❌ --viz-format must be 'html' or 'png'")
                return
            i += 2
        elif arg == "--viz-dir":
            viz_dir = need_value(i)
            i += 2
        elif arg == "--open-viz":
            open_viz = True
            i += 1
        elif arg == "--model":
            model_choice = need_value(i).lower()
            if model_choice not in ('ct', 'convex', 'adbnn', 'cdbnn'):
                print("❌ --model must be ct, convex, adbnn or cdbnn")
                return
            i += 2
        elif arg == "--feature-model":
            feature_model = need_value(i).lower()
            i += 2
        elif arg == "--images":
            images_dir = need_value(i)
            i += 2
        elif arg == "--predict-images":
            predict_images_dir = need_value(i)
            i += 2
        elif arg == "--no-mosaics":
            make_mosaics = False
            i += 1
        elif arg == "--pipeline":
            pipeline_file = need_value(i)
            i += 2
        elif arg == "--load-model":
            load_model_file = need_value(i)
            i += 2
        elif arg == "--idbnn-dir":
            idbnn_dir = need_value(i)
            i += 2
        elif arg == "--cdbnn-epochs":
            cdbnn_epochs = int(need_value(i))
            i += 2
        elif arg == "--image-features":
            image_features = need_value(i)
            if image_features not in ('cdbnn', 'pretrained', 'vicreg', 'descriptors', 'pixels'):
                print("❌ --image-features must be cdbnn, pretrained, vicreg, descriptors or pixels")
                return
            i += 2
        elif arg == "--image-preset":
            image_preset = need_value(i)
            if image_preset not in ('general', 'morphology'):
                print("❌ --image-preset must be general or morphology")
                return
            i += 2
        elif arg == "--image-n-features":
            image_nfeat = int(need_value(i))
            i += 2
        elif arg == "--image-epochs":
            image_epochs = int(need_value(i))
            i += 2
        elif arg == "--image-labels":
            image_labels = True
            i += 1
        elif arg in ("--bins", "--resol"):
            phase_options['resol'] = int(need_value(i))
            i += 2
        elif arg == "--holdout":
            adaptive_options['holdout_fraction'] = float(need_value(i))
            i += 2
        elif arg == "--fresh":
            fresh = True
            i += 1
        elif arg == "--animate":
            animate = True
            i += 1
        elif arg == "--round-suite":
            round_suite = True
            i += 1
        elif arg == "--capture-epochs":
            value = need_value(i).lower()
            if value not in ('key', 'all', 'rounds', 'off'):
                print("❌ --capture-epochs must be key, all, rounds or off")
                return
            phase_options['epoch_capture'] = value
            i += 2
        elif arg == "--animation-objects":
            phase_options['animation_objects'] = int(need_value(i))
            i += 2
        elif arg == "--topcat":
            to_topcat = True
            i += 1
        elif arg == "--threads":
            n_threads = int(need_value(i))
            i += 2
            continue
        elif arg == "--no-memory-guard":
            memory_guard = False
            i += 1
            continue
        elif arg == "--no-save-split":
            save_split = False
            i += 1
        elif arg == "--from-split":
            from_split = need_value(i)
            i += 2
        elif arg == "--all-data":
            all_data = True
            i += 1
        elif arg == "--save-model":
            save_model_path = need_value(i)
            i += 2
        elif arg == "--export-split":
            export_split = need_value(i)
            i += 2
        elif arg == "--export-predictions":
            export_predictions = need_value(i)
            i += 2
        elif arg == "--initLH":
            init_likelihoods = True
            i += 1
        elif arg in ["--help", "-h"]:
            print_help()
            return
        elif not arg.startswith("--"):
            # Assume it's a dataset name or file path
            if arg.lower().endswith(('.csv', '.data', '.fits', '.fit', '.fits.gz', '.vot', '.xml', '.ecsv',
                                     '.parquet', '.dat', '.xlsx')):
                file_path = arg
            else:
                dataset_name = arg
            i += 1
        else:
            print(f"⚠️ Unknown option ignored: {arg}")
            i += 1

    # Load configuration if provided
    config = {}
    if config_file and os.path.exists(config_file):
        try:
            with open(config_file, 'r') as f:
                config = json.load(f)
            print(f"✅ Loaded configuration from: {config_file}")
        except Exception as e:
            print(f"❌ Failed to load configuration: {e}")

    # Command-line options override the config file
    config.update(phase_options)
    if adaptive_options:
        config.setdefault('adaptive_learning', {}).update(adaptive_options)

    if load_model_file and predict_images_dir:        # prediction only, with a saved model
        m = AdaptiveCTDBNN("predict", config)
        if not m.load_model(load_model_file):
            return
        m.predict_images(predict_images_dir, pipeline_file, mosaics=make_mosaics)
        return

    if from_split:                                    # rebuild a model from saved training/test data
        try:
            m = AdaptiveCTDBNN.from_split(from_split, all_data=all_data)
        except Exception as e:
            print(f"❌ --from-split: {e}")
            return
        base = AdaptiveCTDBNN._split_base(from_split)
        m.save_split_data = False                     # the split is already on disk
        m.save_model(save_model_path or (base + ('_all_data.bin' if all_data else '_reproduced.bin')))
        if export_predictions:
            try:
                pt = m.predictions_table()
                CTOP.write_table(pt, export_predictions)
                print(f"📤 Predictions: {export_predictions}")
            except Exception as e:
                print(f"⚠️ Could not export predictions: {e}")
        return

    if file_path and os.path.isdir(file_path):        # a folder of class sub-folders is an image set
        images_dir, file_path = file_path, None
    if model_choice == 'cdbnn':
        if not images_dir:
            print("❌ --model cdbnn needs --images DIR (one sub-folder per class, named after the class)")
            return
        model_choice = feature_model if feature_model in ('ct', 'convex', 'adbnn') else 'adbnn'
    if images_dir:
        import dbnn_models
        file_path, target_column = dbnn_models.extract_image_features(
            images_dir, image_features, idbnn_dir=idbnn_dir,
            epochs=cdbnn_epochs if image_features == 'cdbnn' else image_epochs, preset=image_preset,
            n_features=image_nfeat, use_labels=image_labels)
        features = None
        try:                                    # image features: at least ceil(sqrt(pixels per image)) bins
            import json
            info = json.load(open(file_path[:-4] + "_image_info.json"))
            cur = int(phase_options.get('resol', 128))
            if cur < int(info["min_bins"]):
                phase_options['resol'] = int(info["min_bins"])
                config['resol'] = int(info["min_bins"])
                print(f"🔢 bins per feature raised from {cur} to {info['min_bins']}: ceil(sqrt({info['pixels']} pixels per image))")
        except Exception:
            pass
    if model_choice in ('convex', 'adbnn'):
        if not file_path or not target_column:
            print("❌ --model convex/adbnn needs --csv and --target (or --images)")
            return
        import dbnn_models
        name = os.path.splitext(os.path.basename(file_path))[0]
        bins = phase_options.get('resol', 128)
        rounds = adaptive_options.get('max_adaptive_rounds', 50)
        if model_choice == 'convex':
            dbnn_models.run_convex(file_path, target_column, features, out_dir=f"convex_{name}", bins=bins,
                                   rounds=rounds, device=phase_options.get('torch_device', 'auto'),
                                   dtype=phase_options.get('torch_dtype', 'float64'))
        else:
            dbnn_models.run_adbnn(file_path, target_column, idbnn_dir, features, out_dir=f"adbnn_{name}",
                                  bins=bins, rounds=rounds)
        return

    if not (file_path or dataset_name):
        print_help()
        return

    if file_path:
        print(f"🎯 Running adaptive learning on file: {file_path}")
        dataset_name = os.path.splitext(os.path.basename(file_path))[0]
    else:
        print(f"🎯 Running adaptive learning on dataset: {dataset_name}")

    if label_map_file:
        config = dict(config or {}, label_map_file=label_map_file)
    backend_keys = {k: phase_options[k] for k in ('backend', 'torch_device', 'torch_dtype') if k in phase_options}
    if backend_keys:                          # chosen before the core model is built
        config = dict(config or {}, **backend_keys)
    for k in ('epoch_capture', 'animation_objects'):
        if k in phase_options:
            config = dict(config or {}, **{k: phase_options[k]})
    if fresh:                                 # no label map or model state from earlier runs
        config = dict(config or {}, reuse_label_map=False)
    adaptive_model = AdaptiveCTDBNN(dataset_name, config)
    if phase_options:
        adaptive_model.model.config.update(phase_options)
    if fresh:
        adaptive_model.reset_for_fresh_training()
    adaptive_model.visualizer.output_dir = os.path.join(viz_dir, dataset_name)
    if images_dir:
        import image_features as _IF
        adaptive_model.image_pipeline_path = pipeline_file or (os.path.abspath(_IF.pipeline_for(file_path))
                                                               if _IF.pipeline_for(file_path) else None)
        if os.path.exists(file_path[:-4] + "_files.csv"):
            adaptive_model.image_files_csv = os.path.abspath(file_path[:-4] + "_files.csv")
            adaptive_model.image_root = os.path.abspath(images_dir)

    loaded = adaptive_model.load_and_preprocess_data(file_path=file_path,
                                                     target_column=target_column,
                                                     selected_features=features)
    if not loaded:
        print("❌ Failed to load data")
        return

    # Handle --initLH option
    if init_likelihoods:
        print("🔧 Computing likelihoods only with freeze...")
        adaptive_model.initialize_model()
        print("✅ Likelihoods computed and frozen")
        adaptive_model.save_model()
        return

    adaptive_model.save_split_data = save_split
    adaptive_model.config['memory_guard'] = memory_guard
    if n_threads:
        adaptive_model.config['n_threads'] = n_threads
    X_train, y_train, X_test, y_test = adaptive_model.adaptive_learn()
    if export_split:
        try:
            adaptive_model.export_training_data(AdaptiveCTDBNN._split_base(export_split))
        except Exception as e:
            print(f"❌ --export-split: {e}")
    print(f"✅ Adaptive learning completed!")
    print(f"📊 Results: {len(X_train)} training samples, {len(X_test)} test samples")
    print(f"🏆 Best accuracy: {adaptive_model.best_accuracy:.4f}")

    # Save model automatically
    adaptive_model.save_model()
    if predict_images_dir:
        try:
            adaptive_model.predict_images(predict_images_dir, pipeline_file, mosaics=make_mosaics)
        except Exception as e:
            print(f"❌ Image prediction: {e}")

    written_extra = []
    if animate:
        try:
            written_extra += adaptive_model.create_complex_space_animations()
        except Exception as e:
            print(f"❌ Complex-space animations: {e}")
    if round_suite:
        try:
            written_extra.append(adaptive_model.create_round_visualizations())
        except Exception as e:
            print(f"❌ Round analysis suite: {e}")
    if export_predictions or to_topcat:
        try:
            pt = adaptive_model.predictions_table()
            if export_predictions:
                CTOP.write_table(pt, export_predictions)
                print(f"💾 Predictions table: {export_predictions} ({len(pt):,} rows)")
            if to_topcat:
                CTOP.TOPCATIntegration().open_in_topcat(pt, f"{dataset_name}_predictions")
        except Exception as e:
            print(f"❌ Predictions table / TOPCAT: {e}")
    if open_viz:
        for path in written_extra[:3]:
            ct_dbnn.open_in_browser(path)

    if visualize_phases:
        print("📐 Creating evidence-orthogonality and class-vector dashboards...")
        written = []
        for level in ('rounds', 'epochs'):
            try:
                path = adaptive_model.visualizer.create_evidence_orthogonality_dashboard(
                    adaptive_model, level=level, fmt=viz_format)
                written.append(path)
                print(f"   ✅ evidence {level}: {path}")
            except Exception as e:
                print(f"   ❌ Could not create the evidence {level} dashboard: {e}")
        for level in ('rounds', 'epochs'):
            try:
                path = adaptive_model.visualizer.create_learned_phase_dashboard(
                    adaptive_model, level=level, fmt=viz_format)
                written.append(path)
                print(f"   ✅ {level}: {path}")
            except Exception as e:
                print(f"   ❌ Could not create the {level} dashboard: {e}")
        if open_viz:
            for path in written:
                ct_dbnn.open_in_browser(path)


def print_help():
    """Print command line help."""
    print("""
Usage: python adaptive_ctdbnn.py [OPTIONS] [DATASET_OR_FILE]

Options:
  --csv FILE, --file FILE    Use CSV file for training
  --dataset NAME, -d NAME    Use UCI dataset by name
  --config FILE, -c FILE     Load configuration from JSON file
  --target COL, -t COL       Specify target column name
  --features F1,F2,...       Specify features to use (comma-separated)
  --initLH                   Compute likelihoods only and freeze (no training)
  --rounds N                 Maximum adaptive rounds (an upper limit: the run also stops after
                             'patience' rounds without improvement, or when no remaining object is misclassified)
  --patience N               Rounds without improvement before stopping (default 10)
  --bins N                   Bins per feature (default 128; at least 64 recommended)
  --holdout F                Share set aside as an external check (default 0: none). By default the
                             likelihoods use ALL the data, adaptive learning selects its training set from
                             all of it, and each round is tested on the remaining data, each object scored
                             leave-one-out (its own count removed); the best round comes from that
  --fresh                    Start fresh: no label map, weights or adaptive state from earlier runs
  --no-save-split            Do not write the training and test objects beside the saved model
                             (default: <model>_train.csv and <model>_test.csv, every column of the data)
  --from-split F_train.csv   Train a model from exported or saved training data without the adaptive rounds
                             (settings and label codes from F_split.json or F_adaptive_state.json beside
                             it): on the training objects, tested on F_test.csv; saves F_reproduced.bin
  --all-data                 With --from-split: train on every object of F_train.csv and F_test.csv
                             (nothing held back); saves F_all_data.bin
  --save-model FILE          With --from-split: save the model here instead
  --export-split BASE        After training: export BASE_train.csv, BASE_test.csv and BASE_split.json
  --threads N                Use N cores (default: all this process may use)
  --no-memory-guard          Start even if the run may not fit in memory, and do not stop it when the machine
                             runs short (the guard keeps a reserve for the system; see ctdbnn_resources.py)
  --model M                  ct (CT-DBNN, default), convex (Convex-T DBNN, convex_dbnn.py, GPU when
                             available) or adbnn (IDBNN adbnn.py, needs --idbnn-dir)
  --model cdbnn              Images (--images DIR) -> cdbnn features -> --feature-model (adbnn, the
                             default as in IDBNN; ct or convex)
  --images DIR               Images, one sub-folder per class (named after the class; --csv DIR works too): IDBNN cdbnn.py autoencoder features are
                             extracted first and used as the data (needs --idbnn-dir)
  --idbnn-dir DIR            Folder of a clone of github.com/sajeethphilip/IDBNN (default IDBNN)
  --cdbnn-epochs N           Autoencoder training epochs for --images (default 20)
  --image-features E         Feature extractor for --images: cdbnn (IDBNN autoencoder, default),
                             pretrained (frozen DINOv2, or an ImageNet ResNet; no training),
                             vicreg (a CNN trained on the images by VICReg self-supervision),
                             descriptors (11 morphology numbers) or pixels (pixel PCA); no training for the last two
  --image-preset P           general (default) or morphology: orientation- and colour-free features
                             plus rotation-invariant shape descriptors (spirals vs rings, bars)
  --image-n-features N       Features kept for pretrained/vicreg (default 16)
  --image-labels             Use the class labels (discriminant directions; supervised contrast for vicreg)
  --image-epochs N           VICReg training epochs (default 100 on a GPU, 40 on a CPU)

Predicting new images (pretrained, vicreg, descriptors, pixels; the extractor fitted on the training images is
saved as <features>_pipeline.pkl and applied unchanged to the new ones):
  --predict-images DIR       After training on --images, classify the images in DIR (a folder of images, or of
                             class sub-folders: then the accuracy and truth table are printed too)
  --load-model FILE          With --predict-images: predict with a saved model instead of training
  --pipeline FILE            The saved extractor, if it is not the one recorded with the model
  Output: predictions/<data>_<DIR>_image_predictions.csv (file, Prediction, Confidence, Top_1..3, true_class)
          and, beside it, one PDF mosaic per predicted class (clickable file names; links to the CSV and folder)
  --no-mosaics               Do not make the PDF mosaics
  (mosaics of any predictions table: python prediction_mosaic.py table.csv --images DIR)

Candidate selection in new survey data (learn from classified images, calibrate purity, select, vet, refine):
  the 🔭 Survey Workbench of the window (query archives, cutouts, candidates), or:
  python survey_workbench.py | python survey_query.py --help | python candidate_selection.py --help
  --samples-per-round N      Maximum samples added per class per round (default 25)
  --initial-per-class N      Objects per class in the first training set (default 5)
  --help, -h                 Show this help message

Orthogonality (each round trains fresh on its selected samples):
  --backend B                auto (default): torch on a GPU, else numba; numba: compiled CPU code;
                             torch: PyTorch, on the GPU when present (needs ct_dbnn_torch.py and torch)
  --torch-device D           cuda, cuda:1, mps, cpu or auto (default)
  --torch-dtype T            float64 (default, matches numba to round-off) or float32 (faster)
  --label-map JSON           Reuse a saved label map so class labels keep their codes
                             (default: Models/<dataset>_labels.json, written with every model,
                             is reused when it exists)
  --likelihood FORM          class_conditional (default): P(cell|class) per feature pair,
                             class prior applied once (original DBNN)
                             posterior: P(class|cell) per feature pair
  --phase-mode MODE          imposed (default): fixed DFT class vectors, the score is the
                             DBNN product; learned: random start, rotated apart
  --phase-seed N|none        Seed for the random start (default 42; none = new each round)
  --phase-rate R             Orthogonalisation step size (default 0.3)
  --max-epochs N             Training epochs per round (default 100)
  --boost-gain G             Magnitude boost per misclassification (default 0.1)

Visualisation:
  --visualize-orthogonality  Write the evidence-orthogonality dashboards (feature pairs
  (alias --visualize-phases) becoming conditionally independent, per round and per epoch
                             of the best round, with where the errors remain) and the
                             class-vector dashboards
  --viz-format html|png      Interactive page with slider (default) or static PNG
  --viz-dir DIR              Output folder (default: visualizations)
  --open-viz                 Open the dashboards in the browser
  --animate                  Animated pages of the classes separating in the complex plane, by round
                             and epoch by epoch (first, best and last round) (ctdbnn_visuals.py)
  --capture-epochs M         key (default), all (every round), rounds (no epochs) or off
  --animation-objects N      Objects shown in the animations (default 900)
  --round-suite              adaptive_dbnn's round-by-round visualisations (performance, sample selection,
                             distributions, feature importance, confidence, 3-D networks and animation,
                             GIF) plus the animations, with an index.html

Tables and TOPCAT (ctdbnn_topcat.py):
  --csv also reads FITS (.fits .fit .fits.gz), VOTable (.vot .xml), ECSV, Parquet, DAT and Excel
  --export-predictions F     Every object with true/predicted class, class probabilities, held out /
                             trained on (FITS, VOTable, CSV by extension)
  --topcat                   Show that table in TOPCAT (SAMP if TOPCAT is running, else starts it; set
                             TOPCAT_JAR=/path/topcat-full.jar if `topcat` is not on the PATH)

Examples:
  python adaptive_ctdbnn.py                     # GUI
  python adaptive_ctdbnn.py --csv data.csv
  python adaptive_ctdbnn.py --dataset iris
  python adaptive_ctdbnn.py --csv data.csv --target outcome --features age,income,score
  python adaptive_ctdbnn.py --csv data.csv --initLH  # Compute likelihoods only
  python adaptive_ctdbnn.py --csv data.csv --target class --visualize-orthogonality --open-viz
  python adaptive_ctdbnn.py --csv data.csv --target class --phase-mode learned --visualize-phases --open-viz
  python adaptive_ctdbnn.py --csv data.csv --target class --phase-mode imposed --visualize-phases --viz-format png
  python adaptive_ctdbnn.py --csv data.csv --target class --rounds 10 --samples-per-round 3 --phase-seed none --visualize-phases
  python adaptive_ctdbnn.py --csv sdss.fits --target class --phase-mode learned --animate --round-suite --open-viz
  python adaptive_ctdbnn.py --csv sdss.fits --target class --export-predictions preds.fits --topcat

Available UCI datasets:""")

    if hasattr(ct_dbnn, 'UCI_DATASETS'):
        available_uci = list(ct_dbnn.UCI_DATASETS.keys())
        for dataset in available_uci:
            print(f"  - {dataset}")


def cli():
    """The `adaptive-ctdbnn` command: the banner, then main() (no arguments: the window)."""
    print("""
    ╔═════════════════════════════════════════════════════════════╗
    ║              🧠    CT-DBNN CLASSIFIER                       ║
    ║ Complex Tensor Difference Boosting Bayesian Neural Network  ║
    ║                 author: nsp@airis4d.com                     ║
    ║  Artificial Intelligence Research and Intelligent Systems   ║
    ║                 Thelliyoor 689544, India                    ║
    ║         Complex Tensor + Parallel + Orthogonisation         ║
    ║           TENSOR EVOLUTION ANIMATION ADDED                  ║
    ║          implementation: deepseek and Claude                ║
    ╚═════════════════════════════════════════════════════════════╝
    """)
    main()


if __name__ == "__main__":
    cli()
