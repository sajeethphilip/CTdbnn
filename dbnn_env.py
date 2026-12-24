"""
dbnn_env.py: install and check the packages of the DBNN programs, without disturbing other environments.

    python dbnn_env.py              check this Python; if anything is missing or conflicting, build the
                                    DBNN environment (default ~/.dbnn-venv) and install everything into it
    python dbnn_env.py --check      only report
    python dbnn_env.py --cpu        PyTorch without CUDA (smaller download)
    python dbnn_env.py --no-images  leave out the cdbnn image packages (torchvision, OpenCV, scikit-image)

adaptive_ctdbnn.py and dbnn_models.py call ensure_environment() at start: when the running Python lacks a
package or has a conflicting one (for example a numba release that does not support the installed NumPy),
they build or update the DBNN environment and restart themselves in it. Nothing is installed into the
Python you started from. Settings (environment variables):
    DBNN_VENV=/path          where the DBNN environment lives (default ~/.dbnn-venv)
    DBNN_NO_BOOTSTRAP=1      never install or restart: just report
    DBNN_TORCH=cpu|cuda|auto which PyTorch build (default auto: CUDA when nvidia-smi finds a GPU)
    DBNN_IMAGES=0            leave out the cdbnn image packages
tkinter (for the GUI) is part of Python itself and cannot be installed with pip: on Debian/Ubuntu it is
`sudo apt install python3-tk`.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap

__version__ = "2026.12.24.2"

# One consistent set. NumPy below 2.6 and numba 0.68.1 or later go together (numba 0.68.1 supports
# NumPy 2.0-2.5); OpenCV 4.10+ needs NumPy 2. The headless OpenCV build avoids a second Qt next to tkinter.
CORE = ["numpy>=2.0,<2.6", "numba>=0.68.1", "llvmlite>=0.45", "scipy>=1.13", "pandas>=2.2",
        "scikit-learn>=1.5", "matplotlib>=3.9", "seaborn>=0.13", "plotly>=5.20", "networkx>=3.3",
        "tqdm>=4.66", "requests>=2.31", "Pillow>=10.3"]
TORCH = ["torch>=2.4"]
IMAGES = ["torchvision>=0.19", "opencv-python-headless>=4.10", "scikit-image>=0.24", "astropy>=6.0"]
CONFLICTING = ["opencv-python", "opencv-contrib-python"]     # replaced by the headless build

# what must import cleanly (module, group)
CHECKS = [("numpy", "core"), ("numba", "core"), ("scipy", "core"), ("pandas", "core"), ("sklearn", "core"),
          ("matplotlib", "core"), ("seaborn", "core"), ("plotly", "core"), ("networkx", "core"),
          ("tqdm", "core"), ("requests", "core"), ("PIL", "core"), ("torch", "torch"),
          ("torchvision", "images"), ("cv2", "images"), ("skimage", "images"),
          ("astropy", "images")]

DEFAULT_VENV = os.path.expanduser(os.environ.get("DBNN_VENV", "~/.dbnn-venv"))


def _venv_python(venv):
    return os.path.join(venv, "Scripts" if os.name == "nt" else "bin", "python.exe" if os.name == "nt" else "python")


def _want_images():
    return os.environ.get("DBNN_IMAGES", "1") not in ("0", "false", "no")


def check(python=sys.executable, images=None):
    """Import every needed module in a separate interpreter. Returns {module: error or None}, plus
    '_tkinter' and the pip check result."""
    images = _want_images() if images is None else images
    mods = [m for m, g in CHECKS if g != "images" or images]
    code = textwrap.dedent(f"""
        import importlib, json, warnings
        warnings.filterwarnings("ignore")
        out = {{}}
        for m in {mods!r}:
            try:
                importlib.import_module(m); out[m] = None
            except BaseException as e:
                out[m] = f"{{type(e).__name__}}: {{e}}"[:300]
        try:
            import numba, numpy as np
            @numba.njit(parallel=True)
            def _k(a):
                s = 0.0
                for i in numba.prange(a.shape[0]):
                    s += a[i]
                return s
            assert _k(np.arange(4.0)) == 6.0
        except BaseException as e:
            out["numba-compile"] = f"{{type(e).__name__}}: {{e}}"[:300]
        try:
            import tkinter; out["_tkinter"] = None
        except BaseException as e:
            out["_tkinter"] = f"{{type(e).__name__}}: {{e}}"[:200]
        print(json.dumps(out))
    """)
    try:
        r = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=600)
        import json
        res = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:
        return {"python": f"could not run {python}: {e}"}
    pc = subprocess.run([python, "-m", "pip", "check"], capture_output=True, text=True)
    res["pip-check"] = None if pc.returncode == 0 else pc.stdout.strip()[:600]
    return res


def problems(res):
    return {k: v for k, v in res.items() if v and k != "_tkinter"}


def _has_gpu():
    if os.environ.get("DBNN_TORCH", "auto") == "cpu":
        return False
    if os.environ.get("DBNN_TORCH") == "cuda":
        return True
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        return subprocess.run([exe, "-L"], capture_output=True, timeout=20).returncode == 0
    except Exception:
        return False


def _pip(python, args, log=print):
    cmd = [python, "-m", "pip", "install", "--upgrade", "--upgrade-strategy", "only-if-needed"] + args
    log("   $ " + " ".join(cmd[2:]))
    return subprocess.run(cmd).returncode == 0


def install(venv=DEFAULT_VENV, base_python=None, cpu=None, images=None, log=print):
    """Create (or reuse) the DBNN environment and install a consistent set of packages into it."""
    images = _want_images() if images is None else images
    base_python = base_python or getattr(sys, "_base_executable", None) or sys.executable
    py = _venv_python(venv)
    if not os.path.exists(py):
        log(f"🔧 Creating the DBNN environment at {venv} (Python {sys.version.split()[0]})")
        if subprocess.run([base_python, "-m", "venv", venv]).returncode != 0:
            raise RuntimeError(f"could not create a virtual environment at {venv}; on Debian/Ubuntu install "
                               f"python3-venv, or set DBNN_VENV to another place")
    _pip(py, ["pip", "setuptools", "wheel"], log)
    present = subprocess.run([py, "-m", "pip", "list", "--format=freeze"], capture_output=True, text=True).stdout
    stale = [p for p in CONFLICTING if f"\n{p}==" in "\n" + present.lower()]
    if stale:
        log(f"🔧 Removing {', '.join(stale)} (replaced by opencv-python-headless)")
        subprocess.run([py, "-m", "pip", "uninstall", "-y"] + stale)
    if not _pip(py, CORE, log):
        raise RuntimeError("installing the core packages failed (see the pip output above)")
    gpu = _has_gpu() if cpu is None else not cpu
    torch_pkgs = TORCH + (IMAGES[:1] if images else [])
    ok = False
    if not gpu:
        log("🔧 PyTorch, CPU build")
        ok = _pip(py, torch_pkgs + ["--index-url", "https://download.pytorch.org/whl/cpu",
                                    "--extra-index-url", "https://pypi.org/simple"], log)
    if not ok:
        log("🔧 PyTorch" + (" (CUDA build)" if gpu else " from PyPI"))
        ok = _pip(py, torch_pkgs, log)
    if not ok:
        raise RuntimeError("installing PyTorch failed (see the pip output above)")
    if images and not _pip(py, IMAGES[1:], log):
        raise RuntimeError("installing the image packages failed (see the pip output above)")
    _pip(py, CORE[:2], log)          # keep NumPy and numba consistent after the other installs
    res = check(py, images)
    bad = problems(res)
    if bad:
        raise RuntimeError("the DBNN environment still has problems: " + "; ".join(f"{k}: {v}" for k, v in bad.items()))
    log(f"✅ DBNN environment ready: {venv}")
    if res.get("_tkinter"):
        log("⚠️  tkinter is missing from this Python (needed only for the GUI): sudo apt install python3-tk")
    return py


def _in_venv(venv):
    try:
        return os.path.samefile(sys.prefix, venv)
    except OSError:
        return False


def quick_ok(images=None):
    """Fast check in this process: the core modules import (numba's own NumPy check included) and the
    optional ones are installed."""
    import importlib, importlib.util
    images = _want_images() if images is None else images
    try:
        for m in ("numpy", "numba", "scipy", "pandas", "sklearn", "matplotlib"):
            importlib.import_module(m)
    except BaseException:
        return False
    return all(importlib.util.find_spec(m) is not None for m, g in CHECKS if g != "images" or images)


def ensure_environment(script=None, images=None, log=print):
    """Call at program start. If this Python is fine, return. Otherwise install into the DBNN environment
    and restart the program there with the same arguments."""
    if quick_ok(images):
        return True
    res = check(sys.executable, images)
    bad = problems(res)
    if not bad:
        return True
    log("⚠️  Package problems in " + sys.prefix + ":")
    for k, v in bad.items():
        log(f"     {k}: {v}")
    if os.environ.get("DBNN_NO_BOOTSTRAP") == "1" or os.environ.get("DBNN_BOOTSTRAPPED") == "1":
        log("   Not installing (DBNN_NO_BOOTSTRAP or already restarted). Run: python dbnn_env.py")
        return False
    venv = DEFAULT_VENV
    vpy = _venv_python(venv)
    if not _in_venv(venv) and os.path.exists(vpy) and not problems(check(vpy, images)):
        py = vpy                                   # the DBNN environment is already fine: just switch to it
    else:
        if _in_venv(venv):
            log(f"🔧 Repairing the DBNN environment {venv}")
        py = install(venv, images=images, log=log)
    if _in_venv(venv):
        return True
    log(f"🔁 Restarting in the DBNN environment: {py}")
    env = dict(os.environ, DBNN_BOOTSTRAPPED="1")
    args = [py, os.path.abspath(script or sys.argv[0])] + sys.argv[1:]
    sys.stdout.flush()
    if os.name == "nt":
        sys.exit(subprocess.call(args, env=env))
    os.execve(py, args, env)


def _write_launcher(venv):
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "run_dbnn.sh")
    with open(path, "w") as f:
        f.write(f"""#!/usr/bin/env bash
# Runs a DBNN program in the DBNN environment ({venv}), e.g.
#   ./run_dbnn.sh adaptive_ctdbnn.py            (GUI)
#   ./run_dbnn.sh adaptive_ctdbnn.py --csv data.csv --target class
prog="${{1:-adaptive_ctdbnn.py}}"; shift || true
exec "{_venv_python(venv)}" "{here}/$prog" "$@"
""")
    os.chmod(path, 0o755)
    return path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only report on this Python and the DBNN environment")
    ap.add_argument("--venv", default=DEFAULT_VENV)
    ap.add_argument("--cpu", action="store_true", help="PyTorch without CUDA")
    ap.add_argument("--no-images", action="store_true", help="leave out torchvision, OpenCV and scikit-image")
    a = ap.parse_args()
    images = not a.no_images and _want_images()
    for label, py in [("this Python", sys.executable), ("DBNN environment", _venv_python(a.venv))]:
        if os.path.exists(py):
            res = check(py, images)
            bad = problems(res)
            print(f"{label} ({py}): " + ("all packages fine" if not bad else f"{len(bad)} problem(s)"))
            for k, v in bad.items():
                print(f"   {k}: {v}")
            if res.get("_tkinter"):
                print("   tkinter missing (GUI only): sudo apt install python3-tk")
    if not a.check:
        install(a.venv, cpu=True if a.cpu else None, images=images)
        print(f"Launcher: {_write_launcher(a.venv)}  (e.g. ./run_dbnn.sh adaptive_ctdbnn.py)")
