"""
dbnn_env.py: install and check the packages of the DBNN programs, without disturbing other environments.

    python dbnn_env.py              check this Python and install what it lacks into it (astroquery and
                                    pyvo for the Survey Workbench included); only if pip may not install
                                    there, build the DBNN environment (~/.dbnn-venv) and install into that
    python dbnn_env.py --separate   build the DBNN environment (~/.dbnn-venv) in any case
    python dbnn_env.py --check      only report
    python dbnn_env.py --cpu        PyTorch without CUDA (smaller download)
    python dbnn_env.py --no-images  leave out the cdbnn image packages (torchvision, OpenCV, scikit-image)

adaptive_ctdbnn.py and dbnn_models.py call ensure_environment() at start. It looks for an NVIDIA GPU
(nvidia-smi and the CUDA version of its driver) and installs what the running Python lacks, on the fly and
into that same Python: the missing packages only, and PyTorch (with torchvision) as the CUDA build that
matches the driver when there is a GPU, or the CPU build when there is none. A PyTorch that cannot use a GPU
that is present is replaced by the CUDA build. The program then carries on (it restarts itself once only if
an already-loaded package such as NumPy had to change). If pip may not install into this Python (a system
Python marked "externally managed", or no write access), it builds the DBNN environment (~/.dbnn-venv)
instead and restarts there. Settings (environment variables):
    DBNN_INSTALL=here|venv   where missing packages go (default here: the running Python)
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

__version__ = "2027.01.02.1"

# One consistent set. NumPy below 2.6 and numba 0.68.1 or later go together (numba 0.68.1 supports
# NumPy 2.0-2.5); OpenCV 4.10+ needs NumPy 2. The headless OpenCV build avoids a second Qt next to tkinter.
CORE = ["numpy>=2.0,<2.6", "numba>=0.68.1", "llvmlite>=0.45", "scipy>=1.13", "pandas>=2.2",
        "scikit-learn>=1.5", "matplotlib>=3.9", "seaborn>=0.13", "plotly>=5.20", "networkx>=3.3",
        "tqdm>=4.66", "requests>=2.31", "Pillow>=10.3"]
TORCH = ["torch>=2.4"]
IMAGES = ["torchvision>=0.19", "opencv-python-headless>=4.10", "scikit-image>=0.24", "astropy>=6.0"]
SURVEY = ["astropy>=6.0", "astroquery>=0.4.7", "pyvo>=1.5"]   # survey_query.py and the Survey Workbench
CONFLICTING = ["opencv-python", "opencv-contrib-python"]     # replaced by the headless build

# what must import cleanly (module, group)
CHECKS = [("numpy", "core"), ("numba", "core"), ("scipy", "core"), ("pandas", "core"), ("sklearn", "core"),
          ("matplotlib", "core"), ("seaborn", "core"), ("plotly", "core"), ("networkx", "core"),
          ("tqdm", "core"), ("requests", "core"), ("PIL", "core"), ("torch", "torch"),
          ("torchvision", "images"), ("cv2", "images"), ("skimage", "images"),
          ("astropy", "images"), ("astroquery", "survey"), ("pyvo", "survey")]

DEFAULT_VENV = os.path.expanduser(os.environ.get("DBNN_VENV", "~/.dbnn-venv"))


def _venv_python(venv):
    return os.path.join(venv, "Scripts" if os.name == "nt" else "bin", "python.exe" if os.name == "nt" else "python")


def _want_images():
    return os.environ.get("DBNN_IMAGES", "1") not in ("0", "false", "no")


def check(python=sys.executable, images=None):
    """Import every needed module in a separate interpreter. Returns {module: error or None}, plus
    '_tkinter' and the pip check result."""
    images = _want_images() if images is None else images
    mods = [m for m, g in CHECKS if g != "images" or images or m == "astropy"]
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
    if not _pip(py, SURVEY, log):
        raise RuntimeError("installing the survey packages (astropy, astroquery, pyvo) failed (see above)")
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
    return all(importlib.util.find_spec(m) is not None for m, g in CHECKS
               if g != "images" or images or m == "astropy")


# module -> the pip requirement that provides it
PIP_NAME = {"numpy": CORE[0], "numba": CORE[1], "scipy": CORE[3], "pandas": CORE[4], "sklearn": CORE[5],
            "matplotlib": CORE[6], "seaborn": CORE[7], "plotly": CORE[8], "networkx": CORE[9], "tqdm": CORE[10],
            "requests": CORE[11], "PIL": CORE[12], "torch": TORCH[0], "torchvision": IMAGES[0],
            "cv2": IMAGES[1], "skimage": IMAGES[2], "astropy": IMAGES[3],
            "astroquery": SURVEY[1], "pyvo": SURVEY[2]}          # the Survey Workbench


def gpu_info():
    """(GPU names, CUDA version of the driver as (major, minor) or None) from nvidia-smi; ([], None) if none."""
    if os.environ.get("DBNN_TORCH", "auto") == "cpu":
        return [], None
    exe = shutil.which("nvidia-smi")
    if not exe:
        return ([], (12, 4)) if os.environ.get("DBNN_TORCH") == "cuda" else ([], None)
    try:
        names = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                               text=True, timeout=20).stdout.strip().splitlines()
        head = subprocess.run([exe], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return [], None
    import re
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", head)
    return [n.strip() for n in names if n.strip()], ((int(m.group(1)), int(m.group(2))) if m else None)


def torch_index(cuda):
    """The PyTorch wheel index for a driver's CUDA version (a driver runs wheels built for its version or
    older), or the CPU index."""
    if not cuda:
        return "https://download.pytorch.org/whl/cpu"
    for tag, ver in [("cu128", (12, 8)), ("cu126", (12, 6)), ("cu124", (12, 4)), ("cu121", (12, 1)),
                     ("cu118", (11, 8))]:
        if cuda >= ver:
            return f"https://download.pytorch.org/whl/{tag}"
    return "https://download.pytorch.org/whl/cpu"


def _torch_state():
    """'missing', 'cpu' (installed without CUDA) or 'cuda', checked in a separate interpreter."""
    code = ("import importlib.util,sys\n"
            "if importlib.util.find_spec('torch') is None: print('missing'); sys.exit()\n"
            "import torch\nprint('cuda' if torch.version.cuda else 'cpu')")
    try:
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                              timeout=300).stdout.strip().splitlines()[-1]
    except Exception:
        return "missing"


def _has_pip():
    return subprocess.run([sys.executable, "-c", "import pip"], capture_output=True).returncode == 0


def _pip_here(args, log=print):
    """pip install into this Python. Without pip (a `uv venv`, or a venv made --without-pip): pip is added with
    ensurepip first, or uv installs instead."""
    if not _has_pip():
        r = subprocess.run([sys.executable, "-m", "ensurepip", "--upgrade"], capture_output=True, text=True)
        if r.returncode != 0 or not _has_pip():
            uv = shutil.which("uv")
            if uv:
                uargs = [a for a in args if a not in ("--upgrade-strategy", "only-if-needed")]
                log("   $ uv pip install " + " ".join(uargs))
                r = subprocess.run([uv, "pip", "install", "--python", sys.executable] + uargs,
                                   capture_output=True, text=True)
                if r.returncode != 0:
                    log("   uv: " + " | ".join((r.stderr or r.stdout).strip().splitlines()[-3:])[:600])
                return r.returncode == 0, (r.stderr or "") + (r.stdout or "")
            msg = (f"{sys.executable} has no pip, ensurepip is not available and uv is not installed: install uv "
                   f"(https://docs.astral.sh/uv/) or python3-venv/python3-pip")
            log("   " + msg)
            return False, msg
        log(f"   pip added to {sys.executable} (ensurepip)")
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed"] + args
    log("   $ pip install " + " ".join(args))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        tail = (r.stderr or r.stdout).strip().splitlines()[-3:]
        log("   pip: " + " | ".join(tail)[:600])
    return r.returncode == 0, (r.stderr or "") + (r.stdout or "")


def install_here(missing, images=None, log=print):
    """Install the missing modules (and a GPU-capable PyTorch where a GPU is present) into the running Python.
    Returns (ok, changed_loaded): changed_loaded is True when a module already imported had to change."""
    images = _want_images() if images is None else images
    names, cuda = gpu_info()
    log("🖥️  " + (f"GPU: {', '.join(names) or 'NVIDIA'} (driver CUDA {cuda[0]}.{cuda[1]})" if cuda else
                 "No NVIDIA GPU found: CPU builds"))
    want_torch = "torch" in missing or (images and "torchvision" in missing)
    tstate = _torch_state()
    if cuda and tstate == "cpu":
        log("🔧 PyTorch is installed without CUDA but a GPU is present: installing the CUDA build")
        want_torch = True
    ok, changed = True, False
    if want_torch:
        pkgs = TORCH + (IMAGES[:1] if images else [])
        index = torch_index(cuda)
        extra = ["--force-reinstall", "--no-deps"] if tstate == "cpu" and cuda else []
        good, out = _pip_here(pkgs + extra + ["--index-url", index, "--extra-index-url", "https://pypi.org/simple"], log)
        if good and extra:                       # the CUDA build replaced the CPU one: bring in its dependencies
            good, out = _pip_here(pkgs + ["--index-url", index, "--extra-index-url", "https://pypi.org/simple"], log)
        if not good:
            if "externally-managed" in out or "Permission denied" in out:
                return False, False
            log("   the PyTorch index did not work; trying PyPI")
            good, out = _pip_here(pkgs, log)
        ok &= good
        changed |= "torch" in sys.modules
    rest = [PIP_NAME[m] for m in missing if m in PIP_NAME and m not in ("torch", "torchvision")]
    if rest:
        good, out = _pip_here(rest, log)
        if not good and ("externally-managed" in out or "Permission denied" in out):
            return False, False
        ok &= good
        changed |= any(m in sys.modules for m in missing if m in PIP_NAME)
    import importlib
    importlib.invalidate_caches()
    return ok, changed


def _gpu_unused():
    """A GPU is present but PyTorch is missing or a CPU-only build (quick: no import of torch here)."""
    if os.environ.get("DBNN_TORCH", "auto") == "cpu" or not shutil.which("nvidia-smi"):
        return False
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        return True
    try:
        import importlib.metadata as md
        v = md.version("torch")
        if "+cpu" in v:
            return True
        names = [d.metadata["Name"].lower() for d in md.distributions() if d.metadata["Name"]]
        return not any(n.startswith("nvidia-cuda-runtime") or n.startswith("nvidia-cudnn") for n in names) \
            and "+cu" not in v
    except Exception:
        return False


def ensure_environment(script=None, images=None, log=print):
    """Call at program start. Missing packages are installed into this Python on the fly (with the PyTorch
    build that fits the GPU, if any) and the program carries on. Falls back to the DBNN environment (a
    separate venv, then a restart there) only where pip may not install into this Python."""
    if quick_ok(images) and not _gpu_unused():
        return True
    res = check(sys.executable, images)
    bad = problems(res)
    if not bad and _gpu_unused():
        bad = {"torch": "a GPU is present but PyTorch cannot use it"}
    if set(bad) == {"pip-check"}:            # version notes about other packages: report, do not reinstall
        log("ℹ️  pip check reports: " + bad["pip-check"].splitlines()[0][:300])
        return True
    if not bad:
        return True
    log("⚠️  Package problems in " + sys.prefix + ":")
    for k, v in bad.items():
        log(f"     {k}: {v}")
    if os.environ.get("DBNN_NO_BOOTSTRAP") == "1" or os.environ.get("DBNN_BOOTSTRAPPED") == "1":
        log("   Not installing (DBNN_NO_BOOTSTRAP or already restarted). Run: python dbnn_env.py")
        return False
    if os.environ.get("DBNN_INSTALL", "here") != "venv":
        missing = [k for k in bad if k in PIP_NAME]
        if "numba-compile" in bad:
            missing += ["numpy", "numba"]
        log(f"🔧 Installing into this Python ({sys.executable}): {', '.join(missing) or 'PyTorch for the GPU'}")
        ok, changed = install_here(missing, images, log)
        if ok:
            still = {k: v for k, v in problems(check(sys.executable, images)).items() if k != "pip-check"}
            if not still:
                log("✅ Packages ready")
                if changed:
                    log("🔁 Restarting once, since a loaded package changed")
                    env = dict(os.environ, DBNN_BOOTSTRAPPED="1")
                    args = [sys.executable, os.path.abspath(script or sys.argv[0])] + sys.argv[1:]
                    sys.stdout.flush()
                    if os.name == "nt":
                        sys.exit(subprocess.call(args, env=env))
                    os.execve(sys.executable, args, env)
                return True
            log("⚠️  Still not right: " + "; ".join(f"{k}: {v}" for k, v in still.items()))
        log("   Could not install into this Python; using the DBNN environment instead (DBNN_INSTALL=venv)")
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


def main():
    """The `dbnn-env` command: check, or install what is missing."""
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only report on this Python and the DBNN environment")
    ap.add_argument("--venv", default=DEFAULT_VENV)
    ap.add_argument("--cpu", action="store_true", help="PyTorch without CUDA")
    ap.add_argument("--no-images", action="store_true", help="leave out torchvision, OpenCV and scikit-image")
    ap.add_argument("--separate", action="store_true",
                    help="build the separate DBNN environment (~/.dbnn-venv) instead of installing into this Python")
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
        if a.cpu:
            os.environ["DBNN_TORCH"] = "cpu"
        if os.environ.get("DBNN_INSTALL", "here") != "venv" and not a.separate:
            # install what this Python lacks into this Python (the one you run CT-DBNN with)
            bad = {k: v for k, v in problems(check(sys.executable, images)).items() if k != "pip-check"}
            if not bad:
                print(f"✅ Nothing to install: {sys.executable} has every package")
                sys.exit(0)
            missing = [k for k in bad if k in PIP_NAME] + (["numpy", "numba"] if "numba-compile" in bad else [])
            print(f"🔧 Installing into this Python ({sys.executable}): {', '.join(missing) or 'PyTorch for the GPU'}")
            ok, _ = install_here(missing, images)
            still = {k: v for k, v in problems(check(sys.executable, images)).items() if k != "pip-check"}
            if ok and not still:
                print(f"✅ Packages ready in {sys.executable}")
                sys.exit(0)
            print("⚠️  Could not install everything into this Python"
                  + (": " + "; ".join(f"{k}: {v}" for k, v in still.items()) if still else "")
                  + f"\n   Building the separate DBNN environment {a.venv} instead")
        install(a.venv, cpu=True if a.cpu else None, images=images)
        print(f"Launcher: {_write_launcher(a.venv)}  (e.g. ./run_dbnn.sh adaptive_ctdbnn.py)")


if __name__ == "__main__":
    main()
