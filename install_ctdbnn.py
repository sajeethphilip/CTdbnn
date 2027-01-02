#!/usr/bin/env python3
"""
install_ctdbnn.py - install CT-DBNN from PyPI into an environment of its own and put it in the application
menu (Linux), the Start menu (Windows) or Applications (macOS). Needs only Python 3.9+; run it again to update.

    python3 install_ctdbnn.py                        everything into ~/.ctdbnn/venv: ctdbnn with all its packages,
                                                     PyTorch (the CUDA build with an NVIDIA GPU, else the CPU build),
                                                     the image and tutorial packages; menu entry; work folder ~/CT-DBNN
    python3 install_ctdbnn.py --no-torch              without PyTorch (the window installs it if a feature needs it)
    python3 install_ctdbnn.py --cpu                   the CPU build of PyTorch even with a GPU
    python3 install_ctdbnn.py --desktop               also an icon on the desktop
    python3 install_ctdbnn.py --env DIR --workdir DIR other places
    python3 install_ctdbnn.py --from dist/ctdbnn-2027.1.2-py3-none-any.whl   a wheel (or folder) instead of PyPI
    python3 install_ctdbnn.py --testpypi              from TestPyPI (dependencies still from PyPI)
    python3 install_ctdbnn.py --uninstall             remove the menu entry and the environment (work folder kept)

On Windows use `py install_ctdbnn.py`. The Python that runs this is the one the environment is made from, and
the window needs its Tk: python.org builds for Windows and macOS have it; on Linux install python3-tk (Debian,
Ubuntu) or python3-tkinter (Fedora) first. Everything else comes with it: about 1 GB with PyTorch's CPU build,
a few GB with its CUDA build.
"""
import argparse
import os
import shutil
import subprocess
import sys

__version__ = "2027.01.02.2"
WIN = sys.platform.startswith("win")


def default_env():
    if WIN:
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        return os.path.join(base, "ctdbnn", "venv")
    return os.path.join(os.path.expanduser("~"), ".ctdbnn", "venv")


def env_python(env):
    return os.path.join(env, "Scripts", "python.exe") if WIN else os.path.join(env, "bin", "python")


def run(cmd, **kw):
    print("   $ " + " ".join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], **kw)


def has(py, mod):
    return subprocess.run([py, "-c", f"import {mod}"], capture_output=True).returncode == 0


def make_env(env):
    py = env_python(env)
    if os.path.exists(py):
        print(f"📦 Using the environment {env}")
        return py
    print(f"📦 Making the environment {env}")
    os.makedirs(os.path.dirname(env), exist_ok=True)
    r = run([sys.executable, "-m", "venv", env], capture_output=True, text=True)
    if r.returncode != 0:
        uv = shutil.which("uv")
        if not uv:
            ver = f"{sys.version_info[0]}.{sys.version_info[1]}"
            sys.exit(f"❌ Python could not make an environment: {(r.stderr or r.stdout).strip()[-300:]}\n"
                     f"   Debian/Ubuntu: sudo apt install python{ver}-venv; or install uv "
                     f"(https://docs.astral.sh/uv/) and run this again.")
        shutil.rmtree(env, ignore_errors=True)
        run([uv, "venv", "--quiet", "--python", sys.executable, env], check=True)
    open(os.path.join(env, ".ctdbnn-env"), "w").write("made by install_ctdbnn.py\n")   # ctdbnn-desktop may delete it
    return py


def pip(py, args):
    if not has(py, "pip"):
        if subprocess.run([py, "-m", "ensurepip", "--upgrade"], capture_output=True).returncode != 0 or not has(py, "pip"):
            uv = shutil.which("uv")
            if not uv:
                sys.exit("❌ The environment has no pip and uv is not installed: install uv or python3-venv")
            return run([uv, "pip", "install", "--python", py, *args], check=True)
        run([py, "-m", "pip", "install", "-q", "--upgrade", "pip"], check=False)
    return run([py, "-m", "pip", "install", *args], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default=default_env(), help=f"the environment (default {default_env()})")
    ap.add_argument("--extras", default="", help="extra package groups as pip's ctdbnn[...] (all are installed "
                                                  "anyway unless --no-torch)")
    ap.add_argument("--no-torch", action="store_true", help="leave out PyTorch, torchvision and the image packages")
    ap.add_argument("--cpu", action="store_true", help="the CPU build of PyTorch even where there is a GPU")
    ap.add_argument("--workdir", default=os.path.join(os.path.expanduser("~"), "CT-DBNN"),
                    help="where the window keeps models, logs and outputs (default ~/CT-DBNN)")
    ap.add_argument("--desktop", action="store_true", help="also an icon on the desktop")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--from", dest="source", help="install this wheel or project folder instead of PyPI's ctdbnn")
    src.add_argument("--testpypi", action="store_true", help="ctdbnn from TestPyPI")
    ap.add_argument("--no-menu", action="store_true", help="install only, no menu entry")
    ap.add_argument("--uninstall", action="store_true", help="remove the menu entry and the environment")
    a = ap.parse_args()
    env = os.path.abspath(os.path.expanduser(a.env))

    if a.uninstall:
        py = env_python(env)
        if os.path.exists(py) and has(py, "ctdbnn_desktop"):
            run([py, "-m", "ctdbnn_desktop", "uninstall", "--remove-env", "--yes"])
        elif os.path.exists(os.path.join(env, ".ctdbnn-env")):
            shutil.rmtree(env, ignore_errors=True)
            print(f"🗑  Deleted {env}")
        else:
            print(f"Nothing of CT-DBNN's at {env}")
        return

    if sys.version_info < (3, 9):
        sys.exit(f"❌ Python {sys.version.split()[0]}: CT-DBNN needs 3.9 or later")
    if not has(sys.executable, "tkinter"):
        print("⚠️  This Python has no Tk: the environment will run CT-DBNN on the command line, but not its window.\n"
              "   Debian/Ubuntu: sudo apt install python3-tk; Fedora: sudo dnf install python3-tkinter; then run this "
              "again.")
    py = make_env(env)
    extras = f"[{a.extras.replace(' ', '')}]" if a.extras else ""
    if a.source:
        target = os.path.abspath(a.source) + extras
        pip(py, ["--upgrade", target])
    elif a.testpypi:
        pip(py, ["--upgrade", "--index-url", "https://test.pypi.org/simple/",
                 "--extra-index-url", "https://pypi.org/simple/", "ctdbnn" + extras])
    else:
        pip(py, ["--upgrade", "ctdbnn" + extras])
    v = subprocess.run([py, "-c", "import importlib.metadata as m; print(m.version('ctdbnn'))"],
                       capture_output=True, text=True).stdout.strip()
    print(f"✅ ctdbnn {v} in {env}")
    if not a.no_torch:
        # PyTorch, torchvision and the image packages with the build for this machine (dbnn_env finds the GPU and
        # its CUDA version), then the tutorials' packages that need PyTorch
        print("🔧 PyTorch and the image packages for this machine" + (" (CPU build)" if a.cpu else ""))
        r = run([py, "-m", "dbnn_env"] + (["--cpu"] if a.cpu else []))
        if r.returncode != 0:
            print("⚠️  PyTorch was not installed (see above); the window installs it when a feature needs it")
        else:
            pip(py, ["--upgrade-strategy", "only-if-needed", "medmnist", "ipython"])
    if not a.no_menu:
        args = [py, "-m", "ctdbnn_desktop", "install", "--workdir", a.workdir] + (["--desktop"] if a.desktop else [])
        run(args, check=True)
    bindir = os.path.dirname(py)
    print(f"\nCommands (also without the menu): {os.path.join(bindir, 'ctdbnn-gui')}  (the window), "
          f"{os.path.join(bindir, 'adaptive-ctdbnn')}  (command line)\n"
          f"Update: python3 {os.path.basename(__file__)}{' --extras ' + a.extras if a.extras else ''}   "
          f"Remove: python3 {os.path.basename(__file__)} --uninstall")


if __name__ == "__main__":
    main()
