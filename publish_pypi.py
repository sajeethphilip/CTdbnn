#!/usr/bin/env python3
"""
publish_pypi.py - build, test, version, release and install the `ctdbnn` package (CT-DBNN) from the CTdbnn
git repository. Run it from the repository folder (or give --src).

    python publish_pypi.py init                  write the build files into the repository (once; again after
                                                 adding modules): pyproject.toml, LICENSE (if none), README_PYPI.md
                                                 (if none), .gitignore lines, .github/workflows/publish.yml
    python publish_pypi.py token                 save a PyPI API token (pasted, not shown) to ~/.pypirc
    python publish_pypi.py token --testpypi      the same for TestPyPI
    python publish_pypi.py status                versions (modules, pyproject, PyPI, TestPyPI, git tags),
                                                 tokens present, git state, what the next version would be
    python publish_pypi.py build                 next version -> pyproject.toml, build wheel + sdist, twine check,
                                                 install in a fresh venv and test (nothing uploaded, nothing committed)
    python publish_pypi.py release               build + test, upload to TestPyPI, install from it and test,
                                                 upload to PyPI, commit "Release ctdbnn X", tag vX, push
                                                 (asks before each upload and before pushing)
    python publish_pypi.py release --via github  build + test, then commit, tag vX and push: the GitHub workflow
                                                 builds and publishes with Trusted Publishing (no token anywhere)
    python publish_pypi.py tag                   finish a release that reached PyPI but was not committed/tagged
                                                 (the git step failed): commit, tag vX (pyproject's version), push
    python publish_pypi.py install [--extras survey,torch] [--editable | --local | --testpypi] [--venv DIR]

VERSIONS. The package version is the release date, YYYY.M.D, with .1, .2 ... for more releases on one day
(2027.1.2, 2027.1.2.1). `build` and `release` take the next free one after what PyPI, TestPyPI and the git tags
already hold; --version X sets it yourself. The version is written to pyproject.toml, committed and tagged vX,
so every release can be rebuilt from its tag. Each module keeps its own __version__; the package's metadata says
which module versions went in (status lists them). PyPI never takes the same version twice, even after it has
been deleted: a failed upload after a successful one needs a new version (the script picks it).

TOKENS. PyPI has no way to make an API token from a program: a token is made while signed in on pypi.org
(with two-factor authentication). `token` opens that page, you make the token and paste it (it is not shown),
and the script saves it in ~/.pypirc, readable by you alone (chmod 600). It is never printed, logged or
written into the repository. The first token must have scope "Entire account" (the project does not exist
yet); after the first upload, make one scoped to the project "ctdbnn", run `token` again (it replaces the old
one) and delete the account-wide token on pypi.org. TestPyPI (test.pypi.org) is a separate site with its own
account and token. TWINE_USERNAME=__token__ / TWINE_PASSWORD=... in the environment also work.

NO TOKEN AT ALL (recommended once set up): `init` writes .github/workflows/publish.yml. On pypi.org, under
"Your projects" -> "Publishing" -> "Add a new pending publisher" (or the project's "Publishing" page after the
first upload), enter: PyPI project ctdbnn, owner sajeethphilip, repository CTdbnn, workflow publish.yml,
environment pypi. Then `release --via github` pushes the tag and GitHub publishes.

The script installs build, twine and (for the tests) a venv's packages as needed. Old usage still works:
--try-install (= build), --testpypi / --pypi (= release to that index without git).
"""
import argparse
import ast
import configparser
import datetime as _dt
import getpass
import glob
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.request

__version__ = "2027.01.02.10"

PROJECT = "ctdbnn"
AUTHOR = "Ninan Sajeeth Philip"
EMAIL = "nsp@airis4d.com"
LICENSE = "MIT"                      # as the dbnn package on PyPI; change here (and LICENSE) for another licence
GITHUB = ("sajeethphilip", "CTdbnn")
HOMEPAGE = f"https://github.com/{GITHUB[0]}/{GITHUB[1]}"
SUMMARY = ("CT-DBNN: Complex Tensor Difference Boosting Bayesian Neural Network, with adaptive training, "
           "a Tk window, a training monitor and survey (SDSS/Gaia) tools")

REQUIRED = ["adaptive_ctdbnn", "ct_dbnn", "ct_dbnn_torch", "convex_dbnn", "ctdbnn_monitor", "ctdbnn_topcat",
            "ctdbnn_visuals", "dbnn_browser", "dbnn_env", "dbnn_models", "image_features", "prediction_mosaic",
            "candidate_selection", "survey_query", "survey_workbench", "ctdbnn_desktop", "ctdbnn_resources"]
OPTIONAL = ["run_adbnn", "abraham_repro", "theory_tools", "tutorial_tools"]
# An optional module goes in only from this version on (the last one tested end to end). The repository's
# abraham_repro.py is still the DR18 one, with the same version string as the first DR20 one: left out.
MIN_VERSION = {"abraham_repro": "2027.01.02.1"}
# Not packaged: compare_dbnn_ctdbnn.py, run_experiments.py (the papers' scripts), notebooks, documents.
# The first version of each module that has the function its command calls (older copies lack it).
COMMAND_SINCE = {"ctdbnn_desktop": "2027.01.02.1", "ctdbnn_resources": "2027.01.02.1", "adaptive_ctdbnn": "2027.01.01.7", "ctdbnn_monitor": "2027.01.01.4",
                 "survey_workbench": "2027.01.01.5", "dbnn_env": "2027.01.01.2", "dbnn_browser": "2027.01.01.2"}

COMMANDS = {
    "adaptive-ctdbnn": "adaptive_ctdbnn:cli", "ct-dbnn": "ct_dbnn:main", "convex-dbnn": "convex_dbnn:main",
    "ctdbnn-monitor": "ctdbnn_monitor:main", "survey-workbench": "survey_workbench:main",
    "survey-query": "survey_query:main", "ctdbnn-images": "image_features:main",
    "ctdbnn-candidates": "candidate_selection:main", "ctdbnn-mosaic": "prediction_mosaic:main",
    "dbnn-models": "dbnn_models:main", "dbnn-env": "dbnn_env:main", "dbnn-open": "dbnn_browser:main",
    "ctdbnn-desktop": "ctdbnn_desktop:main", "ctdbnn-resources": "ctdbnn_resources:main",
}
# Windowless launchers (pip makes them without a console window on Windows): the application-menu entry
GUI_COMMANDS = {"ctdbnn-gui": "ctdbnn_desktop:gui"}
# Everything the window and the command line use: tables (FITS, VOTable, Parquet, Excel), TOPCAT, the Surveys
# tab, the tutorials' datasets. PyTorch is the one optional part: its right build depends on the GPU (pip's
# default on Linux brings several GB of CUDA libraries), so install_ctdbnn.py installs it (CPU or CUDA build),
# and the window installs it on first use of image features or the torch backend.
CORE = ["numpy>=1.24", "pandas>=1.5", "scikit-learn>=1.2", "numba>=0.58", "scipy>=1.9", "matplotlib>=3.6",
        "seaborn>=0.12", "plotly>=5.0", "psutil>=5.9", "pillow>=9.0", "requests>=2.25",
        "astropy>=6.0", "astroquery>=0.4.7", "pyvo>=1.5", "pyarrow>=14", "openpyxl>=3.1",
        "h5py>=3.8", "palmerpenguins", "ucimlrepo"]
EXTRAS = {
    "survey": [],                       # in the core now; kept so "ctdbnn[survey]" still installs
    "torch": ["torch>=2.0"],
    "images": ["torch>=2.0", "torchvision>=0.15", "opencv-python-headless>=4.8", "scikit-image>=0.21"],
    "tutorials": ["torch>=2.0", "medmnist", "ipython"],
}
EXTRAS["all"] = sorted({r for v in EXTRAS.values() for r in v})

INDEX = {
    "pypi": {"upload": "https://upload.pypi.org/legacy/", "json": "https://pypi.org/pypi/{}/json",
             "simple": "https://pypi.org/simple/", "token_page": "https://pypi.org/manage/account/token/",
             "project": "https://pypi.org/project/{}/"},
    "testpypi": {"upload": "https://test.pypi.org/legacy/", "json": "https://test.pypi.org/pypi/{}/json",
                 "simple": "https://test.pypi.org/simple/",
                 "token_page": "https://test.pypi.org/manage/account/token/",
                 "project": "https://test.pypi.org/project/{}/"},
}
PYPIRC = os.path.expanduser("~/.pypirc")
# ctdbnn's own sections in ~/.pypirc: [pypi] and [testpypi] may hold another project's tokens (and twine's
# defaults for it), so they are read and left as they are, never overwritten.
SECTION = {"pypi": f"{PROJECT}-pypi", "testpypi": f"{PROJECT}-testpypi"}
GENERATED = "# Written by publish_pypi.py: run `python publish_pypi.py init` to change it, not by hand.\n"

ASSUME_YES = False


# ============================================================================================ small helpers
def sh(cmd, check=True, quiet=False, **kw):
    if not quiet:
        print("   $ " + " ".join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], check=check, **kw)


def out(cmd, cwd=None):
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def ask(question, default=False):
    if ASSUME_YES:
        print(f"❓ {question} yes (--yes)")
        return True
    if not sys.stdin.isatty():
        print(f"❓ {question} no (no terminal to answer; use --yes)")
        return False
    a = input(f"❓ {question} [{'Y/n' if default else 'y/N'}] ").strip().lower()
    return default if not a else a in ("y", "yes")


def module_version(path):
    for node in ast.parse(open(path, encoding="utf-8").read()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "__version__" for t in node.targets):
            try:
                return ast.literal_eval(node.value)
            except Exception:
                return None
    return None


def vkey(v):
    return tuple(int(x) for x in re.findall(r"\d+", str(v or "0")))


def pep440(v):
    parts = re.findall(r"\d+", str(v))
    if not parts:
        raise SystemExit(f"❌ Not a version: {v!r}")
    return ".".join(str(int(p)) for p in parts)


def published_versions(index):
    """Versions of the project on an index (empty if it has none or cannot be reached: then None)."""
    try:
        with urllib.request.urlopen(INDEX[index]["json"].format(PROJECT), timeout=20) as r:
            return sorted(json.load(r).get("releases", {}), key=vkey)
    except urllib.error.HTTPError as e:
        return [] if e.code == 404 else None
    except Exception:
        return None


def open_url(url):
    try:
        from dbnn_browser import open_in_browser
        open_in_browser(url, background=False, quiet=True)
        return
    except Exception:
        pass
    try:
        import webbrowser
        webbrowser.open_new_tab(url)
    except Exception:
        pass


def has_pip(py):
    return subprocess.run([str(py), "-c", "import pip"], capture_output=True).returncode == 0


def has_ensurepip(py):
    return subprocess.run([str(py), "-c", "import ensurepip"], capture_output=True).returncode == 0


NO_PIP_HELP = """\
   {py} has no pip, Python's ensurepip cannot add it, and uv is not installed. Any one of these fixes it:
     curl -LsSf https://astral.sh/uv/install.sh | sh   (uv: the script then uses it instead of pip)
     sudo apt install python{ver}-venv python3-pip     (Debian/Ubuntu: ensurepip and pip for Python {ver};
                                                       then {py} -m ensurepip --upgrade)
   or run the script with a Python that has pip."""


def pip_install(py, args, quiet=False):
    """pip install ARGS into the interpreter py: with its pip; if it has none (a `uv venv` or a venv made
    --without-pip), after adding pip with ensurepip; else with `uv pip install --python py`."""
    py = str(py)
    if has_pip(py):
        return sh([py, "-m", "pip", "install", *args], quiet=quiet)
    if has_ensurepip(py):
        r = subprocess.run([py, "-m", "ensurepip", "--upgrade"], capture_output=True, text=True)
        if r.returncode == 0 and has_pip(py):
            print(f"🔧 {py} had no pip: added it with ensurepip")
            return sh([py, "-m", "pip", "install", *args], quiet=quiet)
    uv = shutil.which("uv")
    if uv:
        uargs = ["--no-cache" if x == "--no-cache-dir" else x for x in args]
        return sh([uv, "pip", "install", "--python", py, *uargs], quiet=quiet)
    ver = out([py, "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"]) or "3"
    raise SystemExit("❌ Cannot install packages.\n" + NO_PIP_HELP.format(py=py, ver=ver))


def make_venv(d):
    """A fresh virtual environment for the tests: python -m venv, or uv venv where venv cannot make one
    (Debian's Python without python3-venv)."""
    r = subprocess.run([sys.executable, "-m", "venv", d], capture_output=True, text=True)
    if r.returncode != 0:
        uv = shutil.which("uv")
        if not uv:
            raise SystemExit(f"❌ Cannot make a test environment: {(r.stderr or r.stdout).strip()[-300:]}\n"
                             f"   Install python3-venv (Debian/Ubuntu) or uv, or skip the test with --no-test.")
        shutil.rmtree(d, ignore_errors=True)
        sh(["uv", "venv", "--quiet", "--python", sys.executable, d], quiet=True)
    py = venv_python(d)
    if has_pip(py):
        sh([py, "-m", "pip", "install", "-q", "--upgrade", "pip"], quiet=True)
    return py


def ensure_tools():
    missing = [p for m, p in (("build", "build"), ("twine", "twine")) if _missing(m)]
    if missing:
        print(f"🔧 Installing {', '.join(missing)} into {sys.executable}")
        pip_install(sys.executable, ["--upgrade", *missing])
        import importlib
        importlib.invalidate_caches()


def _missing(mod):
    try:
        __import__(mod)
        return False
    except ImportError:
        return True


# ============================================================================================ git
class Git:
    def __init__(self, src):
        self.src = src
        self.ok = shutil.which("git") is not None and out(["git", "rev-parse", "--is-inside-work-tree"], src) == "true"

    def __call__(self, *args, check=True):
        return sh(["git", *args], check=check, cwd=self.src)

    def tags(self):
        t = out(["git", "tag", "--list", "v*"], self.src) if self.ok else None
        return [x[1:] for x in (t or "").split()]

    def dirty(self, ignore=()):
        r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=self.src,
                           capture_output=True, text=True)
        s = r.stdout if r.returncode == 0 else ""               # not stripped: the status columns matter
        files = [l[3:].strip().strip('"') for l in s.splitlines() if len(l) > 3]
        files = [f.split(" -> ")[-1] for f in files]
        return [f for f in files if not any(f == i or f.startswith(i.rstrip("/") + "/") for i in ignore)]

    def branch(self):
        return out(["git", "rev-parse", "--abbrev-ref", "HEAD"], self.src)

    def remote(self):
        return out(["git", "remote", "get-url", "origin"], self.src)

    def can_push(self):
        """Whether git can push to origin now, without asking for anything: a dry-run push (sends nothing) with
        prompts off. (ok, git's message)."""
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_SSH_COMMAND="ssh -o BatchMode=yes")
        r = subprocess.run(["git", "push", "--dry-run", "--porcelain", "origin", "HEAD"], cwd=self.src,
                           capture_output=True, text=True, env=env, timeout=60)
        return r.returncode == 0, (r.stderr or r.stdout).strip()

    def unpushed_tags(self):
        """Release tags (vX) here that origin does not have."""
        remote = out(["git", "ls-remote", "--tags", "origin"], self.src)
        have = {line.split("refs/tags/")[-1].replace("^{}", "") for line in (remote or "").splitlines()}
        return [f"v{t}" for t in self.tags() if f"v{t}" not in have] if remote is not None else None

    def identity(self):
        return out(["git", "config", "user.name"], self.src), out(["git", "config", "user.email"], self.src)

    def ensure_identity(self):
        """git needs a name and e-mail to commit. Check before anything is uploaded; offer to set them for
        this repository (git config, without --global) with the package's author as the default."""
        name, email = self.identity()
        if name and email:
            return True
        print(f"⚠️  git has no {'name' if not name else 'e-mail'} to commit with (user.name / user.email).")
        if not sys.stdin.isatty() and not ASSUME_YES:
            raise SystemExit("❌ Set them first, then run this again:\n"
                             f'   git config --global user.name "{AUTHOR}"\n   git config --global user.email "{EMAIL}"\n'
                             "   (or without --global for this repository only; --no-git releases without committing)")
        if ASSUME_YES:
            new_name, new_email = name or AUTHOR, email or EMAIL
        else:
            new_name = name or input(f"   Name for git commits [{AUTHOR}]: ").strip() or AUTHOR
            new_email = email or input(f"   E-mail for git commits [{EMAIL}]: ").strip() or EMAIL
        self("config", "user.name", new_name)
        self("config", "user.email", new_email)
        print(f"   Set for this repository (for all your repositories: git config --global user.name / user.email).")
        return True


# ============================================================================================ modules
def collect_modules(src, verbose=True):
    modules, info, missing = [], {}, []
    for m in REQUIRED + OPTIONAL:
        path = os.path.join(src, m + ".py")
        if not os.path.isfile(path):
            if m in REQUIRED:
                missing.append(m + ".py")
            elif verbose:
                print(f"⚠️  {m}.py not in the folder: left out of the package")
            continue
        v = module_version(path)
        if m in MIN_VERSION and vkey(v) < vkey(MIN_VERSION[m]):
            if verbose:
                print(f"⚠️  {m}.py is version {v}, older than the tested {MIN_VERSION[m]}: left out "
                      f"(copy the tested one from CT-DBNN-Abraham.zip to include it)")
            continue
        modules.append(m)
        info[m] = v
    if missing:
        raise SystemExit(f"❌ Missing in {src}: {', '.join(missing)}")
    check_commands(src, modules, info)
    if "implementation: deepseek and Claude" not in open(os.path.join(src, "adaptive_ctdbnn.py"), encoding="utf-8").read():
        print("⚠️  adaptive_ctdbnn.py has no banner line 'implementation: deepseek and Claude'")
    return modules, info


def check_commands(src, modules, versions):
    """Every command must call a function that its module defines: stop before building if one does not
    (an older copy of the module), naming the files to update."""
    bad = []
    for cmd, target in {**COMMANDS, **GUI_COMMANDS}.items():
        mod, fn = target.split(":")
        if mod not in modules:
            continue
        tree = ast.parse(open(os.path.join(src, mod + ".py"), encoding="utf-8").read())
        if fn not in {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}:
            since = COMMAND_SINCE.get(mod)
            bad.append(f"   {mod + '.py':22s} version {versions.get(mod)}: no {fn}() for the command {cmd}"
                       + (f" (it has one from version {since})" if since else ""))
    if bad:
        raise SystemExit("❌ These modules are older than the package needs:\n" + "\n".join(bad)
                         + "\n   Copy the current ones from CT-DBNN-Abraham.zip into this folder, then build again.")


# ============================================================================================ build files
def pyproject_text(version, modules, module_versions):
    q = lambda xs: ", ".join(f'"{x}"' for x in xs)
    extras = "\n".join(f'{k} = [{q(v)}]' for k, v in EXTRAS.items())
    scripts = "\n".join(f'{k} = "{v}"' for k, v in COMMANDS.items() if v.split(":")[0] in modules)
    gui_scripts = "\n".join(f'{k} = "{v}"' for k, v in GUI_COMMANDS.items() if v.split(":")[0] in modules)
    mv = "\n".join(f'# {m:22s} {module_versions.get(m) or ""}'.rstrip() for m in modules)
    body = textwrap.dedent(f'''\
        # Module versions in this release:
        @MV@

        [build-system]
        requires = ["setuptools>=77", "wheel"]
        build-backend = "setuptools.build_meta"

        [project]
        name = "{PROJECT}"
        version = "{version}"
        description = "{SUMMARY}"
        readme = "README_PYPI.md"
        requires-python = ">=3.9"
        license = "{LICENSE}"
        license-files = ["LICENSE"]
        authors = [{{name = "{AUTHOR}", email = "{EMAIL}"}}]
        keywords = ["DBNN", "CT-DBNN", "Bayesian neural network", "difference boosting", "classification",
                    "astronomy", "SDSS", "Gaia", "machine learning"]
        classifiers = [
            "Programming Language :: Python :: 3",
            "Operating System :: OS Independent",
            "Intended Audience :: Science/Research",
            "Topic :: Scientific/Engineering :: Artificial Intelligence",
            "Topic :: Scientific/Engineering :: Astronomy",
        ]
        dependencies = [{q(CORE)}]

        [project.optional-dependencies]
        @EXTRAS@

        [project.urls]
        Homepage = "{HOMEPAGE}"
        Source = "{HOMEPAGE}"
        Issues = "{HOMEPAGE}/issues"

        [project.scripts]
        @SCRIPTS@

        [project.gui-scripts]
        @GUI_SCRIPTS@

        [tool.setuptools]
        py-modules = [{q(modules)}]
        ''')
    return GENERATED + body.replace("@MV@", mv).replace("@EXTRAS@", extras).replace("@SCRIPTS@", scripts).replace("@GUI_SCRIPTS@", gui_scripts)


def pyproject_version(src):
    p = os.path.join(src, "pyproject.toml")
    if not os.path.exists(p):
        return None
    m = re.search(r'^version\s*=\s*"([^"]+)"', open(p, encoding="utf-8").read(), re.M)
    return m.group(1) if m else None


def license_text():
    year = _dt.date.today().year
    return textwrap.dedent(f"""\
        MIT License

        Copyright (c) 2025-{year} {AUTHOR}

        Permission is hereby granted, free of charge, to any person obtaining a copy
        of this software and associated documentation files (the "Software"), to deal
        in the Software without restriction, including without limitation the rights
        to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
        copies of the Software, and to permit persons to whom the Software is
        furnished to do so, subject to the following conditions:

        The above copyright notice and this permission notice shall be included in all
        copies or substantial portions of the Software.

        THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
        IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
        FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
        AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
        LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
        OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
        SOFTWARE.
        """)


README_DEFAULT = f"""# ctdbnn: CT-DBNN and adaptive CT-DBNN

{SUMMARY}.

Source, tutorials and manual: {HOMEPAGE}

```bash
pip install ctdbnn
pip install "ctdbnn[all]"
adaptive-ctdbnn
```

Modules: <!-- modules:start --><!-- modules:end -->
"""


def workflow_text():
    core = ["adaptive_ctdbnn", "ct_dbnn", "ctdbnn_monitor", "dbnn_browser", "survey_query"]
    imports = "; ".join(f"import {m}" for m in core)
    return GENERATED + textwrap.dedent(f"""\
        # Builds ctdbnn on every push of a tag vX (made by `python publish_pypi.py release --via github`),
        # checks that the tag matches pyproject.toml, tests the wheel and publishes it to PyPI with Trusted
        # Publishing: no token is stored anywhere. Set up once on pypi.org -> Publishing -> pending publisher:
        # project {PROJECT}, owner {GITHUB[0]}, repository {GITHUB[1]}, workflow publish.yml, environment pypi.
        name: Publish {PROJECT}

        on:
          push:
            tags: ["v*"]
          workflow_dispatch:

        jobs:
          build:
            runs-on: ubuntu-latest
            steps:
              - uses: actions/checkout@v4
              - uses: actions/setup-python@v5
                with:
                  python-version: "3.12"
              - name: The tag is the version in pyproject.toml
                if: startsWith(github.ref, 'refs/tags/')
                run: |
                  V=$(python -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")
                  if [ "$GITHUB_REF_NAME" != "v$V" ]; then echo "tag $GITHUB_REF_NAME, pyproject.toml $V"; exit 1; fi
              - run: python -m pip install --upgrade build twine
              - run: python -m build
              - run: python -m twine check --strict dist/*
              - name: The wheel installs and imports
                run: |
                  python -m venv /tmp/t && /tmp/t/bin/pip install -q dist/*.whl
                  cd /tmp && /tmp/t/bin/python -c "{imports}; print('imports ok')"
              - uses: actions/upload-artifact@v4
                with:
                  name: dist
                  path: dist/

          publish:
            needs: build
            runs-on: ubuntu-latest
            environment:
              name: pypi
              url: https://pypi.org/project/{PROJECT}/
            permissions:
              id-token: write
            steps:
              - uses: actions/download-artifact@v4
                with:
                  name: dist
                  path: dist/
              - uses: pypa/gh-action-pypi-publish@release/v1
        """)


def write_build_files(src, version, modules, module_versions, verbose=True):
    """pyproject.toml (always, from the module list), README_PYPI.md's module line, LICENSE and
    README_PYPI.md if missing, .gitignore lines, the GitHub workflow. Returns the files written."""
    written = []

    def put(rel, text, only_if_missing=False):
        p = os.path.join(src, rel)
        if only_if_missing and os.path.exists(p):
            return
        old = open(p, encoding="utf-8").read() if os.path.exists(p) else None
        if old != text:
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
            written.append(rel)

    put("pyproject.toml", pyproject_text(version, modules, module_versions))
    put("LICENSE", license_text(), only_if_missing=True)
    here = os.path.dirname(os.path.abspath(__file__))
    tpl = os.path.join(here, "README_PYPI.md")
    rp = os.path.join(src, "README_PYPI.md")
    if not os.path.exists(rp):
        text = open(tpl, encoding="utf-8").read() if os.path.exists(tpl) and os.path.abspath(tpl) != os.path.abspath(rp) \
            else README_DEFAULT
        put("README_PYPI.md", text)
    text = open(rp, encoding="utf-8").read()
    mods = ", ".join(f"`{m}`" for m in modules)
    new = re.sub(r"<!-- modules:start -->.*?<!-- modules:end -->",
                 f"<!-- modules:start -->{mods}<!-- modules:end -->", text, flags=re.S)
    new = new.replace("{MODULES}", f"<!-- modules:start -->{mods}<!-- modules:end -->").replace("{VERSION}", version)
    put("README_PYPI.md", new)
    gi = os.path.join(src, ".gitignore")
    lines = open(gi, encoding="utf-8").read().splitlines() if os.path.exists(gi) else []
    add = [l for l in ("build/", "dist/", "*.egg-info/", "pypi_build/", "__pycache__/") if l not in lines]
    if add:
        put(".gitignore", "\n".join(lines + (["# build output (publish_pypi.py)"] if lines else []) + add) + "\n")
    put(os.path.join(".github", "workflows", "publish.yml"), workflow_text())
    if verbose:
        print("📝 " + (f"Written: {', '.join(written)}" if written else "Build files up to date"))
    return written


BUILD_FILES = ["pyproject.toml", "LICENSE", "README_PYPI.md", ".gitignore", ".github/workflows/publish.yml"]


# ============================================================================================ versions
def next_version(src, git, want=None, indexes=("pypi", "testpypi")):
    taken = set(git.tags()) if git.ok else set()
    reached = {}
    for ix in indexes:
        v = published_versions(ix)
        reached[ix] = v
        taken |= set(v or [])
    if want:
        v = pep440(want)
        if v in taken:
            raise SystemExit(f"❌ Version {v} is already taken (on PyPI/TestPyPI or as a git tag); PyPI never reuses one")
        return v, reached
    t = _dt.date.today()
    base = f"{t.year}.{t.month}.{t.day}"
    v, n = base, 0
    newest = max(taken, key=vkey) if taken else None
    while v in taken or (newest and vkey(v) <= vkey(newest)):
        n += 1
        v = f"{base}.{n}"
        if n > 999:
            raise SystemExit("❌ No free version found; give --version")
    return v, reached


# ============================================================================================ tokens
def read_pypirc():
    c = configparser.RawConfigParser()
    if os.path.exists(PYPIRC):
        c.read(PYPIRC)
    return c


def token_info(tok):
    """Where a PyPI API token works, read from the token itself (a macaroon: its location is the site that
    made it, its caveats the projects it is limited to). Returns (site or None, [projects] or None = all)."""
    import base64
    try:
        raw = base64.urlsafe_b64decode(tok[len("pypi-"):] + "=" * (-len(tok[len("pypi-"):]) % 4))
    except Exception:
        return None, None
    site = "test.pypi.org" if b"test.pypi.org" in raw[:40] else ("pypi.org" if b"pypi.org" in raw[:40] else None)
    projects = None
    text = raw.decode("latin-1")
    m = re.search(r'"projects"\s*:\s*\[([^\]]*)\]', text)          # older caveat: {"permissions": {"projects": [...]}}
    if m:
        projects = re.findall(r'"([^"]+)"', m.group(1))
    for m in re.finditer(r'\[1,\s*\[([^\]]*)\]\]', text):           # newer caveat: [1, ["name", ...]]
        projects = (projects or []) + re.findall(r'"([^"]+)"', m.group(1))
    return site, projects


def token_in_use(index):
    """(the token twine will use for this index, where it comes from). TWINE_PASSWORD wins over ~/.pypirc."""
    if os.environ.get("TWINE_PASSWORD"):
        return os.environ["TWINE_PASSWORD"], "the environment (TWINE_PASSWORD)"
    c = read_pypirc()
    sec = SECTION[index]
    if c.has_section(sec):
        return c.get(sec, "password", fallback=""), f"{PYPIRC} [{sec}]"
    return "", None


def token_problems(index, tok=None):
    """What is wrong with the token for this index, in plain words (empty: nothing found)."""
    where = "the token pasted"
    if tok is None:
        tok, where = token_in_use(index)
        if not where:
            return [f"no {index} token is saved (run: python publish_pypi.py token{' --testpypi' if index == 'testpypi' else ''})"]
    want = "test.pypi.org" if index == "testpypi" else "pypi.org"
    if not tok.startswith("pypi-"):
        return [f"{where} is not a PyPI token (PyPI tokens start with pypi-)"]
    site, projects = token_info(tok)
    out_ = []
    if site and site != want:
        out_.append(f"{where} was made on {site}, not {want}: the two sites have separate accounts and tokens")
    if projects is not None and PROJECT not in projects:
        out_.append(f"{where} may only upload to {', '.join(projects) or 'other projects'}, not {PROJECT} "
                    f"(the first upload needs a token with scope \"Entire account\")")
    if where.startswith("the environment") and index == "testpypi" and site == "pypi.org":
        out_.append("TWINE_PASSWORD is set in this shell and overrides ~/.pypirc for both sites: "
                    "run `unset TWINE_USERNAME TWINE_PASSWORD` to use the saved tokens")
    return out_


def has_token(index):
    if os.environ.get("TWINE_PASSWORD"):
        return "environment (TWINE_PASSWORD)"
    c = read_pypirc()
    sec = SECTION[index]
    return f"~/.pypirc [{sec}]" if c.has_section(sec) and c.get(sec, "password", fallback="").startswith("pypi-") else None


def save_token(index, token):
    c = read_pypirc()
    if not c.has_section("distutils"):
        c.add_section("distutils")
    have = [x.strip() for x in c.get("distutils", "index-servers", fallback="").split() if x.strip()]
    # twine reads only the sections listed here: keep the ones already in the file (another project's
    # [pypi] / [testpypi] go on working) and add ctdbnn's
    for x in ["pypi", "testpypi"] + [v for v in SECTION.values() if c.has_section(v)] + [SECTION[index]]:
        if x not in have and (c.has_section(x) or x == SECTION[index]):
            have.append(x)
    c.set("distutils", "index-servers", "\n" + "\n".join(have))
    sec = SECTION[index]
    if not c.has_section(sec):
        c.add_section(sec)
    c.set(sec, "repository", INDEX[index]["upload"])
    c.set(sec, "username", "__token__")
    c.set(sec, "password", token)
    if os.path.exists(PYPIRC) and not os.path.exists(PYPIRC + ".bak"):
        shutil.copy2(PYPIRC, PYPIRC + ".bak")       # this rewrite drops comments: the original is kept once
        os.chmod(PYPIRC + ".bak", stat.S_IRUSR | stat.S_IWUSR)
    old = os.umask(0o077)
    try:
        tmp = PYPIRC + ".part"
        with open(tmp, "w") as f:
            c.write(f)
        os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
        os.replace(tmp, PYPIRC)
    finally:
        os.umask(old)
    os.chmod(PYPIRC, stat.S_IRUSR | stat.S_IWUSR)


def token_flow(index, replace=False):
    """Open the token page, read the pasted token without echo, check its form, save it to ~/.pypirc."""
    have = has_token(index)
    if have and not replace:
        print(f"🔑 A {index} token is already in {have}. Use `token --replace` to replace it.")
        return True
    site = "test.pypi.org" if index == "testpypi" else "pypi.org"
    first = not published_versions(index)
    print(textwrap.dedent(f"""
        🔑 A {index} API token. PyPI makes tokens only on its website, while you are signed in:
           1. The page {INDEX[index]['token_page']} opens now (sign in; {site} asks for two-factor
              authentication, and a {'new account needs its e-mail confirmed first' if index == 'testpypi' else 'first login sets it up'}).
           2. "Add API token": name it e.g. ctdbnn-upload, scope {'"Entire account" (the project does not exist yet)' if first else f'"Project: {PROJECT}"'}.
           3. Copy the token (it starts with pypi-; the site shows it once) and paste it here. It is not shown
              while you paste, and is saved only in {PYPIRC} (readable by you alone)."""))
    open_url(INDEX[index]["token_page"])
    if not sys.stdin.isatty():
        print("❌ No terminal to paste the token into: run `python publish_pypi.py token` in a terminal.")
        return False
    tok = getpass.getpass("   Token (hidden): ").strip()
    if not re.fullmatch(r"pypi-[A-Za-z0-9_\-]{50,}", tok):
        print("❌ That is not a PyPI token (it starts with pypi- and is long). Nothing saved.")
        return False
    problems = token_problems(index, tok)
    if problems:
        print("⚠️  " + "\n⚠️  ".join(problems))
        if not ask("Save it anyway?", default=False):
            del tok
            print("   Nothing saved. Make the token on " + ("test.pypi.org" if index == "testpypi" else "pypi.org")
                  + " and run this again.")
            return False
    save_token(index, tok)
    del tok
    print(f"✅ Saved in {PYPIRC} ({oct(os.stat(PYPIRC).st_mode & 0o777)}).")
    if first:
        print(f"   After the first upload, make a token scoped to the project {PROJECT}, run "
              f"`python publish_pypi.py token{' --testpypi' if index == 'testpypi' else ''} --replace`, "
              f"and delete this account-wide one on {site}.")
    return True


# ============================================================================================ build / test
def build_dist(src):
    ensure_tools()
    dist = os.path.join(src, "dist")
    shutil.rmtree(dist, ignore_errors=True)
    shutil.rmtree(os.path.join(src, "build"), ignore_errors=True)
    for e in glob.glob(os.path.join(src, "*.egg-info")):
        shutil.rmtree(e, ignore_errors=True)
    cmd = [sys.executable, "-m", "build", "--outdir", dist]
    if not has_ensurepip(sys.executable) and shutil.which("uv"):
        cmd.append("--installer=uv")           # no ensurepip for build's own environment: uv makes it
    sh(cmd + [src])
    files = sorted(glob.glob(os.path.join(dist, "*")))
    sh([sys.executable, "-m", "twine", "check", "--strict", *files])
    shutil.rmtree(os.path.join(src, "build"), ignore_errors=True)
    for e in glob.glob(os.path.join(src, "*.egg-info")):
        shutil.rmtree(e, ignore_errors=True)
    return files


def venv_python(d):
    return os.path.join(d, "Scripts" if os.name == "nt" else "bin", "python")


def smoke_test(py, modules, version):
    """Import the modules and run a command, from a folder away from the source."""
    has_tk = subprocess.run([py, "-c", "import tkinter"], capture_output=True).returncode == 0
    skip = {"run_adbnn", "ct_dbnn_torch", "tutorial_tools"} | (set() if has_tk else {"survey_workbench"})
    code = ("import importlib, importlib.metadata as md\n"
            f"assert md.version({PROJECT!r}) == {version!r}, md.version({PROJECT!r})\n"
            + "".join(f"importlib.import_module({m!r})\n" for m in modules if m not in skip)
            + f"print('   {len([m for m in modules if m not in skip])} modules import; {PROJECT}', md.version({PROJECT!r}))\n")
    with tempfile.TemporaryDirectory() as work:
        feature_test = textwrap.dedent("""\
            import pandas as pd, ctdbnn_topcat as T
            df = pd.DataFrame({"u_g": [0.1, 0.2, 0.3], "cls": ["QSO", "STAR", "QSO"]})
            for ext in ("fits", "vot", "parquet", "xlsx", "csv"):
                T.write_table(df, "t." + ext) if ext not in ("xlsx", "csv") else (
                    df.to_excel("t.xlsx", index=False) if ext == "xlsx" else df.to_csv("t.csv", index=False))
                back = T.read_table("t." + ext)
                assert len(back) == 3 and list(back["cls"]) == ["QSO", "STAR", "QSO"], ext
            import astroquery, pyvo, h5py
            print("   tables: FITS, VOTable, Parquet, Excel, CSV read and write; survey packages present")
            """)
        try:
            sh([py, "-c", code], cwd=work, quiet=True)
            sh([py, "-c", feature_test], cwd=work, quiet=True)
            bindir = os.path.dirname(py)
            mon = os.path.join(bindir, "ctdbnn-monitor" + (".exe" if os.name == "nt" else ""))
            sh([mon], cwd=work, quiet=True, stdout=subprocess.DEVNULL)
            for c in GUI_COMMANDS:
                if not any(os.path.exists(os.path.join(bindir, c + x)) for x in ("", ".exe")):
                    raise SystemExit(f"❌ The installed package has no {c} launcher")
            sh([os.path.join(bindir, "ctdbnn-desktop" + (".exe" if os.name == "nt" else "")), "status"],
               cwd=work, quiet=True, stdout=subprocess.DEVNULL)
        except subprocess.CalledProcessError as e:
            raise SystemExit(f"❌ The installed package failed its test ({os.path.basename(str(e.cmd[0]))}): "
                             f"the error is above. Nothing was uploaded.")
    if not has_tk:
        print("   (no tkinter in this Python: survey_workbench not imported; the window needs python3-tk)")


def test_wheel(files, modules, version):
    wheel = [f for f in files if f.endswith(".whl")][0]
    print(f"🧪 Installing {os.path.basename(wheel)} in a fresh environment")
    with tempfile.TemporaryDirectory() as d:
        py = make_venv(d)
        pip_install(py, ["-q", wheel])
        smoke_test(py, modules, version)
    print("✅ The wheel installs and works in a fresh environment")


def test_from_index(index, modules, version, tries=6):
    print(f"🧪 Installing {PROJECT}=={version} from {index} in a fresh environment")
    with tempfile.TemporaryDirectory() as d:
        py = make_venv(d)
        args = ["-q", "--no-cache-dir", f"{PROJECT}=={version}"]
        if index == "testpypi":
            args += ["--index-url", INDEX["testpypi"]["simple"], "--extra-index-url", INDEX["pypi"]["simple"]]
        for k in range(tries):
            try:
                pip_install(py, args)
                ok = True
            except subprocess.CalledProcessError:
                ok = False
            if ok:
                smoke_test(py, modules, version)
                print(f"✅ {PROJECT} {version} installs from {index}")
                return True
            print(f"   not there yet (the index takes a minute); again in 20 s ({k + 1}/{tries})")
            time.sleep(20)
    print(f"❌ {PROJECT} {version} did not install from {index}")
    return False


def upload(files, index, _retry=True):
    """Upload with twine. --skip-existing: after a partial upload (the wheel went, the sdist did not) the same
    command completes it. A refused upload is explained, and the token can be replaced and the upload retried."""
    if not has_token(index):
        print(f"🔑 No {index} token yet.")
        if not token_flow(index):
            raise SystemExit(f"❌ No token for {index}: nothing uploaded")
    for pr in token_problems(index):
        print(f"⚠️  {pr}")
    print(f"⬆️  Uploading to {index}")
    r = sh([sys.executable, "-m", "twine", "upload", "--repository", SECTION[index], "--non-interactive", "--skip-existing",
            *files], check=False)
    if r.returncode == 0:
        print(f"✅ {INDEX[index]['project'].format(PROJECT)}")
        return
    site = "test.pypi.org" if index == "testpypi" else "pypi.org"
    tok, where = token_in_use(index)
    print(textwrap.dedent(f"""
        ❌ {site} refused the upload (the reason is in twine's lines above). Nothing needs resetting: a refused
           upload stores nothing, the version is still free, and no commit or tag was made.
           If twine says 403 Forbidden, the token ({where}) is not accepted for {PROJECT} on {site}:"""))
    found = token_problems(index)
    for pr in found:
        print(f"           • {pr}")
    if not found:
        print(textwrap.dedent(f"""                   • it was made on the other site (pypi.org and test.pypi.org have separate accounts and tokens),
                   • or it is scoped to another project (the first upload needs scope "Entire account"),
                   • or it was deleted or mistyped,
                   • or the name {PROJECT} on {site} already belongs to another account: see
                     {INDEX[index]['project'].format(PROJECT)} (Not Found means the name is free)."""))
    print(f"           For twine's full answer: {sys.executable} -m twine upload --repository {SECTION[index]} --verbose dist/*")
    if _retry and sys.stdin.isatty() and not os.environ.get("TWINE_PASSWORD") and \
            ask(f"Make a new {site} token now, save it over the old one and try again?", default=True):
        if token_flow(index, replace=True):
            return upload(files, index, _retry=False)
    raise SystemExit(f"❌ Not uploaded to {index}. Fix the token (python publish_pypi.py token"
                     f"{' --testpypi' if index == 'testpypi' else ''} --replace) and run the same command again.")


# ============================================================================================ commands
def cmd_init(a):
    modules, mv = collect_modules(a.src)
    git = Git(a.src)
    v = pyproject_version(a.src) or next_version(a.src, git, a.version)[0]
    write_build_files(a.src, v, modules, mv)
    print(textwrap.dedent(f"""
        Next:
          python publish_pypi.py status          what is where
          python publish_pypi.py build           build and test (uploads nothing)
          python publish_pypi.py token           save a PyPI token   (or Trusted Publishing, below)
          python publish_pypi.py release         TestPyPI, then PyPI, then commit, tag and push
        Trusted Publishing (no token): on pypi.org -> Your projects -> Publishing -> Add a new pending publisher:
          project {PROJECT}, owner {GITHUB[0]}, repository {GITHUB[1]}, workflow publish.yml, environment pypi;
          then `python publish_pypi.py release --via github`."""))


def cmd_token(a):
    token_flow("testpypi" if a.testpypi else "pypi", replace=a.replace)


def cmd_status(a):
    git = Git(a.src)
    modules, mv = collect_modules(a.src, verbose=False)
    print(f"📦 {PROJECT} in {a.src}")
    print(f"   pyproject.toml version: {pyproject_version(a.src) or '(none: run init)'}")
    for ix in ("pypi", "testpypi"):
        v = published_versions(ix)
        print(f"   {ix:9s}: " + ("unreachable" if v is None else (", ".join(v[-5:]) or "not published yet"))
              + f"   token: {has_token(ix) or 'none'}")
        if has_token(ix):
            for pr in token_problems(ix):
                print(f"      ⚠️  {pr}")
        c = read_pypirc()
        if c.has_section(ix) and c.get(ix, "password", fallback="").startswith("pypi-"):
            site, projects = token_info(c.get(ix, "password"))
            print(f"      ~/.pypirc [{ix}] holds another token ({site or '?'}"
                  + (f", for {', '.join(projects)}" if projects else "") + f"): not used for {PROJECT}, left as it is")
    if git.ok:
        d = git.dirty()
        print(f"   git: branch {git.branch()}, origin {git.remote() or '(none)'}, tags {', '.join(git.tags()[-5:]) or 'none'}, "
              f"{'clean' if not d else str(len(d)) + ' changed file(s)'}")
    else:
        print("   git: not a git repository (releases are then not committed or tagged)")
    print(f"   next version: {next_version(a.src, git)[0]}")
    wf = os.path.exists(os.path.join(a.src, ".github", "workflows", "publish.yml"))
    print(f"   GitHub workflow: {'present' if wf else 'none (run init)'}")
    print("   modules: " + ", ".join(f"{m} {mv[m]}" for m in modules))


def prepare(a, indexes):
    git = Git(a.src)
    modules, mv = collect_modules(a.src)
    version, reached = next_version(a.src, git, a.version, indexes)
    for ix, v in reached.items():
        if v is None:
            print(f"⚠️  {ix} could not be reached: its versions were not checked")
    print(f"🏷️  Version {version}")
    write_build_files(a.src, version, modules, mv)
    files = build_dist(a.src)
    print("📦 Built:\n" + "\n".join(f"   {os.path.relpath(f, a.src)}" for f in files))
    if not a.no_test:
        test_wheel(files, modules, version)
    return git, modules, version, files


def cmd_build(a):
    prepare(a, ("pypi", "testpypi"))
    print("Nothing uploaded or committed. `release` publishes it.")


PUSH_HELP = """\
   GitHub does not take your account password for git. Any one of these sets it up (once):
     gh auth login && gh auth setup-git        GitHub's command-line tool (https://cli.github.com): easiest
     SSH: add a key to GitHub (https://github.com/settings/keys), then
          git remote set-url origin git@github.com:{owner}/{repo}.git
     a personal access token (https://github.com/settings/tokens, scope "repo"): type it where git asks for
          the password; `git config --global credential.helper store` keeps it (in ~/.git-credentials, as
          plain text) or use your desktop's keyring helper
   Then: python publish_pypi.py tag        (pushes the release commit and the tags GitHub does not have)"""


def push_release(git, version):
    """Push HEAD and the release tags GitHub lacks. Explains a failure instead of stopping with a traceback."""
    if not git.remote():
        print(f"   No origin remote: nothing pushed")
        return False
    if not ask(f"Push the commit and tag v{version} to {git.remote()}?", default=True):
        print("   Not pushed. Later: python publish_pypi.py tag")
        return False
    if git("push", "origin", "HEAD", check=False).returncode != 0:
        print("❌ The push to GitHub failed: the release is on PyPI, and the commit and tag are kept here.\n"
              + PUSH_HELP.format(owner=GITHUB[0], repo=GITHUB[1]))
        return False
    tags = git.unpushed_tags()
    tags = [f"v{version}"] if tags is None else (tags or [])
    for t in tags:
        if git("push", "origin", t, check=False).returncode != 0:
            print(f"❌ Could not push the tag {t}.\n" + PUSH_HELP.format(owner=GITHUB[0], repo=GITHUB[1]))
            return False
    print(f"✅ Pushed: the commit{' and ' + ', '.join(tags) if tags else ' (the tags were already there)'}")
    return True


def git_release(git, version, push=True):
    if not git.ok:
        print("⚠️  Not a git repository: release not committed or tagged")
        return
    git.ensure_identity()
    git("add", *[f for f in BUILD_FILES if os.path.exists(os.path.join(git.src, f))])
    if out(["git", "diff", "--cached", "--name-only"], git.src):
        git("commit", "-m", f"Release {PROJECT} {version}")
    if version in git.tags():
        print(f"   The tag v{version} is already there")
    else:
        git("tag", "-a", f"v{version}", "-m", f"{PROJECT} {version}")
    if push:
        push_release(git, version)


def cmd_release(a):
    git = Git(a.src)
    if git.ok and not a.allow_dirty and not a.dry_run:
        d = git.dirty(ignore=BUILD_FILES + ["dist/", "build/", "pypi_build/"])
        if d:
            print("⚠️  Changes not committed: " + ", ".join(d[:8]) + (" ..." if len(d) > 8 else ""))
            print("   A release should be rebuildable from its tag: commit them first (or --allow-dirty).")
            if not ask("Go on anyway?"):
                raise SystemExit(1)
    if git.ok and not a.no_git and not a.dry_run:
        git.ensure_identity()                  # before anything is uploaded: the commit comes last
        if not a.no_push and git.remote():
            ok, msg = git.can_push()
            if not ok:
                print(f"⚠️  git cannot push to {git.remote()} yet: {msg.splitlines()[-1] if msg else 'no access'}\n"
                      + PUSH_HELP.format(owner=GITHUB[0], repo=GITHUB[1]))
                if not ask("Release anyway (uploaded, committed and tagged here; push later with `tag`)?"):
                    raise SystemExit(1)
                a.no_push = True
    targets = ["testpypi", "pypi"] if a.to == "both" else [a.to]
    git, modules, version, files = prepare(a, ("pypi", "testpypi"))
    if a.via == "github":
        if not git.ok or not git.remote():
            raise SystemExit("❌ --via github needs the git repository with its GitHub remote")
        git_release(git, version, push=True)
        print(f"🚀 GitHub builds and publishes v{version}: {HOMEPAGE}/actions  ->  {INDEX['pypi']['project'].format(PROJECT)}")
        return
    if a.dry_run:
        print(f"🧯 Dry run: would upload to {' then '.join(targets)}, then commit, tag v{version} and push")
        return
    for ix in targets:
        if ix == "pypi" and not ask(f"Upload {PROJECT} {version} to PyPI (public, permanent)?", default=False):
            print("   Not uploaded to PyPI.")
            return
        upload(files, ix)
        if ix == "testpypi" and not test_from_index("testpypi", modules, version):
            if not ask("It did not install from TestPyPI. Upload to PyPI anyway?"):
                return
    if "pypi" in targets:
        test_from_index("pypi", modules, version)
    if not a.no_git:
        git_release(git, version, push=not a.no_push)


def cmd_tag(a):
    """Commit the build files, tag the version of pyproject.toml and push: for a release that reached PyPI
    but whose git step did not run (or failed)."""
    git = Git(a.src)
    if not git.ok:
        raise SystemExit("❌ Not a git repository")
    version = pep440(a.version) if a.version else pyproject_version(a.src)
    if not version:
        raise SystemExit("❌ No version in pyproject.toml: give --version")
    on_pypi = published_versions("pypi")
    if on_pypi is not None and version not in on_pypi:
        print(f"⚠️  {PROJECT} {version} is not on PyPI ({', '.join(on_pypi[-3:]) or 'nothing published'}).")
        if not ask(f"Tag v{version} anyway?"):
            raise SystemExit(1)
    git_release(git, version, push=not a.no_push)
    print(f"✅ v{version} committed and tagged here")


def cmd_install(a):
    extras = f"[{a.extras}]" if a.extras else ""
    py = sys.executable
    if a.venv:
        py = venv_python(a.venv) if os.path.exists(venv_python(a.venv)) else make_venv(a.venv)
    if a.editable:
        if not os.path.exists(os.path.join(a.src, "pyproject.toml")):
            raise SystemExit("❌ No pyproject.toml: run `python publish_pypi.py init` first")
        pip_install(py, ["-e", a.src + extras])
    elif a.local:
        wheels = sorted(glob.glob(os.path.join(a.src, "dist", "*.whl")), key=os.path.getmtime)
        if not wheels:
            raise SystemExit("❌ No wheel in dist/: run `python publish_pypi.py build` first")
        pip_install(py, ["--upgrade", wheels[-1] + extras])
    elif a.testpypi:
        pip_install(py, ["--upgrade", "--index-url", INDEX["testpypi"]["simple"],
                         "--extra-index-url", INDEX["pypi"]["simple"], PROJECT + extras])
    else:
        pip_install(py, ["--upgrade", PROJECT + extras])
    v = out([py, "-c", f"import importlib.metadata as m; print(m.version('{PROJECT}'))"])
    tk = subprocess.run([py, "-c", "import tkinter"], capture_output=True).returncode == 0
    print(f"✅ {PROJECT} {v} in {py}" + ("" if tk else
          "\n   The window needs Tk: sudo apt install python3-tk (Debian/Ubuntu), sudo dnf install python3-tkinter (Fedora)"))
    if a.venv:
        print(f"   Commands are in {os.path.dirname(py)}: e.g. {os.path.join(os.path.dirname(py), 'adaptive-ctdbnn')}")


# ============================================================================================ main
def main(argv=None):
    global ASSUME_YES
    argv = list(sys.argv[1:] if argv is None else argv)
    # old usage: flags without a command
    if not argv or argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        legacy = {"--testpypi": ["release", "--to", "testpypi", "--no-git"],
                  "--pypi": ["release", "--to", "pypi", "--no-git"]}
        cmd = next((legacy[x] for x in argv if x in legacy), ["build"])
        argv = cmd + [x for x in argv if x not in legacy and x not in ("--try-install", "--full")]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=".", help="the CTdbnn repository folder (default: here)")
    ap.add_argument("--yes", action="store_true", help="answer yes to every question (uploads, push)")
    common = argparse.ArgumentParser(add_help=False)          # the same two options after the command too
    common.add_argument("--src", default=argparse.SUPPRESS, help="the CTdbnn repository folder")
    common.add_argument("--yes", action="store_true", default=argparse.SUPPRESS, help="answer yes to every question")
    sub = ap.add_subparsers(dest="cmd", required=True)
    _add = sub.add_parser
    sub.add_parser = lambda *x, **k: _add(*x, parents=[common], **k)
    p = sub.add_parser("init", help="write the build files into the repository")
    p.add_argument("--version")
    p = sub.add_parser("token", help="save a PyPI or TestPyPI token in ~/.pypirc")
    p.add_argument("--testpypi", action="store_true")
    p.add_argument("--replace", action="store_true")
    sub.add_parser("status", help="versions, tokens, git state")
    p = sub.add_parser("tag", help="commit, tag and push a release already on PyPI (after a failed git step)")
    p.add_argument("--version", help="default: the version in pyproject.toml")
    p.add_argument("--no-push", action="store_true")
    for name in ("build", "release"):
        p = sub.add_parser(name, help="build and test" if name == "build" else "build, test, upload, commit, tag, push")
        p.add_argument("--version", help="this version instead of the next free date version")
        p.add_argument("--no-test", action="store_true", help="skip the fresh-environment test")
        if name == "release":
            p.add_argument("--to", choices=["testpypi", "pypi", "both"], default="both")
            p.add_argument("--via", choices=["token", "github"], default="token",
                           help="github: push the tag and let the GitHub workflow publish (Trusted Publishing)")
            p.add_argument("--dry-run", action="store_true", help="build and test, upload nothing, change no git state")
            p.add_argument("--no-git", action="store_true", help="do not commit or tag")
            p.add_argument("--no-push", action="store_true", help="commit and tag, but do not push")
            p.add_argument("--allow-dirty", action="store_true", help="release with uncommitted changes")
    p = sub.add_parser("install", help="install ctdbnn (from PyPI by default)")
    p.add_argument("--extras", help="e.g. survey,torch or all")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--editable", action="store_true", help="pip install -e from this repository (development)")
    g.add_argument("--local", action="store_true", help="the newest wheel in dist/")
    g.add_argument("--testpypi", action="store_true", help="from TestPyPI")
    p.add_argument("--venv", help="install into this virtual environment (made if missing)")
    a = ap.parse_args(argv)
    a.src = os.path.abspath(a.src)
    ASSUME_YES = a.yes
    {"init": cmd_init, "token": cmd_token, "status": cmd_status, "build": cmd_build,
     "release": cmd_release, "install": cmd_install, "tag": cmd_tag}[a.cmd](a)


if __name__ == "__main__":
    main()
