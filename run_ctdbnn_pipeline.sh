#!/usr/bin/env bash
# =====================================================================================================
# run_ctdbnn_pipeline.sh: run every cell of CT_DBNN_Colab_Demo.ipynb headless (no browser, no Colab),
# including the environment setup, on a Linux compute node.
#
#   ./run_ctdbnn_pipeline.sh                          # defaults below
#   SDSS_ROUNDS=100 ROWS_PER_CLASS=None ./run_ctdbnn_pipeline.sh
#   CACHE_FROM=/data/previous_run ./run_ctdbnn_pipeline.sh     # reuse downloaded SkyServer/Gaia pieces
#   SDSS_FALLBACK_CSV=/data/sdsstrain.csv ./run_ctdbnn_pipeline.sh   # offline node: Abraham et al. DR7 file
#   nohup ./run_ctdbnn_pipeline.sh > pipeline.out 2>&1 &              # leave it running after logout
#
# What it does
#   1. creates (or reuses) a Python virtual environment and installs the packages the notebook imports;
#   2. reports the machine (CPU cores, memory, GPUs) and tunes the thread settings for it;
#   3. checks that SkyServer and the Gaia archive can be reached (the notebook falls back to
#      SDSS_FALLBACK_CSV, or skips the Gaia part, when they cannot);
#   4. executes the notebook cell by cell in a Jupyter kernel with the parameters below substituted, and
#      saves the executed notebook (all outputs and figures), a log, and the download bundles
#      (queries, data per survey and combined, adaptive training sets, predictions, visualisations, models).
#
# About GPUs: CT-DBNN's heavy work (likelihood counting, scoring, difference boosting, evidence
# correlations) is Numba-compiled, multi-threaded CPU code. It does not run on a GPU; ct_dbnn's
# 'use_gpu' option currently changes nothing. On a GPU node the script therefore uses all CPU cores
# for Numba and reports the GPUs only for the record.
# =====================================================================================================
set -euo pipefail

# ---------------------------------------------------------------- settings (override from the environment)
WORKDIR="${WORKDIR:-$PWD/ctdbnn_run_$(date +%Y%m%d_%H%M%S)}"   # all outputs go here
CODE_DIR="${CODE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"   # holds ct_dbnn.py, adaptive_ctdbnn.py, the notebook
NOTEBOOK="${NOTEBOOK:-$CODE_DIR/CT_DBNN_Colab_Demo.ipynb}"
PYTHON="${PYTHON:-python3}"                                      # Python 3.10+ to build the environment from
VENV="${VENV:-$HOME/.venvs/ctdbnn}"                              # reused between runs
SDSS_ROUNDS="${SDSS_ROUNDS:-100}"                                # adaptive rounds (upper limit) per run
SAMPLES_PER_ROUND="${SAMPLES_PER_ROUND:-25}"                     # objects added per class per round
ROWS_PER_CLASS="${ROWS_PER_CLASS:-None}"                         # None = every object in the colour window
SDSS_RELEASES="${SDSS_RELEASES:-[20, 19, 18, 17]}"
CHUNK_ROWS="${CHUNK_ROWS:-30000}"                                # rows per SkyServer query piece
GAIA_CHUNK="${GAIA_CHUNK:-50000}"                                # objIDs per Gaia archive job
RUN_PART_A="${RUN_PART_A:-1}"                                    # 0 = skip the standard-data-set demos
RUN_PART_C="${RUN_PART_C:-1}"                                    # 0 = skip the command-line demos
CELL_TIMEOUT="${CELL_TIMEOUT:-0}"                                # seconds per cell; 0 = no limit
CACHE_FROM="${CACHE_FROM:-}"                                     # folder with sdss_cache/ and gaia_cache/ to reuse
SDSS_FALLBACK_CSV="${SDSS_FALLBACK_CSV:-}"                       # sdsstrain.csv for nodes without internet
THREADS="${THREADS:-$(nproc)}"                                   # CPU threads for Numba

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

for f in ct_dbnn.py adaptive_ctdbnn.py; do
  [[ -f "$CODE_DIR/$f" ]] || { echo "Missing $CODE_DIR/$f (set CODE_DIR)"; exit 1; }
done
[[ -f "$NOTEBOOK" ]] || { echo "Missing notebook $NOTEBOOK (set NOTEBOOK)"; exit 1; }

# ---------------------------------------------------------------- 1. environment
if [[ ! -x "$VENV/bin/python" ]]; then
  log "creating virtual environment $VENV"
  "$PYTHON" -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python - <<'PY'
import sys
if sys.version_info < (3, 10):
    sys.exit(f"Python {sys.version.split()[0]} is too old: 3.10 or later is needed (set PYTHON)")
PY
log "installing packages (first run only takes a while)"
python -m pip install --quiet --upgrade pip wheel
python -m pip install --quiet \
  "numpy>=1.24" "pandas>=2.2" "scipy>=1.10" "scikit-learn>=1.3" "numba>=0.59" \
  "matplotlib>=3.7" "plotly>=5.18" "astropy>=5.3" "astroquery>=0.4.7" "requests>=2.31" \
  "nbformat>=5.9" "nbclient>=0.9" "ipykernel>=6.25" "tabulate"
python -m ipykernel install --user --name ctdbnn --display-name "CT-DBNN" >/dev/null 2>&1 || true

# ---------------------------------------------------------------- 2. machine and threads
log "machine: $(nproc) CPU threads, $(awk '/MemTotal/ {printf "%.0f GB", $2/1048576}' /proc/meminfo) memory"
if command -v nvidia-smi >/dev/null 2>&1; then
  log "GPUs (reported only; CT-DBNN computes on the CPU):"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | sed 's/^/        /' || true
else
  log "no NVIDIA GPU found (none is needed)"
fi
export NUMBA_NUM_THREADS="$THREADS"            # Numba parallel loops use every core
export NUMBA_CACHE_DIR="$VENV/numba_cache"     # compiled kernels are cached between runs
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS"
export MPLBACKEND=Agg                          # no display
export PYTHONUNBUFFERED=1
mkdir -p "$NUMBA_CACHE_DIR"

# ---------------------------------------------------------------- 3. working folder and network
mkdir -p "$WORKDIR"
cp "$CODE_DIR/ct_dbnn.py" "$CODE_DIR/adaptive_ctdbnn.py" "$WORKDIR/"
cp "$NOTEBOOK" "$WORKDIR/notebook_input.ipynb"
if [[ -n "$CACHE_FROM" ]]; then
  for d in sdss_cache gaia_cache Models; do
    [[ -d "$CACHE_FROM/$d" ]] && { log "reusing $CACHE_FROM/$d"; cp -r "$CACHE_FROM/$d" "$WORKDIR/"; }
  done
fi
if [[ -n "$SDSS_FALLBACK_CSV" ]]; then
  cp "$SDSS_FALLBACK_CSV" "$WORKDIR/sdsstrain.csv"
fi
reach() { python - "$1" <<'PY'
import sys, requests
try:
    r = requests.get(sys.argv[1], timeout=20)
    print("yes" if r.status_code < 400 else f"no (HTTP {r.status_code})")
except Exception as e:
    print(f"no ({type(e).__name__})")
PY
}
SKY=$(reach https://skyserver.sdss.org/dr20/en/home.aspx); GAI=$(reach https://gea.esac.esa.int/tap-server/tap/availability)
log "SkyServer reachable: $SKY"; log "Gaia archive reachable: $GAI"
USE_SKYSERVER=$([[ $SKY == yes ]] && echo True || echo False)
USE_GAIA=$([[ $GAI == yes ]] && echo True || echo False)
if [[ $USE_SKYSERVER == False && ! -d "$WORKDIR/sdss_cache" && ! -f "$WORKDIR/sdsstrain.csv" ]]; then
  echo "SkyServer cannot be reached and there is no cache (CACHE_FROM) or SDSS_FALLBACK_CSV: nothing to classify."; exit 1
fi

# ---------------------------------------------------------------- 4. run the notebook headless
cd "$WORKDIR"
export SDSS_ROUNDS SAMPLES_PER_ROUND ROWS_PER_CLASS SDSS_RELEASES CHUNK_ROWS GAIA_CHUNK RUN_PART_A RUN_PART_C CELL_TIMEOUT
export USE_SKYSERVER USE_GAIA
log "running the notebook in $WORKDIR (log: $WORKDIR/pipeline.log)"
set +e
python - <<'PY' 2>&1 | tee pipeline.log
import os, re, sys, time
import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

env = os.environ
nb = nbformat.read("notebook_input.ipynb", as_version=4)
subs = {   # parameter lines in the notebook -> values from the environment
    r"^SDSS_ROUNDS = .*$": f"SDSS_ROUNDS = {env['SDSS_ROUNDS']}",
    r"^SAMPLES_PER_ROUND = .*$": f"SAMPLES_PER_ROUND = {env['SAMPLES_PER_ROUND']}",
    r"^ROWS_PER_CLASS = .*$": f"ROWS_PER_CLASS = {env['ROWS_PER_CLASS']}",
    r"^SDSS_RELEASES = .*$": f"SDSS_RELEASES = {env['SDSS_RELEASES']}",
    r"^CHUNK_ROWS = .*$": f"CHUNK_ROWS = {env['CHUNK_ROWS']}",
    r"^GAIA_CHUNK = .*$": f"GAIA_CHUNK = {env['GAIA_CHUNK']}",
    r"^USE_SKYSERVER = .*$": f"USE_SKYSERVER = {env['USE_SKYSERVER']}",
    r"^USE_GAIA = .*$": f"USE_GAIA = {env['USE_GAIA']}",
    r"^DOWNLOAD = .*$": "DOWNLOAD = []          # headless: the zips stay in the run folder",
}
part = None
keep = []
for cell in nb.cells:
    if cell.cell_type == "markdown":
        m = re.match(r"^##\s+Part\s+(\w+\+?)", cell.source)
        if m:
            part = m.group(1)
    if cell.cell_type == "code":
        if (part == "A" and env["RUN_PART_A"] == "0") or (part == "C" and env["RUN_PART_C"] == "0"):
            continue
        src = cell.source
        for pat, rep in subs.items():
            src = re.sub(pat, rep, src, flags=re.M)
        cell.source = src
    keep.append(cell)
nb.cells = keep
print("parameters:", {k: env[k] for k in ["SDSS_ROUNDS", "SAMPLES_PER_ROUND", "ROWS_PER_CLASS", "SDSS_RELEASES",
                                          "CHUNK_ROWS", "GAIA_CHUNK", "RUN_PART_A", "RUN_PART_C",
                                          "USE_SKYSERVER", "USE_GAIA"]}, flush=True)

timeout = int(env["CELL_TIMEOUT"]) or None
client = NotebookClient(nb, timeout=timeout, kernel_name="ctdbnn", resources={"metadata": {"path": "."}},
                        allow_errors=False, record_timing=True)
t0 = time.time()
status = 0
try:
    with client.setup_kernel():
        n_code = sum(c.cell_type == "code" for c in nb.cells)
        k = 0
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            k += 1
            first = next((l for l in cell.source.splitlines() if l.strip() and not l.startswith("#")), "")[:70]
            t1 = time.time()
            client.execute_cell(cell, i)
            for o in cell.get("outputs", []):          # echo printed text to the log
                if o.get("output_type") == "stream":
                    sys.stdout.write(o.get("text", ""))
            print(f"--- cell {k}/{n_code} done in {time.time() - t1:.0f} s: {first}", flush=True)
except CellExecutionError as e:
    status = 1
    print(f"\nA cell failed after {time.time() - t0:.0f} s:\n{str(e)[-3000:]}", flush=True)
finally:
    nbformat.write(nb, "CT_DBNN_executed.ipynb")
    print(f"executed notebook: {os.path.abspath('CT_DBNN_executed.ipynb')}  ({time.time() - t0:.0f} s)", flush=True)
sys.exit(status)
PY
status=${PIPESTATUS[0]}
set -e

# ---------------------------------------------------------------- 5. summary
if [[ $status -eq 0 ]]; then
  log "done. Outputs in $WORKDIR:"
  ls -1 "$WORKDIR"/*.zip 2>/dev/null | sed 's/^/        /' || true
  [[ -f "$WORKDIR/ctdbnn_sdss_outputs/run_config.json" ]] && \
    python -c "import json; c=json.load(open('$WORKDIR/ctdbnn_sdss_outputs/run_config.json')); [print('       ', k, v) for k, v in c['runs'].items()]"
else
  log "the run stopped with an error; see $WORKDIR/pipeline.log and CT_DBNN_executed.ipynb"
fi
exit "$status"
