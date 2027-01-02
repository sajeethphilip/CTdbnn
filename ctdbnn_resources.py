"""
ctdbnn_resources.py - use the machine's cores, keep CT-DBNN inside its memory, and say what fits.

    resources()                  cores (usable by this process), memory (total, available, container limit),
                                 swap and GPUs
    configure_threads(n=None)    Numba (and PyTorch, if loaded) use n threads; default: every usable core
    estimate(n_objects, n_features, bins, n_classes)
                                 memory a run needs: the model's tensors, (n+2)^2 (R+2)^2 (K+2) cells, plus
                                 working space and the data. Measured: peak = 1.05 GB + 55 bytes per cell
                                 (the arrays themselves are ~30 bytes a cell) + ~64 bytes per data value
    budget()                     memory CT-DBNN may use now: what is available, less a reserve for the system
                                 (the larger of 1.5 GB and 10 % of memory)
    check(...)                   ok / tight / too big, with what to change
    recommend(...)               settings for this machine and data: threads, largest bins that fit, backend
    MemoryWatchdog               during a run: if the machine's free memory falls below the reserve, training
                                 stops at the end of the epoch (as ⏹ Stop) before the system runs out and hangs
    report(...)                  all of it as text (the window's Resources panel and `python ctdbnn_resources.py`)
"""
import os
import shutil
import subprocess
import sys
import threading
import time

__version__ = "2027.01.02.1"

GB = 2 ** 30
BASE_BYTES = 1.05 * GB          # interpreter, NumPy/Numba/SciPy, compiled kernels, plotting
BYTES_PER_CELL = 55.0           # model arrays ~30 B/cell + working copies during training and scoring
BYTES_PER_VALUE = 64.0          # the data (objects x features): table, normalised copy, bins, scoring batches


# ============================================================================================ the machine
def _meminfo():
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                out[k] = int(v.split()[0]) * 1024
    except Exception:
        pass
    return out


def _cgroup_limit():
    """A container's memory limit (cgroup v2 or v1), or None."""
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(p).read().strip()
            if v and v != "max" and int(v) < 1 << 60:
                return int(v)
        except Exception:
            pass
    return None


def _cgroup_usage():
    for p in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            return int(open(p).read().strip())
        except Exception:
            pass
    return None


def memory():
    """total, available (what can be used without swapping), swap, this process's RSS, container limit."""
    m = {"total": None, "available": None, "swap_total": None, "swap_free": None, "rss": None, "limit": None}
    try:
        import psutil
        vm, sw = psutil.virtual_memory(), psutil.swap_memory()
        m.update(total=vm.total, available=vm.available, swap_total=sw.total, swap_free=sw.free,
                 rss=psutil.Process().memory_info().rss)
    except Exception:
        mi = _meminfo()
        m.update(total=mi.get("MemTotal"), available=mi.get("MemAvailable"), swap_total=mi.get("SwapTotal"),
                 swap_free=mi.get("SwapFree"))
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        m["rss"] = int(line.split()[1]) * 1024
        except Exception:
            pass
    lim = _cgroup_limit()
    if lim:
        m["limit"] = lim
        used = _cgroup_usage()
        if used is not None:
            m["available"] = min(m["available"] or lim, max(lim - used, 0))
        m["total"] = min(m["total"] or lim, lim)
    return m


def cores():
    """Cores this process may use (affinity / container), and the physical ones."""
    try:
        usable = len(os.sched_getaffinity(0))
    except Exception:
        usable = os.cpu_count() or 1
    try:                                                  # cgroup v2 CPU quota
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            usable = max(1, min(usable, int(int(q) / int(p))))
    except Exception:
        pass
    physical = None
    try:
        import psutil
        physical = psutil.cpu_count(logical=False)
    except Exception:
        pass
    return {"usable": usable, "logical": os.cpu_count() or usable, "physical": physical}


def gpus():
    """[(name, total bytes, free bytes)] from nvidia-smi (no import of PyTorch)."""
    if not shutil.which("nvidia-smi"):
        return []
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        out = []
        for line in r.stdout.strip().splitlines():
            name, tot, free = [x.strip() for x in line.split(",")]
            out.append((name, int(float(tot)) * 2 ** 20, int(float(free)) * 2 ** 20))
        return out
    except Exception:
        return []


def resources():
    return {"cores": cores(), "memory": memory(), "gpus": gpus()}


# ============================================================================================ threads
def configure_threads(n=None):
    """Numba (and PyTorch if it is loaded) use n threads; n=None or 0: every usable core. Returns the number."""
    usable = cores()["usable"]
    n = usable if not n or n <= 0 else min(int(n), usable)
    try:
        import numba
        n_nb = min(n, numba.config.NUMBA_NUM_THREADS)
        numba.set_num_threads(n_nb)
    except Exception:
        pass
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            torch.set_num_threads(n)
        except Exception:
            pass
    return n


def threads_in_use():
    try:
        import numba
        return numba.get_num_threads()
    except Exception:
        return None


# ============================================================================================ memory
def cells(n_features, bins, n_classes):
    return (n_features + 2) ** 2 * (bins + 2) ** 2 * (n_classes + 2)


def estimate(n_objects, n_features, bins, n_classes):
    c = cells(n_features, bins, n_classes)
    model = 30.0 * c
    data = BYTES_PER_VALUE * n_objects * n_features
    peak = BASE_BYTES + BYTES_PER_CELL * c + data
    return {"cells": c, "model_bytes": model, "data_bytes": data, "peak_bytes": peak}


def reserve_bytes(total=None):
    total = total or memory()["total"] or 8 * GB
    return max(1.5 * GB, 0.10 * total)


def budget(m=None):
    """Bytes CT-DBNN may still take now: available memory less the reserve, plus what this process holds."""
    m = m or memory()
    if m["available"] is None:
        return None
    return max(0.0, m["available"] - reserve_bytes(m["total"])) + (m["rss"] or 0)


def max_bins_that_fit(n_objects, n_features, n_classes, m=None):
    b = budget(m)
    if b is None:
        return None
    room = b - BASE_BYTES - BYTES_PER_VALUE * n_objects * n_features
    if room <= 0:
        return 0
    rb = (room / (BYTES_PER_CELL * (n_features + 2) ** 2 * (n_classes + 2))) ** 0.5 - 2
    return max(0, int(rb))


def check(n_objects, n_features, bins, n_classes, m=None):
    """('ok' | 'tight' | 'too_big', estimate, message)."""
    m = m or memory()
    e = estimate(n_objects, n_features, bins, n_classes)
    b = budget(m)
    if b is None:
        return "ok", e, "memory could not be read: not checked"
    if e["peak_bytes"] <= 0.8 * b:
        return "ok", e, f"needs about {gb(e['peak_bytes'])} of the {gb(b)} it may use"
    fit = max_bins_that_fit(n_objects, n_features, n_classes, m)
    if e["peak_bytes"] <= b:
        return "tight", e, (f"needs about {gb(e['peak_bytes'])} of the {gb(b)} it may use: close to the limit "
                            f"(bins ≤ {fit} leave room)")
    fix = (f"use bins ≤ {fit}, fewer features, or close other programs" if fit and fit >= 8 else
           "even a coarse model does not fit in the memory free now: close other programs, or use fewer objects "
           "or features")
    return "too_big", e, (f"needs about {gb(e['peak_bytes'])}, more than the {gb(b)} it may use without risking "
                          f"the system: {fix}")


def gb(x):
    return "?" if x is None else (f"{x / GB:.1f} GB" if x >= 0.1 * GB else f"{x / 2 ** 20:.0f} MB")


# ============================================================================================ watchdog
class MemoryWatchdog:
    """Watches the machine's available memory during a run. Below the reserve it calls on_low (the run stops at
    the end of the epoch, keeping the best model so far); below half the reserve it calls it once more (the final
    training after a stop ends early too). The peak of this process is kept."""

    def __init__(self, on_low, reserve=None, interval=0.5, log=print):
        self.on_low, self.interval, self.log = on_low, interval, log
        self.reserve = reserve or reserve_bytes()
        self.triggered = False
        self.critical = False
        self.peak_rss = 0
        self.min_available = None
        self._stop = threading.Event()
        self._t = None

    def start(self):
        _lower_oom_priority()
        self._t = threading.Thread(target=self._run, daemon=True, name="ctdbnn-memory-watchdog")
        self._t.start()
        return self

    def stop(self):
        self._stop.set()

    def _run(self):
        while not self._stop.wait(self.interval):
            m = memory()
            if m["rss"]:
                self.peak_rss = max(self.peak_rss, m["rss"])
            a = m["available"]
            if a is None:
                continue
            self.min_available = a if self.min_available is None else min(self.min_available, a)
            if self.triggered and not self.critical and a < self.reserve / 2:
                self.critical = True            # still falling after the first stop: stop the final training too
                self.log(f"🛑 Memory: {gb(a)} left; stopping the final training as well.")
                try:
                    self.on_low()
                except Exception:
                    pass
            if a < self.reserve and not self.triggered:
                self.triggered = True
                self.log(f"🛑 Memory: only {gb(a)} left for the system (reserve {gb(self.reserve)}); this process "
                         f"holds {gb(m['rss'])}. Training stops at the end of this epoch to keep the machine "
                         f"responsive. Lower the bins or the features (Resources panel) and run again.")
                try:
                    self.on_low()
                except Exception:
                    pass


def _lower_oom_priority():
    """Linux: if memory does run out, let the kernel end CT-DBNN before the desktop (an unprivileged process
    may raise its own oom_score_adj)."""
    try:
        with open("/proc/self/oom_score_adj", "r+") as f:
            cur = int(f.read().strip() or 0)
            if cur < 500:
                f.seek(0)
                f.write("500")
    except Exception:
        pass


# ============================================================================================ advice
def recommend(n_objects=None, n_features=None, bins=None, n_classes=None, backend=None, res=None):
    """Advice for this machine (and these data and settings, when given): a list of lines."""
    res = res or resources()
    c, m, g = res["cores"], res["memory"], res["gpus"]
    tips = []
    t = threads_in_use()
    if t is not None and t < c["usable"]:
        tips.append(f"Threads: {t} of {c['usable']} cores in use; all of them are used unless you keep some for "
                    f"other work (Threads box).")
    if c["usable"] >= 6:
        tips.append("On a desktop, one core less than all keeps the window and other programs smooth during "
                    "long runs.")
    if (m["swap_total"] or 0) == 0:
        tips.append("No swap: memory use above the budget would not slow down but fail. The memory guard stops "
                    "training first; a few GB of swap also protects the desktop.")
    if g:
        name, tot, free = g[0]
        tips.append(f"GPU {name} ({gb(free)} free of {gb(tot)}): choose backend torch (needs PyTorch's CUDA build) "
                    f"for larger data; the tensors then live in GPU memory.")
    if n_objects and n_features and bins and n_classes:
        status, e, msg = check(n_objects, n_features, bins, n_classes, m)
        fit = max_bins_that_fit(n_objects, n_features, n_classes, m)
        tips.append(f"These settings ({n_objects:,} objects, {n_features} features, {bins} bins, {n_classes} classes): "
                    f"model {gb(e['model_bytes'])} ({e['cells'] / 1e6:.0f} M cells), run {msg}.")
        if status != "ok" and fit and fit >= 8:
            tips.append(f"Largest bins that fit comfortably: {fit}. Each halving of the bins quarters the model.")
        if bins and bins > 64 and n_objects < 2000 * bins:
            tips.append(f"{bins} bins for {n_objects:,} objects leave many bins sparsely filled: 64 bins need a "
                        f"quarter of the memory; compare their test accuracy with {bins} on your data before choosing.")
    return tips


def report(n_objects=None, n_features=None, bins=None, n_classes=None, backend=None):
    res = resources()
    c, m, g = res["cores"], res["memory"], res["gpus"]
    lines = [f"Cores: {c['usable']} usable" + (f" ({c['physical']} physical)" if c.get("physical") else "")
             + f"; threads in use: {threads_in_use() or '?'}",
             f"Memory: {gb(m['available'])} available of {gb(m['total'])}"
             + (f" (container limit {gb(m['limit'])})" if m.get("limit") else "")
             + f"; swap {gb(m['swap_total']) if m['swap_total'] else 'none'}; this process {gb(m['rss'])}",
             f"Budget for CT-DBNN now: {gb(budget(m))} (reserve kept for the system: {gb(reserve_bytes(m['total']))})",
             "GPU: " + ("; ".join(f"{n} {gb(f)} free of {gb(t)}" for n, t, f in g) if g else "none found")]
    lines += ["• " + t for t in recommend(n_objects, n_features, bins, n_classes, backend, res)]
    return "\n".join(lines)


def main():
    """The `ctdbnn-resources` command: this machine, and advice for N_OBJECTS N_FEATURES BINS N_CLASSES."""
    args = [int(a) for a in sys.argv[1:5]] if len(sys.argv) >= 5 else []
    print(report(*args) if args else report())
    if not args:
        print("\n(ctdbnn-resources N_OBJECTS N_FEATURES BINS N_CLASSES  gives advice for a run)")


if __name__ == "__main__":
    main()
