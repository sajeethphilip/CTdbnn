"""
ctdbnn_monitor.py - plots of a CT-DBNN adaptive run, drawn from its log.

Every adaptive run of adaptive_ctdbnn.py writes logs/<data>_<date-time>.log (copied beside a saved model as
<model>_training.log). Besides what the Output Log shows, the file holds one '📈 STATS {json}' line per epoch and
per round: accuracy per class, objects per class in training and remaining, evidence orthogonality, interference,
time stamps and, at the start, the machine (CPU, cores, memory, GPU, backend, library versions).

This module reads such a log - while the run goes on (following the file) or afterwards - and draws:
  1. accuracy per class by epoch, for any round (training objects, leave-one-out)
  2. accuracy per class by round on the remaining objects (leave-one-out), with the best round
  3. objects per class: in training, and remaining
  4. evidence orthogonality (mean |corr| between feature pairs within class), orthogonality index and
     interference by epoch
  5. memory through the whole run, epoch by epoch: the process's RAM now and at peak, the model's own arrays,
     GPU memory where a GPU is used; round starts marked
  6. peak memory of each round
Moving the mouse over a point shows its statistics. Logs written before the STATS lines existed (the plain
Output Log text, saved to a file) are read too: overall accuracy, training counts and orthogonality, but no
per-class accuracy.

    python ctdbnn_monitor.py run.log                 interactive HTML page (run.log.html), opened in a browser
    python ctdbnn_monitor.py run.log --window        the Tk window (follows the file while it grows)
    from ctdbnn_monitor import TrainingMonitor       the window inside adaptive_ctdbnn's GUI
"""
import json
import os
import re
import sys
import time

__version__ = "2027.01.01.3"

STATS_PREFIX = "📈 STATS "
CLASS_COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#8C6D1F", "#000000",
                 "#999999", "#F0E442"]          # Okabe-Ito order: tells classes apart with colour blindness too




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

def _mb(v):
    return "?" if v is None else (f"{v / 1024:.2f} GB" if v >= 1024 else f"{v:.0f} MB")


def memory_text(mem):
    """One or two lines for a STATS 'memory' record."""
    if not mem:
        return ""
    t = f"Memory: process {_mb(mem.get('rss_mb'))} (peak {_mb(mem.get('peak_rss_mb'))}), " \
        f"model arrays {_mb(mem.get('model_arrays_mb'))}"
    if mem.get('sys_available_mb') is not None:
        t += f", machine free {_mb(mem['sys_available_mb'])}"
    if mem.get('gpu_allocated_mb') is not None:
        t += f"\nGPU: {_mb(mem['gpu_allocated_mb'])} allocated (peak {_mb(mem.get('gpu_peak_mb'))}), " \
             f"{_mb(mem.get('gpu_reserved_mb'))} reserved, {_mb(mem.get('gpu_free_mb'))} free"
    return t


MEMORY_SERIES = (('rss_mb', "process RAM", "#0072B2", '-'), ('peak_rss_mb', "process RAM, peak so far", "#0072B2", ':'),
                 ('model_arrays_mb', "model arrays", "#009E73", '-'),
                 ('gpu_allocated_mb', "GPU allocated", "#D55E00", '-'), ('gpu_peak_mb', "GPU peak so far", "#D55E00", ':'))


# ==================================================================================================== the log
class RunLog:
    """What a run log says, built line by line (so a growing file can be fed as it grows)."""

    _re = {
        'classes': re.compile(r"🏷️ Classes: (.*)"),
        'machine': re.compile(r"🖥️ (\S+)\s+(.*)"),
        'round': re.compile(r"🎯 Round (\d+)/(\d+)"),
        'breakdown': re.compile(r"Samples breakdown by class: \(array\(\[(.*?)\]\), array\(\[(.*?)\]\)\)"),
        'epoch': re.compile(r"Epoch (\d+): acc=([\d.eE+-]+)\s+interference=([\d.eE+-]+)\s+orthogonality=([\d.eE+-]+)"),
        'evidence': re.compile(r"📐 Evidence orthogonality .*?: ([\d.]+) -> ([\d.]+)"),
        'train': re.compile(r"🎯 Training accuracy:\s+([\d.]+) \((\d+) samples"),
        'test': re.compile(r"📊 Test accuracy:\s+([\d.]+) \((\d+) samples\)"),
        'pool': re.compile(r"📊 Test pool: (\d+) samples"),
        'best': re.compile(r"🏆 New best accuracy"),
        'done': re.compile(r"Adaptive learning completed after (\d+) rounds \(stopped: (.*?)\)"),
    }

    def __init__(self):
        self.classes = {}          # code (str) -> name
        self.meta = {}             # the 'start' record (or what the text says)
        self.epochs = []           # {round, epoch, accuracy, interference, orthogonality, evidence_R, class_accuracy, time}
        self.rounds = []           # {round, train_accuracy, test_accuracy, class_test_accuracy, n_train, n_test, time}
        self.round_starts = {}     # round -> {n_train, n_remaining}
        self.finish = None
        self.best_round = None
        self.has_stats = False
        self._cur = None
        self._pending = {}

    # ------------------------------------------------------------------ reading
    def feed(self, line):
        line = line.rstrip("\n")
        if STATS_PREFIX in line:
            try:
                rec = json.loads(line.split(STATS_PREFIX, 1)[1])
            except Exception:
                return False
            if not self.has_stats:                 # STATS lines replace what the text gave
                self.has_stats = True
                self.epochs, self.rounds, self.round_starts = [], [], {}
            self._stat(rec)
            return True
        m = self._re['classes'].search(line)
        if m:
            for part in m.group(1).split(","):
                if "=" in part:
                    k, v = part.strip().split("=", 1)
                    self.classes[k.strip()] = v.strip()
            return True
        m = self._re['machine'].search(line)
        if m and 'machine_text' not in self.meta:
            self.meta['started'] = self.meta.get('started') or m.group(1)
            self.meta['machine_text'] = m.group(2)
            return True
        if self.has_stats:
            m = self._re['done'].search(line)
            if m and self.finish is None:
                self.finish = {'rounds': int(m.group(1)), 'stop_reason': m.group(2)}
                return True
            return False
        return self._text(line)

    def _stat(self, r):
        k = r.get('kind')
        if k == 'start':
            self.meta.update(r)
            for c, n in (r.get('classes') or {}).items():
                self.classes[str(int(float(c)))] = str(n)
        elif k == 'round_start':
            self.round_starts[int(r['round'])] = {'n_train': r.get('n_train') or {}, 'n_remaining': r.get('n_remaining') or {},
                                                 'time': r.get('time')}
        elif k == 'epoch':
            self.epochs.append(r)
        elif k == 'round_end':
            self.rounds.append(r)
            self.best_round = r.get('best_round') or self.best_round
        elif k == 'finish':
            self.finish = r
            self.best_round = r.get('best_round') or self.best_round

    def _text(self, line):
        R = self._re
        m = R['round'].search(line)
        if m:
            self._cur = int(m.group(1))
            self.meta.setdefault('max_rounds', int(m.group(2)))
            self._pending = {'round': self._cur}
            return True
        m = R['breakdown'].search(line)
        if m and self._cur is not None:
            codes = [str(int(float(x))) for x in m.group(1).replace(".", ". ").split(",") if x.strip()]
            counts = [int(x) for x in m.group(2).split(",") if x.strip()]
            self.round_starts[self._cur] = {'n_train': dict(zip(codes, counts)), 'n_remaining': {}}
            return True
        m = R['epoch'].search(line)
        if m and self._cur is not None:
            self.epochs.append({'round': self._cur, 'epoch': int(m.group(1)), 'accuracy': float(m.group(2)),
                                'interference': float(m.group(3)), 'orthogonality': float(m.group(4))})
            return True
        m = R['evidence'].search(line)
        if m and self._cur is not None:
            self._pending['evidence_R'] = float(m.group(2))
            for e in reversed(self.epochs):
                if e['round'] != self._cur:
                    break
                e.setdefault('evidence_R', None)
            return True
        m = R['train'].search(line)
        if m and self._cur is not None:
            self._pending['train_accuracy'] = float(m.group(1))
            return True
        m = R['test'].search(line)
        if m and self._cur is not None:
            self._pending['test_accuracy'] = float(m.group(1))
            self._pending['n_test_total'] = int(m.group(2))
            self.rounds.append(dict(self._pending))
            return True
        m = R['best'].search(line)
        if m and self._cur is not None:
            self.best_round = self._cur
            return True
        m = R['done'].search(line)
        if m:
            self.finish = {'rounds': int(m.group(1)), 'stop_reason': m.group(2), 'best_round': self.best_round}
            return True
        return False

    @classmethod
    def read(cls, path):
        log = cls()
        with open(path, encoding='utf-8', errors='replace') as f:
            for line in f:
                log.feed(line)
        return log

    # ------------------------------------------------------------------ helpers
    def class_codes(self):
        codes = set(self.classes)
        for e in self.epochs:
            codes.update((e.get('class_accuracy') or {}).keys())
        for r in self.rounds:
            codes.update((r.get('class_test_accuracy') or {}).keys())
        for s in self.round_starts.values():
            codes.update((s.get('n_train') or {}).keys())
        return sorted(codes, key=lambda c: float(c))

    def name(self, code):
        return self.classes.get(str(code), f"class {code}")

    def colour(self, code):
        codes = self.class_codes()
        return CLASS_COLOURS[codes.index(code) % len(CLASS_COLOURS)] if code in codes else "#555555"

    def round_numbers(self):
        return sorted({e['round'] for e in self.epochs} | {r['round'] for r in self.rounds})

    def counts(self, rnd):
        """(n_train, n_remaining) per class at the start of a round."""
        s = self.round_starts.get(rnd) or {}
        ntr, nrem = dict(s.get('n_train') or {}), dict(s.get('n_remaining') or {})
        for r in self.rounds:
            if r['round'] == rnd:
                ntr = ntr or dict(r.get('n_train') or {})
                nrem = nrem or dict(r.get('n_test') or {})
        return ntr, nrem

    def machine_text(self):
        m = self.meta.get('machine')
        if isinstance(m, dict):
            g = ", ".join(m.get('gpu') or ['none'])
            return (f"{m.get('host', '?')} | {m.get('cpu', '?')} | {m.get('cpu_cores', '?')} cores"
                    + (f" | {m['memory_gb']} GB" if m.get('memory_gb') else "") + f" | GPU: {g}"
                    + (f" | backend {m['backend']}" if m.get('backend') else ""))
        return self.meta.get('machine_text', '')

    def describe_epoch(self, e, code=None):
        ntr, nrem = self.counts(e['round'])
        lines = [f"Round {e['round']}, epoch {e['epoch']}" + (f"   {e['time'].replace('T', ' ')}" if e.get('time') else "")]
        if code is not None:
            ca = (e.get('class_accuracy') or {}).get(code)
            lines.append(f"{self.name(code)}: training accuracy {ca:.4f}" if ca is not None else self.name(code))
            lines.append(f"   objects: {ntr.get(code, '?')} in training, {nrem.get(code, '?')} remaining")
        lines.append(f"All classes: training accuracy {e['accuracy']:.4f} (leave-one-out)")
        lines.append(f"   training objects {sum(ntr.values()) if ntr else '?'}, remaining {sum(nrem.values()) if nrem else '?'}")
        if e.get('orthogonality') is not None:
            lines.append(f"Orthogonality index {e['orthogonality']:.4f}   interference {e.get('interference', 0):.4f}")
        if e.get('evidence_R') is not None:
            lines.append(f"Evidence |corr| within class {e['evidence_R']:.4f}")
        if e.get('memory'):
            lines.append(memory_text(e['memory']))
        return "\n".join(lines)

    def describe_round(self, r, code=None):
        ntr, nrem = self.counts(r['round'])
        lines = [f"Round {r['round']}" + ("  (best)" if self.best_round == r['round'] else "")
                 + (f"   {r['time'].replace('T', ' ')}" if r.get('time') else "")]
        if code is not None:
            te = (r.get('class_test_accuracy') or {}).get(code)
            tr = (r.get('class_train_accuracy') or {}).get(code)
            lines.append(f"{self.name(code)}: remaining-data accuracy {te:.4f}" if te is not None else self.name(code))
            if tr is not None:
                lines.append(f"   training accuracy {tr:.4f} (leave-one-out)")
            nt = (r.get('n_test') or {}).get(code, nrem.get(code, '?'))
            lines.append(f"   objects: {(r.get('n_train') or ntr).get(code, '?')} in training, {nt} remaining")
        lines.append(f"All classes: remaining-data accuracy {r.get('test_accuracy', float('nan')):.4f}, "
                     f"training {r.get('train_accuracy', float('nan')):.4f}")
        if r.get('evidence_R') is not None:
            lines.append(f"Evidence |corr| within class {r['evidence_R']:.4f}")
        pk = self.round_peak(r['round'])
        if pk:
            lines.append("Peak this round: " + ", ".join(f"{lab} {_mb(pk[k])}" for k, lab, *_ in MEMORY_SERIES
                                                          if k in pk and 'peak' not in k))
        if r.get('memory'):
            lines.append(memory_text(r['memory']))
        return "\n".join(lines)

    def memory_track(self):
        """Epoch records with memory, in run order, with a running index (x of the memory panel)."""
        return [e for e in self.epochs if e.get('memory')]

    def round_peak(self, rnd):
        """Largest value of each memory quantity over the epochs (and round records) of one round."""
        recs = [e.get('memory') for e in self.epochs if e['round'] == rnd and e.get('memory')]
        recs += [r.get('memory') for r in self.rounds if r['round'] == rnd and r.get('memory')]
        out = {}
        for m in recs:
            for k, v in m.items():
                if isinstance(v, (int, float)) and k not in ('sys_available_mb', 'sys_used_pct', 'gpu_free_mb'):
                    out[k] = max(out.get(k, v), v)
        return out

    def peak_memory(self):
        out = {}
        for r in self.round_numbers():
            for k, v in self.round_peak(r).items():
                out[k] = max(out.get(k, v), v)
        return out


# ==================================================================================================== drawing
def draw(fig, log, rnd=None, hover_store=None):
    """Draw the four panels of a RunLog on a matplotlib Figure. rnd: the round whose epochs are shown (default:
    the latest). hover_store: a list that receives (line, records, describe) for the hover boxes."""
    fig.clear()
    axA, axB, axE, axC, axD, axF = fig.subplots(2, 3).ravel()
    rounds = log.round_numbers()
    rnd = rnd if rnd in rounds else (rounds[-1] if rounds else None)
    codes = log.class_codes()
    store = hover_store if hover_store is not None else []

    def keep(line, recs, describe):
        store.append((line, recs, describe))

    # A: accuracy by epoch in one round
    ep = [e for e in log.epochs if e['round'] == rnd]
    if ep:
        x = [e['epoch'] for e in ep]
        for c in codes:
            y = [(e.get('class_accuracy') or {}).get(c) for e in ep]
            if any(v is not None for v in y):
                ln, = axA.plot(x, [float('nan') if v is None else v for v in y], '-', lw=1.6, color=log.colour(c),
                               label=log.name(c))
                keep(ln, ep, lambda e, c=c: log.describe_epoch(e, c))
        ln, = axA.plot(x, [e['accuracy'] for e in ep], '--', lw=1.4, color="#333333", label="all classes")
        keep(ln, ep, lambda e: log.describe_epoch(e))
        axA.legend(fontsize=7, frameon=False, loc="lower right")
    axA.set_title(f"Round {rnd}: accuracy by epoch (training objects, leave-one-out)" if rnd else "Accuracy by epoch",
                  fontsize=9, loc="left")
    axA.set_xlabel("epoch", fontsize=8)
    axA.set_ylabel("accuracy", fontsize=8)

    # B: accuracy on the remaining objects by round
    rs = log.rounds
    if rs:
        x = [r['round'] for r in rs]
        for c in codes:
            y = [(r.get('class_test_accuracy') or {}).get(c) for r in rs]
            if any(v is not None for v in y):
                ln, = axB.plot(x, [float('nan') if v is None else v for v in y], 'o-', ms=3, lw=1.4,
                               color=log.colour(c), label=log.name(c))
                keep(ln, rs, lambda r, c=c: log.describe_round(r, c))
        ln, = axB.plot(x, [r.get('test_accuracy', float('nan')) for r in rs], 's--', ms=3, lw=1.4,
                       color="#333333", label="all classes")
        keep(ln, rs, lambda r: log.describe_round(r))
        if log.best_round:
            axB.axvline(log.best_round, color="#999999", lw=0.8, ls=":")
            axB.annotate("best round", (log.best_round, 1.0), xycoords=("data", "axes fraction"), fontsize=7,
                         color="#666666", xytext=(3, -10), textcoords="offset points")
        axB.legend(fontsize=7, frameon=False, loc="best")
    axB.set_title("Accuracy on the remaining objects by round (leave-one-out)", fontsize=9, loc="left")
    axB.set_xlabel("round", fontsize=8)
    axB.set_ylabel("accuracy", fontsize=8)

    # C: objects per class by round
    rr = sorted(set(log.round_starts) | {r['round'] for r in rs})
    if rr:
        for c in codes:
            ntr = [log.counts(k)[0].get(c) for k in rr]
            nre = [log.counts(k)[1].get(c) for k in rr]
            recs = [{'round': k} for k in rr]
            if any(v for v in ntr if v):
                ln, = axC.plot(rr, [v or float('nan') for v in ntr], 'o-', ms=3, lw=1.4, color=log.colour(c),
                               label=f"{log.name(c)}: training")
                keep(ln, recs, lambda q, c=c: _count_text(log, q['round'], c))
            if any(v for v in nre if v):
                ln, = axC.plot(rr, [v or float('nan') for v in nre], 's:', ms=3, lw=1.2, color=log.colour(c),
                               label=f"{log.name(c)}: remaining")
                keep(ln, recs, lambda q, c=c: _count_text(log, q['round'], c))
        axC.set_yscale("log")
        axC.legend(fontsize=6, frameon=False, ncol=2, loc="best")
    axC.set_title("Objects per class: in training (solid) and remaining (dotted)", fontsize=9, loc="left")
    axC.set_xlabel("round", fontsize=8)
    axC.set_ylabel("objects", fontsize=8)

    # D: orthogonality by epoch in the round
    if ep:
        x = [e['epoch'] for e in ep]
        for key, lab, col, st in (('evidence_R', "evidence |corr| within class (0 = independent)", "#D55E00", '-'),
                                  ('orthogonality', "orthogonality index (1 = orthogonal)", "#0072B2", '--'),
                                  ('interference', "interference (0 = none)", "#009E73", ':')):
            y = [e.get(key) for e in ep]
            if any(v is not None for v in y):
                ln, = axD.plot(x, [float('nan') if v is None else v for v in y], st, lw=1.5, color=col, label=lab)
                keep(ln, ep, lambda e: log.describe_epoch(e))
        axD.legend(fontsize=7, frameon=False, loc="best")
    axD.set_title(f"Round {rnd}: evidence orthogonality and interference by epoch" if rnd else "Orthogonality",
                  fontsize=9, loc="left")
    axD.set_xlabel("epoch", fontsize=8)
    axD.set_ylabel("value", fontsize=8)

    from matplotlib.ticker import MaxNLocator
    # E: memory through the run
    track = log.memory_track()
    if track:
        x = list(range(1, len(track) + 1))
        scale, unit = (1024.0, "GB") if max(max((e['memory'].get(k) or 0) for k, *_ in MEMORY_SERIES)
                                           for e in track) >= 2048 else (1.0, "MB")
        for key, lab, col, st in MEMORY_SERIES:
            y = [e['memory'].get(key) for e in track]
            if any(v is not None for v in y):
                ln, = axE.plot(x, [float('nan') if v is None else v / scale for v in y], st, lw=1.5, color=col, label=lab)
                keep(ln, track, lambda e: log.describe_epoch(e))
        prev = None
        for i, e in enumerate(track):
            if e['round'] != prev and prev is not None:
                axE.axvline(i + 0.5, color="#BBBBBB", lw=0.6, ls=":")
            prev = e['round']
        axE.set_ylabel(f"memory ({unit})", fontsize=8)
        axE.legend(fontsize=7, frameon=False, loc="best")
    else:
        axE.text(0.5, 0.5, "no memory records in this log", ha="center", va="center", fontsize=8,
                 color="#777777", transform=axE.transAxes)
    axE.set_title("Memory through the run, epoch by epoch (dotted lines: new rounds)", fontsize=9, loc="left")
    axE.set_xlabel("epoch, counted over the whole run", fontsize=8)

    # F: peak memory per round
    rr_m = [r for r in rounds if log.round_peak(r)]
    if rr_m:
        peaks = [log.round_peak(r) for r in rr_m]
        scale, unit = (1024.0, "GB") if max(max(p.values()) for p in peaks) >= 2048 else (1.0, "MB")
        for key, lab, col, st in MEMORY_SERIES:
            if 'peak' in key:
                continue
            y = [p.get(key) for p in peaks]
            if any(v is not None for v in y):
                ln, = axF.plot(rr_m, [float('nan') if v is None else v / scale for v in y], 'o-', ms=3, lw=1.4,
                               color=col, label=f"{lab}, peak in round")
                keep(ln, [{'round': r} for r in rr_m], lambda q: _peak_text(log, q['round']))
        axF.set_ylabel(f"memory ({unit})", fontsize=8)
        axF.legend(fontsize=7, frameon=False, loc="best")
    axF.set_title("Peak memory in each round", fontsize=9, loc="left")
    axF.set_xlabel("round", fontsize=8)

    for ax in (axA, axB, axC, axD, axE, axF):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.tick_params(labelsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return rnd


def _peak_text(log, rnd):
    ntr, nrem = log.counts(rnd)
    pk = log.round_peak(rnd)
    t = f"Round {rnd}: largest values over its epochs\n" + "\n".join(
        f"{lab}: {_mb(pk[k])}" for k, lab, *_ in MEMORY_SERIES if k in pk and 'peak' not in k)
    if pk.get('peak_rss_mb'):
        t += f"\nprocess RAM peak since start: {_mb(pk['peak_rss_mb'])}"
    t += f"\nobjects: {sum(ntr.values()) if ntr else '?'} in training, {sum(nrem.values()) if nrem else '?'} remaining"
    return t


def _count_text(log, rnd, code):
    ntr, nrem = log.counts(rnd)
    t = f"Round {rnd}\n{log.name(code)}: {ntr.get(code, '?')} in training, {nrem.get(code, '?')} remaining"
    t += f"\nAll classes: {sum(ntr.values()) if ntr else '?'} in training, {sum(nrem.values()) if nrem else '?'} remaining"
    s = log.round_starts.get(rnd) or {}
    if s.get('time'):
        t += f"\n{s['time'].replace('T', ' ')}"
    return t


def header_text(log, path=None):
    m = log.meta
    parts = []
    if m.get('dataset'):
        parts.append(f"{m['dataset']}: {m.get('n_objects', '?'):,} objects" if isinstance(m.get('n_objects'), int)
                     else str(m['dataset']))
    if m.get('features'):
        parts.append(f"{len(m['features'])} features")
    if m.get('bins'):
        parts.append(f"{m['bins']} bins")
    if log.rounds:
        r = log.rounds[-1]
        parts.append(f"round {r['round']}" + (f"/{m['max_rounds']}" if m.get('max_rounds') else "")
                     + f": remaining-data accuracy {r.get('test_accuracy', float('nan')):.4f}")
    if log.best_round:
        parts.append(f"best round {log.best_round}")
    if log.finish:
        parts.append(f"finished ({log.finish.get('stop_reason', '')})")
    pk = log.peak_memory()
    if pk:
        parts.append(f"peak RAM {_mb(pk.get('peak_rss_mb', pk.get('rss_mb')))}"
                     + (f", GPU {_mb(pk['gpu_peak_mb'])}" if pk.get('gpu_peak_mb') is not None else ""))
    line1 = "   |   ".join(parts)
    started = m.get('started') or ''
    line2 = (f"started {str(started).replace('T', ' ')}   " if started else "") + log.machine_text()
    if path:
        line2 += f"\nlog: {path}"
    return line1 + "\n" + line2


# ==================================================================================================== HTML
def log_to_html(path, out=None, rnd=None):
    """An interactive HTML page (plotly) of a run log: the same four panels, with the statistics on hover.
    Works in a browser or in Colab/Jupyter (display with IPython.display.IFrame or adaptive_ctdbnn's AR.show)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    log = RunLog.read(path)
    rounds = log.round_numbers()
    rnd = rnd if rnd in rounds else (rounds[-1] if rounds else None)
    codes = log.class_codes()
    br = "<br>"
    fig = make_subplots(rows=2, cols=3, subplot_titles=(
        f"Round {rnd}: accuracy by epoch (training, leave-one-out)",
        "Accuracy on the remaining objects by round",
        "Memory through the run, epoch by epoch (MB)",
        "Objects per class: training (solid), remaining (dotted)",
        f"Round {rnd}: evidence orthogonality and interference",
        "Peak memory in each round (MB)"))
    ep = [e for e in log.epochs if e['round'] == rnd]
    for c in codes:
        col = log.colour(c)
        y = [(e.get('class_accuracy') or {}).get(c) for e in ep]
        if any(v is not None for v in y):
            fig.add_trace(go.Scatter(x=[e['epoch'] for e in ep], y=y, mode="lines", line=dict(color=col),
                                     name=log.name(c), legendgroup=c,
                                     hovertext=[log.describe_epoch(e, c).replace("\n", br) for e in ep],
                                     hoverinfo="text"), 1, 1)
        y = [(r.get('class_test_accuracy') or {}).get(c) for r in log.rounds]
        if any(v is not None for v in y):
            fig.add_trace(go.Scatter(x=[r['round'] for r in log.rounds], y=y, mode="lines+markers",
                                     line=dict(color=col), name=log.name(c), legendgroup=c, showlegend=False,
                                     hovertext=[log.describe_round(r, c).replace("\n", br) for r in log.rounds],
                                     hoverinfo="text"), 1, 2)
        rr = sorted(set(log.round_starts) | {r['round'] for r in log.rounds})
        for k, dash, lab in ((0, "solid", "training"), (1, "dot", "remaining")):
            y = [log.counts(q)[k].get(c) for q in rr]
            if any(y):
                fig.add_trace(go.Scatter(x=rr, y=y, mode="lines+markers", line=dict(color=col, dash=dash),
                                         name=f"{log.name(c)} {lab}", legendgroup=c, showlegend=False,
                                         hovertext=[_count_text(log, q, c).replace("\n", br) for q in rr],
                                         hoverinfo="text"), 2, 1)
    if ep:
        fig.add_trace(go.Scatter(x=[e['epoch'] for e in ep], y=[e['accuracy'] for e in ep], mode="lines",
                                 line=dict(color="#333333", dash="dash"), name="all classes",
                                 hovertext=[log.describe_epoch(e).replace("\n", br) for e in ep], hoverinfo="text"), 1, 1)
        for key, lab, col, dash in (('evidence_R', "evidence |corr|", "#D55E00", "solid"),
                                    ('orthogonality', "orthogonality index", "#0072B2", "dash"),
                                    ('interference', "interference", "#009E73", "dot")):
            y = [e.get(key) for e in ep]
            if any(v is not None for v in y):
                fig.add_trace(go.Scatter(x=[e['epoch'] for e in ep], y=y, mode="lines", line=dict(color=col, dash=dash),
                                         name=lab, hovertext=[log.describe_epoch(e).replace("\n", br) for e in ep],
                                         hoverinfo="text"), 2, 2)
    if log.rounds:
        fig.add_trace(go.Scatter(x=[r['round'] for r in log.rounds], y=[r.get('test_accuracy') for r in log.rounds],
                                 mode="lines+markers", line=dict(color="#333333", dash="dash"), name="all classes",
                                 showlegend=False,
                                 hovertext=[log.describe_round(r).replace("\n", br) for r in log.rounds],
                                 hoverinfo="text"), 1, 2)
    track = log.memory_track()
    for key, lab, col, st in MEMORY_SERIES:
        y = [e['memory'].get(key) for e in track]
        if any(v is not None for v in y):
            fig.add_trace(go.Scatter(x=list(range(1, len(track) + 1)), y=y, mode="lines",
                                     line=dict(color=col, dash="dot" if st == ':' else "solid"), name=lab,
                                     hovertext=[log.describe_epoch(e).replace("\n", br) for e in track],
                                     hoverinfo="text"), 1, 3)
    rr_m = [r for r in rounds if log.round_peak(r)]
    for key, lab, col, st in MEMORY_SERIES:
        if 'peak' in key:
            continue
        y = [log.round_peak(r).get(key) for r in rr_m]
        if any(v is not None for v in y):
            fig.add_trace(go.Scatter(x=rr_m, y=y, mode="lines+markers", line=dict(color=col), name=f"{lab}, round peak",
                                     showlegend=False, hovertext=[_peak_text(log, r).replace("\n", br) for r in rr_m],
                                     hoverinfo="text"), 2, 3)
    fig.update_yaxes(type="log", row=2, col=1)
    for (r_, c_), (xl, yl) in {(1, 1): ("epoch", "accuracy"), (1, 2): ("round", "accuracy"),
                               (2, 1): ("round", "objects"), (2, 2): ("epoch", "value"),
                               (1, 3): ("epoch over the whole run", "MB"), (2, 3): ("round", "MB")}.items():
        fig.update_xaxes(title_text=xl, row=r_, col=c_)
        fig.update_yaxes(title_text=yl, row=r_, col=c_)
    fig.update_layout(height=820, width=1500, template="simple_white", hovermode="closest",
                      title=dict(text=header_text(log).replace("\n", br), font=dict(size=12), x=0.01),
                      margin=dict(t=110))
    out = out or (path + ".html")
    fig.write_html(out, include_plotlyjs="cdn")
    return out


# ==================================================================================================== window
class TrainingMonitor:
    """A Tk window with the four panels of a run log, redrawn while the file grows; the mouse over a point
    shows its statistics. follow(path) watches a log; open_log() asks for one."""

    def __init__(self, master=None, path=None, follow=True, poll_ms=800):
        import tkinter as tk
        from tkinter import ttk
        import matplotlib
        matplotlib.use("TkAgg", force=False)
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        self.tk, self.ttk = tk, ttk
        self.win = tk.Toplevel(master) if master is not None else tk.Tk()
        self.win.title("📈 CT-DBNN training monitor")
        self.win.geometry("1500x880")
        self.poll_ms = poll_ms
        self.path, self._fh, self._buf = None, None, ""
        self.log = RunLog()
        self.closed = False
        self._last_draw, self._dirty = 0.0, False
        self.round_var = tk.StringVar(value="latest")

        top = ttk.Frame(self.win, padding=(8, 6))
        top.pack(fill=tk.X)
        ttk.Button(top, text="📂 Open log…", command=self.open_log).pack(side=tk.LEFT)
        ttk.Label(top, text="   Epochs of round:").pack(side=tk.LEFT)
        self.round_box = ttk.Combobox(top, textvariable=self.round_var, width=8, state="readonly", values=["latest"])
        self.round_box.pack(side=tk.LEFT)
        self.round_box.bind("<<ComboboxSelected>>", lambda e: self.redraw(force=True))
        ttk.Button(top, text="🌐 Interactive HTML", command=self.save_html).pack(side=tk.RIGHT)
        ttk.Button(top, text="🖼 Save picture", command=self.save_png).pack(side=tk.RIGHT, padx=4)
        ttk.Button(top, text="💾 Statistics (CSV)", command=self.save_csv).pack(side=tk.RIGHT)
        self.header = ttk.Label(self.win, text="No log yet: training writes one, or open a saved log.",
                                justify=tk.LEFT, padding=(10, 2), font=("TkDefaultFont", 9))
        self.header.pack(fill=tk.X)

        self.fig = Figure(figsize=(14.5, 7.6), dpi=96)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.win)
        tb = NavigationToolbar2Tk(self.canvas, self.win, pack_toolbar=False)
        tb.update()
        tb.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._hover = []
        self._annot = None
        self.canvas.mpl_connect("motion_notify_event", self._on_move)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.redraw(force=True)
        if path:
            self.follow(path) if follow else self.load(path)

    # ------------------------------------------------------------------ files
    def load(self, path):
        self.path = path
        self.log = RunLog.read(path)
        self._fh = None
        self.redraw(force=True)

    def follow(self, path):
        """Read the log and keep reading what is appended (a run in progress)."""
        self.path, self.log, self._buf = path, RunLog(), ""
        try:
            self._fh = open(path, encoding='utf-8', errors='replace')
        except OSError:
            self._fh = None
        self._poll()

    def _poll(self):
        if self.closed:
            return
        changed = False
        if self._fh is not None:
            chunk = self._fh.read()
            if chunk:
                self._buf += chunk
                *lines, self._buf = self._buf.split("\n")
                for ln in lines:
                    changed |= bool(self.log.feed(ln))
        if changed:
            self._dirty = True
        if self._dirty and time.time() - self._last_draw > 0.6:
            self.redraw()
        self.win.after(self.poll_ms, self._poll)

    def poll_now(self):
        """Read new lines now (the GUI calls this between epochs, when Tk timers may not run)."""
        if not self.closed and self._fh is not None:
            chunk = self._fh.read()
            if chunk:
                self._buf += chunk
                *lines, self._buf = self._buf.split("\n")
                if any(self.log.feed(ln) for ln in lines):
                    self._dirty = True
            if self._dirty and time.time() - self._last_draw > 0.6:
                self.redraw()

    def open_log(self):
        from tkinter import filedialog
        p = filedialog.askopenfilename(parent=self.win, title="Open a training log",
                                       initialdir="logs" if os.path.isdir("logs") else ".",
                                       filetypes=[("Logs", "*.log *.txt"), ("All files", "*.*")])
        if p:
            self.follow(p)

    # ------------------------------------------------------------------ drawing
    def redraw(self, force=False):
        if self.closed:
            return
        rounds = self.log.round_numbers()
        self.round_box['values'] = ["latest"] + [str(r) for r in rounds]
        sel = self.round_var.get()
        rnd = int(sel) if sel.isdigit() else None
        self._hover = []
        self._annot = None
        draw(self.fig, self.log, rnd, self._hover)
        txt = header_text(self.log, self.path)
        if not self.log.has_stats and self.log.rounds:
            txt += "\n(an older log without 📈 STATS lines: overall values only, no per-class accuracy)"
        self.header.config(text=txt)
        self.canvas.draw_idle()
        self._last_draw, self._dirty = time.time(), False

    def _on_move(self, ev):
        if ev.inaxes is None:
            if self._annot is not None and self._annot.get_visible():
                self._annot.set_visible(False)
                self.canvas.draw_idle()
            return
        best = None
        for line, recs, describe in self._hover:
            if line.axes is not ev.inaxes:
                continue
            xs, ys = line.get_xdata(), line.get_ydata()
            for k, (x, y) in enumerate(zip(xs, ys)):
                if y != y:          # NaN
                    continue
                px, py = ev.inaxes.transData.transform((x, y))
                d = (px - ev.x) ** 2 + (py - ev.y) ** 2
                if d < 144 and (best is None or d < best[0]):
                    best = (d, line, recs[k] if k < len(recs) else None, describe, x, y)
        if best is None or best[2] is None:
            if self._annot is not None and self._annot.get_visible():
                self._annot.set_visible(False)
                self.canvas.draw_idle()
            return
        _, line, rec, describe, x, y = best
        text = describe(rec)
        if self.log.machine_text():
            text += "\n" + self.log.machine_text()
        if self._annot is None or self._annot.axes is not ev.inaxes:
            if self._annot is not None:
                self._annot.remove()
            self._annot = ev.inaxes.annotate("", xy=(0, 0), xytext=(12, 12), textcoords="offset points",
                                             fontsize=7, bbox=dict(boxstyle="round", fc="#FFFFF0", ec="#888888"),
                                             zorder=10)
        ax = ev.inaxes
        right = ev.x > (ax.bbox.x0 + ax.bbox.x1) / 2
        top = ev.y > (ax.bbox.y0 + ax.bbox.y1) / 2
        self._annot.set_position((-12 if right else 12, -12 if top else 12))
        self._annot.set_ha("right" if right else "left")
        self._annot.set_va("top" if top else "bottom")
        self._annot.xy = (x, y)
        self._annot.set_text(text)
        self._annot.set_visible(True)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ saving
    def save_png(self):
        from tkinter import filedialog
        p = filedialog.asksaveasfilename(parent=self.win, defaultextension=".png",
                                         initialfile=os.path.basename(self.path or "training") + ".png")
        if p:
            self.fig.savefig(p, dpi=160)

    def save_html(self):
        if not self.path:
            return
        sel = self.round_var.get()
        out = log_to_html(self.path, rnd=int(sel) if sel.isdigit() else None)
        open_page(out)

    def save_csv(self):
        from tkinter import filedialog
        import csv
        p = filedialog.asksaveasfilename(parent=self.win, defaultextension=".csv",
                                         initialfile=os.path.basename(self.path or "training") + "_epochs.csv")
        if not p:
            return
        codes = self.log.class_codes()
        base = os.path.splitext(p)[0].replace("_epochs", "")
        with open(base + "_epochs.csv", "w", newline="") as f:
            w = csv.writer(f)
            mkeys = sorted({k for e in self.log.epochs for k in (e.get('memory') or {})})
            w.writerow(["time", "round", "epoch", "accuracy", "interference", "orthogonality", "evidence_R"]
                       + [f"accuracy_{self.log.name(c)}" for c in codes] + mkeys)
            for e in self.log.epochs:
                ca, mem = e.get('class_accuracy') or {}, e.get('memory') or {}
                w.writerow([e.get('time', ''), e['round'], e['epoch'], e.get('accuracy'), e.get('interference'),
                            e.get('orthogonality'), e.get('evidence_R')] + [ca.get(c) for c in codes]
                           + [mem.get(k) for k in mkeys])
        with open(base + "_rounds.csv", "w", newline="") as f:
            w = csv.writer(f)
            pkeys = sorted({k for r in self.log.rounds for k in self.log.round_peak(r['round'])})
            w.writerow(["time", "round", "train_accuracy", "test_accuracy", "best"]
                       + [f"test_accuracy_{self.log.name(c)}" for c in codes]
                       + [f"n_train_{self.log.name(c)}" for c in codes] + [f"n_remaining_{self.log.name(c)}" for c in codes]
                       + [f"round_max_{k}" for k in pkeys])
            for r in self.log.rounds:
                ntr, nre = self.log.counts(r['round'])
                cta = r.get('class_test_accuracy') or {}
                w.writerow([r.get('time', ''), r['round'], r.get('train_accuracy'), r.get('test_accuracy'),
                            r['round'] == self.log.best_round] + [cta.get(c) for c in codes]
                           + [ntr.get(c) for c in codes] + [nre.get(c) for c in codes]
                           + [self.log.round_peak(r['round']).get(k) for k in pkeys])
        with open(base + "_machine.json", "w") as f:
            json.dump({'machine': self.log.meta.get('machine') or self.log.meta.get('machine_text'),
                       'started': self.log.meta.get('started'), 'log': self.path}, f, indent=1)

    def close(self):
        self.closed = True
        try:
            if self._fh:
                self._fh.close()
        except Exception:
            pass
        self.win.destroy()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print(__doc__)
        sys.exit(0)
    if "--window" in sys.argv:
        m = TrainingMonitor(path=args[0])
        m.win.mainloop()
    else:
        out = log_to_html(args[0])
        print(f"📈 {out}")
        try:
            open_page(out)
        except Exception:
            pass
