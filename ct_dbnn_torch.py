"""
ct_dbnn_torch.py: PyTorch backend for CT-DBNN.

TorchCTDBNN is the same model as ct_dbnn.ParallelCTDBNN, with the same API, the same saved-model format
and the same results; only the heavy steps run in PyTorch, on the GPU when one is present:

  * scoring (every prediction, and every evaluation inside training): the evidence
    log P(cell|k) + log W of all ordered feature pairs is gathered from one lookup table and summed,
    in batches sized for the device;
  * the DBNN boost of one epoch: each misclassified sample adds g (1 - P_t / P_q) to the weights of its
    cells for the true class. The increments use the previous epoch's posteriors, so they commute and
    the whole epoch is one scatter-add.

Inherited unchanged (fast enough on the CPU, or order-dependent): likelihood counting (compiled with
Numba), preprocessing and label maps, the evidence-orthogonality and contamination measurements, the
rotation of learned class vectors, saving and loading. A model trained here loads in ParallelCTDBNN and
vice versa.

Use:
    from ct_dbnn_torch import TorchCTDBNN
    m = TorchCTDBNN({'torch_device': 'auto'})          # 'cuda', 'cuda:1', 'mps', 'cpu' or 'auto'
or, in the adaptive wrapper:  adaptive_ctdbnn.py --backend torch   (or the Backend choice in the GUI).

Precision: float64 by default, so results agree with the Numba path to round-off. 'torch_dtype':
'float32' is faster on most GPUs (log-evidence sums are well within float32 range). Apple's MPS has no
float64, so it uses float32 there.
"""
__version__ = "2027.01.01.1"

import time
import numpy as np
import torch

import ct_dbnn
from ct_dbnn import ParallelCTDBNN, overlap_table


def pick_device(pref="auto"):
    """'auto': the first CUDA GPU, else Apple MPS, else the CPU."""
    if pref in (None, "", "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


def gpu_available():
    mps = getattr(torch.backends, "mps", None)
    return torch.cuda.is_available() or (mps is not None and mps.is_available())


class TorchCTDBNN(ParallelCTDBNN):
    """ParallelCTDBNN with scoring and boosting in PyTorch (GPU when present)."""

    def __init__(self, config=None):
        super().__init__(config)
        self.config["backend"] = "torch"
        self.config.setdefault("torch_device", "auto")
        self.config.setdefault("torch_dtype", "float64")
        self.config.setdefault("torch_batch_elements", 40_000_000)   # gathered evidence values per batch
        self._init_torch()

    # ------------------------------------------------------------------ device
    def _init_torch(self):
        self.device = pick_device(self.config.get("torch_device", "auto"))
        dt = str(self.config.get("torch_dtype", "float64"))
        if self.device.type == "mps" and dt == "float64":
            dt = "float32"                       # MPS has no float64
        self.tdtype = torch.float64 if dt == "float64" else torch.float32
        name = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else self.device.type
        print(f"🔥 PyTorch backend: {name}, {dt} (torch {torch.__version__})")

    def load_model(self, filepath):
        super().load_model(filepath)
        self.config["backend"] = "torch"
        for k, v in {"torch_device": "auto", "torch_dtype": "float64", "torch_batch_elements": 40_000_000}.items():
            self.config.setdefault(k, v)
        self._init_torch()

    def _t(self, a, dtype=None):
        return torch.as_tensor(np.ascontiguousarray(a), device=self.device, dtype=dtype or self.tdtype)

    # ------------------------------------------------------------------ scoring
    def _evidence_table(self):
        """E[i, b, l, b', k] = log L + log W of every cell (0 where either factor is not positive),
        exactly as the Numba kernels compute it, and the log prior (applied once)."""
        K = self.outnodes
        mode, norm, logprior = self._likelihood_terms()
        G = self._t(self.global_anti_net)
        C = G[..., 1:K + 1]
        if mode == 1:                                             # P(cell | k), per-pair class counts
            nrm = self._t(norm[:, :, 1:K + 1])                    # (n+2, n+2, K)
            L = C / nrm[:, None, :, None, :]
        else:                                                     # P(k | cell)
            tot = G[..., 0:1]
            L = torch.where(tot > 0, C / torch.where(tot > 0, tot, torch.ones_like(tot)),
                            torch.full_like(C, 1.0 / K))
        W = self._t(self.anti_wts[..., 1:K + 1])
        ok = (L > 0) & (W > 0)
        tiny = torch.finfo(self.tdtype).tiny
        E = torch.where(ok, torch.log(L.clamp_min(tiny)) + torch.log(W.clamp_min(tiny)), torch.zeros_like(L))
        return E, self._t(logprior)

    def _torch_scores(self, features_norm, bins, Gtab=None):
        """Posterior probabilities, and the summed |direct| and |cross-class| score terms.
        Gtab[i, l, j, k] = Re<u_ilj, u_ilk> (None or orthonormal: the plain DBNN product)."""
        n, K = self.innodes, self.outnodes
        S = len(features_norm)
        if S == 0:
            return np.zeros((0, K)), 0.0, 0.0
        E, logprior = self._evidence_table()
        miss = float(self.config["missing_value_placeholder"])
        ii, ll = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        I = torch.as_tensor(ii.ravel(), device=self.device)
        Lx = torch.as_tensor(ll.ravel(), device=self.device)
        P = n * n
        identity = Gtab is None or np.allclose(Gtab[1:n + 1, 1:n + 1], np.eye(K), atol=1e-12)
        if not identity:
            Gp = self._t(Gtab[1:n + 1, 1:n + 1].reshape(P, K, K))      # [pair, j, k]
            A = Gp.abs()
            diag = torch.diagonal(A, dim1=1, dim2=2)                    # (P, K): |G[k, k]|
            off = A.sum(dim=1) - diag                                   # (P, K): sum over j != k of |G[j, k]|
        batch = max(1, int(self.config.get("torch_batch_elements", 40_000_000) // (P * K)))
        probs = np.empty((S, K))
        direct = cross = 0.0
        with torch.no_grad():
            for a in range(0, S, batch):
                fn = self._t(features_norm[a:a + batch])
                b = torch.as_tensor(np.ascontiguousarray(bins[a:a + batch]), device=self.device, dtype=torch.long)
                obs = fn != miss                                           # (B, n)
                e = E[I + 1, b[:, I] + 1, Lx + 1, b[:, Lx] + 1]           # (B, P, K)
                e = e * (obs[:, I] & obs[:, Lx]).unsqueeze(-1).to(e.dtype)
                ae = e.abs()
                if identity:
                    scores = e.sum(dim=1)
                    direct += float(ae.sum())
                else:
                    scores = torch.einsum("bpk,pjk->bj", e, Gp)
                    direct += float((ae * diag).sum())
                    cross += float((ae * off).sum())
                scores = scores + logprior
                probs[a:a + batch] = torch.softmax(scores, dim=1).to(torch.float64).cpu().numpy()
        return probs, direct, cross

    def _complex_eval(self, features_norm, bins=None):
        """Probabilities plus interference ratio = |cross-talk| / (|direct| + |cross-talk|)."""
        if bins is None:
            bins = self._find_closest_bins_batch(features_norm)
        Gtab = np.ascontiguousarray(overlap_table(self.class_vectors, self.outnodes).real)
        probs, d, c = self._torch_scores(features_norm, bins, Gtab)
        self._mask_empty_classes(probs)
        denom = d + c
        return probs, (c / denom if denom > 0 else 0.0)

    def _predict_proba_batch(self, features_norm, bins=None):
        if bins is None:
            bins = self._find_closest_bins_batch(features_norm)
        self._ensure_class_vectors()
        if self._use_complex_path():
            return self._complex_eval(features_norm, bins)[0]
        return self._mask_empty_classes(self._torch_scores(features_norm, bins, None)[0])   # magnitude-only path

    # ------------------------------------------------------------------ training
    def _boost_epoch(self, features_norm, bins, true_k, probs, missing, gain, rate, learn, min_w):
        """DBNN boost of one epoch as a single scatter-add (increments commute: they depend only on the
        previous epoch's posteriors). Learned class vectors rotate in an order-dependent way: Numba."""
        if learn:
            return super()._boost_epoch(features_norm, bins, true_k, probs, missing, gain, rate, learn, min_w)
        n, K = self.innodes, self.outnodes
        R2 = self.anti_wts.shape[1]
        t = np.asarray(true_k, dtype=np.int64)
        valid = t >= 1
        q = np.argmax(probs, axis=1) + 1                     # first maximum, as in the Numba kernel
        pq = probs.max(axis=1)
        pt = np.where(valid, probs[np.arange(len(t)), np.clip(t - 1, 0, K - 1)], 0.0)
        mis = valid & (q != t)
        if not mis.any():
            return 0
        delta = np.where(pq > 0, gain * (1.0 - pt / np.where(pq > 0, pq, 1.0)), gain)[mis]
        fn, bs, tk = features_norm[mis], bins[mis], t[mis]
        dev = self.device if self.device.type != "mps" else torch.device("cpu")   # weights stay float64
        f64 = torch.float64
        with torch.no_grad():
            obs = torch.as_tensor(fn != missing, device=dev)
            b = torch.as_tensor(np.ascontiguousarray(bs), device=dev, dtype=torch.long)
            ii, ll = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            I = torch.as_tensor(ii.ravel(), device=dev)
            Lx = torch.as_tensor(ll.ravel(), device=dev)
            kk = torch.as_tensor(tk, device=dev).unsqueeze(1)
            flat = (((((I + 1) * R2 + b[:, I] + 1) * (n + 2) + (Lx + 1)) * R2 + b[:, Lx] + 1) * (K + 2) + kk)
            vals = torch.as_tensor(delta, device=dev, dtype=f64).unsqueeze(1) * (obs[:, I] & obs[:, Lx]).to(f64)
            W = torch.as_tensor(self.anti_wts, device=dev, dtype=f64).reshape(-1)
            W.index_add_(0, flat.reshape(-1), vals.reshape(-1))
            np.copyto(self.anti_wts, W.reshape(self.anti_wts.shape).cpu().numpy())
        return int(mis.sum())

