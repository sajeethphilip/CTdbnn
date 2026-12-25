"""
image_features.py: image -> low-dimensional feature table for CT-DBNN, as an alternative to cdbnn's autoencoder.

Two extractors, each usable without labels (and able to use labels where they exist):

  pretrained   a frozen network trained elsewhere: DINOv2 (self-supervised on 142 M images; falls back to an
               ImageNet ResNet if DINOv2 cannot be downloaded). Nothing is trained here.
  vicreg       a small CNN trained on your own images by VICReg self-supervision: two random views of every
               image must give the same embedding, while each embedding dimension keeps its variance and the
               dimensions stay uncorrelated (the last point suits CT-DBNN's conditional independence). With
               labels, a supervised contrastive term also pulls images of one class together (labels may be
               partial: -1 or None = unlabelled).

Both end with a reduction to a few features: PCA with whitening (decorrelated, unit variance; no labels), or
PCA then linear discriminant analysis (uses labels; K-1 directions that separate the classes).

Morphology (preset="morphology", e.g. spirals against rings in galaxies):
  - the image is stretched with asinh, so that faint arms and rings count as much as the bright centre;
  - it is taken in luminance (grey), so that colour does not stand in for shape;
  - training views are rotated by any angle and mirrored, and zoomed only slightly around the centre, so the
    network learns what a spiral or a ring is, not which way it points or where it sits;
  - embeddings are averaged over 8 rotations and their mirror images, so the features do not depend on the
    orientation;
  - rotation-invariant morphology descriptors are added beside the learned features: concentration,
    asymmetry, ellipticity, ring contrast in the radial profile, the strength of the m = 1, 2, 3 azimuthal
    Fourier modes, and how the m = 2 phase winds with log radius (spiral arms wind, rings and ellipticals do
    not). They need no training and are readable: a ring shows as a bump in the radial profile with little
    m = 2 power, a spiral as strong m = 2 power whose phase winds.
"""
__version__ = "2026.12.24.5"

import os
import time

import numpy as np
import pandas as pd

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp", ".npy", ".fits", ".fit", ".fts")

PRESETS = {
    # digits, letters, products, faces: orientation matters, so no rotation or mirroring
    "general": dict(rotate=False, flip=False, scale=(0.75, 1.0), shift=0.10, stretch=None, gray=False,
                    tta=1, descriptors=False),
    # galaxies, cells, particles: the shape matters, not its orientation, position or colour
    "morphology": dict(rotate=True, flip=True, scale=(0.80, 1.0), shift=0.04, stretch="asinh", gray=True,
                       tta=8, descriptors=True),
}


def _log(msg, log):
    if log is not None:
        log(msg)


# ------------------------------------------------------------------------------------------------ images
def read_image_folder(image_dir, size=None, log=print):
    """Images in class-named sub-folders (image_dir/<class>/...) -> (images float32 N x H x W x C in 0..1,
    class names per image, file paths). Images of different sizes are resized to `size` (default: the
    most common size)."""
    from PIL import Image
    root = os.path.join(image_dir, "train") if os.path.isdir(os.path.join(image_dir, "train")) else image_dir
    items = []
    for d in sorted(os.listdir(root)):
        full = os.path.join(root, d)
        if os.path.isdir(full) and not d.startswith("."):
            for dp, _, files in os.walk(full):
                for f in sorted(files):
                    if f.lower().endswith(IMAGE_EXT):
                        items.append((os.path.join(dp, f), d))
    if not items:
        raise ValueError(f"no images in class sub-folders of {root}")
    arrays, keep = [], []
    for p, c in items:
        try:
            if p.lower().endswith(".npy"):
                a = np.load(p).astype(np.float32)
            elif p.lower().endswith((".fits", ".fit", ".fts")):
                from astropy.io import fits
                a = np.asarray(fits.getdata(p), np.float32)
                a = a if a.ndim == 2 else a[0]
            else:
                im = Image.open(p)
                a = np.asarray(im.convert("RGB") if im.mode not in ("L", "I;16", "I", "F") else im, np.float32)
            a = np.nan_to_num(a)
            lo, hi = np.percentile(a, [0.5, 99.9]) if a.max() > 255 or a.min() < 0 else (0.0, 255.0)
            a = np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1)
            if a.ndim == 2:
                a = a[..., None]
            arrays.append(a); keep.append((p, c))
        except Exception as e:
            _log(f"   skipped {p}: {e}", log)
    shapes = pd.Series([a.shape[:2] for a in arrays]).value_counts()
    if size is None:
        size = shapes.index[0]
    size = (size, size) if np.isscalar(size) else tuple(size)
    ch = max(a.shape[2] for a in arrays)
    out = np.zeros((len(arrays), size[0], size[1], ch), np.float32)
    for i, a in enumerate(arrays):
        if a.shape[2] != ch:
            a = np.repeat(a, ch, axis=2)
        if a.shape[:2] != size:
            a = np.stack([np.asarray(Image.fromarray(a[..., k]).resize(size[::-1], Image.BILINEAR))
                          for k in range(ch)], axis=2)
        out[i] = a
    _log(f"read {len(out):,} images ({size[0]}x{size[1]}, {ch} channel{'s' * (ch > 1)}) in "
         f"{len(set(c for _, c in keep))} classes", log)
    return out, np.array([c for _, c in keep]), [p for p, _ in keep]


def as_float_images(imgs):
    """uint8 (N,H,W) / (N,H,W,C) or float arrays -> float32 N x H x W x C in 0..1."""
    x = np.asarray(imgs)
    x = x.astype(np.float32) / (255.0 if x.dtype == np.uint8 or x.max() > 1.5 else 1.0)
    return x[..., None] if x.ndim == 3 else x


def _prepare(imgs, cfg):
    """float images -> torch tensor N x C x H x W after the preset's stretch and grey conversion."""
    import torch
    x = as_float_images(imgs)
    if cfg["gray"] and x.shape[-1] == 3:
        x = (x @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    if cfg["stretch"] == "asinh":
        # per image: subtract the background (median of the border), asinh stretch, scale to 0..1
        b = np.concatenate([x[:, :2].reshape(len(x), -1), x[:, -2:].reshape(len(x), -1),
                            x[:, :, :2].reshape(len(x), -1), x[:, :, -2:].reshape(len(x), -1)], 1)
        bg = np.median(b, 1)[:, None, None, None]
        y = np.clip(x - bg, 0, None)
        sc = np.percentile(y.reshape(len(y), -1), 99.5, axis=1)[:, None, None, None] + 1e-6
        y = np.arcsinh(10 * y / sc) / np.arcsinh(10)
        x = np.clip(y, 0, 1).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


def _affine(x, angle, flip, scale, tx, ty):
    """Rotate (radians), mirror (flip = -1), zoom (scale < 1 zooms in) and shift a batch N x C x H x W."""
    import torch
    import torch.nn.functional as F
    c, s = torch.cos(angle) * scale, torch.sin(angle) * scale
    theta = torch.stack([torch.stack([c * flip, -s, tx], 1), torch.stack([s * flip, c, ty], 1)], 1)
    grid = F.affine_grid(theta.float(), list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def _augment(x, cfg, gen):
    import torch
    n = len(x)
    u = lambda: torch.rand(n, generator=gen)
    angle = (u() * 2 * np.pi) if cfg["rotate"] else torch.zeros(n)
    flip = torch.where(u() < 0.5, -1.0, 1.0) if cfg["flip"] else torch.ones(n)
    lo, hi = cfg["scale"]
    scale = lo + (hi - lo) * u()
    tx, ty = (u() * 2 - 1) * cfg["shift"] * 2, (u() * 2 - 1) * cfg["shift"] * 2
    y = _affine(x, angle, flip, scale, tx, ty)
    y = y * (0.8 + 0.4 * u()).view(-1, 1, 1, 1) + (u() * 0.1 - 0.05).view(-1, 1, 1, 1)   # brightness, offset
    y = y + 0.02 * torch.randn(y.shape, generator=gen)                                     # noise
    return y.clamp(0, 1)


def _tta_views(x, cfg):
    """The views whose embeddings are averaged: 1, or k rotations and their mirror images."""
    import torch
    k = cfg["tta"]
    if k <= 1:
        return [x]
    n = len(x)
    views = []
    for j in range(k):
        a = torch.full((n,), 2 * np.pi * j / k)
        for f in ([1.0, -1.0] if cfg["flip"] else [1.0]):
            views.append(_affine(x, a, torch.full((n,), f), torch.ones(n), torch.zeros(n), torch.zeros(n)))
    return views


# ------------------------------------------------------------------------------------------------ pretrained
def _load_pretrained(name, log):
    """(model, input size, mean, std, name used). DINOv2 from torch.hub, else torchvision ResNets."""
    import torch
    import torch.nn as nn
    tried = []
    order = [name] + [m for m in ("dinov2_vits14", "resnet50", "resnet18") if m != name]
    for m in order:
        try:
            if m.startswith("dinov2"):
                net = torch.hub.load("facebookresearch/dinov2", m, verbose=False)
                return net, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), m
            import torchvision
            w = {"resnet50": "IMAGENET1K_V2", "resnet18": "IMAGENET1K_V1"}[m]
            net = getattr(torchvision.models, m)(weights=w)
            net.fc = nn.Identity()
            return net, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), m
        except Exception as e:
            tried.append(f"{m}: {type(e).__name__}: {str(e)[:120]}")
            _log(f"   {m} not available ({type(e).__name__}); trying the next network", log)
    raise RuntimeError("no pretrained network could be loaded (the weights must be downloaded once, from "
                       "github.com / dl.fbaipublicfiles.com for DINOv2 or download.pytorch.org for ResNets):\n  "
                       + "\n  ".join(tried))


def pretrained_embeddings(imgs, preset="general", network="dinov2_vits14", batch=64, device=None, log=print):
    """Frozen pretrained network -> one embedding per image (averaged over rotations for 'morphology')."""
    import torch
    import torch.nn.functional as F
    cfg = PRESETS[preset] if isinstance(preset, str) else preset
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    net, size, mean, std, used = _load_pretrained(network, log)
    net = net.to(device).eval()
    x = _prepare(imgs, cfg)
    mean = torch.tensor(mean).view(1, 3, 1, 1)
    std = torch.tensor(std).view(1, 3, 1, 1)
    out = []
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(x), batch):
            xb = x[s:s + batch]
            acc = 0
            views = _tta_views(xb, cfg)
            for v in views:
                v = v.repeat(1, 3, 1, 1) if v.shape[1] == 1 else v
                v = F.interpolate(v, size=(size, size), mode="bilinear", align_corners=False)
                acc = acc + net(((v - mean) / std).to(device)).float().cpu()
            out.append((acc / len(views)).numpy())
            if s // batch % 10 == 0:
                _log(f"   {used}: {min(s + batch, len(x)):,}/{len(x):,} images ({time.time() - t0:.0f} s)", log)
    E = np.concatenate(out)
    _log(f"{used} embeddings: {E.shape[1]} numbers per image, {len(views)} view(s) averaged", log)
    return E, used


# ------------------------------------------------------------------------------------------------ VICReg
def _encoder(in_ch, width=32):
    import torch.nn as nn

    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
    w = width
    return nn.Sequential(*block(in_ch, w), *block(w, 2 * w), *block(2 * w, 4 * w), *block(4 * w, 8 * w),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten())


def _vicreg_loss(z1, z2, sim=25.0, var=25.0, cov=1.0):
    import torch
    import torch.nn.functional as F
    inv = F.mse_loss(z1, z2)
    z1 = z1 - z1.mean(0)
    z2 = z2 - z2.mean(0)
    std1, std2 = torch.sqrt(z1.var(0) + 1e-4), torch.sqrt(z2.var(0) + 1e-4)
    v = torch.mean(F.relu(1 - std1)) / 2 + torch.mean(F.relu(1 - std2)) / 2
    n, d = z1.shape
    c1, c2 = (z1.T @ z1) / (n - 1), (z2.T @ z2) / (n - 1)
    off = lambda c: (c - torch.diag(torch.diag(c))).pow(2).sum() / d
    return sim * inv + var * v + cov * (off(c1) + off(c2))


def _supcon_loss(h, y, tau=0.2):
    """Supervised contrastive loss on the labelled images of a batch (y >= 0)."""
    import torch
    import torch.nn.functional as F
    m = y >= 0
    if m.sum() < 2:
        return h.sum() * 0
    h, y = F.normalize(h[m], dim=1), y[m]
    s = h @ h.T / tau
    eye = torch.eye(len(y), dtype=torch.bool, device=h.device)
    s = s.masked_fill(eye, -1e9)
    pos = (y[:, None] == y[None, :]) & ~eye
    logp = s - torch.logsumexp(s, 1, keepdim=True)
    has = pos.sum(1) > 0
    if not has.any():
        return h.sum() * 0
    return -((logp * pos).sum(1)[has] / pos.sum(1)[has]).mean()


def vicreg_embeddings(imgs, labels=None, preset="general", epochs=None, size=64, width=32, batch=128,
                      supervised_weight=1.0, lr=2e-3, device=None, seed=0, log=print):
    """Train a small CNN on these images by VICReg (plus supervised contrast where labels are given) and
    return one embedding per image (averaged over rotations for 'morphology'). labels: None, or one class
    index per image with -1 for unlabelled images."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    cfg = PRESETS[preset] if isinstance(preset, str) else preset
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    epochs = epochs or (100 if device == "cuda" else 40)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    x = _prepare(imgs, cfg)
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False) if x.shape[-1] != size else x
    y = torch.full((len(x),), -1, dtype=torch.long) if labels is None else torch.as_tensor(
        np.where(pd.isna(labels), -1, labels).astype(int))
    enc = _encoder(x.shape[1], width).to(device)
    d = 8 * width
    proj = nn.Sequential(nn.Linear(d, 4 * d), nn.BatchNorm1d(4 * d), nn.ReLU(inplace=True),
                         nn.Linear(4 * d, 4 * d)).to(device)
    params = list(enc.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    steps = epochs * max(1, len(x) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    use_sup = labels is not None and (y >= 0).sum() > 1 and supervised_weight > 0
    _log(f"VICReg: {len(x):,} images at {size}x{size}, {epochs} epochs on {device}" +
         (f", supervised contrast on {(y >= 0).sum():,} labelled images" if use_sup else ", no labels used"), log)
    t0 = time.time()
    for ep in range(epochs):
        enc.train(); proj.train()
        perm = torch.randperm(len(x), generator=gen)
        tot = 0.0
        for s in range(0, len(x) - batch + 1 if len(x) >= batch else 1, batch):
            idx = perm[s:s + batch]
            xb = x[idx]
            v1, v2 = _augment(xb, cfg, gen).to(device), _augment(xb, cfg, gen).to(device)
            h1, h2 = enc(v1), enc(v2)
            loss = _vicreg_loss(proj(h1), proj(h2))
            if use_sup:
                yb = y[idx].to(device)
                loss = loss + supervised_weight * 10 * 0.5 * (_supcon_loss(h1, yb) + _supcon_loss(h2, yb))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss)
        if ep == 0 or (ep + 1) % max(1, epochs // 10) == 0:
            _log(f"   epoch {ep + 1}/{epochs}: loss {tot / max(1, len(x) // batch):.3f} ({time.time() - t0:.0f} s)", log)
    enc.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(x), 256):
            views = _tta_views(x[s:s + 256], cfg)
            out.append((sum(enc(v.to(device)).cpu() for v in views) / len(views)).numpy())
    E = np.concatenate(out)
    _log(f"VICReg embeddings: {E.shape[1]} numbers per image, {len(views)} view(s) averaged", log)
    return E


# ------------------------------------------------------------------------------------------------ morphology
MORPHOLOGY_NAMES = ["concentration", "asymmetry", "ellipticity", "ring_contrast", "ring_radius",
                    "m1_power", "m2_power", "m3_power", "m2_winding", "m2_coherence", "bar_strength"]


def morphology_descriptors(imgs, n_r=24, n_a=64, preset="morphology"):
    """Rotation-invariant shape numbers per image, from the image in polar coordinates about its light-weighted
    centre (after the preset's stretch, in grey):
      concentration  5 log10(r80 / r20), from the growth curve
      asymmetry      sum |I - I rotated 180 deg| / sum I
      ellipticity    1 - b/a from the second moments
      ring_contrast  height of the largest bump of the radial profile above the lowest point inside it,
                     relative to the profile's mean (a ring: large; a bulge + disc: about 0)
      ring_radius    where that bump is, as a fraction of the image radius
      m1..m3_power   power of the m = 1, 2, 3 azimuthal Fourier modes relative to m = 0, light-weighted
                     over the radii (lopsidedness, two-armed spirals and bars, three-armed patterns)
      m2_winding     |d phase(m=2) / d ln r| from a light-weighted fit: spiral arms wind (large), bars,
                     rings and ellipticals do not (about 0)
      m2_coherence   how well one straight line fits phase against ln r (1 = a clean logarithmic spiral)
      bar_strength   m = 2 power inside 35 % of the radius (a bar is a strong inner m = 2 mode)"""
    import torch
    import torch.nn.functional as F
    cfg = dict(PRESETS[preset]); cfg["gray"] = True
    x = _prepare(imgs, cfg)[:, 0].numpy().astype(np.float64)     # N x H x W, stretched, grey
    n, H, W = x.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    R = 0.5 * min(H, W) * 0.95
    rr = np.linspace(0.04, 1.0, n_r) * R
    aa = np.linspace(0, 2 * np.pi, n_a, endpoint=False)
    out = np.zeros((n, len(MORPHOLOGY_NAMES)))
    tot = x.sum((1, 2)) + 1e-9
    # centre: light-weighted, from the central half only (neighbours near the edge do not pull it)
    cmask = ((yy - H / 2) ** 2 + (xx - W / 2) ** 2) < (0.25 * min(H, W)) ** 2
    w = x * cmask
    ws = w.sum((1, 2)) + 1e-9
    cy, cx = (w * yy).sum((1, 2)) / ws, (w * xx).sum((1, 2)) / ws
    # polar images, all at once: N x n_r x n_a
    py = cy[:, None, None] + rr[None, :, None] * np.sin(aa)[None, None, :]
    px = cx[:, None, None] + rr[None, :, None] * np.cos(aa)[None, None, :]
    grid = torch.from_numpy(np.stack([px / (W - 1) * 2 - 1, py / (H - 1) * 2 - 1], -1).astype(np.float32))
    P = F.grid_sample(torch.from_numpy(x.astype(np.float32))[:, None], grid, align_corners=True)[:, 0].numpy()
    P = P.astype(np.float64)
    prof = P.mean(2)                                             # N x n_r
    # concentration from the growth curve
    rf = prof * rr
    cum = np.cumsum(rf, 1) / (rf.sum(1, keepdims=True) + 1e-9)
    r20 = np.array([np.interp(0.2, c, rr) for c in cum])
    r80 = np.array([np.interp(0.8, c, rr) for c in cum])
    out[:, 0] = 5 * np.log10(np.maximum(r80, 1e-3) / np.maximum(r20, 1e-3))
    # asymmetry under a 180-degree rotation about the image centre
    out[:, 1] = np.abs(x - x[:, ::-1, ::-1]).sum((1, 2)) / tot / 2
    # ellipticity from second moments within R about each centre
    dy, dx = yy[None] - cy[:, None, None], xx[None] - cx[:, None, None]
    m = (dy ** 2 + dx ** 2) < R ** 2
    wI = x * m
    s0 = wI.sum((1, 2)) + 1e-9
    cxx, cyy, cxy = (wI * dx * dx).sum((1, 2)) / s0, (wI * dy * dy).sum((1, 2)) / s0, (wI * dx * dy).sum((1, 2)) / s0
    tr, det = cxx + cyy, cxx * cyy - cxy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    l1, l2 = tr / 2 + disc, np.maximum(tr / 2 - disc, 1e-9)
    out[:, 2] = 1 - np.sqrt(l2 / np.maximum(l1, 1e-9))
    # ring: largest rise of the profile above its running minimum (outside the very centre)
    runmin = np.minimum.accumulate(prof, axis=1)
    rise = prof - runmin
    rise[:, :2] = 0
    j = rise.argmax(1)
    out[:, 3] = rise[np.arange(n), j] / (prof.mean(1) + 1e-9)
    out[:, 4] = rr[j] / R
    # azimuthal Fourier modes per radius, light-weighted over the radii
    Fm = np.fft.rfft(P, axis=2) / n_a
    a0 = np.abs(Fm[:, :, 0]) + 1e-9
    wr = rf / (rf.sum(1, keepdims=True) + 1e-9)
    for k, col in zip((1, 2, 3), (5, 6, 7)):
        out[:, col] = (wr * np.abs(Fm[:, :, k]) / a0).sum(1)
    inner = rr < 0.35 * R
    out[:, 10] = (wr[:, inner] * np.abs(Fm[:, inner, 2]) / a0[:, inner]).sum(1) / (wr[:, inner].sum(1) + 1e-9)
    # m = 2 phase against ln r, where the m = 2 mode is strong
    sel = rr > 0.15 * R
    lr = np.log(rr[sel])
    A = np.vstack([lr, np.ones_like(lr)]).T
    for i in range(n):
        ph = np.unwrap(np.angle(Fm[i, :, 2]))[sel]
        w2 = (wr[i] * np.abs(Fm[i, :, 2]) / a0[i])[sel]
        if w2.sum() <= 0:
            continue
        ww = w2 / w2.sum()
        Wd = np.sqrt(ww)
        coef, *_ = np.linalg.lstsq(A * Wd[:, None], ph * Wd, rcond=None)
        resid = (ww * (ph - A @ coef) ** 2).sum()
        var = (ww * (ph - (ww * ph).sum()) ** 2).sum() + 1e-9
        out[i, 8] = abs(coef[0])
        out[i, 9] = float(np.clip(1 - resid / var, 0, 1)) if abs(coef[0]) > 1e-6 else 0.0
    return pd.DataFrame(out.astype(np.float32), columns=MORPHOLOGY_NAMES)


# ------------------------------------------------------------------------------------------------ reduction
def reduce_embeddings(E, labels=None, n_features=16, method="pca"):
    """Embeddings -> n_features columns. 'pca': principal components, whitened (uncorrelated, unit variance;
    no labels used). 'lda': whitened PCA to at most 64 dimensions, then linear discriminant analysis (K-1
    directions that separate the classes; uses the labelled images, -1 = unlabelled), topped up with
    whitened principal components up to n_features."""
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    E = np.asarray(E, np.float64)
    E = (E - E.mean(0)) / (E.std(0) + 1e-9)
    k = min(n_features, E.shape[1], len(E) - 1)
    if method == "pca" or labels is None:
        return PCA(k, whiten=True, random_state=0).fit_transform(E), [f"pc{j + 1}" for j in range(k)]
    lab = np.asarray(labels)
    m = lab >= 0
    P = PCA(min(64, E.shape[1], len(E) - 1), whiten=True, random_state=0).fit_transform(E)
    K = len(np.unique(lab[m]))
    nl = min(K - 1, n_features)
    L = LinearDiscriminantAnalysis(n_components=nl).fit(P[m], lab[m]).transform(P)
    L = (L - L.mean(0)) / (L.std(0) + 1e-9)
    extra = P[:, :max(0, n_features - nl)]
    return np.hstack([L, extra]), [f"ld{j + 1}" for j in range(nl)] + [f"pc{j + 1}" for j in range(extra.shape[1])]


# ------------------------------------------------------------------------------------------------ one call
def extract(imgs, method="pretrained", labels=None, use_labels=False, preset="general", n_features=16,
            network="dinov2_vits14", epochs=None, descriptors=None, log=print):
    """Images -> feature DataFrame for CT-DBNN (no target column). method: 'pretrained' or 'vicreg'.
    labels: class index per image (-1 = unknown); used only if use_labels (LDA for 'pretrained', LDA and
    supervised contrast for 'vicreg'). descriptors: add the morphology descriptors (default: the preset's)."""
    cfg = PRESETS[preset]
    lab = None if labels is None else np.asarray(labels)
    t0 = time.time()
    if method == "pretrained":
        E, used = pretrained_embeddings(imgs, preset, network=network, log=log)
        tag = used.split("_")[0]
    elif method == "vicreg":
        E = vicreg_embeddings(imgs, lab if use_labels else None, preset, epochs=epochs, log=log)
        tag = "vicreg"
    else:
        raise ValueError(f"unknown method {method!r}: 'pretrained' or 'vicreg'")
    add = cfg["descriptors"] if descriptors is None else descriptors
    n_deep = n_features - (len(MORPHOLOGY_NAMES) if add else 0)
    n_deep = max(4, n_deep)
    Z, names = reduce_embeddings(E, lab if use_labels else None, n_deep, "lda" if use_labels else "pca")
    df = pd.DataFrame(Z.astype(np.float32), columns=[f"{tag}_{c}" for c in names])
    if add:
        df = pd.concat([df, morphology_descriptors(imgs, preset=preset)], axis=1)
    _log(f"{method} features: {df.shape[1]} per image ({time.time() - t0:.0f} s)", log)
    return df


def extract_folder(image_dir, method="pretrained", preset="general", n_features=16, use_labels=False,
                   network="dinov2_vits14", epochs=None, out_csv=None, size=None, log=print):
    """Image folder (one sub-folder per class) -> feature table CSV with a 'target' column (the class
    folder's name); the image file of each row is written beside it (<table>_files.csv). Returns
    (csv_path, 'target')."""
    imgs, names, paths = read_image_folder(image_dir, size=size, log=log)
    classes = sorted(set(names))
    lab = np.array([classes.index(c) for c in names])
    df = extract(imgs, method, labels=lab, use_labels=use_labels, preset=preset, n_features=n_features,
                 network=network, epochs=epochs, log=log)
    df["target"] = names
    out_csv = out_csv or os.path.join(os.getcwd(), f"{os.path.basename(os.path.normpath(image_dir))}_{method}"
                                                   f"_{preset}_features.csv")
    df.to_csv(out_csv, index=False)
    # the image behind each row (same order), kept beside the table so the table stays all numbers + target
    pd.DataFrame({"row": np.arange(len(paths)), "file": [os.path.relpath(p, image_dir) for p in paths],
                  "target": names}).to_csv(out_csv[:-4] + "_files.csv", index=False)
    _log(f"features written: {out_csv} ({len(df):,} images, {df.shape[1] - 1} features; image of each row in "
         f"{os.path.basename(out_csv[:-4])}_files.csv)", log)
    return out_csv, "target"


# ------------------------------------------------------------------------------------------------ test images
def synthetic_galaxies(per_class=200, size=64, seed=0):
    """Toy galaxy images for morphology tests: elliptical, spiral (two logarithmic arms), ring (bulge + ring)
    and barred spiral, each at a random orientation, inclination, size, handedness and pitch, blurred by
    'seeing' and with noise. Returns (uint8 images N x size x size, labels, class names)."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    names = ["elliptical", "spiral", "ring", "barred spiral"]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64) - (size - 1) / 2
    imgs, labs = [], []
    for c in range(4):
        for _ in range(per_class):
            pa, q = rng.uniform(0, np.pi), rng.uniform(0.55, 1.0)
            sc = rng.uniform(0.75, 1.15) * size / 64
            dx, dy = rng.normal(0, 1.0, 2)
            xr = ((xx - dx) * np.cos(pa) + (yy - dy) * np.sin(pa)) / sc
            yr = (-(xx - dx) * np.sin(pa) + (yy - dy) * np.cos(pa)) / sc / q
            r = np.hypot(xr, yr) + 1e-6
            phi = np.arctan2(yr, xr)
            bulge = np.exp(-(r / rng.uniform(2.0, 3.5)) ** 0.7)
            disc = np.exp(-r / rng.uniform(6, 9))
            if c == 0:
                img = np.exp(-(r / rng.uniform(3, 6)) ** 0.5) * 1.5
            else:
                img = rng.uniform(0.4, 0.9) * bulge
                if c in (1, 3):
                    pitch = np.deg2rad(rng.uniform(12, 30)) * rng.choice([-1, 1])
                    arms = 1 + rng.uniform(0.7, 1.0) * np.cos(2 * (phi - np.log(r) / np.tan(pitch)))
                    img = img + disc * arms * (r > 3)
                if c == 2:
                    r0 = rng.uniform(9, 15)
                    img = img + 0.25 * disc + rng.uniform(0.5, 0.9) * np.exp(-0.5 * ((r - r0) / rng.uniform(1.2, 2.2)) ** 2)
                if c == 3:
                    lb = rng.uniform(6, 10)
                    img = img + rng.uniform(0.8, 1.2) * np.exp(-0.5 * ((xr / lb) ** 2 + (yr / 1.5) ** 2))
            img = gaussian_filter(img, rng.uniform(0.8, 1.4))
            img = img / img.max() * rng.uniform(0.6, 1.0)
            img = img + rng.normal(0, 0.03, img.shape)
            imgs.append(np.clip(np.sqrt(np.clip(img, 0, None)) * 255, 0, 255).astype(np.uint8))
            labs.append(c)
    imgs, labs = np.array(imgs), np.array(labs)
    order = rng.permutation(len(labs))
    return imgs[order], labs[order], names


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Image folder -> feature table for CT-DBNN")
    ap.add_argument("image_dir")
    ap.add_argument("--method", choices=["pretrained", "vicreg"], default="pretrained")
    ap.add_argument("--preset", choices=list(PRESETS), default="general")
    ap.add_argument("--n-features", type=int, default=16)
    ap.add_argument("--use-labels", action="store_true")
    ap.add_argument("--network", default="dinov2_vits14")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    extract_folder(a.image_dir, a.method, a.preset, a.n_features, a.use_labels, a.network, a.epochs, a.out)


if __name__ == "__main__":
    main()
