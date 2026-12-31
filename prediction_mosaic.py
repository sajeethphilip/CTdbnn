#!/usr/bin/env python3
"""
prediction_mosaic.py - PDF mosaics of predicted images, one PDF per predicted class, for visual validation.

Each page shows a grid of thumbnails of the images given one class. Under every thumbnail its file name is a
clickable link to the image file, followed by the confidence and, when the true class is known, the true class
(a green frame: right; red: wrong; grey: no truth). The page header links to the predictions table (CSV) and to
the image folder. Links are absolute file:// addresses, so keep the images, the CSV and the PDFs where they were
made (or make the mosaics again after moving them).

    from prediction_mosaic import make_mosaics
    make_mosaics("predictions/run_new_images_image_predictions.csv", image_root="new_images",
                 out_dir="predictions/mosaics")

Command line:
    python prediction_mosaic.py predictions.csv --images new_images [--out-dir mosaics]
                                [--class-col Prediction] [--sort confidence|file|wrong-first] [--cols 5 --rows 6]
"""

__version__ = "2026.12.25.5"

import argparse
import os
import pathlib
import re

import numpy as np
import pandas as pd

TRUE_COLS = ("true_class", "truth", "target", "class_true")
CONF_COLS = ("Confidence", "p_calibrated", "score", "confidence")


def _uri(path):
    return pathlib.Path(os.path.abspath(path)).as_uri()


def _safe(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_") or "class"


def _thumb(path, size=128):
    """An image file -> a small array for display (grey or RGB, stretched to 0..1)."""
    import image_features as IF
    from PIL import Image
    a = IF.read_image_file(path)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    elif a.ndim == 3 and a.shape[2] > 3:
        a = a[..., :3]
    h, w = a.shape[:2]
    if max(h, w) > size:
        s = size / max(h, w)
        mode = None if a.ndim == 2 else "RGB"
        im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), mode)
        a = np.asarray(im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR), np.float32) / 255.0
    lo, hi = np.percentile(a, [0.5, 99.5])
    return np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)


def make_mosaics(predictions, image_root=None, out_dir=None, class_col=None, file_col="file", sort="confidence",
                 cols=5, rows=6, csv_path=None, title=None, log=print):
    """predictions: a CSV path or a DataFrame with a file column (relative to image_root, or absolute) and the
    predicted class. Writes one PDF per predicted class into out_dir and returns {class: pdf path}.
    sort: 'confidence' (highest first), 'low-confidence' (lowest first: the doubtful ones on page 1),
    'wrong-first' (misclassified first, when the truth is known) or 'file'."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    if isinstance(predictions, (str, os.PathLike)):
        csv_path = csv_path or str(predictions)
        df = pd.read_csv(predictions)
    else:
        df = predictions.copy()
    class_col = class_col or next(c for c in ("Prediction", "class", "predicted") if c in df.columns)
    true_col = next((c for c in TRUE_COLS if c in df.columns), None)
    conf_col = next((c for c in CONF_COLS if c in df.columns), None)
    if file_col not in df.columns:
        raise ValueError(f"no '{file_col}' column: the mosaics need the image file of every row")
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(csv_path)) if csv_path else os.getcwd(),
                                      "mosaics")
    os.makedirs(out_dir, exist_ok=True)

    def full(f):
        f = str(f)
        return f if os.path.isabs(f) or image_root is None else os.path.join(image_root, f)

    df["_path"] = [full(f) for f in df[file_col]]
    if true_col:
        df["_wrong"] = df[true_col].astype(str).values != df[class_col].astype(str).values
    written = {}
    per_page = cols * rows
    for cls, g in df.groupby(class_col, sort=True):
        if sort == "confidence" and conf_col:
            g = g.sort_values(conf_col, ascending=False)
        elif sort == "low-confidence" and conf_col:
            g = g.sort_values(conf_col, ascending=True)
        elif sort == "wrong-first" and true_col:
            g = g.sort_values(["_wrong"] + ([conf_col] if conf_col else []), ascending=[False] + ([True] if conf_col else []))
        else:
            g = g.sort_values(file_col)
        pdf_path = os.path.join(out_dir, f"{_safe(cls)}.pdf")
        n_pages = int(np.ceil(len(g) / per_page))
        n_wrong = int(g["_wrong"].sum()) if true_col else None
        with PdfPages(pdf_path) as pdf:
            for p in range(n_pages):
                part = g.iloc[p * per_page:(p + 1) * per_page]
                fig = plt.figure(figsize=(8.27, 11.69))            # A4 portrait
                fig.text(0.04, 0.985, f"Predicted class: {cls}", fontsize=12, weight="bold", va="top")
                sub = (f"{len(g):,} images" + (f", {n_wrong} with another true class" if n_wrong is not None else "")
                       + f"  -  page {p + 1} of {n_pages}" + (f"  -  {title}" if title else ""))
                fig.text(0.04, 0.968, sub, fontsize=8, va="top")
                x = 0.04
                if csv_path:
                    t = fig.text(x, 0.953, "predictions table (CSV)", fontsize=8, color="#1f5fa8", va="top")
                    t.set_url(_uri(csv_path))
                    x += 0.22
                if image_root:
                    t = fig.text(x, 0.953, f"image folder: {os.path.abspath(image_root)}", fontsize=8,
                                 color="#1f5fa8", va="top")
                    t.set_url(_uri(image_root))
                fig.text(0.04, 0.938, "Click a file name to open the image. Frame: green = right, red = wrong, "
                                     "grey = no true class.", fontsize=7, color="#555555", va="top")
                gw, gh = 0.92 / cols, 0.90 / rows
                for i, (_, r) in enumerate(part.iterrows()):
                    cx, cy = 0.04 + (i % cols) * gw, 0.92 - (i // cols + 1) * gh
                    ax = fig.add_axes([cx + 0.005, cy + 0.035, gw - 0.01, gh - 0.045])
                    try:
                        im = _thumb(r["_path"])
                        ax.imshow(im, cmap="gray" if im.ndim == 2 else None, interpolation="nearest")
                    except Exception as e:                 # a missing or unreadable file: say so in the tile
                        ax.text(0.5, 0.5, f"cannot read\n{type(e).__name__}", ha="center", va="center", fontsize=6)
                    ax.set_xticks([]); ax.set_yticks([])
                    edge = "#999999" if not true_col else ("#c0392b" if r["_wrong"] else "#2a8c55")
                    for sp in ax.spines.values():
                        sp.set_edgecolor(edge); sp.set_linewidth(2.0 if true_col else 0.8)
                    name = str(r[file_col]) if not os.path.isabs(str(r[file_col])) else os.path.basename(str(r[file_col]))
                    t = fig.text(cx + gw / 2, cy + 0.022, name if len(name) <= 28 else name[:12] + "..." + name[-13:],
                                 fontsize=6, color="#1f5fa8", ha="center", va="bottom")
                    t.set_url(_uri(r["_path"]))
                    info = []
                    if conf_col:
                        info.append(f"{conf_col.lower()} {float(r[conf_col]):.3g}")
                    if true_col:
                        info.append(f"true: {r[true_col]}")
                    if "round_added" in r.index and pd.notna(r["round_added"]):
                        info.append(f"added in round {int(r['round_added'])}")
                    if info:
                        fig.text(cx + gw / 2, cy + 0.006, "  ".join(info), fontsize=5.5, ha="center", va="bottom",
                                 color="#c0392b" if true_col and r["_wrong"] else "#333333")
                pdf.savefig(fig)
                plt.close(fig)
        written[str(cls)] = pdf_path
        if log:
            log(f"   mosaic '{cls}': {len(g):,} images, {n_pages} page(s): {pdf_path}")
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description="PDF mosaics of predicted images, one per predicted class")
    ap.add_argument("predictions", help="predictions CSV with a 'file' column")
    ap.add_argument("--images", help="folder the file names are relative to")
    ap.add_argument("--out-dir")
    ap.add_argument("--class-col")
    ap.add_argument("--file-col", default="file")
    ap.add_argument("--sort", default="confidence", choices=["confidence", "low-confidence", "wrong-first", "file"])
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--rows", type=int, default=6)
    a = ap.parse_args(argv)
    out = make_mosaics(a.predictions, a.images, a.out_dir, a.class_col, a.file_col, a.sort, a.cols, a.rows)
    print(f"{len(out)} PDF mosaic(s) written")


if __name__ == "__main__":
    main()
