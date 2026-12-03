"""Command line interface: ``paiscan {weights,grid,scan,evaluate}``. Research and education use only."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import __version__

DISCLAIMER = "paiscan: research and education use only; not a medical device."


def _cmd_weights(a: argparse.Namespace) -> int:
    from .weights import MODEL_SPECS, fetch_weights

    for k in MODEL_SPECS:
        print(f"{k}: {fetch_weights(k, a.cache)} (SHA-256 verified)")
    return 0


def _cmd_grid(a: argparse.Namespace) -> int:
    from .preprocess import window_grid, window_px

    win = window_px(a.pixel_size)
    boxes = window_grid(a.height, a.width, win, max(1, round(win * a.stride)))
    print(json.dumps({"window_px": win, "n_windows": len(boxes), "boxes": boxes}))
    return 0


def _cmd_scan(a: argparse.Namespace) -> int:
    from .aggregate import expected_pai
    from .models import load_ensemble, load_released
    from .preprocess import load_gray
    from .scan import scan_image

    gray = load_gray(a.image)  # read the image first: a bad file fails before any weights download
    models = load_ensemble(a.cache) if a.model == "ensemble" else [load_released(a.model, a.cache)]
    res = scan_image(gray, models, None if a.whole else a.pixel_size, normalization=a.normalization)
    ws = res.window_scores(a.model)
    order = np.argsort(-ws)[: a.top]
    mean_probs = np.mean(np.stack(list(res.probs.values())), 0)
    out = {
        "image": a.image,
        "model": a.model,
        "mode": "whole" if a.whole else f"scan pixel_size={a.pixel_size} mm",
        "n_windows": len(res.boxes),
        "image_score_p_pai_ge_3": res.image_score(a.model, a.aggregate),
        "aggregate": a.aggregate,
        "top_windows": [
            {
                "box_top_left_h_w": list(map(int, res.boxes[i])),
                "p_pai_ge_3": float(ws[i]),
                "expected_pai": float(expected_pai(mean_probs[i])),
            }
            for i in order
        ],
        "note": "Uncalibrated on new data; see README (external validation). " + DISCLAIMER,
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_evaluate(a: argparse.Namespace) -> int:
    import pandas as pd

    from .metrics import auroc, cluster_bootstrap, summary

    try:
        df = pd.read_csv(a.csv)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        return _fail(f"cannot read {a.csv}: {exc}")
    for c in [a.label, a.score] + ([a.group] if a.group else []):
        if c not in df.columns:
            return _fail(f"column {c!r} not in {a.csv}")
    if df.empty:
        return _fail("no rows")
    yv = pd.to_numeric(df[a.label], errors="coerce").to_numpy(float)
    s = pd.to_numeric(df[a.score], errors="coerce").to_numpy(float)
    if np.any(~np.isfinite(yv)) or not set(np.unique(yv)) <= {0.0, 1.0}:
        return _fail("labels must be 0 or 1 (no missing values)")
    if np.any(~np.isfinite(s)) or np.any((s < 0) | (s > 1)):
        return _fail("scores must be probabilities in [0, 1] (no missing values)")
    y = yv.astype(int)
    if len(np.unique(y)) < 2:
        return _fail("both classes (0 and 1) are needed")
    if a.group:
        if df[a.group].isna().any():
            return _fail(f"missing values in group column {a.group!r}")
        groups = df[a.group].astype(str).to_numpy()
    else:
        groups = np.arange(len(df))
    out = summary(y, s, a.threshold)
    est, lo, hi = cluster_bootstrap(lambda i: auroc(y[i], s[i]), groups, a.n_boot, a.seed)
    out["auroc_ci95"] = [lo, hi]
    out["bootstrap_unit"] = a.group or "row"
    out = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in out.items()}
    print(json.dumps(out, indent=2, allow_nan=False, default=lambda v: None))
    return 0


def _fail(msg: str) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return 2


def _pos_int(v: str) -> int:
    n = int(v)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="paiscan", description=DISCLAIMER)
    p.add_argument("--version", action="version", version=f"paiscan {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    w = sub.add_parser("weights", help="download and verify the open PAI-meets-AI weights (MIT)")
    w.add_argument("--cache", default=None)
    w.set_defaults(func=_cmd_weights)

    g = sub.add_parser("grid", help="show the 12 mm window grid for an image size (no model needed)")
    g.add_argument("--height", type=int, required=True)
    g.add_argument("--width", type=int, required=True)
    g.add_argument("--pixel-size", type=float, default=0.052)
    g.add_argument("--stride", type=float, default=0.5, help="stride as a fraction of the window (0 < s <= 1)")
    g.set_defaults(func=_cmd_grid)

    s = sub.add_parser("scan", help="score one periapical radiograph")
    s.add_argument("image")
    s.add_argument("--model", default="ensemble", choices=["ensemble", "resnet50", "efficientnet_b3", "convnext_tiny"])
    s.add_argument("--pixel-size", type=float, default=0.052, help="mm per pixel (default 0.052, an assumption)")
    s.add_argument("--whole", action="store_true", help="resize the whole image instead of scanning windows")
    s.add_argument("--aggregate", default="max", choices=["max", "top2", "mean", "noisy_or"])
    s.add_argument("--normalization", default="pai_dataset", choices=["pai_dataset", "imagenet"])
    s.add_argument("--top", type=_pos_int, default=3)
    s.add_argument("--cache", default=None)
    s.set_defaults(func=_cmd_scan)

    e = sub.add_parser("evaluate", help="external-validation summary for a CSV of labels and probabilities")
    e.add_argument("csv")
    e.add_argument("--label", default="label")
    e.add_argument("--score", default="score")
    e.add_argument("--group", default=None, help="cluster column (e.g. patient) for the bootstrap")
    e.add_argument("--threshold", type=float, default=0.5)
    e.add_argument("--n-boot", type=int, default=1000)
    e.add_argument("--seed", type=int, default=0)
    e.set_defaults(func=_cmd_evaluate)
    return p


def main(argv: list[str] | None = None) -> int:
    import math
    from pathlib import Path

    a = build_parser().parse_args(argv)
    if a.cmd == "scan":
        if not Path(a.image).is_file():
            return _fail(f"no such image {a.image}")
        if not a.whole and not (math.isfinite(a.pixel_size) and a.pixel_size > 0):
            return _fail("--pixel-size must be a positive number")
    if a.cmd == "grid":
        vals = (a.pixel_size, a.stride)
        if a.height <= 0 or a.width <= 0 or not all(math.isfinite(v) and v > 0 for v in vals) or a.stride > 1:
            return _fail("height, width and pixel size must be positive; stride must be in (0, 1]")
    try:
        return a.func(a)
    except FileNotFoundError as exc:
        return _fail(str(exc))
    except (OSError, ValueError, KeyError) as exc:  # unreadable image, checksum or network failure
        return _fail(f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
