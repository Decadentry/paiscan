"""Image loading, physical window sizing and normalisation."""

from __future__ import annotations

import math

import numpy as np
import torch
from PIL import Image

#: Normalisation presets. ``pai_dataset`` is the grayscale statistic used in the authors' training
#: code (data_utils.py / config defaults, 0.378 / 0.167); ``imagenet`` is what their model card lists.
NORMALIZATIONS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "pai_dataset": ((0.378, 0.378, 0.378), (0.167, 0.167, 0.167)),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}

#: Physical side of the apex-centred clips the models were trained on (mm).
CLIP_MM = 12.0


def window_px(pixel_size_mm: float, clip_mm: float = CLIP_MM) -> int:
    """Window side in pixels that covers ``clip_mm`` at ``pixel_size_mm`` per pixel."""
    if not math.isfinite(pixel_size_mm) or pixel_size_mm <= 0:
        raise ValueError("pixel_size_mm must be a positive finite number")
    return max(8, int(round(clip_mm / pixel_size_mm)))


def _starts(length: int, win: int, stride: int) -> list[int]:
    if win >= length:
        return [0]
    n = math.ceil((length - win) / stride)
    starts = [min(i * stride, length - win) for i in range(n + 1)]
    return sorted(set(starts))


def window_grid(height: int, width: int, win: int, stride: int | None = None) -> list[tuple[int, int, int, int]]:
    """Overlapping square windows (top, left, h, w) covering the whole image; last row/column flush to the edge.

    A window larger than the image is clipped to the image size on that axis.
    """
    if win <= 0:
        raise ValueError("win must be positive")
    stride = stride or max(1, win // 2)
    if stride <= 0 or stride > win:
        raise ValueError("stride must be between 1 and the window size (larger strides leave gaps)")
    wh, ww = min(win, height), min(win, width)
    return [(t, left, wh, ww) for t in _starts(height, wh, stride) for left in _starts(width, ww, stride)]


def load_gray(path: str) -> np.ndarray:
    """Load a radiograph as a float array in [0, 1].

    8-bit grayscale (mode L, the format the models were trained on) is divided by 255. Palette, 1-bit and colour
    images are converted to 8-bit grayscale first. 16-bit and 32-bit images have no fixed white level (12-bit
    detectors are often stored as 16-bit), so they are min-max scaled to [0, 1]; export 8-bit images for results
    comparable with 8-bit input.
    """
    im = Image.open(path)
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.asarray(im, dtype=np.float32)
        lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
        return np.zeros_like(arr) if hi <= lo else (arr - lo) / (hi - lo)
    if im.mode != "L":
        im = im.convert("L")
    return np.asarray(im, dtype=np.float32) / 255.0


def to_batch(
    gray: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    size: int,
    normalization: str = "pai_dataset",
) -> torch.Tensor:
    """Crop windows, resize to ``size`` (bilinear), replicate to 3 channels and normalise."""
    if normalization not in NORMALIZATIONS:
        raise KeyError(f"unknown normalization {normalization!r}")
    mean, std = NORMALIZATIONS[normalization]
    t = torch.from_numpy(np.ascontiguousarray(gray))[None, None]
    crops = []
    for top, left, h, w in boxes:
        c = t[:, :, top : top + h, left : left + w]
        crops.append(torch.nn.functional.interpolate(c, size=(size, size), mode="bilinear", align_corners=False))
    x = torch.cat(crops, 0).repeat(1, 3, 1, 1)
    m = torch.tensor(mean).view(1, 3, 1, 1)
    s = torch.tensor(std).view(1, 3, 1, 1)
    return (x - m) / s
