"""Apply PAI models to a whole periapical radiograph.

The released models were trained on 12 x 12 mm apex-centred clips. A whole radiograph has no apex
annotation, so paiscan slides 12 mm windows over the image (pixel size assumed or given) and
aggregates the window-level P(PAI >= 3). ``whole`` mode instead resizes the full image to the
model input, which is what a user gets by feeding an uncropped radiograph (a known misuse,
included as a reference point).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .aggregate import aggregate, ensemble, p_disease
from .models import PAIModel
from .preprocess import to_batch, window_grid, window_px


@dataclass
class ScanResult:
    """Window boxes and, per model key, window probabilities [n_win, 5] and features [n_win, d]."""

    boxes: list[tuple[int, int, int, int]]
    probs: dict[str, np.ndarray] = field(default_factory=dict)
    feats: dict[str, np.ndarray] = field(default_factory=dict)

    def window_scores(self, model: str = "ensemble") -> np.ndarray:
        """Window-level P(PAI >= 3) for one model or the ensemble."""
        if model == "ensemble":
            return p_disease(ensemble(list(self.probs.values())))
        return p_disease(self.probs[model])

    def image_score(self, model: str = "ensemble", how: str = "max") -> float:
        """Image-level score."""
        return aggregate(self.window_scores(model), how)


def scan_image(
    gray: np.ndarray,
    models: list[PAIModel],
    pixel_size_mm: float | None = 0.052,
    stride_frac: float = 0.5,
    normalization: str = "pai_dataset",
    batch_size: int = 16,
    keep_features: bool = False,
) -> ScanResult:
    """Run every model on every window of ``gray`` (float [0, 1]).

    ``pixel_size_mm=None`` means whole-image mode (one window = the full image).
    """
    h, w = gray.shape
    if pixel_size_mm is None:
        boxes = [(0, 0, h, w)]
    else:
        if not 0 < stride_frac <= 1:
            raise ValueError("stride_frac must be in (0, 1]")
        win = window_px(pixel_size_mm)
        boxes = window_grid(h, w, win, max(1, int(round(win * stride_frac))))
    res = ScanResult(boxes)
    for m in models:
        ps, fs = [], []
        for i in range(0, len(boxes), batch_size):
            x = to_batch(gray, boxes[i : i + batch_size], m.input_size, normalization)
            p, f = m.predict(x)
            ps.append(p)
            if keep_features:
                fs.append(f)
        res.probs[m.key] = np.concatenate(ps)
        if keep_features:
            res.feats[m.key] = np.concatenate(fs)
    return res
