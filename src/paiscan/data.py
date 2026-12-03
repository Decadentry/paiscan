"""Index the public Lesion_Dataset (Can 2026, Zenodo 10.5281/zenodo.18824283, CC BY 4.0)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LABEL_DIRS = {"healthy_root": 0, "lesion": 1}


def index_lesion_dataset(root: str | Path) -> pd.DataFrame:
    """Return one row per image: path, image_id, patient, label (1 = lesion)."""
    root = Path(root)
    if (root / "Lesion_Dataset").is_dir():
        root = root / "Lesion_Dataset"
    rows = []
    for sub, lab in LABEL_DIRS.items():
        d = root / sub
        if not d.is_dir():
            raise FileNotFoundError(f"missing folder {d}")
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in (".tif", ".tiff", ".png", ".jpg"):
                patient = f.stem.split("_")[0]
                rows.append({"path": str(f), "image_id": f"{sub}/{f.stem}", "patient": patient, "label": lab})
    if not rows:
        raise FileNotFoundError(f"no images under {root}")
    return pd.DataFrame(rows)


def one_per_patient(df: pd.DataFrame, n: int | None = None, seed: int = 0) -> pd.DataFrame:
    """One random image per patient (optionally ``n`` patients), so clustering cannot inflate precision."""
    rng = np.random.default_rng(seed)
    picks = []
    for _, g in df.groupby("patient", sort=True):
        picks.append(g.iloc[int(rng.integers(len(g)))])
    out = pd.DataFrame(picks).reset_index(drop=True)
    if n is not None and n < len(out):
        out = out.iloc[np.sort(rng.choice(len(out), size=n, replace=False))].reset_index(drop=True)
    return out
