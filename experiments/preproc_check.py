"""Check paiscan's tensor preprocessing against the authors' torchvision pipeline (PIL RGB -> Resize -> ToTensor
-> Normalize, as in PAI-meets-AI data_utils.py) on the primary windows of the first N per-patient images.
Writes results/preprocessing_check.json. Usage: python experiments/preproc_check.py [--n 60]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from paiscan.aggregate import aggregate, ensemble, p_disease
from paiscan.metrics import auroc
from paiscan.models import load_ensemble
from paiscan.preprocess import NORMALIZATIONS, load_gray, to_batch, window_grid, window_px


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    torch.set_num_threads(2)
    idx = pd.read_csv("data/cache/scan052_pp/index.csv").iloc[: a.n]
    models = load_ensemble()
    mean, std = NORMALIZATIONS["pai_dataset"]
    ours, ref, maxdiff = [], [], []
    for p in idx.path:
        gray = load_gray(p)
        img = Image.open(p).convert("RGB")
        win = window_px(0.052)
        boxes = window_grid(*gray.shape, win, round(win * 0.5))
        po, pr = [], []
        for m in models:
            x1 = to_batch(gray, boxes, m.input_size)
            tf = transforms.Compose(
                [
                    transforms.Resize((m.input_size, m.input_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                ]
            )
            x2 = torch.stack([tf(img.crop((left, t, left + w, t + h))) for t, left, h, w in boxes])
            maxdiff.append(float((x1 - x2).abs().max()))
            po.append(m.predict(x1)[0])
            pr.append(m.predict(x2)[0])
        ours.append(aggregate(p_disease(ensemble(po)), "max"))
        ref.append(aggregate(p_disease(ensemble(pr)), "max"))
    ours, ref = np.array(ours), np.array(ref)
    y = idx.label.to_numpy()
    out = {
        "n_images": int(len(idx)),
        "max_abs_input_difference": max(maxdiff),
        "image_score_mean_abs_difference": float(np.mean(np.abs(ours - ref))),
        "image_score_max_abs_difference": float(np.max(np.abs(ours - ref))),
        "image_score_pearson_r": float(np.corrcoef(ours, ref)[0, 1]),
        "auroc_paiscan": auroc(y, ours),
        "auroc_torchvision_reference": auroc(y, ref),
    }
    Path("results/preprocessing_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
