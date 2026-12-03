"""Controls for the linear-probe result (same 1,295 per-patient images, same 5-fold patient-grouped CV).

(a) PAI-fine-tuned ResNet50 whole-image features (from the cache) vs (b) ImageNet-only ResNet50 features
(timm resnet50.a1_in1k, never trained on radiographs) vs (c) 34 intensity statistics (32-bin histogram, mean, sd).
If (b) or (c) match (a), the probe's accuracy says little about PAI-specific knowledge.
Writes results/probe_controls.json. Usage: python experiments/controls.py [--cache data/cache]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from paiscan.evaluate import cv_linear_probe
from paiscan.metrics import auroc, cluster_bootstrap
from paiscan.preprocess import load_gray, to_batch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    torch.set_num_threads(2)
    C = Path(a.cache)
    idx = pd.read_csv(C / "scan052_pp" / "index.csv")
    y, g = idx.label.to_numpy(), idx.patient.to_numpy()

    pai = np.stack(
        [np.load(C / "whole_all" / "img" / (i.replace("/", "__") + ".npz"))["f_resnet50"][0] for i in idx.image_id]
    ).astype(float)

    import timm

    net = timm.create_model("resnet50.a1_in1k", pretrained=True, num_classes=0).eval()
    imnet, hist = [], []
    with torch.no_grad():
        for p in idx.path:
            gray = load_gray(p)
            x = to_batch(gray, [(0, 0, *gray.shape)], 224, "imagenet")
            imnet.append(net(x).numpy()[0])
            h, _ = np.histogram(gray, bins=32, range=(0, 1))
            hist.append(np.concatenate([h / gray.size, [gray.mean(), gray.std()]]))
    feats = {
        "pai_resnet50_whole": pai,
        "imagenet_resnet50_whole": np.array(imnet),
        "intensity_histogram": np.array(hist),
    }
    out = {
        "n": int(len(y)),
        "settings": "L2 logistic regression C=0.01 on standardised features, 5-fold "
        "StratifiedGroupKFold seed 0; bootstrap over patients",
    }
    preds = {}
    for k, X in feats.items():
        preds[k] = cv_linear_probe(X, y, g)
        est, lo, hi = cluster_bootstrap(lambda i, s=preds[k]: auroc(y[i], s[i]), g, a.n_boot)
        out[k] = {"auroc": est, "ci95": [lo, hi], "n_features": int(X.shape[1])}
    for k in ("imagenet_resnet50_whole", "intensity_histogram"):
        est, lo, hi = cluster_bootstrap(
            lambda i, s=preds[k]: auroc(y[i], preds["pai_resnet50_whole"][i]) - auroc(y[i], s[i]), g, a.n_boot
        )
        out[f"delta_pai_minus_{k}"] = {"delta_auroc": est, "ci95": [lo, hi]}
    Path("results/probe_controls.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
