"""Run the released models over the Lesion_Dataset and cache window-level outputs (resumable).

Usage: python experiments/extract.py --data data/lesion --out data/cache/<tag> --mode whole|scan
        [--pixel-size 0.052] [--normalization pai_dataset] [--sample all|perpatient] [--n N] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from paiscan.data import index_lesion_dataset, one_per_patient
from paiscan.models import load_ensemble
from paiscan.preprocess import load_gray
from paiscan.scan import scan_image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["whole", "scan"], default="scan")
    ap.add_argument("--pixel-size", type=float, default=0.052)
    ap.add_argument("--normalization", default="pai_dataset")
    ap.add_argument("--sample", choices=["all", "perpatient"], default="perpatient")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    df = index_lesion_dataset(a.data)
    if a.sample == "perpatient":
        df = one_per_patient(df, a.n, a.seed)
    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "index.csv", index=False)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    models = load_ensemble()
    t0 = time.time()
    for i, r in df.iterrows():
        f = out / "img" / (r.image_id.replace("/", "__") + ".npz")
        if f.exists():
            continue
        g = load_gray(r.path)
        res = scan_image(
            g,
            models,
            None if a.mode == "whole" else a.pixel_size,
            normalization=a.normalization,
            keep_features=a.features,
        )
        arrs = {f"p_{k}": v.astype(np.float32) for k, v in res.probs.items()}
        arrs.update({f"f_{k}": v.astype(np.float16) for k, v in res.feats.items()})
        np.savez_compressed(f, boxes=np.array(res.boxes), **arrs)
        if i % 25 == 0:
            print(f"{i + 1}/{len(df)} {time.time() - t0:.0f}s", flush=True)
    (out / "DONE").write_text(f"{len(df)} images {time.time() - t0:.0f}s\n")


if __name__ == "__main__":
    main()
