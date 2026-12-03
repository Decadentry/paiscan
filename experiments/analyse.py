"""Compute every reported number from the cached model outputs (see experiments/run_all_extract.sh).

Writes results/*.json, docs/figures/*.png and docs/results_tables.md.
Usage: python experiments/analyse.py [--cache data/cache] [--n-boot 2000]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paiscan.aggregate import AGGREGATORS, aggregate, ensemble, expected_pai, p_disease
from paiscan.evaluate import cv_linear_probe, cv_recalibrate
from paiscan.metrics import auroc, cluster_bootstrap, summary
from paiscan.weights import MODEL_SPECS

MODELS = list(MODEL_SPECS)
RES = Path("results")
FIG = Path("docs/figures")


def load_cache(d: Path, features: bool = False) -> tuple[pd.DataFrame, list[dict]]:
    idx = pd.read_csv(d / "index.csv")
    recs = []
    for r in idx.itertuples():
        z = np.load(d / "img" / (r.image_id.replace("/", "__") + ".npz"))
        rec = {"probs": {m: z[f"p_{m}"].astype(float) for m in MODELS}}
        if features:
            rec["feats"] = {m: z[f"f_{m}"].astype(np.float32) for m in MODELS}
        recs.append(rec)
    return idx, recs


def scores(recs: list[dict], model: str = "ensemble", how: str = "max") -> np.ndarray:
    out = []
    for r in recs:
        pr = ensemble(list(r["probs"].values())) if model == "ensemble" else r["probs"][model]
        out.append(aggregate(p_disease(pr), how))
    return np.array(out)


def ci_auc(y, s, groups, n_boot, seed=0):
    est, lo, hi = cluster_bootstrap(lambda i: auroc(y[i], s[i]), groups, n_boot, seed)
    return {"auroc": est, "ci95": [lo, hi]}


def paired_delta(y, s1, s2, groups, n_boot, seed=0):
    est, lo, hi = cluster_bootstrap(lambda i: auroc(y[i], s1[i]) - auroc(y[i], s2[i]), groups, n_boot, seed)
    return {"delta_auroc": est, "ci95": [lo, hi]}


def full(y, s, groups, n_boot):
    out = summary(y, s)
    out["auroc_ci95"] = ci_auc(y, s, groups, n_boot)["ci95"]
    return out


def dump(name: str, obj) -> None:
    RES.mkdir(exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=2, default=float) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    C = Path(a.cache)
    B = a.n_boot
    FIG.mkdir(parents=True, exist_ok=True)

    # ---------- cohort + whole-image mode on all images (patient-clustered) ----------
    widx, wrec = load_cache(C / "whole_all", features=True)
    yw, gw = widx.label.to_numpy(), widx.patient.to_numpy()
    cohort = {
        "dataset": "Lesion_Dataset (Can 2026, doi:10.5281/zenodo.18824283, CC BY 4.0)",
        "n_images": int(len(widx)),
        "n_patients": int(widx.patient.nunique()),
        "n_lesion_images": int(yw.sum()),
        "n_healthy_images": int((1 - yw).sum()),
        "patients_in_both_classes": int((widx.groupby("patient").label.nunique() > 1).sum()),
    }
    from PIL import Image

    widths = pd.Series([Image.open(p).size[0] for p in widx.path], name="width")
    tab = pd.crosstab(widths, widx.label)
    cohort["image_width_by_label"] = {int(k): {"healthy": int(r[0]), "lesion": int(r[1])} for k, r in tab.iterrows()}
    whole_all = {m: full(yw, scores(wrec, m), gw, B) for m in ["ensemble", *MODELS]}
    whole_all["note"] = (
        "whole radiograph resized to model input (model card warns against uncropped input); bootstrap over patients"
    )

    # ---------- primary: scan, one image per patient ----------
    pidx, prec = load_cache(C / "scan052_pp", features=True)
    y, g = pidx.label.to_numpy(), pidx.patient.to_numpy()
    cohort["primary_n_patients"] = int(len(pidx))
    cohort["primary_n_lesion"] = int(y.sum())
    cohort["windows_per_image"] = sorted({int(len(r["probs"][MODELS[0]])) for r in prec})
    s_primary = scores(prec, "ensemble", "max")
    primary = {
        "config": {
            "model": "ensemble",
            "pixel_size_mm": 0.052,
            "window_px": 231,
            "stride": 0.5,
            "normalization": "pai_dataset (0.378/0.167)",
            "aggregate": "max",
            "threshold": 0.5,
        },
        "metrics": full(y, s_primary, g, B),
    }
    singles = {}
    for m in ["ensemble", *MODELS]:
        singles[m] = {how: ci_auc(y, scores(prec, m, how), g, B) for how in AGGREGATORS}
    # whole mode on the same patients/images
    wpos = {iid: i for i, iid in enumerate(widx.image_id)}
    sel = np.array([wpos[i] for i in pidx.image_id])
    s_whole_pp = scores([wrec[i] for i in sel], "ensemble")
    primary["whole_same_images"] = full(y, s_whole_pp, g, B)
    primary["delta_scan_minus_whole"] = paired_delta(y, s_primary, s_whole_pp, g, B)
    ens_best = {m: singles[m]["max"]["auroc"] for m in MODELS}
    best_single = max(ens_best, key=ens_best.get)
    primary["delta_ensemble_minus_best_single"] = {
        "note": "post hoc: best single model selected on the same test data",
        "best_single": best_single,
        **paired_delta(y, s_primary, scores(prec, best_single, "max"), g, B),
    }

    # predicted PAI at the highest-scoring window, by label
    pai_tab = {}
    for lab, name in [(0, "healthy"), (1, "lesion")]:
        counts = np.zeros(5, int)
        for r, yy in zip(prec, y, strict=True):
            if yy != lab:
                continue
            pr = ensemble(list(r["probs"].values()))
            k = int(np.argmax(p_disease(pr)))
            counts[int(np.argmax(pr[k]))] += 1
        pai_tab[name] = {f"PAI{i + 1}": int(c) for i, c in enumerate(counts)}
    primary["argmax_pai_at_top_window"] = pai_tab
    primary["mean_expected_pai_top_window"] = {
        name: float(
            np.mean(
                [
                    expected_pai(ensemble(list(r["probs"].values())))[
                        int(np.argmax(p_disease(ensemble(list(r["probs"].values())))))
                    ]
                    for r, yy in zip(prec, y, strict=True)
                    if yy == lab
                ]
            )
        )
        for lab, name in [(0, "healthy"), (1, "lesion")]
    }
    dump("cohort.json", cohort)
    dump("whole_all.json", whole_all)
    dump("primary.json", primary)
    dump("models_aggregators.json", singles)

    # ---------- adaptation: recalibration + linear probe (5-fold patient-grouped CV) ----------
    adapt = {"raw": full(y, s_primary, g, B)}
    for meth in ("platt", "isotonic"):
        adapt[f"recal_{meth}"] = full(y, cv_recalibrate(s_primary, y, g, meth), g, B)
    Xw = np.concatenate([np.stack([wrec[i]["feats"][m][0] for i in sel]) for m in MODELS], 1)
    top = [int(np.argmax(p_disease(ensemble(list(r["probs"].values()))))) for r in prec]
    Xtop = np.concatenate([np.stack([r["feats"][m][k] for r, k in zip(prec, top, strict=True)]) for m in MODELS], 1)
    Xmean = np.concatenate([np.stack([r["feats"][m].mean(0) for r in prec]) for m in MODELS], 1)
    probes = {"whole_image_features": Xw, "top_window_features": Xtop, "mean_window_features": Xmean}
    pr_scores = {}
    for name, X in probes.items():
        pr_scores[name] = cv_linear_probe(X, y, g)
        adapt[f"probe_{name}"] = full(y, pr_scores[name], g, B)
        adapt[f"probe_{name}"]["n_features"] = int(X.shape[1])
    adapt["probe_settings"] = (
        "standardised features, L2 logistic regression C=0.01 fixed a priori (not tuned), 5-fold "
        "StratifiedGroupKFold seed 0; mean-window features were added to the plan before the scan results were seen; "
        "CIs resample fixed out-of-fold predictions (refitting variability not included)"
    )
    adapt["delta_probe_mean_window_minus_raw"] = paired_delta(y, pr_scores["mean_window_features"], s_primary, g, B)
    dump("adaptation.json", adapt)

    # ---------- sensitivity: 0.040 mm on all 1,295 patients; 0.070 mm and ImageNet normalisation on 150 ----------
    sens = {}
    for tag, d in [
        ("pixel_0.040", "scan040_pp"),
        ("pixel_0.070", "scan070_pp150"),
        ("imagenet_norm_0.052", "scan052_imagenet_pp150"),
    ]:
        if not (C / d / "DONE").exists():
            sens[tag] = "not run"
            continue
        sidx, srec = load_cache(C / d)
        ys, gs = sidx.label.to_numpy(), sidx.patient.to_numpy()
        ss = scores(srec)
        sens[tag] = full(ys, ss, gs, B)
        sens[tag]["windows_per_image"] = sorted({int(len(r["probs"][MODELS[0]])) for r in srec})
        ppos = {iid: i for i, iid in enumerate(pidx.image_id)}
        k = np.array([ppos[i] for i in sidx.image_id])
        sens[tag]["primary_same_patients"] = full(ys, s_primary[k], gs, B)
        sens[tag]["delta_vs_primary"] = paired_delta(ys, ss, s_primary[k], gs, B)
    dump("sensitivity.json", sens)

    # ---------- figures ----------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    curves = [
        ("Scan, ensemble (zero-shot)", s_primary),
        ("Whole image, ensemble (zero-shot)", s_whole_pp),
        ("Linear probe, mean-window features (CV)", pr_scores["mean_window_features"]),
    ]
    for lab, s in curves:
        fpr, tpr, _ = roc_curve(y, s)
        ax[0].plot(fpr, tpr, label=f"{lab}: {auroc(y, s):.3f}")
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    ax[0].set(xlabel="1 - specificity", ylabel="Sensitivity", title="ROC (1,295 patients)")
    ax[0].legend(fontsize=7, loc="lower right")
    bins = np.linspace(0, 1, 11)
    for lab, s in [("Raw scan score", s_primary), ("Platt (CV)", cv_recalibrate(s_primary, y, g, "platt"))]:
        idx = np.clip(np.digitize(s, bins[1:-1]), 0, 9)
        xs = [s[idx == b].mean() for b in range(10) if (idx == b).sum() >= 10]
        ys_ = [y[idx == b].mean() for b in range(10) if (idx == b).sum() >= 10]
        ax[1].plot(xs, ys_, "o-", label=lab)
    ax[1].plot([0, 1], [0, 1], "k:", lw=0.8)
    ax[1].set(xlabel="Predicted P(PAI >= 3)", ylabel="Observed lesion fraction", title="Calibration (bins n >= 10)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "roc_calibration.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for lab, name, col in [(0, "healthy", "tab:blue"), (1, "lesion", "tab:red")]:
        ax.hist(
            s_primary[y == lab],
            bins=20,
            range=(0, 1),
            alpha=0.55,
            label=f"{name} (n={int((y == lab).sum())})",
            color=col,
        )
    ax.set(xlabel="Image score: max window P(PAI >= 3)", ylabel="Patients")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "score_distribution.png", dpi=200)
    plt.close(fig)
    print("done")


if __name__ == "__main__":
    main()
