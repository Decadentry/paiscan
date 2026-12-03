"""Render docs/results_tables.md from results/*.json (no other source of numbers)."""

from __future__ import annotations

import json
from pathlib import Path

R = Path("results")


def j(name: str) -> dict:
    return json.loads((R / name).read_text())


def f3(x: float) -> str:
    return f"{x:.3f}"


def ci(v: list[float]) -> str:
    return f"{v[0]:.3f} to {v[1]:.3f}"


def row(name: str, m: dict) -> str:
    return (
        f"| {name} | {f3(m['auroc'])} ({ci(m['auroc_ci95'])}) | {f3(m['brier'])} | {f3(m['ece'])} | "
        f"{m['cal_intercept']:.2f} / {m['cal_slope']:.2f} | {f3(m['mean_p'])} | {f3(m['sensitivity'])} | "
        f"{f3(m['specificity'])} |"
    )


HEAD = (
    "| Setting | AUROC (95% CI) | Brier | ECE | Cal. intercept / slope | Mean P | Sens. at 0.5 | Spec. at 0.5 |\n"
    "|---|---|---|---|---|---|---|---|"
)


def main() -> None:
    c, p, a, s, m, w = (
        j(x)
        for x in (
            "cohort.json",
            "primary.json",
            "adaptation.json",
            "sensitivity.json",
            "models_aggregators.json",
            "whole_all.json",
        )
    )
    pc = j("probe_controls.json") if (R / "probe_controls.json").exists() else None
    out = []
    out.append(
        f"**Table 1. Zero-shot and adapted performance** (1,295 patients, one image each; prevalence "
        f"{f3(p['metrics']['prevalence'])}). Recalibration and probes: 5-fold patient-grouped cross-validation.\n"
    )
    out.append(HEAD)
    out.append(row("Window scan, ensemble, max (primary)", p["metrics"]))
    out.append(row("Whole image resized, ensemble", p["whole_same_images"]))
    out.append(row("Window scan + Platt recalibration", a["recal_platt"]))
    out.append(row("Window scan + isotonic recalibration", a["recal_isotonic"]))
    out.append(row("Linear probe, whole-image features (3 models concatenated)", a["probe_whole_image_features"]))
    out.append(row("Linear probe, top-window features (3 models)", a["probe_top_window_features"]))
    out.append(row("Linear probe, mean window features (3 models)", a["probe_mean_window_features"]))
    d = p["delta_scan_minus_whole"]
    e = p["delta_ensemble_minus_best_single"]
    out.append(
        f"\nPaired differences (patient bootstrap, 2,000 resamples): scan minus whole image "
        f"{d['delta_auroc']:+.3f} ({ci(d['ci95'])}); ensemble minus {e['best_single']} "
        f"{e['delta_auroc']:+.3f} ({ci(e['ci95'])}); mean-window probe minus zero-shot scan "
        f"{a['delta_probe_mean_window_minus_raw']['delta_auroc']:+.3f} "
        f"({ci(a['delta_probe_mean_window_minus_raw']['ci95'])}).\n"
    )
    out.append("**Table 2. AUROC (95% CI) by model and window aggregation** (window scan, 1,295 patients)\n")
    aggs = list(next(iter(m.values())).keys())
    out.append("| Model | " + " | ".join(aggs) + " | Whole image, all 2,285 images |")
    out.append("|---|" + "---|" * (len(aggs) + 1))
    for k, v in m.items():
        cells = [f"{f3(v[h]['auroc'])} ({ci(v[h]['ci95'])})" for h in aggs]
        out.append(f"| {k} | " + " | ".join(cells) + f" | {f3(w[k]['auroc'])} ({ci(w[k]['auroc_ci95'])}) |")
    out.append("\nWhole-image column: all 2,285 images, bootstrap over patients.\n")
    out.append(
        "**Table 3. Sensitivity analyses** (ensemble, max; each compared with the primary setting on the same "
        "patients)\n"
    )
    out.append(
        "| Setting | Patients | Windows/image | AUROC (95% CI) | Primary on same patients | Difference (95% CI) | "
        "Mean P | Spec. at 0.5 |"
    )
    out.append("|---|---|---|---|---|---|---|---|")
    names = {
        "pixel_0.040": "Pixel size 0.040 mm (300 px windows)",
        "pixel_0.070": "Pixel size 0.070 mm (171 px)",
        "imagenet_norm_0.052": "ImageNet normalisation (model card)",
    }
    for k, v in s.items():
        if not isinstance(v, dict):
            continue
        dd = v["delta_vs_primary"]
        out.append(
            f"| {names.get(k, k)} | {v['n']} | {v['windows_per_image'][0]} | {f3(v['auroc'])} "
            f"({ci(v['auroc_ci95'])}) | {f3(v['primary_same_patients']['auroc'])} | "
            f"{dd['delta_auroc']:+.3f} ({ci(dd['ci95'])}) | {f3(v['mean_p'])} | {f3(v['specificity'])} |"
        )
    if pc:
        out.append("\n**Table 4. Probe controls (post hoc)** (whole-image features, same folds)\n")
        out.append("| Features | n features | AUROC (95% CI) |")
        out.append("|---|---|---|")
        for k, lab in [
            ("pai_resnet50_whole", "PAI-fine-tuned ResNet50"),
            ("imagenet_resnet50_whole", "ImageNet-only ResNet50 (resnet50.a1_in1k)"),
            ("intensity_histogram", "Intensity histogram + mean + SD"),
        ]:
            out.append(f"| {lab} | {pc[k]['n_features']} | {f3(pc[k]['auroc'])} ({ci(pc[k]['ci95'])}) |")
        dd = pc["delta_pai_minus_imagenet_resnet50_whole"]
        out.append(f"\nPAI-fine-tuned minus ImageNet-only: {dd['delta_auroc']:+.3f} ({ci(dd['ci95'])}).\n")
    t = p["argmax_pai_at_top_window"]
    out.append("**Table 5. Predicted PAI class (ensemble argmax) at the highest-scoring window**\n")
    out.append("| Label | " + " | ".join(t["healthy"].keys()) + " |")
    out.append("|---|" + "---|" * 5)
    for lab in ("healthy", "lesion"):
        out.append(f"| {lab} | " + " | ".join(str(x) for x in t[lab].values()) + " |")
    Path("docs/results_tables.md").write_text(
        "# Results tables (generated by experiments/tables.py from results/*.json)\n\n" + "\n".join(out) + "\n"
    )
    print("\n".join(out))


if __name__ == "__main__":
    main()
