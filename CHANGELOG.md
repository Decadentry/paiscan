# Changelog

## 1.0.0 (2026-12-04)
First public release.
- Download + SHA-256 verification + safe loading of the MIT-licensed PAI-meets-AI weights (pinned revision).
- Whole-radiograph window scanning (12 mm windows, assumed pixel size) with max / top-2 / mean / noisy-OR aggregation.
- Metrics: AUROC with patient-clustered bootstrap, Brier, ECE, calibration intercept/slope, threshold metrics.
- Patient-grouped cross-validated Platt / isotonic recalibration and frozen-feature linear probes.
- CLI: `weights`, `grid`, `scan`, `evaluate`.
- External evaluation on the public Lesion_Dataset (CC BY 4.0) with sensitivity analyses and controls; technical note.
