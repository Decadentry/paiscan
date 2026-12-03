paiscan v1.0.0 - first public release.

External validation of the open-weight Periapical Index models of Torgersen et al. (Int Endod J 2026,
doi:10.1111/iej.70268; weights MIT) on whole periapical radiographs from an independent public dataset
(Lesion_Dataset, doi:10.5281/zenodo.18824283, CC BY 4.0; 1,295 patients).

- CPU-only package + CLI: safe weight loading, 12 mm window scanning, calibration, recalibration, linear probes.
- Pre-specified primary result: ensemble AUROC 0.725 (95% CI 0.697 to 0.751) vs 0.623 for naive whole-image resizing;
  max-aggregated scores overpredict (mean 0.667 vs prevalence 0.537) and need local recalibration.
- Technical note attached (technical_note.pdf).

Research and education use only; not a medical device. Independent implementation, not endorsed by the original authors.
