# paiscan - SPEC (written 3 Dec 2026, before any results were looked at)

## Problem
Torgersen et al. (Int Endod J 2026, doi:10.1111/iej.70268) trained ResNet50, EfficientNet-B3 and ConvNeXt-Tiny
to score the Periapical Index (PAI 1-5) on 12 x 12 mm apex-centred clips from 17,549 intraoral radiographs (Oslo),
and released the weights under the MIT licence (Hugging Face geraldOslo/pai-meets-ai). Their test set (200 clips,
40 per class) was from the same source. Nothing is yet known about how the open weights behave on radiographs from
another clinic, device and labelling protocol.

## What paiscan adds
1. A CPU-only, pip-installable package that downloads the released weights at a pinned revision, verifies SHA-256
   and loads them without unpickling (`weights_only=True`).
2. Whole-radiograph use: public datasets have no apex coordinates, so paiscan slides 12 mm windows over the
   radiograph (pixel size assumed) and aggregates window-level P(PAI >= 3) to an image score (max, top-2 mean,
   mean, noisy-OR). "Whole" mode (resize full image) is a reference for the misuse the model card warns about.
3. External evaluation on an independent public dataset with patient-clustered bootstrap CIs, calibration
   (intercept, slope, ECE, Brier), threshold transfer (paper's PAI >= 3 cut-off at P = 0.5), patient-grouped
   cross-validated recalibration (Platt, isotonic), and a frozen-feature linear probe (does the representation
   transfer even if the head does not?).
4. Sensitivity: pixel size (0.040 / 0.052 / 0.070 mm), normalisation (training-code statistics vs model-card
   ImageNet statistics), aggregator, single models vs ensemble.

## Data
Lesion_Dataset (Can Z, Zenodo 2026, doi:10.5281/zenodo.18824283, CC BY 4.0): 2,285 grayscale periapical
radiographs (690 or 692 x 440 px), 1,295 patients, Ankara; image-level labels healthy_root (1,093) / lesion (1,192)
by expert visual assessment; 114 patients have images in both classes. Downloaded by script, never redistributed.
Label mapping (pre-specified): lesion = positive, compared with model P(PAI >= 3) ("diseased" in the paper's
dichotomy). This is a different reference standard (lesion present/absent on a whole view, not PAI on one apex),
so results measure transfer to a related task, not reproduction of the paper's QWK.

## Pre-specified primary analysis
- Unit: one randomly chosen image per patient (seed 0), all 1,295 patients (no clustering left).
- Configuration: equal-weight ensemble, pixel size 0.052 mm (=231 px windows, stride 50 %), training-code
  normalisation (0.378 / 0.167), max aggregation, threshold P >= 0.5.
- Pixel size rationale: 690 px across a size-2 sensor of about 36 mm gives about 0.052 mm/px. The true pixel size
  of this dataset is not published; this is an assumption, tested in sensitivity analyses.
- Metrics: AUROC (95 % bootstrap CI, 2,000 resamples), Brier, ECE (10 bins), calibration intercept/slope,
  sensitivity/specificity/PPV/NPV at 0.5.
- Secondary: all 2,285 images with patient-clustered bootstrap (whole mode); single models; aggregators;
  5-fold patient-grouped CV recalibration and linear probe (features from whole mode and from the window with the
  highest ensemble score); sensitivity subsets of 300 patients.

## Acceptance criteria
- Tests pass on Python 3.10-3.12 (CI), ruff clean; tests need no weights or data.
- Every number in README / technical note is read from results/*.json produced by experiments/analyse.py.
- README states: research and education use only, not a medical device; weights MIT (Torgersen); data CC BY 4.0
  (Can); independent implementation (no code copied from PAI-meets-AI).

## Repo
Name: paiscan. Description: "External validation of open-weight periapical index (PAI) models on whole periapical
radiographs: window scanning, calibration, recalibration (research use only)". Topics: dental-ai, endodontics,
periapical-index, apical-periodontitis, external-validation, calibration, deep-learning, radiology, pytorch, open-science.

## Amendments (3 Dec 2026, recorded as they happened)
1. After the primary results were seen, a post-hoc control was added for the linear probe
   (experiments/controls.py): ImageNet-only ResNet50 features and 34 intensity statistics, same CV. Reported as post-hoc.
2. For compute time (2 CPU cores), the 0.070 mm and ImageNet-normalisation sensitivity runs were cut from 300 to 150
   patients before their results were seen (the 0.070 mm run uses 40 windows per image; a partial 300-patient run of 31 images
   was abandoned and not analysed). The 0.040 mm run kept 300.
3. Linear-probe details fixed before any scan result was seen (in src/paiscan/evaluate.py and experiments/analyse.py):
   L2 logistic regression with C = 0.01 (not tuned) and a third feature set, the mean over windows.
4. After internal review (4 Dec 2026), the 0.040 mm sensitivity run was extended from 300 to all 1,295 patients,
   because the subset estimates were imprecise; a check of paiscan's preprocessing against the authors' torchvision
   pipeline (60 images) and an image-width-by-label table were added. The ensemble-vs-best-single comparison is
   labelled post hoc (best model chosen on the test data).
