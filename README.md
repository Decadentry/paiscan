# paiscan

[![tests](https://github.com/Decadentry/paiscan/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/paiscan/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24800980.svg)](https://doi.org/10.5281/zenodo.24800980)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10-3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](pyproject.toml)

**External validation of open-weight Periapical Index (PAI) models on whole periapical radiographs.**

> Research and education use only. Not a medical device. Do not use for diagnosis or treatment decisions.

Torgersen et al. trained ResNet50, EfficientNet-B3 and ConvNeXt-Tiny to score the Periapical Index (PAI 1-5) on
12 x 12 mm apex-centred clips from 17,549 intraoral radiographs and released the weights under the MIT licence
([paper](https://doi.org/10.1111/iej.70268), [weights](https://huggingface.co/geraldOslo/pai-meets-ai),
[code](https://github.com/geraldOslo/PAI-meets-AI)). Their test set came from the same source.
`paiscan` asks what happens when those open weights meet radiographs from another clinic:

- downloads the released weights at a pinned revision, checks SHA-256 and loads them without unpickling;
- applies them to **whole** periapical radiographs (no apex coordinates needed) by scanning 12 mm windows and
  aggregating window-level P(PAI >= 3) into one image score;
- evaluates on independent data: patient-clustered bootstrap CIs, calibration, threshold transfer,
  patient-grouped cross-validated recalibration and frozen-feature linear probes;
- runs on a laptop CPU (about 3 s per radiograph for the three-model ensemble with 15 windows, 2 cores).

`paiscan` is an independent implementation (no code copied from PAI-meets-AI) and is not affiliated with or
endorsed by the original authors.

## Quickstart

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU PyTorch
pip install git+https://github.com/Decadentry/paiscan
paiscan weights                                  # download + verify the three checkpoints (~250 MB, MIT)
paiscan scan radiograph.tif --pixel-size 0.04    # JSON: image score + top windows (set your detector's mm/pixel)
paiscan grid --height 440 --width 690            # show the 12 mm window grid (no model needed)
paiscan evaluate scores.csv --group patient      # AUROC (patient bootstrap CI), calibration, threshold metrics
```

```python
from paiscan.models import load_ensemble
from paiscan.preprocess import load_gray
from paiscan.scan import scan_image

models = load_ensemble()
res = scan_image(load_gray("radiograph.tif"), models, pixel_size_mm=0.04)
print(res.image_score("ensemble", "max"))  # uncalibrated P(PAI >= 3) of the most suspicious window
```

## External evaluation on the public Lesion_Dataset

Data: Lesion_Dataset (Can, Zenodo 2026, [doi:10.5281/zenodo.18824283](https://doi.org/10.5281/zenodo.18824283),
CC BY 4.0): 2,285 periapical radiographs of 1,295 patients from one clinic in Ankara, labelled healthy root (1,093)
or periapical lesion (1,192) by expert visual assessment. It is downloaded by `scripts/download_lesion_dataset.py`
and never redistributed here.

The reference standard differs from the paper's (lesion present/absent on a whole radiograph vs PAI on one apex),
and the pixel size of the dataset is not published (assumed 0.052 mm, see sensitivity). So these results measure
**transfer to a related task**, not a reproduction of the paper's five-class QWK.

Pre-specified primary analysis (see [docs/SPEC.md](docs/SPEC.md)): one random image per patient (1,295 patients,
695 lesion), three-model ensemble, 231-pixel windows (12 mm at 0.052 mm/pixel, 50 % overlap, 15 per image),
max aggregation, threshold 0.5.

### Main findings

- **Window scanning beats naive resizing.** The pre-specified ensemble separated lesion from healthy radiographs
  with AUROC 0.725 (95 % CI 0.697 to 0.751), 0.102 (0.059 to 0.144) above resizing the whole radiograph (0.623),
  which the model card already warns against.
- **The max-aggregated image score is miscalibrated, and the window count drives it.** With 15 windows the mean
  predicted P(PAI >= 3) was 0.667 against a lesion prevalence of 0.537 (specificity 0.387 at 0.5). Taking the
  maximum over more windows raises scores: mean P was 0.544 with 8 windows (0.040 mm/pixel, all 1,295 patients;
  ECE 0.031, specificity 0.662) and 0.825 with 40 windows (0.070 mm, 150 patients; specificity 0.081). The
  paper's own figures (sensitivity 83 %, specificity 90 %) are for single apex-centred clips, a different task.
  Cross-validated Platt scaling brought the ECE of the primary score from 0.134 to 0.040 (a monotone map, so AUROC
  cannot change; 0.724 vs 0.725 is a fold artefact). Calibration-in-the-large also depends on this dataset's
  curated prevalence.
- **The ensemble did not outperform ResNet50 here.** ResNet50 alone reached 0.752 (ensemble minus ResNet50
  -0.027, -0.051 to -0.004; post hoc, best model chosen on the same data); EfficientNet-B3 0.696, ConvNeXt-Tiny
  0.638. On the authors' own test set the ensemble had the highest QWK (0.79), with overlapping CIs.
- **Frozen features separate this dataset well, much of it without PAI training.** A cross-validated linear probe
  reached AUROC 0.920 on whole-image features (3 models) and 0.956 on mean window features. In a post-hoc control on
  whole-image ResNet50 features, the released PAI weights gave 0.920 and ImageNet-only weights 0.896 (difference
  +0.024, 0.004 to 0.044); intensity statistics alone gave 0.620. The control was not repeated on window features.
  Image size did not track the label (692-pixel-wide images: 49 healthy, 65 lesion). Other dataset cues (root
  fillings, restorations, acquisition differences, label noise from image-level expert reading) cannot be excluded.
  Models trained on this dataset by its authors reported AUC up to 0.99 ([Can & Aydin 2025](https://doi.org/10.3390/diagnostics15161997)).
- **Larger windows look slightly better but not significantly.** At 0.040 mm/pixel (8 windows) AUROC was 0.743 vs
  0.725 (+0.018, -0.016 to 0.053, all 1,295 patients). Model-card ImageNet normalisation gave +0.016 (-0.005 to
  0.038, 150 patients).
- **paiscan's preprocessing matches the authors' torchvision pipeline closely** (60 images: image-score correlation
  0.998, mean absolute difference 0.010).

![ROC and calibration](docs/figures/roc_calibration.png)

**Table 1. Zero-shot and adapted performance** (1,295 patients, one image each; prevalence 0.537). Recalibration and probes: 5-fold patient-grouped cross-validation.

| Setting | AUROC (95% CI) | Brier | ECE | Cal. intercept / slope | Mean P | Sens. at 0.5 | Spec. at 0.5 |
|---|---|---|---|---|---|---|---|
| Window scan, ensemble, max (primary) | 0.725 (0.697 to 0.751) | 0.230 | 0.134 | -0.71 / 0.66 | 0.667 | 0.866 | 0.387 |
| Whole image resized, ensemble | 0.623 (0.593 to 0.655) | 0.295 | 0.214 | 1.20 / 0.26 | 0.330 | 0.319 | 0.863 |
| Window scan + Platt recalibration | 0.724 (0.696 to 0.749) | 0.212 | 0.040 | 0.00 / 0.99 | 0.536 | 0.646 | 0.705 |
| Window scan + isotonic recalibration | 0.716 (0.687 to 0.743) | 0.211 | 0.030 | 0.00 / 0.54 | 0.536 | 0.712 | 0.643 |
| Linear probe, whole-image features (3 models concatenated) | 0.920 (0.906 to 0.934) | 0.112 | 0.026 | 0.01 / 0.80 | 0.536 | 0.845 | 0.842 |
| Linear probe, top-window features (3 models) | 0.867 (0.847 to 0.886) | 0.151 | 0.066 | 0.02 / 0.65 | 0.535 | 0.790 | 0.790 |
| Linear probe, mean window features (3 models) | 0.956 (0.945 to 0.966) | 0.081 | 0.025 | 0.07 / 0.85 | 0.532 | 0.891 | 0.890 |

Paired differences (patient bootstrap, 2,000 resamples): scan minus whole image +0.102 (0.059 to 0.144); ensemble minus resnet50 -0.027 (-0.051 to -0.004); mean-window probe minus zero-shot scan +0.231 (0.206 to 0.260).

**Table 2. AUROC (95% CI) by model and window aggregation** (window scan, 1,295 patients)

| Model | max | top2 | mean | noisy_or | Whole image, all 2,285 images |
|---|---|---|---|---|---|
| ensemble | 0.725 (0.697 to 0.751) | 0.735 (0.707 to 0.760) | 0.707 (0.678 to 0.733) | 0.733 (0.706 to 0.759) | 0.626 (0.600 to 0.652) |
| resnet50 | 0.752 (0.725 to 0.778) | 0.754 (0.728 to 0.780) | 0.733 (0.706 to 0.760) | 0.761 (0.735 to 0.787) | 0.643 (0.617 to 0.667) |
| efficientnet_b3 | 0.696 (0.669 to 0.724) | 0.687 (0.659 to 0.715) | 0.627 (0.596 to 0.655) | 0.678 (0.649 to 0.707) | 0.594 (0.568 to 0.620) |
| convnext_tiny | 0.638 (0.607 to 0.668) | 0.638 (0.608 to 0.666) | 0.624 (0.591 to 0.653) | 0.644 (0.613 to 0.673) | 0.523 (0.497 to 0.551) |

Whole-image column: all 2,285 images, bootstrap over patients.

**Table 3. Sensitivity analyses** (ensemble, max; each compared with the primary setting on the same patients)

| Setting | Patients | Windows/image | AUROC (95% CI) | Primary on same patients | Difference (95% CI) | Mean P | Spec. at 0.5 |
|---|---|---|---|---|---|---|---|
| Pixel size 0.040 mm (300 px windows) | 1295 | 8 | 0.743 (0.716 to 0.769) | 0.725 | +0.018 (-0.016 to 0.053) | 0.544 | 0.662 |
| Pixel size 0.070 mm (171 px) | 150 | 40 | 0.665 (0.575 to 0.752) | 0.755 | -0.090 (-0.186 to 0.004) | 0.825 | 0.081 |
| ImageNet normalisation (model card) | 150 | 15 | 0.771 (0.694 to 0.839) | 0.755 | +0.016 (-0.005 to 0.038) | 0.668 | 0.452 |

**Table 4. Probe controls (post hoc)** (whole-image features, same folds)

| Features | n features | AUROC (95% CI) |
|---|---|---|
| PAI-fine-tuned ResNet50 | 2048 | 0.920 (0.905 to 0.934) |
| ImageNet-only ResNet50 (resnet50.a1_in1k) | 2048 | 0.896 (0.879 to 0.913) |
| Intensity histogram + mean + SD | 34 | 0.620 (0.591 to 0.651) |

PAI-fine-tuned minus ImageNet-only: +0.024 (0.004 to 0.044).

**Table 5. Predicted PAI class (ensemble argmax) at the highest-scoring window**

| Label | PAI1 | PAI2 | PAI3 | PAI4 | PAI5 |
|---|---|---|---|---|---|
| healthy | 114 | 46 | 389 | 48 | 3 |
| lesion | 65 | 21 | 450 | 92 | 67 |

Confidence intervals for the recalibrated and probe rows resample fixed out-of-fold predictions, so they leave out
refitting variability and are somewhat too narrow.

## Reproduce

```bash
pip install -e ".[dev]"
python scripts/download_lesion_dataset.py --out data/lesion
paiscan weights
bash experiments/run_all_extract.sh data/lesion     # cache model outputs (about 2-3 h on 2 CPU cores)
python experiments/analyse.py                       # results/*.json, docs/figures, docs/results_tables.md
python experiments/controls.py                      # results/probe_controls.json (post-hoc probe control)
python experiments/preproc_check.py                 # results/preprocessing_check.json
python experiments/tables.py                        # docs/results_tables.md
python -m pytest -q
```

Every number in this README and in the technical note is read from `results/*.json`.

## Limitations

- **Different reference standard.** Image-level expert "lesion" labels on whole radiographs, not PAI scores on
  apex-centred clips; the image may show several roots and the label refers to the view as a whole.
- **Pixel size unknown.** The dataset does not publish mm/pixel; 0.052 mm was assumed before looking at results and
  varied in sensitivity analyses.
- **Window scanning is not apex localisation.** Windows may contain no apex, several apices, crowns or restorations;
  the models were not trained for that. Taking the maximum over many windows inflates scores and false positives
  (multiple comparisons); recalibrate locally before using any threshold.
- **Input formats.** 8-bit grayscale is divided by 255 as in training; 16-bit and float images are min-max scaled
  (no fixed white level), so export 8-bit images for comparable scores.
- **One external source.** One clinic, one labelling protocol; results may not carry over to other clinics.
- **Linear probes are fitted on this dataset** (cross-validated by patient). They show what the frozen features can
  separate here, not a ready-to-use classifier; dataset-specific shortcuts cannot be excluded (see controls).
- No information on patients, devices or exposure settings is available, so subgroup analyses are not possible.

## Intended use

Research and education: benchmarking open dental imaging models, teaching external validation and calibration,
and planning local validation studies. Not for clinical use, triage or any patient-level decision.

## How to cite

Please cite this software (see [CITATION.cff](CITATION.cff)):

- Boustani Hezarani H. paiscan: external validation of open-weight periapical index models on whole periapical
  radiographs (v1.0.0). Zenodo 2026. doi:[10.5281/zenodo.24800981](https://doi.org/10.5281/zenodo.24800981)
  (all versions: [10.5281/zenodo.24800980](https://doi.org/10.5281/zenodo.24800980))

and also:

- Torgersen G, Winsnes K, Handal T, Diep MT, Ørstavik D, Sunde PT. Open-Weight Deep Learning for Periapical Index
  Scoring: Training and Comparison of Convolutional Neural Network Models Based on Three Distinct Architectures and
  an Ensemble Approach. *Int Endod J* 2026. doi:10.1111/iej.70268
- Torgersen G. PAI-meets-AI model weights (MIT). Hugging Face 2025. doi:10.57967/hf/7112
- Can Z. Lesion_Dataset: Periapical Radiographs for Lesion Classification. Zenodo 2026. doi:10.5281/zenodo.18824283
  (CC BY 4.0)

## Technical note

A 4-page technical note (methods, results, limitations) is in [docs/technical_note.pdf](docs/technical_note.pdf)
and on Zenodo: doi:[10.5281/zenodo.24801018](https://doi.org/10.5281/zenodo.24801018).

## Acknowledgements

Thanks to Gerald Torgersen and co-authors for releasing their trained weights and code under the MIT licence, and to
Zuhal Can and the clinicians who curated and openly licensed the Lesion_Dataset.

## Licence

Code: MIT, copyright Hossein Boustani Hezarani / Decadentry. Model weights: MIT, Torgersen et al. (downloaded, not
included). Data: CC BY 4.0, Can (downloaded, not included).
