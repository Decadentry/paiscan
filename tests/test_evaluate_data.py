import numpy as np
import pytest
from PIL import Image

from paiscan.data import index_lesion_dataset, one_per_patient
from paiscan.evaluate import cv_linear_probe, cv_recalibrate, grouped_folds


def _fake_dataset(root):
    d = root / "Lesion_Dataset"
    for sub in ("healthy_root", "lesion"):
        (d / sub).mkdir(parents=True)
    img = Image.fromarray(np.zeros((8, 8), np.uint8))
    for i in range(6):
        img.save(d / "healthy_root" / f"P{i:06d}_001.TIF")
        img.save(d / "lesion" / f"P{i + 3:06d}_002.TIF")
    return root


def test_index_and_one_per_patient(tmp_path):
    df = index_lesion_dataset(_fake_dataset(tmp_path))
    assert len(df) == 12 and df.label.sum() == 6
    one = one_per_patient(df, seed=0)
    assert one.patient.is_unique and len(one) == 9
    assert len(one_per_patient(df, n=4, seed=0)) == 4
    with pytest.raises(FileNotFoundError):
        index_lesion_dataset(tmp_path / "missing")


def test_grouped_folds_never_split_patient():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(60), 2)
    y = rng.integers(0, 2, 120)
    for tr, te in grouped_folds(y, groups, 5):
        assert not set(groups[tr]) & set(groups[te])


def test_recalibration_improves_bias():
    rng = np.random.default_rng(3)
    n = 1000
    y = rng.integers(0, 2, n)
    s = np.clip(0.9 - 0.1 * y + rng.normal(0, 0.05, n), 0.01, 0.99)  # inverted + overconfident
    groups = np.arange(n)
    for method in ("platt", "isotonic"):
        p = cv_recalibrate(s, y, groups, method)
        assert abs(p.mean() - y.mean()) < 0.05
    with pytest.raises(KeyError):
        cv_recalibrate(s, y, groups, "beta")


def test_linear_probe_learns_signal():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 300)
    X = rng.normal(0, 1, (300, 10))
    X[:, 0] += 2 * y
    p = cv_linear_probe(X, y, np.arange(300), C=1.0)
    from paiscan.metrics import auroc

    assert auroc(y, p) > 0.85
