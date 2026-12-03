import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from paiscan.metrics import (
    auroc,
    brier,
    calibration_intercept_slope,
    cluster_bootstrap,
    ece,
    summary,
    threshold_metrics,
)


def test_auroc_matches_sklearn_and_nan():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = rng.random(200) + 0.3 * y
    assert auroc(y, s) == pytest.approx(roc_auc_score(y, s))
    assert np.isnan(auroc(np.ones(5), np.arange(5)))


def test_brier_ece_perfect():
    y = np.array([0, 1, 0, 1])
    assert brier(y, y.astype(float)) == 0
    assert ece(y, y.astype(float)) == 0


def test_calibration_recovers_known_values():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, 20000)
    p = 1 / (1 + np.exp(-z))
    y = rng.random(20000) < 1 / (1 + np.exp(-(0.5 * z)))  # true slope 0.5
    a, b = calibration_intercept_slope(y, p)
    assert b == pytest.approx(0.5, abs=0.05)
    y2 = rng.random(20000) < p
    a2, b2 = calibration_intercept_slope(y2, p)
    assert a2 == pytest.approx(0, abs=0.05) and b2 == pytest.approx(1, abs=0.05)


def test_threshold_metrics():
    m = threshold_metrics(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.6, 0.1]))
    assert m["sensitivity"] == 0.5 and m["specificity"] == 0.5 and m["ppv"] == 0.5 and m["accuracy"] == 0.5
    m2 = threshold_metrics(np.array([0, 0]), np.array([0.1, 0.2]))
    assert np.isnan(m2["sensitivity"]) and np.isnan(m2["ppv"])


def test_cluster_bootstrap_groups_whole_patients():
    y = np.array([0, 1] * 50)
    s = y + np.random.default_rng(2).normal(0, 1, 100)
    groups = np.repeat(np.arange(50), 2)
    est, lo, hi = cluster_bootstrap(lambda i: auroc(y[i], s[i]), groups, n_boot=300)
    assert lo <= est <= hi
    # identical clusters -> CI collapses
    est2, lo2, hi2 = cluster_bootstrap(lambda i: float(len(i)), np.zeros(10), n_boot=50)
    assert lo2 == hi2 == 10


def test_summary_keys():
    out = summary(np.array([0, 1, 1, 0]), np.array([0.2, 0.7, 0.6, 0.4]))
    for k in ("auroc", "brier", "ece", "cal_slope", "sensitivity", "prevalence"):
        assert k in out
