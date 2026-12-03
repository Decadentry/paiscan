"""Discrimination, calibration and patient-clustered bootstrap."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import roc_auc_score


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Area under the ROC curve (nan if one class is missing)."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    """Mean squared error of probabilities."""
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_intercept_slope(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Logistic calibration: slope from logit(y) ~ a + b*logit(p); intercept as calibration-in-the-large
    (offset model with slope fixed at 1). Unpenalised Newton fits."""
    y = np.asarray(y, float)
    z = _logit(p)
    # slope model
    X = np.column_stack([np.ones_like(z), z])
    beta = np.zeros(2)
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(X @ beta)))
        W = mu * (1 - mu) + 1e-12
        step = np.linalg.solve(X.T @ (X * W[:, None]) + 1e-9 * np.eye(2), X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    # intercept with offset z
    a = 0.0
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(a + z)))
        step = np.sum(y - mu) / (np.sum(mu * (1 - mu)) + 1e-12)
        a += step
        if abs(step) < 1e-10:
            break
    return float(a), float(beta[1])


def threshold_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    """Sensitivity, specificity, PPV, NPV, accuracy at ``thr`` (positive if p >= thr)."""
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    def div(a: int, b: int) -> float:
        return a / b if b else float("nan")

    return {
        "sensitivity": div(tp, tp + fn),
        "specificity": div(tn, tn + fp),
        "ppv": div(tp, tp + fp),
        "npv": div(tn, tn + fn),
        "accuracy": div(tp + tn, len(y)),
        "positive_rate": float(pred.mean()),
    }


def summary(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict[str, float]:
    """AUROC, Brier, ECE, calibration intercept/slope, threshold metrics."""
    a, b = calibration_intercept_slope(y, p)
    out = {
        "n": int(len(y)),
        "prevalence": float(np.mean(y)),
        "auroc": auroc(y, p),
        "brier": brier(y, p),
        "ece": ece(y, p),
        "cal_intercept": a,
        "cal_slope": b,
        "mean_p": float(np.mean(p)),
    }
    out.update(threshold_metrics(y, p, thr))
    return out


def cluster_bootstrap(
    stat: Callable[[np.ndarray], float],
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Percentile CI of ``stat(index_array)`` resampling whole clusters (patients) with replacement.

    Returns (estimate on all rows, lower, upper).
    """
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    est = stat(np.arange(len(groups)))
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        v = stat(idx)
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return float(est), float("nan"), float("nan")
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(est), float(lo), float(hi)
