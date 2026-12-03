"""Patient-grouped cross-validated recalibration and linear probing."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def grouped_folds(y: np.ndarray, groups: np.ndarray, k: int = 5, seed: int = 0):
    """Stratified folds that never split a patient."""
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))


def cv_recalibrate(
    score: np.ndarray, y: np.ndarray, groups: np.ndarray, method: str = "platt", k: int = 5, seed: int = 0
) -> np.ndarray:
    """Out-of-fold recalibrated probabilities (Platt on logit(score), or isotonic)."""
    score, y = np.asarray(score, float), np.asarray(y).astype(int)
    out = np.empty(len(y))
    for tr, te in grouped_folds(y, groups, k, seed):
        if method == "platt":
            m = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(score[tr])[:, None], y[tr])
            out[te] = m.predict_proba(_logit(score[te])[:, None])[:, 1]
        elif method == "isotonic":
            m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(score[tr], y[tr])
            out[te] = m.predict(score[te])
        else:
            raise KeyError(method)
    return out


def cv_linear_probe(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, C: float = 0.01, k: int = 5, seed: int = 0
) -> np.ndarray:
    """Out-of-fold probabilities of an L2 logistic regression on frozen features (standardised)."""
    X, y = np.asarray(X, float), np.asarray(y).astype(int)
    out = np.empty(len(y))
    for tr, te in grouped_folds(y, groups, k, seed):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        m.fit(X[tr], y[tr])
        out[te] = m.predict_proba(X[te])[:, 1]
    return out
