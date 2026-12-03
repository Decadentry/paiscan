"""Turn per-window PAI probabilities into one image-level score."""

from __future__ import annotations

import numpy as np


def p_disease(probs: np.ndarray, threshold_class: int = 3) -> np.ndarray:
    """P(PAI >= threshold_class) from probabilities over PAI 1..5 (last axis)."""
    probs = np.asarray(probs, dtype=float)
    if probs.shape[-1] != 5:
        raise ValueError("expected 5 PAI classes on the last axis")
    if not 2 <= threshold_class <= 5:
        raise ValueError("threshold_class must be 2..5")
    return probs[..., threshold_class - 1 :].sum(-1)


def expected_pai(probs: np.ndarray) -> np.ndarray:
    """Expected PAI score (1..5)."""
    return (np.asarray(probs, dtype=float) * np.arange(1, 6)).sum(-1)


def _max(p: np.ndarray) -> float:
    return float(np.max(p))


def _mean(p: np.ndarray) -> float:
    return float(np.mean(p))


def _top2(p: np.ndarray) -> float:
    k = min(2, p.size)
    return float(np.mean(np.sort(p)[-k:]))


def _noisy_or(p: np.ndarray) -> float:
    q = np.clip(p, 0.0, 1.0 - 1e-12)
    return float(1.0 - np.exp(np.sum(np.log1p(-q))))


AGGREGATORS = {"max": _max, "top2": _top2, "mean": _mean, "noisy_or": _noisy_or}


def aggregate(window_scores: np.ndarray, how: str = "max") -> float:
    """Image-level score from window-level P(disease)."""
    if how not in AGGREGATORS:
        raise KeyError(f"unknown aggregator {how!r}; choose from {sorted(AGGREGATORS)}")
    p = np.asarray(window_scores, dtype=float).ravel()
    if p.size == 0:
        raise ValueError("no windows")
    return AGGREGATORS[how](p)


def ensemble(prob_list: list[np.ndarray]) -> np.ndarray:
    """Equal-weight soft voting (mean of class probabilities), as in the paper."""
    return np.mean(np.stack([np.asarray(p, dtype=float) for p in prob_list]), axis=0)
