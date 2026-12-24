"""Calibration: does "90% AI" mean the essay is AI nine times out of ten?

A detector is calibrated if, among essays given probability p, a fraction p really are
AI-generated. Calibration is a property of the detector AND the population it is used
on: the same scores are miscalibrated as soon as the share of AI essays changes (see
`shift_prior`), which is the usual situation in deployment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Logistic function, computed without overflow for large |z|."""
    z = np.asarray(z, float)
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


# ------------------------------------------------------------------- reliability / ECE
@dataclass(frozen=True)
class Reliability:
    mean_pred: np.ndarray   # mean predicted probability in each bin
    frac_pos: np.ndarray    # observed fraction of positives in each bin
    count: np.ndarray       # essays in each bin
    ece: float              # expected calibration error
    mce: float              # maximum calibration error


def reliability(prob: np.ndarray, y: np.ndarray, n_bins: int = 15, equal_mass: bool = True) -> Reliability:
    """Reliability diagram data and expected calibration error.

        ECE = sum_b (n_b / n) * |mean_pred_b - frac_pos_b|

    Equal-mass bins (quantiles of the predictions) are the default: with equal-width
    bins, detectors that push nearly everything to 0 or 1 leave most bins empty and the
    estimate is dominated by two bins.
    """
    prob, y = np.asarray(prob, float), np.asarray(y, float)
    if equal_mass:
        edges = np.unique(np.quantile(prob, np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 2:
            edges = np.array([prob.min(), prob.max() + 1e-12])
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, prob, side="right") - 1, 0, len(edges) - 2)
    count = np.bincount(idx, minlength=len(edges) - 1).astype(float)
    keep = count > 0
    mean_pred = np.bincount(idx, weights=prob, minlength=len(count))[keep] / count[keep]
    frac_pos = np.bincount(idx, weights=y, minlength=len(count))[keep] / count[keep]
    gap = np.abs(mean_pred - frac_pos)
    ece = float(np.sum(count[keep] / len(prob) * gap))
    return Reliability(mean_pred, frac_pos, count[keep], ece, float(gap.max()))


def brier_decomposition(prob: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict[str, float]:
    """Brier score and Murphy's (1973) decomposition over equal-mass bins:

        Brier = reliability - resolution + uncertainty

    reliability  sum_b w_b (mean_pred_b - frac_pos_b)^2   calibration error (lower = better)
    resolution   sum_b w_b (frac_pos_b - base_rate)^2     how far bins separate (higher = better)
    uncertainty  base_rate (1 - base_rate)                difficulty of the task itself

    The identity is exact only when predictions are constant within a bin; the small
    remainder is returned as `within_bin`.
    """
    prob, y = np.asarray(prob, float), np.asarray(y, float)
    rel = reliability(prob, y, n_bins)
    w = rel.count / rel.count.sum()
    base = float(y.mean())
    out = {
        "brier": float(np.mean((prob - y) ** 2)),
        "reliability": float(np.sum(w * (rel.mean_pred - rel.frac_pos) ** 2)),
        "resolution": float(np.sum(w * (rel.frac_pos - base) ** 2)),
        "uncertainty": base * (1 - base),
    }
    out["within_bin"] = out["brier"] - (out["reliability"] - out["resolution"] + out["uncertainty"])
    return out


# --------------------------------------------------------------------- recalibration
def fit_platt(score: np.ndarray, y: np.ndarray, max_iter: int = 100, tol: float = 1e-10) -> tuple[float, float]:
    """Platt scaling: fit P(y = 1 | s) = sigmoid(a * s + b) by maximum likelihood.

    Two-parameter logistic regression solved with Newton's method (the Hessian is 2x2,
    so each step is a closed-form solve). The score is standardised internally for
    conditioning; the returned (a, b) apply to the raw score.
    """
    s, y = np.asarray(score, float), np.asarray(y, float)
    mu, sd = s.mean(), s.std() or 1.0
    x = (s - mu) / sd
    a, b = 0.0, math.log((y.mean() + 1e-12) / (1 - y.mean() + 1e-12))
    for _ in range(max_iter):
        p = _sigmoid(a * x + b)
        w = np.maximum(p * (1 - p), 1e-12)
        g = np.array([np.sum((p - y) * x), np.sum(p - y)])
        h = np.array([[np.sum(w * x * x), np.sum(w * x)], [np.sum(w * x), np.sum(w)]])
        step = np.linalg.solve(h, g)
        a, b = a - step[0], b - step[1]
        if np.max(np.abs(step)) < tol:
            break
    return a / sd, b - a * mu / sd


def apply_platt(score: np.ndarray, a: float, b: float) -> np.ndarray:
    return _sigmoid(a * np.asarray(score, float) + b)


def fit_isotonic(score: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isotonic regression by the pool-adjacent-violators algorithm (PAVA).

    Finds the non-decreasing step function of the score that minimises squared error to
    the labels. Returns (knots, values); use `apply_isotonic` to evaluate it.

    PAVA scans the labels in score order, keeping a stack of blocks; whenever a new
    block's mean is below the previous block's mean, the two are pooled. Each point is
    pushed and merged at most once, so the cost is O(n) after sorting.
    """
    s, y = np.asarray(score, float), np.asarray(y, float)
    # Essays with identical scores must get identical fitted values: pool them first.
    xs, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    ybar = np.bincount(inverse, weights=y) / counts
    means: list[float] = []
    weights: list[float] = []
    right: list[int] = []     # index (into xs) of the last point in each block
    for i in range(len(xs)):
        means.append(float(ybar[i]))
        weights.append(float(counts[i]))
        right.append(i)
        while len(means) > 1 and means[-2] > means[-1]:
            w = weights[-2] + weights[-1]
            m = (means[-2] * weights[-2] + means[-1] * weights[-1]) / w
            means[-2:], weights[-2:], right[-2:] = [m], [w], [right[-1]]
    left = [0] + [r + 1 for r in right[:-1]]
    # Each block is flat over the score span it covers; between blocks, interpolate.
    knots, values = [], []
    for l, r, m in zip(left, right, means):
        span = (xs[l],) if l == r else (xs[l], xs[r])
        knots.extend(span)
        values.extend([m] * len(span))
    return np.array(knots), np.array(values)


def apply_isotonic(score: np.ndarray, knots: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.interp(np.asarray(score, float), knots, values)


# ------------------------------------------------------------------------ prior shift
def shift_prior(prob: np.ndarray, train_prior: float, new_prior: float) -> np.ndarray:
    """Re-express a calibrated probability for a population with a different share of AI.

    Bayes' rule in odds form: posterior odds = likelihood ratio x prior odds, so moving
    from prior pi to pi' multiplies the odds by [pi' / (1 - pi')] / [pi / (1 - pi)].
    Valid when only the class balance changes (the score distributions within each
    class stay the same): "label shift".
    """
    prob = np.clip(np.asarray(prob, float), 1e-12, 1 - 1e-12)
    odds = prob / (1 - prob) * (new_prior / (1 - new_prior)) / (train_prior / (1 - train_prior))
    return odds / (1 + odds)


def ppv(tpr: float, fpr: float, prevalence: float) -> float:
    """Positive predictive value: P(essay is AI | flagged) by Bayes' rule."""
    num = tpr * prevalence
    den = num + fpr * (1 - prevalence)
    return num / den if den > 0 else math.nan
