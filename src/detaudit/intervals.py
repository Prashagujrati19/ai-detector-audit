"""Confidence intervals for rates and for comparisons of two rates.

A false-positive rate is a binomial proportion, usually a small one, and the normal
("Wald") interval is badly wrong there: with 0 false positives in n trials it returns
[0, 0]. The exact Clopper-Pearson interval is the default throughout the audit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .special import beta_ppf, norm_ppf, norm_sf


@dataclass(frozen=True)
class Interval:
    estimate: float
    lo: float
    hi: float

    def __iter__(self):
        return iter((self.estimate, self.lo, self.hi))


def clopper_pearson(k: int, n: int, level: float = 0.95) -> Interval:
    """Exact binomial interval, obtained by inverting two one-sided binomial tests.

    The bounds are Beta quantiles:
        lo = Beta^{-1}(a/2;   k,   n-k+1)
        hi = Beta^{-1}(1-a/2; k+1, n-k)
    Coverage is at least `level` for every true p (the interval is conservative).
    """
    if n <= 0:
        return Interval(math.nan, 0.0, 1.0)
    a = 1.0 - level
    lo = 0.0 if k == 0 else beta_ppf(a / 2.0, k, n - k + 1)
    hi = 1.0 if k == n else beta_ppf(1.0 - a / 2.0, k + 1, n - k)
    return Interval(k / n, lo, hi)


def clopper_pearson_upper(k: int, n: int, level: float = 0.95) -> float:
    """One-sided exact upper bound: with confidence `level`, the true rate is below it.

    For k = 0 this is 1 - (1-level)^(1/n), the "rule of three" (about 3/n at 95%).
    """
    return 1.0 if k >= n else beta_ppf(level, k + 1, n - k)


def wilson(k: int, n: int, level: float = 0.95) -> Interval:
    """Wilson score interval: inverts the score test, so it behaves well near 0 and 1."""
    if n <= 0:
        return Interval(math.nan, 0.0, 1.0)
    z = norm_ppf(1.0 - (1.0 - level) / 2.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return Interval(p, max(0.0, centre - half), min(1.0, centre + half))


def risk_ratio(k1: int, n1: int, k0: int, n0: int, level: float = 0.95) -> Interval:
    """Ratio of two rates (k1/n1) / (k0/n0) with Katz's log-normal interval.

    Var[log RR] ~= 1/k1 - 1/n1 + 1/k0 - 1/n0 (delta method). If either count is zero,
    0.5 is added to every cell so the ratio and its interval stay finite.
    """
    if k1 == 0 or k0 == 0:
        k1, k0, n1, n0 = k1 + 0.5, k0 + 0.5, n1 + 0.5, n0 + 0.5
    rr = (k1 / n1) / (k0 / n0)
    se = math.sqrt(1.0 / k1 - 1.0 / n1 + 1.0 / k0 - 1.0 / n0)
    z = norm_ppf(1.0 - (1.0 - level) / 2.0)
    return Interval(rr, rr * math.exp(-z * se), rr * math.exp(z * se))


def two_proportion_z(k1: int, n1: int, k0: int, n0: int) -> tuple[float, float]:
    """Pooled two-proportion z statistic and its two-sided p-value."""
    p1, p0 = k1 / n1, k0 / n0
    pooled = (k1 + k0) / (n1 + n0)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0))
    if se == 0:
        return 0.0, 1.0
    z = (p1 - p0) / se
    return z, 2.0 * norm_sf(abs(z))


def bootstrap(
    statistic: Callable[..., float],
    *samples: np.ndarray,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap, resampling each sample independently (stratified)."""
    rng = np.random.default_rng(seed)
    samples = tuple(np.asarray(s) for s in samples)
    point = float(statistic(*samples))
    reps = np.empty(n_boot)
    for b in range(n_boot):
        reps[b] = statistic(*(s[rng.integers(0, len(s), len(s))] for s in samples))
    a = (1.0 - level) / 2.0
    lo, hi = np.nanquantile(reps, [a, 1.0 - a])
    return Interval(point, float(lo), float(hi))
