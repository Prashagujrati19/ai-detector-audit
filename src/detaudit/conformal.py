"""Conformal guarantees on false accusations.

Setting. A detector gives each essay a score s(x), higher = more AI-like. We hold a
calibration set of n essays known to be human-written, with scores S_1..S_n. A new
human essay arrives with score S. The only assumption is that S_1..S_n, S are
*exchangeable* (e.g. i.i.d. from the same population of writers); nothing is assumed
about the detector, which may be arbitrarily bad or biased.

Conformal p-value (Vovk et al. 2005; Bates et al. 2023):

    p(x) = (1 + #{i : S_i >= s(x)}) / (n + 1)

By exchangeability the rank of S among the n+1 scores is uniform, so for every alpha

    P(p(X) <= alpha | X is human) <= alpha.                                  (marginal)

Flagging an essay when p(x) <= alpha therefore accuses an honest writer with
probability at most alpha: a finite-sample guarantee, for any detector.

Three refinements matter in practice and are implemented below.

1. Group-conditional ("Mondrian") calibration. The guarantee above is an average over
   the whole population; a subgroup can sit far above alpha. Calibrating within each
   group gives P(flag | human, group = g) <= alpha for every g.

2. Training-conditional ("PAC") calibration. The marginal statement also averages over
   the draw of the calibration set. Conditional on the set we happened to draw, the
   false-positive rate of the threshold at the k-th largest calibration score is
   exactly Beta(k, n+1-k) distributed (for continuous scores), which lets us pick k so
   that FPR <= alpha holds with probability >= 1 - delta over calibration sets.

3. Many essays at once. Conformal p-values computed against one calibration set are
   positively dependent (PRDS), so the Benjamini-Hochberg procedure controls the false
   discovery rate: among the essays flagged in a batch, the expected share that are
   honest is at most q.
"""
from __future__ import annotations

import math

import numpy as np

from .special import betainc, binom_sf, log_comb


# ------------------------------------------------------------------ conformal p-values
def conformal_pvalues(cal: np.ndarray, test: np.ndarray) -> np.ndarray:
    """p_j = (1 + #{i : cal_i >= test_j}) / (n + 1)."""
    cal = np.sort(np.asarray(cal, float))
    n = len(cal)
    n_ge = n - np.searchsorted(cal, np.asarray(test, float), side="left")
    return (1.0 + n_ge) / (n + 1.0)


def mondrian_pvalues(
    cal: np.ndarray, cal_group: np.ndarray, test: np.ndarray, test_group: np.ndarray
) -> np.ndarray:
    """Group-conditional conformal p-values: each essay is ranked only against
    calibration essays from its own group."""
    cal, test = np.asarray(cal, float), np.asarray(test, float)
    cal_group, test_group = np.asarray(cal_group), np.asarray(test_group)
    out = np.full(len(test), np.nan)
    for g in np.unique(test_group):
        ref = cal[cal_group == g]
        if len(ref) == 0:
            raise ValueError(f"no calibration essays for group {g!r}")
        out[test_group == g] = conformal_pvalues(ref, test[test_group == g])
    return out


def weighted_conformal_pvalues(
    cal: np.ndarray, cal_weight: np.ndarray, test: np.ndarray, test_weight: np.ndarray
) -> np.ndarray:
    """Conformal p-values under covariate shift (Tibshirani et al. 2019).

    If test essays come from a population whose density ratio to the calibration
    population is w(x) = dP_test / dP_cal, exchangeability is restored by weighting:

        p(x) = (sum_i w_i 1{S_i >= s(x)} + w(x)) / (sum_i w_i + w(x))
    """
    cal, cw = np.asarray(cal, float), np.asarray(cal_weight, float)
    test, tw = np.asarray(test, float), np.asarray(test_weight, float)
    order = np.argsort(cal)
    cal, cw = cal[order], cw[order]
    tail = np.r_[np.cumsum(cw[::-1])[::-1], 0.0]          # tail[i] = sum of weights from i on
    w_ge = tail[np.searchsorted(cal, test, side="left")]
    return (w_ge + tw) / (cw.sum() + tw)


# ------------------------------------------------------------------------- thresholds
def conformal_rank(n: int, alpha: float) -> int:
    """k = floor(alpha (n+1)): flagging scores above the k-th largest calibration score
    is the same rule as "p <= alpha". k = 0 means n is too small to ever flag."""
    return int(math.floor(alpha * (n + 1) + 1e-12))


def pac_rank(n: int, alpha: float, delta: float) -> int:
    """Largest k such that P(FPR <= alpha) >= 1 - delta when thresholding at the k-th
    largest of n calibration scores.

    The realised FPR is the k-th smallest of n uniforms, i.e. Beta(k, n+1-k), and

        P(Beta(k, n+1-k) <= alpha) = P(Binomial(n, alpha) >= k).

    This decreases in k, so the answer is found by bisection. Returns 0 if even k = 1
    fails, which happens when n < log(delta) / log(1 - alpha).
    """
    def ok(k: int) -> bool:
        return binom_sf(k - 1, n, alpha) >= 1.0 - delta

    if n < 1 or not ok(1):
        return 0
    lo, hi = 1, n          # invariant: ok(lo); answer in [lo, hi]
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def threshold_from_rank(cal: np.ndarray, k: int) -> float:
    """The k-th largest calibration score (flag if score > threshold); +inf if k = 0."""
    if k < 1:
        return math.inf
    cal = np.sort(np.asarray(cal, float))
    return float(cal[len(cal) - k])


def conformal_threshold(cal: np.ndarray, alpha: float) -> float:
    return threshold_from_rank(cal, conformal_rank(len(cal), alpha))


def pac_threshold(cal: np.ndarray, alpha: float, delta: float) -> float:
    return threshold_from_rank(cal, pac_rank(len(cal), alpha, delta))


def min_calibration_size(alpha: float, delta: float | None = None) -> int:
    """Fewest calibration essays for which any essay can be flagged at level alpha.

    Marginal guarantee: need floor(alpha (n+1)) >= 1, i.e. n >= 1/alpha - 1.
    PAC guarantee:      need 1 - (1-alpha)^n >= 1 - delta, i.e. n >= log(delta)/log(1-alpha).
    """
    if delta is None:
        return int(math.ceil(1.0 / alpha - 1.0 - 1e-9))
    return int(math.ceil(math.log(delta) / math.log1p(-alpha) - 1e-9))


# ---------------------------------------------- distribution of the realised FPR
def fpr_beta_params(n: int, k: int) -> tuple[float, float]:
    """(a, b) of the Beta law of the population FPR at the k-th largest of n scores."""
    return float(k), float(n + 1 - k)


def prob_fpr_below(n: int, k: int, alpha: float) -> float:
    """P(FPR <= alpha) over the draw of the calibration set."""
    return 0.0 if k < 1 else betainc(k, n + 1 - k, alpha)


def false_positive_count_pmf(n: int, k: int, m: int) -> np.ndarray:
    """Exact law of the NUMBER of false positives among m exchangeable human test essays
    when the threshold is the k-th largest of n calibration scores.

    Pool the n+m scores; every arrangement of "calibration" and "test" labels along the
    sorted order is equally likely. J test scores exceed the k-th largest calibration
    score exactly when, reading from the top, j tests precede the k-th calibration
    point: a negative hypergeometric distribution,

        P(J = j) = C(j+k-1, j) C(n-k+m-j, m-j) / C(n+m, m),   j = 0..m.

    As m grows, J/m converges to the Beta(k, n+1-k) law above. Returns the pmf array.
    """
    j = np.arange(m + 1)
    logp = np.array([log_comb(v + k - 1, v) + log_comb(n - k + m - v, m - v) for v in j])
    return np.exp(logp - log_comb(n + m, m))


# --------------------------------------------------------------- multiple essays
def benjamini_hochberg(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg step-up procedure. Returns a boolean mask of rejections.

    Sort the m p-values; find the largest i with p_(i) <= q i / m; reject the i smallest.
    Controls the false discovery rate at q (m0/m) <= q under independence or positive
    regression dependence, which conformal p-values satisfy.
    """
    p = np.asarray(p, float)
    m = len(p)
    if m == 0:
        return np.zeros(0, bool)
    order = np.argsort(p)
    passed = p[order] <= q * np.arange(1, m + 1) / m
    reject = np.zeros(m, bool)
    if passed.any():
        reject[order[: np.flatnonzero(passed).max() + 1]] = True
    return reject
