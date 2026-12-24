"""Tests for whether a detector treats two groups of human writers differently.

The audit's fairness criterion is *false-positive-rate parity* (one half of "equalised
odds"): an honest writer's chance of being accused should not depend on which group
they belong to. The functions here answer three questions in turn:

1. Is the gap real?                     fisher_exact, permutation_test
2. Does it survive holding the essay     cochran_mantel_haenszel (stratify by prompt),
   prompt and other covariates fixed?    logistic_regression (adjust for covariates)
3. Does it grow with proficiency?        cochran_armitage (dose-response trend)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .intervals import Interval
from .special import log_comb, norm_ppf, norm_sf


# ---------------------------------------------------------------------- 2x2 exact test
def fisher_exact(k1: int, n1: int, k0: int, n0: int) -> float:
    """Two-sided Fisher exact p-value for the 2x2 table [[k1, n1-k1], [k0, n0-k0]].

    Conditional on the margins, k1 is hypergeometric under the null. The p-value sums
    the probabilities of every table no more likely than the one observed.
    """
    k = k1 + k0
    lo, hi = max(0, k - n0), min(k, n1)
    log_denom = log_comb(n1 + n0, k)
    logp = np.array([log_comb(n1, a) + log_comb(n0, k - a) - log_denom for a in range(lo, hi + 1)])
    obs = logp[k1 - lo]
    return float(min(1.0, np.exp(logp[logp <= obs + 1e-7]).sum()))


def permutation_test(
    flagged: np.ndarray, group: np.ndarray, n_perm: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """Permutation test for a difference in flag rate between two groups.

    `group` is boolean (True = the group of interest). Shuffling the group labels
    simulates the null "group is irrelevant to being flagged". Returns the observed
    difference in rates and the two-sided p-value, with the +1 correction that keeps a
    Monte Carlo p-value valid.
    """
    flagged, group = np.asarray(flagged, float), np.asarray(group, bool)
    rng = np.random.default_rng(seed)
    n1 = int(group.sum())

    def diff(g: np.ndarray) -> float:
        return flagged[g].mean() - flagged[~g].mean()

    observed = diff(group)
    # Under permutation only the number of flagged essays landing in the group matters,
    # and that is hypergeometric: draw it directly instead of shuffling n labels.
    total, n = int(flagged.sum()), len(flagged)
    if set(np.unique(flagged)) <= {0.0, 1.0}:
        k = rng.hypergeometric(total, n - total, n1, size=n_perm)
        null = k / n1 - (total - k) / (n - n1)
    else:
        null = np.empty(n_perm)
        for b in range(n_perm):
            null[b] = diff(rng.permutation(group))
    p = (1 + np.sum(np.abs(null) >= abs(observed) - 1e-12)) / (n_perm + 1)
    return float(observed), float(p)


# ----------------------------------------------------------- stratified 2x2xK analysis
@dataclass(frozen=True)
class CMHResult:
    odds_ratio: Interval      # Mantel-Haenszel common odds ratio
    risk_ratio: Interval      # Mantel-Haenszel common risk ratio
    chi2: float               # CMH statistic (1 df, continuity corrected)
    p_value: float
    n_strata: int


def cochran_mantel_haenszel(tables: np.ndarray, level: float = 0.95) -> CMHResult:
    """Cochran-Mantel-Haenszel analysis of K stratified 2x2 tables.

    `tables` has shape (K, 2, 2): for each stratum,
        [[a, b],     group 1: flagged, not flagged
         [c, d]]     group 0: flagged, not flagged

    The test asks whether group and flag are associated *within* strata, which removes
    confounding by the stratifying variable (here, the essay prompt: English learners
    were not assigned prompts at the same rates as other students).

        chi2 = (|sum_k (a_k - E[a_k])| - 1/2)^2 / sum_k Var[a_k]

    with the hypergeometric mean and variance of a_k given the margins. The pooled odds
    ratio is sum(a d / n) / sum(b c / n) with the Robins-Breslow-Greenland variance;
    the pooled risk ratio uses the Greenland-Robins variance.
    """
    t = np.asarray(tables, float)
    t = t[t.sum(axis=(1, 2)) > 1]
    a, b, c, d = t[:, 0, 0], t[:, 0, 1], t[:, 1, 0], t[:, 1, 1]
    n = a + b + c + d
    n1, n0, m1, m0 = a + b, c + d, a + c, b + d

    expected = n1 * m1 / n
    var = n1 * n0 * m1 * m0 / (n * n * (n - 1))
    chi2 = (abs(np.sum(a - expected)) - 0.5) ** 2 / var.sum() if var.sum() > 0 else 0.0
    p = 2.0 * norm_sf(math.sqrt(chi2))          # chi-square(1) tail via the normal
    z = norm_ppf(1.0 - (1.0 - level) / 2.0)

    # common odds ratio + Robins-Breslow-Greenland variance of its log
    r, s = a * d / n, b * c / n
    pk, qk = (a + d) / n, (b + c) / n
    R, S = r.sum(), s.sum()
    if R > 0 and S > 0:
        or_mh = R / S
        var_or = (np.sum(pk * r) / (2 * R * R)
                  + np.sum(pk * s + qk * r) / (2 * R * S)
                  + np.sum(qk * s) / (2 * S * S))
        se = math.sqrt(var_or)
        or_int = Interval(or_mh, or_mh * math.exp(-z * se), or_mh * math.exp(z * se))
    else:
        or_int = Interval(math.nan, math.nan, math.nan)

    # common risk ratio + Greenland-Robins variance of its log
    num, den = np.sum(a * n0 / n), np.sum(c * n1 / n)
    if num > 0 and den > 0:
        rr_mh = num / den
        var_rr = np.sum((n1 * n0 * m1 - a * c * n) / (n * n)) / (num * den)
        se = math.sqrt(var_rr)
        rr_int = Interval(rr_mh, rr_mh * math.exp(-z * se), rr_mh * math.exp(z * se))
    else:
        rr_int = Interval(math.nan, math.nan, math.nan)
    return CMHResult(or_int, rr_int, float(chi2), float(p), len(t))


def stratified_tables(flagged: np.ndarray, group: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """Build the (K, 2, 2) array `cochran_mantel_haenszel` expects."""
    flagged, group = np.asarray(flagged, bool), np.asarray(group, bool)
    out = []
    for s in np.unique(strata):
        m = strata == s
        f, g = flagged[m], group[m]
        out.append([[np.sum(f & g), np.sum(~f & g)], [np.sum(f & ~g), np.sum(~f & ~g)]])
    return np.array(out, float)


# ----------------------------------------------------------------- logistic regression
@dataclass(frozen=True)
class LogitFit:
    names: list[str]
    coef: np.ndarray
    se: np.ndarray
    z: np.ndarray
    p_value: np.ndarray
    loglik: float
    converged: bool

    def odds_ratio(self, name: str, level: float = 0.95) -> Interval:
        i = self.names.index(name)
        zc = norm_ppf(1.0 - (1.0 - level) / 2.0)
        return Interval(math.exp(self.coef[i]), math.exp(self.coef[i] - zc * self.se[i]),
                        math.exp(self.coef[i] + zc * self.se[i]))


def logistic_regression(
    X: np.ndarray, y: np.ndarray, names: list[str] | None = None,
    ridge: float = 0.0, max_iter: int = 100, tol: float = 1e-9,
) -> LogitFit:
    """Logistic regression by iteratively reweighted least squares (Newton-Raphson).

    Model: logit P(y = 1 | x) = x' beta. The log-likelihood is concave, with
        gradient  X' (y - p)
        Hessian  -X' W X,   W = diag(p (1 - p))
    so each Newton step solves (X' W X + ridge I) delta = X' (y - p) - ridge beta.
    Standard errors are the square roots of the diagonal of (X' W X)^{-1}, the inverse
    Fisher information; z = coef / se gives Wald tests.

    `X` must already contain an intercept column. A small `ridge` keeps the fit finite
    when a dummy variable perfectly predicts the outcome (e.g. a prompt on which nobody
    was flagged); the intercept (column 0) is never penalised.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, k = X.shape
    names = names or [f"x{i}" for i in range(k)]
    pen = np.full(k, ridge)
    pen[0] = 0.0
    beta = np.zeros(k)
    beta[0] = math.log((y.mean() + 1e-9) / (1 - y.mean() + 1e-9))

    def loglik(bv: np.ndarray) -> float:
        eta = X @ bv
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)) - 0.5 * np.sum(pen * bv * bv))

    ll = loglik(beta)
    converged = False
    for _ in range(max_iter):
        eta = X @ beta
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -35, 35)))
        w = p * (1 - p)
        grad = X.T @ (y - p) - pen * beta
        hess = (X * w[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(hess, grad)
        # step-halving keeps the likelihood increasing if a full Newton step overshoots
        scale = 1.0
        while scale > 1e-4:
            new = beta + scale * step
            ll_new = loglik(new)
            if ll_new >= ll - 1e-12:
                break
            scale /= 2
        beta, delta, ll = new, abs(ll_new - ll), ll_new
        if delta < tol:
            converged = True
            break
    eta = X @ beta
    p = 1.0 / (1.0 + np.exp(-np.clip(eta, -35, 35)))
    cov = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X + np.diag(pen))
    se = np.sqrt(np.diag(cov))
    z = beta / se
    pv = np.array([2.0 * norm_sf(abs(v)) for v in z])
    return LogitFit(list(names), beta, se, z, pv, ll, converged)


# ------------------------------------------------------------------------- trend test
def cochran_armitage(events: np.ndarray, totals: np.ndarray, doses: np.ndarray) -> tuple[float, float]:
    """Cochran-Armitage test for a linear trend in proportions across ordered groups.

    With r_i events out of n_i at dose x_i and overall rate p:

        T = sum_i x_i (r_i - n_i p)
        Var[T] = p (1 - p) [sum_i n_i x_i^2 - (sum_i n_i x_i)^2 / N]

    z = T / sd(T) is asymptotically standard normal under "no trend"; it is the score
    test for the slope in a logistic regression of the outcome on dose. Returns
    (z, two-sided p). Negative z means the rate falls as the dose rises.
    """
    r, n, x = (np.asarray(v, float) for v in (events, totals, doses))
    N = n.sum()
    p = r.sum() / N
    t = np.sum(x * (r - n * p))
    var = p * (1 - p) * (np.sum(n * x * x) - np.sum(n * x) ** 2 / N)
    if var <= 0:
        return 0.0, 1.0
    z = t / math.sqrt(var)
    return float(z), 2.0 * norm_sf(abs(z))


def standardized_mean_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d with a pooled standard deviation: (mean(a) - mean(b)) / sd_pooled."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0
