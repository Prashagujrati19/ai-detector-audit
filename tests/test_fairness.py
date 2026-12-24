"""fairness.py against SciPy and statsmodels."""
import math

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable

from detaudit import fairness

@pytest.mark.parametrize("k1,n1,k0,n0", [(12, 100, 3, 120), (0, 40, 5, 60), (30, 1122, 60, 6000), (7, 7, 0, 9)])
def test_fisher_exact(k1, n1, k0, n0):
    ref = stats.fisher_exact([[k1, n1 - k1], [k0, n0 - k0]])[1]
    assert fairness.fisher_exact(k1, n1, k0, n0) == pytest.approx(ref, rel=1e-8)


def test_permutation_test_agrees_with_fisher():
    rng = np.random.default_rng(0)
    group = rng.random(3000) < 0.15
    flagged = rng.random(3000) < np.where(group, 0.05, 0.02)
    diff, p = fairness.permutation_test(flagged, group, n_perm=50_000, seed=1)
    k1, n1 = int(flagged[group].sum()), int(group.sum())
    k0, n0 = int(flagged[~group].sum()), int((~group).sum())
    assert diff == pytest.approx(k1 / n1 - k0 / n0)
    exact = fairness.fisher_exact(k1, n1, k0, n0)
    assert p == pytest.approx(exact, rel=0.25, abs=2e-4)


def _strata(seed=0, k=12):
    rng = np.random.default_rng(seed)
    tables = []
    for _ in range(k):
        n1, n0 = rng.integers(40, 400), rng.integers(300, 2000)
        base = rng.uniform(0.01, 0.08)
        a, c = rng.binomial(n1, min(1, base * 2.2)), rng.binomial(n0, base)
        tables.append([[a, n1 - a], [c, n0 - c]])
    return np.array(tables, float)


def test_cmh_matches_statsmodels():
    tables = _strata()
    res = fairness.cochran_mantel_haenszel(tables)
    ref = StratifiedTable([t for t in tables])
    assert res.odds_ratio.estimate == pytest.approx(ref.oddsratio_pooled, rel=1e-10)
    lo, hi = ref.oddsratio_pooled_confint()
    assert res.odds_ratio.lo == pytest.approx(lo, rel=1e-8)
    assert res.odds_ratio.hi == pytest.approx(hi, rel=1e-8)
    assert res.risk_ratio.estimate == pytest.approx(ref.riskratio_pooled, rel=1e-10)
    test = ref.test_null_odds(correction=True)
    assert res.chi2 == pytest.approx(test.statistic, rel=1e-10)
    assert res.p_value == pytest.approx(test.pvalue, rel=1e-8)


def test_cmh_risk_ratio_interval_coverage():
    # Greenland-Robins interval should cover a true common risk ratio ~95% of the time
    rng = np.random.default_rng(2)
    true_rr, hits, reps = 2.0, 0, 400
    for _ in range(reps):
        tables = []
        for base in (0.02, 0.04, 0.06, 0.03):
            a, c = rng.binomial(600, base * true_rr), rng.binomial(2500, base)
            tables.append([[a, 600 - a], [c, 2500 - c]])
        rr = fairness.cochran_mantel_haenszel(np.array(tables)).risk_ratio
        hits += rr.lo <= true_rr <= rr.hi
    assert 0.92 <= hits / reps <= 0.98


def test_cmh_removes_confounding():
    # Simpson-style setup: no within-stratum effect, but the group is concentrated in
    # the high-rate stratum, so the crude comparison shows a spurious gap.
    tables = np.array([[[80, 720], [20, 180]], [[2, 198], [80, 7920]]], float)
    crude = (tables[:, 0, 0].sum() / tables[:, 0].sum()) / (tables[:, 1, 0].sum() / tables[:, 1].sum())
    res = fairness.cochran_mantel_haenszel(tables)
    assert crude > 5
    assert res.risk_ratio.estimate == pytest.approx(1.0, abs=1e-9)
    assert res.p_value > 0.5


def test_stratified_tables():
    flagged = np.array([1, 0, 1, 0, 0, 1], bool)
    group = np.array([1, 1, 0, 0, 1, 0], bool)
    strata = np.array(["a", "a", "a", "b", "b", "b"])
    t = fairness.stratified_tables(flagged, group, strata)
    assert t.tolist() == [[[1, 1], [1, 0]], [[0, 1], [1, 1]]]


def test_logistic_regression_matches_statsmodels():
    rng = np.random.default_rng(3)
    n = 5000
    X = np.column_stack([np.ones(n), rng.random(n) < 0.2, rng.normal(size=n), rng.normal(size=n)]).astype(float)
    beta = np.array([-3.0, 0.9, 0.5, -0.4])
    y = (rng.random(n) < 1 / (1 + np.exp(-X @ beta))).astype(float)
    fit = fairness.logistic_regression(X, y, names=["const", "ell", "x1", "x2"])
    ref = sm.Logit(y, X).fit(disp=0, tol=1e-12)
    assert fit.converged
    assert np.allclose(fit.coef, ref.params, atol=1e-6)
    assert np.allclose(fit.se, ref.bse, rtol=1e-5)
    assert np.allclose(fit.p_value, ref.pvalues, rtol=1e-4, atol=1e-12)
    assert fit.loglik == pytest.approx(ref.llf, rel=1e-9)
    lo, hi = np.exp(ref.conf_int()[1])
    orr = fit.odds_ratio("ell")
    assert (orr.lo, orr.hi) == pytest.approx((lo, hi), rel=1e-5)


def test_logistic_regression_survives_separation():
    # a dummy on which the outcome never occurs has an infinite MLE; ridge keeps it finite
    rng = np.random.default_rng(4)
    n = 2000
    dummy = (rng.random(n) < 0.1).astype(float)
    x = rng.normal(size=n)
    y = ((rng.random(n) < 1 / (1 + np.exp(-(-2 + 0.8 * x)))) & (dummy == 0)).astype(float)
    fit = fairness.logistic_regression(np.column_stack([np.ones(n), dummy, x]), y, ridge=1e-3)
    assert np.all(np.isfinite(fit.coef)) and fit.coef[1] < -3
    assert fit.coef[2] == pytest.approx(0.8, abs=0.2)


def test_cochran_armitage_equals_correlation_form():
    # the trend statistic satisfies z^2 = N r^2, r = Pearson correlation of dose and outcome
    events, totals, doses = np.array([30, 22, 11, 4]), np.array([200, 260, 240, 180]), np.array([1.0, 2, 3, 4])
    z, p = fairness.cochran_armitage(events, totals, doses)
    x = np.repeat(doses, totals)
    y = np.concatenate([np.r_[np.ones(e), np.zeros(t - e)] for e, t in zip(events, totals)])
    r = np.corrcoef(x, y)[0, 1]
    assert z == pytest.approx(math.sqrt(len(x)) * r, rel=1e-10)
    assert z < 0 and p < 1e-4
