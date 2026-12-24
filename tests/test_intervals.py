"""intervals.py against statsmodels, SciPy and simulation."""
import math

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

from detaudit import intervals

@pytest.mark.parametrize("k,n", [(0, 100), (1, 1122), (17, 2244), (120, 12000), (50, 50), (25, 50)])
def test_clopper_pearson_and_wilson(k, n):
    est, lo, hi = intervals.clopper_pearson(k, n)
    ref_lo, ref_hi = proportion_confint(k, n, alpha=0.05, method="beta")
    assert est == k / n
    assert lo == pytest.approx(ref_lo, rel=1e-8, abs=1e-12)
    assert hi == pytest.approx(ref_hi, rel=1e-8, abs=1e-12)
    _, lo, hi = intervals.wilson(k, n)
    ref_lo, ref_hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    assert lo == pytest.approx(ref_lo, abs=1e-10)
    assert hi == pytest.approx(ref_hi, abs=1e-10)


def test_rule_of_three():
    # zero events in n trials: the exact one-sided 95% bound is 1 - 0.05^(1/n) ~= 3/n
    n = 3000
    upper = intervals.clopper_pearson_upper(0, n)
    assert upper == pytest.approx(1 - 0.05 ** (1 / n), rel=1e-9)
    assert upper == pytest.approx(3 / n, rel=0.01)


def test_clopper_pearson_coverage():
    # the exact interval must cover the truth at least 95% of the time, even for tiny p
    rng = np.random.default_rng(0)
    p, n = 0.004, 800
    ks = rng.binomial(n, p, size=4000)
    cache = {k: intervals.clopper_pearson(int(k), n) for k in np.unique(ks)}
    cover = np.mean([cache[k].lo <= p <= cache[k].hi for k in ks])
    assert cover >= 0.95


def test_risk_ratio():
    rr = intervals.risk_ratio(30, 1000, 10, 1000)
    se = math.sqrt(1 / 30 - 1 / 1000 + 1 / 10 - 1 / 1000)
    assert rr.estimate == pytest.approx(3.0)
    assert rr.lo == pytest.approx(3.0 * math.exp(-stats.norm.ppf(0.975) * se))
    assert math.isfinite(intervals.risk_ratio(5, 100, 0, 100).hi)


def test_bootstrap_brackets_mean():
    rng = np.random.default_rng(1)
    x = rng.normal(2.0, 1.0, 500)
    est, lo, hi = intervals.bootstrap(np.mean, x, n_boot=1000, seed=2)
    half = 1.96 / math.sqrt(500)
    assert lo < est < hi
    assert (hi - lo) / 2 == pytest.approx(half, rel=0.15)
