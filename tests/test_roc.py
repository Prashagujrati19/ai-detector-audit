"""roc.py against scikit-learn, SciPy and brute force."""
import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve as sk_roc_curve

from detaudit import roc

@pytest.fixture(scope="module")
def scores():
    rng = np.random.default_rng(0)
    pos = rng.normal(1.2, 1.0, 700)
    neg = rng.normal(0.0, 1.0, 3000)
    # add ties, which real detectors produce when they saturate
    pos[:50] = np.round(pos[:50], 1)
    neg[:300] = np.round(neg[:300], 1)
    return pos, neg


def test_midranks(scores):
    x = np.r_[scores]
    assert np.allclose(roc.midranks(x), stats.rankdata(x, method="average"))


def test_auc_matches_sklearn(scores):
    pos, neg = scores
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    assert roc.auc(pos, neg) == pytest.approx(roc_auc_score(y, np.r_[pos, neg]), abs=1e-12)


def test_roc_curve_matches_sklearn(scores):
    pos, neg = scores
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    fpr, tpr, _ = roc.roc_curve(pos, neg)
    ref_fpr, ref_tpr, _ = sk_roc_curve(y, np.r_[pos, neg], drop_intermediate=False)
    assert np.allclose(fpr, ref_fpr) and np.allclose(tpr, ref_tpr)


def test_delong_variance_matches_bruteforce():
    rng = np.random.default_rng(3)
    pos, neg = rng.normal(0.8, 1, 60), rng.normal(0, 1, 90)
    interval, se = roc.delong(pos, neg)
    # O(mn) definition of the structural components
    psi = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    v10, v01 = psi.mean(1), psi.mean(0)
    var = v10.var(ddof=1) / len(pos) + v01.var(ddof=1) / len(neg)
    assert interval.estimate == pytest.approx(psi.mean())
    assert se == pytest.approx(np.sqrt(var), rel=1e-10)


def test_delong_interval_coverage():
    # true AUC for N(d,1) vs N(0,1) is Phi(d / sqrt 2)
    rng = np.random.default_rng(4)
    d = 1.0
    truth = stats.norm.cdf(d / np.sqrt(2))
    hits = 0
    for _ in range(600):
        iv, _ = roc.delong(rng.normal(d, 1, 150), rng.normal(0, 1, 300))
        hits += iv.lo <= truth <= iv.hi
    assert 0.92 <= hits / 600 <= 0.98


def test_delong_paired_null_is_calibrated():
    # two equally good detectors scored on the same essays: p-values should be ~uniform
    rng = np.random.default_rng(5)
    pvals = []
    for _ in range(400):
        base_p, base_n = rng.normal(1, 1, 120), rng.normal(0, 1, 200)
        a_p, a_n = base_p + rng.normal(0, 0.7, 120), base_n + rng.normal(0, 0.7, 200)
        b_p, b_n = base_p + rng.normal(0, 0.7, 120), base_n + rng.normal(0, 0.7, 200)
        pvals.append(roc.delong_paired_test(a_p, a_n, b_p, b_n)[1])
    assert 0.02 <= np.mean(np.array(pvals) < 0.05) <= 0.09


def test_tpr_at_fpr(scores):
    pos, neg = scores
    for target in (0.05, 0.01, 0.001):
        t = roc.threshold_at_fpr(neg, target)
        assert np.mean(neg > t) <= target
        assert roc.tpr_at_fpr(pos, neg, target) == np.mean(pos > t)
    # a looser target can only flag more
    assert roc.tpr_at_fpr(pos, neg, 0.05) >= roc.tpr_at_fpr(pos, neg, 0.01)


def test_partial_auc(scores):
    pos, neg = scores
    assert roc.partial_auc(pos, neg, 1.0) == pytest.approx(roc.auc(pos, neg), abs=1e-9)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    fpr, tpr, _ = sk_roc_curve(y, np.r_[pos, neg], drop_intermediate=False)
    grid = np.linspace(0, 0.01, 20001)
    ref = np.trapezoid(np.interp(grid, fpr, tpr), grid) / 0.01
    assert roc.partial_auc(pos, neg, 0.01) == pytest.approx(ref, abs=2e-4)
