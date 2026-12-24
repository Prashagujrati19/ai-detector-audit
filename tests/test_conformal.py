"""conformal.py: every guarantee is checked by simulation, plus statsmodels for BH."""
import math

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from detaudit import conformal

def test_pvalue_definition_and_threshold_equivalence():
    rng = np.random.default_rng(0)
    cal, test = rng.normal(size=997), rng.normal(size=5000)
    p = conformal.conformal_pvalues(cal, test)
    brute = (1 + (cal[None, :] >= test[:, None]).sum(1)) / (len(cal) + 1)
    assert np.allclose(p, brute)
    for alpha in (0.2, 0.05, 0.01, 0.001, 0.0005):
        t = conformal.conformal_threshold(cal, alpha)
        assert np.array_equal(p <= alpha, test > t)


def test_marginal_validity_is_exact():
    # P(p <= alpha) = floor(alpha (n+1)) / (n+1) for continuous exchangeable scores
    rng = np.random.default_rng(1)
    n, alpha, reps = 199, 0.05, 20000
    scores = rng.standard_normal((reps, n + 1)) ** 3          # any continuous law
    p = (1 + (scores[:, :n] >= scores[:, [n]]).sum(1)) / (n + 1)
    expected = math.floor(alpha * (n + 1)) / (n + 1)
    assert np.mean(p <= alpha) == pytest.approx(expected, abs=4 * math.sqrt(expected * (1 - expected) / reps))


def test_pvalues_are_uniform():
    rng = np.random.default_rng(2)
    p = np.concatenate([conformal.conformal_pvalues(rng.normal(size=500), rng.normal(size=1)) for _ in range(4000)])
    assert stats.kstest(p, "uniform").pvalue > 0.01


def test_realised_fpr_is_beta():
    # scores ~ U(0,1) so the population FPR of threshold t is exactly 1 - t
    rng = np.random.default_rng(3)
    n, alpha = 1000, 0.02
    k = conformal.conformal_rank(n, alpha)
    fpr = np.array([1 - conformal.threshold_from_rank(rng.random(n), k) for _ in range(5000)])
    a, b = conformal.fpr_beta_params(n, k)
    assert stats.kstest(fpr, stats.beta(a, b).cdf).pvalue > 0.01
    assert fpr.mean() == pytest.approx(k / (n + 1), rel=0.02)
    assert conformal.prob_fpr_below(n, k, alpha) == pytest.approx(stats.beta(a, b).cdf(alpha), rel=1e-9)


@pytest.mark.parametrize("n,alpha,delta", [(1000, 0.01, 0.05), (6000, 0.01, 0.05), (6000, 0.001, 0.1), (1122, 0.01, 0.01)])
def test_pac_rank_is_tight(n, alpha, delta):
    k = conformal.pac_rank(n, alpha, delta)
    assert k >= 1
    assert stats.beta(k, n + 1 - k).cdf(alpha) >= 1 - delta
    assert stats.beta(k + 1, n - k).cdf(alpha) < 1 - delta       # k + 1 would break it
    assert k <= conformal.conformal_rank(n, alpha)               # PAC is stricter


def test_pac_guarantee_holds_in_simulation():
    rng = np.random.default_rng(4)
    n, alpha, delta = 800, 0.02, 0.1
    k = conformal.pac_rank(n, alpha, delta)
    fpr = np.array([1 - conformal.threshold_from_rank(rng.random(n), k) for _ in range(4000)])
    assert np.mean(fpr > alpha) <= delta + 0.015
    # the plain conformal rank exceeds alpha roughly half the time
    k0 = conformal.conformal_rank(n, alpha)
    fpr0 = np.array([1 - conformal.threshold_from_rank(rng.random(n), k0) for _ in range(4000)])
    assert np.mean(fpr0 > alpha) > 0.35


def test_min_calibration_size():
    assert conformal.min_calibration_size(0.01) == 99
    assert conformal.min_calibration_size(0.001) == 999
    n = conformal.min_calibration_size(0.001, delta=0.05)
    assert n == 2995
    assert conformal.pac_rank(n, 0.001, 0.05) == 1 and conformal.pac_rank(n - 1, 0.001, 0.05) == 0
    assert math.isinf(conformal.pac_threshold(np.arange(100.0), 0.001, 0.05))


def test_false_positive_count_pmf():
    n, k, m = 300, 6, 500
    pmf = conformal.false_positive_count_pmf(n, k, m)
    assert pmf.sum() == pytest.approx(1.0, abs=1e-10)
    assert (pmf * np.arange(m + 1)).sum() == pytest.approx(m * k / (n + 1), rel=1e-9)
    rng = np.random.default_rng(5)
    counts = np.empty(20000, int)
    for i in range(len(counts)):
        s = rng.random(n + m)
        counts[i] = np.sum(s[n:] > conformal.threshold_from_rank(s[:n], k))
    emp = np.bincount(counts, minlength=m + 1) / len(counts)
    assert np.abs(emp - pmf).max() < 0.01


def test_mondrian_restores_group_validity():
    # the minority group scores higher; pooled calibration over-flags it, Mondrian does not
    rng = np.random.default_rng(6)
    alpha = 0.05

    def draw(n):
        g = rng.random(n) < 0.1
        return rng.normal(np.where(g, 1.0, 0.0), 1.0), g

    pooled, mond = [], []
    for _ in range(300):
        cal, cg = draw(3000)
        test, tg = draw(3000)
        pooled.append(np.mean(conformal.conformal_pvalues(cal, test)[tg] <= alpha))
        mond.append(np.mean(conformal.mondrian_pvalues(cal, cg, test, tg)[tg] <= alpha))
    assert np.mean(pooled) > 3 * alpha
    assert np.mean(mond) == pytest.approx(alpha, abs=0.006)


def test_weighted_conformal_corrects_covariate_shift():
    # calibration: 10% of essays from the high-scoring group; test: 60%
    rng = np.random.default_rng(7)
    alpha = 0.05

    def draw(n, share):
        g = rng.random(n) < share
        return rng.normal(np.where(g, 1.0, 0.0), 1.0), g

    plain, weighted = [], []
    for _ in range(300):
        cal, cg = draw(4000, 0.1)
        test, tg = draw(2000, 0.6)
        w = lambda g: np.where(g, 0.6 / 0.1, 0.4 / 0.9)     # known density ratio
        plain.append(np.mean(conformal.conformal_pvalues(cal, test) <= alpha))
        weighted.append(np.mean(conformal.weighted_conformal_pvalues(cal, w(cg), test, w(tg)) <= alpha))
    assert np.mean(plain) > 2 * alpha
    assert np.mean(weighted) == pytest.approx(alpha, abs=0.008)
    # with equal weights it reduces to the ordinary p-value
    cal, test = rng.normal(size=500), rng.normal(size=50)
    assert np.allclose(conformal.weighted_conformal_pvalues(cal, np.ones(500), test, np.ones(50)),
                       conformal.conformal_pvalues(cal, test))


def test_benjamini_hochberg_matches_statsmodels():
    rng = np.random.default_rng(8)
    p = np.r_[rng.random(180), rng.beta(0.3, 8, 40)]
    for q in (0.05, 0.1, 0.2):
        assert np.array_equal(conformal.benjamini_hochberg(p, q), multipletests(p, alpha=q, method="fdr_bh")[0])


def test_bh_on_conformal_pvalues_controls_fdr():
    # 30 essays per class, 20% AI; conformal p-values share one calibration set
    rng = np.random.default_rng(9)
    q, fdp = 0.1, []
    for _ in range(3000):
        cal = rng.normal(size=1000)
        is_ai = rng.random(30) < 0.2
        scores = rng.normal(np.where(is_ai, 3.0, 0.0), 1.0)
        rej = conformal.benjamini_hochberg(conformal.conformal_pvalues(cal, scores), q)
        fdp.append((rej & ~is_ai).sum() / max(rej.sum(), 1))
    assert np.mean(fdp) <= q * 0.8 + 0.01          # bound is q * (share of humans)
