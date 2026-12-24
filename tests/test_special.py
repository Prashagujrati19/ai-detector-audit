"""special.py against SciPy."""
import pytest
from scipy import stats

from detaudit import special

@pytest.mark.parametrize("p", [1e-12, 1e-6, 0.001, 0.02425, 0.3, 0.5, 0.9, 0.975, 0.999, 1 - 1e-9])
def test_norm_ppf(p):
    assert special.norm_ppf(p) == pytest.approx(stats.norm.ppf(p), rel=1e-10, abs=1e-10)


@pytest.mark.parametrize("x", [-9.0, -3.0, -0.1, 0.0, 1.5, 6.0])
def test_norm_cdf_sf(x):
    assert special.norm_cdf(x) == pytest.approx(stats.norm.cdf(x), rel=1e-12)
    assert special.norm_sf(x) == pytest.approx(stats.norm.sf(x), rel=1e-12)


@pytest.mark.parametrize(
    "a,b,x",
    [(0.5, 0.5, 0.3), (1, 1, 0.42), (2, 5, 0.1), (5, 2, 0.9), (30, 4000, 0.008),
     (1, 12000, 0.0001), (120, 11881, 0.01), (2500, 2500, 0.51), (3, 3, 1e-8)],
)
def test_betainc(a, b, x):
    assert special.betainc(a, b, x) == pytest.approx(stats.beta.cdf(x, a, b), rel=1e-9, abs=1e-14)


@pytest.mark.parametrize("q", [0.001, 0.025, 0.5, 0.95, 0.999])
@pytest.mark.parametrize("a,b", [(1, 1), (0.5, 3), (7, 2), (12, 5989), (1, 1122)])
def test_beta_ppf(q, a, b):
    assert special.beta_ppf(q, a, b) == pytest.approx(stats.beta.ppf(q, a, b), rel=1e-9)


def test_beta_logpdf():
    assert special.beta_logpdf(0.01, 12, 5989) == pytest.approx(stats.beta.logpdf(0.01, 12, 5989), rel=1e-10)


@pytest.mark.parametrize("k,n,p", [(0, 50, 0.01), (3, 1122, 0.001), (59, 6000, 0.01), (10, 10, 0.5), (7, 20, 0.3)])
def test_binom_tails(k, n, p):
    assert special.binom_cdf(k, n, p) == pytest.approx(stats.binom.cdf(k, n, p), rel=1e-9)
    assert special.binom_sf(k, n, p) == pytest.approx(stats.binom.sf(k, n, p), rel=1e-9, abs=1e-15)
