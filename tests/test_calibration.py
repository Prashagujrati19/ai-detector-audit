"""calibration.py against scikit-learn."""
import numpy as np
import pytest
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from detaudit import calibration

@pytest.fixture(scope="module")
def labelled():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, 4000)
    s = rng.normal(1.5 * y, 1.0)
    return s, y


def test_platt_matches_sklearn(labelled):
    s, y = labelled
    a, b = calibration.fit_platt(s, y)
    ref = LogisticRegression(C=1e12, tol=1e-12, max_iter=1000).fit(s[:, None], y)
    assert a == pytest.approx(ref.coef_[0, 0], rel=1e-4)
    assert b == pytest.approx(ref.intercept_[0], rel=1e-4, abs=1e-5)


def test_isotonic_matches_sklearn(labelled):
    s, y = labelled
    s = np.round(s, 2)                       # force tied scores
    knots, values = calibration.fit_isotonic(s, y)
    ref = IsotonicRegression(out_of_bounds="clip").fit(s, y)
    grid = np.linspace(s.min() - 1, s.max() + 1, 3000)
    assert np.allclose(calibration.apply_isotonic(s, knots, values), ref.predict(s), atol=1e-10)
    assert np.allclose(calibration.apply_isotonic(grid, knots, values), ref.predict(grid), atol=1e-10)
    assert np.all(np.diff(values) >= -1e-12)


def test_reliability_matches_sklearn(labelled):
    s, y = labelled
    prob = calibration.apply_platt(s, *calibration.fit_platt(s, y))
    rel = calibration.reliability(prob, y, n_bins=10, equal_mass=False)
    frac, mean = calibration_curve(y, prob, n_bins=10, strategy="uniform")
    assert np.allclose(rel.frac_pos, frac) and np.allclose(rel.mean_pred, mean)
    assert rel.ece < 0.03                    # well specified model => nearly calibrated
    assert calibration.reliability(np.clip(prob * 1.6, 0, 1), y).ece > rel.ece


def test_brier_decomposition(labelled):
    s, y = labelled
    prob = calibration.apply_platt(s, *calibration.fit_platt(s, y))
    d = calibration.brier_decomposition(prob, y, n_bins=20)
    assert d["brier"] == pytest.approx(brier_score_loss(y, prob))
    assert abs(d["within_bin"]) < 5e-3
    # with predictions constant inside each bin the identity is exact
    edges = np.quantile(prob, np.linspace(0, 1, 21))
    idx = np.clip(np.searchsorted(edges, prob, side="right") - 1, 0, 19)
    binned = np.array([prob[idx == i].mean() for i in range(20)])[idx]
    assert abs(calibration.brier_decomposition(binned, y, n_bins=20)["within_bin"]) < 1e-12


def test_prior_shift_and_ppv():
    # a likelihood ratio of 9 at a 50% prior is 90%; at a 10% prior it is only 50%
    assert calibration.shift_prior(np.array([0.9]), 0.5, 0.1)[0] == pytest.approx(0.5)
    assert calibration.ppv(tpr=0.9, fpr=0.1, prevalence=0.1) == pytest.approx(0.5)
    assert calibration.ppv(tpr=0.8, fpr=0.01, prevalence=0.5) == pytest.approx(0.8 / 0.81)
