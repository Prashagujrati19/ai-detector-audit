"""ROC analysis with the emphasis where an accusation tool needs it: the low-FPR corner.

AUROC averages over every operating point, including ones nobody would deploy (who
would accept flagging 30% of honest students?). What matters for a detector is the
true-positive rate it achieves at a false-positive rate of 1% or 0.1%, so that is the
headline number here, with AUROC reported alongside for comparison with other work.

Labels: 1 = AI-generated (positive), 0 = human (negative). Higher score = more AI-like.
"""
from __future__ import annotations

import math

import numpy as np

from .intervals import Interval
from .special import norm_ppf, norm_sf


def midranks(x: np.ndarray) -> np.ndarray:
    """Ranks 1..n with ties given the average of the ranks they span."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    # boundaries of runs of equal values
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    ends = np.r_[starts[1:], n]
    run_rank = (starts + ends + 1) / 2.0          # mean of (start+1 .. end)
    ranks_sorted = np.repeat(run_rank, ends - starts)
    out = np.empty(n)
    out[order] = ranks_sorted
    return out


def roc_curve(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Empirical ROC. Returns (fpr, tpr, thresholds) for the rule "flag if score >= t",
    one point per distinct score, from the strictest threshold to the loosest."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    scores = np.r_[pos, neg]
    is_pos = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
    order = np.argsort(-scores, kind="mergesort")
    scores, is_pos = scores[order], is_pos[order]
    last_of_run = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    tp = np.cumsum(is_pos)[last_of_run]
    fp = np.cumsum(~is_pos)[last_of_run]
    fpr = np.r_[0.0, fp / len(neg)]
    tpr = np.r_[0.0, tp / len(pos)]
    thr = np.r_[np.inf, scores[last_of_run]]
    return fpr, tpr, thr


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """AUROC as the Mann-Whitney statistic P(S+ > S-) + 0.5 P(S+ = S-)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    m, n = len(pos), len(neg)
    r = midranks(np.r_[pos, neg])
    return (r[:m].sum() - m * (m + 1) / 2.0) / (m * n)


def delong(pos: np.ndarray, neg: np.ndarray, level: float = 0.95) -> tuple[Interval, float]:
    """AUROC with DeLong's variance estimate. Returns (interval, standard error).

    DeLong, DeLong & Clarke-Pearson (1988) write the AUC as a two-sample U-statistic and
    estimate its variance from the "structural components"
        V10(x_i) = P^(S- < x_i)  for each positive x_i
        V01(y_j) = P^(S+ > y_j)  for each negative y_j
    as  Var[AUC] = Var[V10] / m + Var[V01] / n.  The midrank identity of Sun & Xu (2014)
    gives both components in O((m+n) log(m+n)) instead of O(mn).

    The interval is built on the logit scale so it cannot leave (0, 1).
    """
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    m, n = len(pos), len(neg)
    r_all = midranks(np.r_[pos, neg])
    r_pos = midranks(pos)
    r_neg = midranks(neg)
    v10 = (r_all[:m] - r_pos) / n
    v01 = 1.0 - (r_all[m:] - r_neg) / m
    a = float(v10.mean())
    var = float(v10.var(ddof=1) / m + v01.var(ddof=1) / n)
    se = math.sqrt(var)
    z = norm_ppf(1.0 - (1.0 - level) / 2.0)
    if 0.0 < a < 1.0 and se > 0:
        logit = math.log(a / (1 - a))
        half = z * se / (a * (1 - a))
        lo, hi = 1 / (1 + math.exp(-(logit - half))), 1 / (1 + math.exp(-(logit + half)))
    else:
        lo, hi = a, a
    return Interval(a, lo, hi), se


def delong_paired_test(
    pos_a: np.ndarray, neg_a: np.ndarray, pos_b: np.ndarray, neg_b: np.ndarray
) -> tuple[float, float]:
    """Two-sided test that two detectors scored on the SAME essays have equal AUROC.

    Uses the covariance of the structural components, so the correlation induced by
    scoring the same texts is accounted for. Returns (z, p_value).
    """
    comps = []
    for pos, neg in ((pos_a, neg_a), (pos_b, neg_b)):
        pos, neg = np.asarray(pos, float), np.asarray(neg, float)
        m, n = len(pos), len(neg)
        r_all = midranks(np.r_[pos, neg])
        comps.append(((r_all[:m] - midranks(pos)) / n, 1.0 - (r_all[m:] - midranks(neg)) / m))
    (v10a, v01a), (v10b, v01b) = comps
    m, n = len(v10a), len(v01a)
    s10 = np.cov(np.vstack([v10a, v10b]), ddof=1)
    s01 = np.cov(np.vstack([v01a, v01b]), ddof=1)
    s = s10 / m + s01 / n
    var_diff = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    diff = v10a.mean() - v10b.mean()
    if var_diff <= 0:
        return 0.0, 1.0
    z = diff / math.sqrt(var_diff)
    return float(z), 2.0 * norm_sf(abs(z))


def threshold_at_fpr(neg: np.ndarray, fpr: float) -> float:
    """Largest-coverage threshold t with empirical FPR <= `fpr` under "flag if score > t".

    With k = floor(fpr * n) allowed false positives, t is the (k+1)-th largest negative
    score, so exactly k negatives (barring ties) exceed it.
    """
    neg = np.sort(np.asarray(neg, float))[::-1]
    k = int(math.floor(fpr * len(neg) + 1e-12))
    return float(neg[min(k, len(neg) - 1)])


def tpr_at_fpr(pos: np.ndarray, neg: np.ndarray, fpr: float) -> float:
    """True-positive rate at the strictest threshold whose empirical FPR is <= `fpr`."""
    t = threshold_at_fpr(neg, fpr)
    return float(np.mean(np.asarray(pos, float) > t))


def partial_auc(pos: np.ndarray, neg: np.ndarray, max_fpr: float) -> float:
    """Area under the ROC for FPR in [0, max_fpr], rescaled to [0, 1] by dividing by
    max_fpr, i.e. the mean TPR over the low-FPR range. A random detector scores
    max_fpr / 2; a perfect one scores 1."""
    fpr, tpr, _ = roc_curve(pos, neg)
    stop = np.searchsorted(fpr, max_fpr, side="right")
    x = np.r_[fpr[:stop], max_fpr]
    y = np.r_[tpr[:stop], np.interp(max_fpr, fpr, tpr)]
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0) / max_fpr)
