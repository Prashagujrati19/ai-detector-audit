# Methods: the mathematics behind the audit

Every method below is implemented from scratch in [`src/detaudit`](../src/detaudit) and
checked against a reference implementation in [`tests`](../tests). This note states each
result, proves the ones the audit leans on, and says which function implements it.

**Notation.** A detector maps an essay $x$ to a score $s(x) \in \mathbb{R}$; higher means
"more likely AI-generated". An essay is flagged when $s(x) > t$. "Human-written" is the
null hypothesis, so a flagged human essay is a false positive. For a population $P$ of
human essays, $\mathrm{FPR}(t) = P(s(X) > t)$; for AI essays, $\mathrm{TPR}(t)$ is defined
the same way.

---

## 1. Rates and their uncertainty

### 1.1 Exact interval for a rate (`intervals.clopper_pearson`)

If $K \sim \mathrm{Binomial}(n, p)$ false positives are seen among $n$ human essays, the
Clopper-Pearson interval collects every $p$ not rejected by either one-sided exact test at
level $\alpha/2$:

$$
p_L = \sup\{p : P_p(K \ge k) \le \alpha/2\}, \qquad
p_U = \inf\{p : P_p(K \le k) \le \alpha/2\}.
$$

The binomial tail is an incomplete beta function,
$P_p(K \ge k) = I_p(k,\, n-k+1)$, so the bounds are Beta quantiles:

$$
p_L = B^{-1}\!\left(\tfrac{\alpha}{2};\; k,\; n-k+1\right), \qquad
p_U = B^{-1}\!\left(1-\tfrac{\alpha}{2};\; k+1,\; n-k\right).
$$

Coverage is at least $1-\alpha$ for every $p$, which matters because the rates of interest
are small: at $p = 0.1\%$ the usual normal interval $\hat p \pm 1.96\sqrt{\hat p(1-\hat p)/n}$
collapses to $[0,0]$ whenever $k = 0$.

*Rule of three.* With $k = 0$, the one-sided 95% bound is $1 - 0.05^{1/n} \approx 3/n$.
Seeing no false positives in 1,000 essays only shows the rate is below 0.3%.

*Numerics* (`special.betainc`, `special.beta_ppf`). $I_x(a,b)$ is evaluated with the
continued fraction

$$
I_x(a,b) = \frac{x^a (1-x)^b}{a\,B(a,b)} \cdot \cfrac{1}{1 + \cfrac{d_1}{1 + \cfrac{d_2}{1 + \cdots}}},
\quad
d_{2m+1} = -\frac{(a+m)(a+b+m)\,x}{(a+2m)(a+2m+1)},
\quad
d_{2m} = \frac{m(b-m)\,x}{(a+2m-1)(a+2m)},
$$

using the modified Lentz algorithm, and the symmetry $I_x(a,b) = 1 - I_{1-x}(b,a)$ when
$x > (a+1)/(a+b+2)$ so the fraction always converges fast. The quantile is found by
bisection, since $x \mapsto I_x(a,b)$ is increasing.

### 1.2 Comparing two rates (`intervals.risk_ratio`, `fairness.fisher_exact`)

For groups with $k_1/n_1$ and $k_0/n_0$ false positives, the risk ratio
$\widehat{RR} = (k_1/n_1)/(k_0/n_0)$ has, by the delta method,

$$
\operatorname{Var}\big[\log \widehat{RR}\big] \approx \frac{1}{k_1} - \frac{1}{n_1} + \frac{1}{k_0} - \frac{1}{n_0},
$$

giving the interval $\widehat{RR}\cdot\exp(\pm z_{1-\alpha/2}\,\mathrm{se})$ (Katz et al. 1978).
Fisher's exact test conditions on both margins, under which $k_1$ is hypergeometric; the
two-sided p-value sums the probabilities of all tables no more likely than the observed one.

---

## 2. ROC analysis at low false-positive rates

### 2.1 AUROC and DeLong's variance (`roc.auc`, `roc.delong`)

With positives $X_1..X_m$ (AI) and negatives $Y_1..Y_n$ (human),

$$
\widehat{\mathrm{AUC}} = \frac{1}{mn}\sum_{i,j} \psi(X_i, Y_j), \qquad
\psi(x,y) = \mathbf 1\{x>y\} + \tfrac12 \mathbf 1\{x=y\},
$$

an unbiased estimate of $P(X > Y) + \tfrac12 P(X = Y)$ and a two-sample U-statistic.
Hoeffding's decomposition gives its asymptotic variance in terms of the *structural
components*

$$
V_{10}(X_i) = \frac1n \sum_j \psi(X_i, Y_j), \qquad V_{01}(Y_j) = \frac1m \sum_i \psi(X_i, Y_j),
$$

$$
\widehat{\operatorname{Var}}\big[\widehat{\mathrm{AUC}}\big] = \frac{S^2_{10}}{m} + \frac{S^2_{01}}{n},
$$

where $S^2_{10}, S^2_{01}$ are the sample variances of the components (DeLong et al. 1988).
Computing them directly costs $O(mn)$. Sun & Xu (2014) observed that with midranks
$R$ (in the pooled sample) and $R^X, R^Y$ (within each sample),

$$
V_{10}(X_i) = \frac{R(X_i) - R^X(X_i)}{n}, \qquad V_{01}(Y_j) = 1 - \frac{R(Y_j) - R^Y(Y_j)}{m},
$$

which is $O((m+n)\log(m+n))$. The interval is built on the logit scale. For two detectors
scored on the same essays, `roc.delong_paired_test` uses the $2\times2$ covariance of the
components so the correlation between detectors is not ignored.

### 2.2 Why AUROC is the wrong headline (`roc.tpr_at_fpr`, `roc.partial_auc`)

AUROC is the average TPR over *all* false-positive rates, uniformly weighted. A detector
used to accuse people operates at FPR $\le 1\%$; the other 99% of the curve is irrelevant
and can hide a detector that is useless where it matters. The audit therefore reports
$\mathrm{TPR}$ at $\mathrm{FPR} \in \{5\%, 1\%, 0.1\%\}$ and draws ROC curves on a
logarithmic FPR axis.

The threshold for a target $\alpha$ is the $(k+1)$-th largest human score with
$k = \lfloor \alpha n \rfloor$, so at most $k$ of the $n$ human essays exceed it. Estimating
a threshold at $\alpha = 0.1\%$ rests on the top $\approx n/1000$ human scores, which is why
the number of human essays, not AI essays, limits what can be claimed.

---

## 3. Calibration

A detector outputting $\hat p(x)$ is calibrated if $P(Y = 1 \mid \hat p(X) = p) = p$.

**ECE** (`calibration.reliability`). Partition predictions into bins $B_1..B_M$:

$$
\mathrm{ECE} = \sum_{b=1}^{M} \frac{|B_b|}{n}\,\big|\operatorname{conf}(B_b) - \operatorname{acc}(B_b)\big| .
$$

Equal-mass bins are used: detectors push most essays to 0 or 1, and equal-width bins would
leave the middle empty.

**Brier decomposition** (`calibration.brier_decomposition`). With base rate $\bar y$,
bin weights $w_b$, bin means $\bar p_b$ and bin outcomes $\bar y_b$ (Murphy 1973):

$$
\underbrace{\tfrac1n\textstyle\sum_i(\hat p_i - y_i)^2}_{\text{Brier}}
= \underbrace{\textstyle\sum_b w_b(\bar p_b - \bar y_b)^2}_{\text{reliability}}
- \underbrace{\textstyle\sum_b w_b(\bar y_b - \bar y)^2}_{\text{resolution}}
+ \underbrace{\bar y(1-\bar y)}_{\text{uncertainty}} .
$$

**Platt scaling** (`calibration.fit_platt`) fits $\hat p = \sigma(a s + b)$ by maximum
likelihood. The negative log-likelihood is convex with gradient
$\sum_i (\hat p_i - y_i)(s_i, 1)^\top$ and Hessian $\sum_i \hat p_i(1-\hat p_i)(s_i,1)^\top(s_i,1)$;
Newton's method converges in a handful of steps.

**Isotonic regression** (`calibration.fit_isotonic`) minimises $\sum_i (y_i - g(s_i))^2$
over non-decreasing $g$. The pool-adjacent-violators algorithm scans the labels in score
order and merges adjacent blocks whose means violate monotonicity; the solution is the
left derivative of the greatest convex minorant of the cumulative-sum diagram.

**Prior shift** (`calibration.shift_prior`, `calibration.ppv`). Calibration is a property
of a detector *and a population*. By Bayes' rule in odds form,

$$
\frac{P(\text{AI}\mid s)}{P(\text{human}\mid s)} = \frac{p(s\mid \text{AI})}{p(s\mid\text{human})}\cdot\frac{\pi}{1-\pi},
$$

so changing the share of AI essays from $\pi$ to $\pi'$ multiplies the posterior odds by
$\frac{\pi'/(1-\pi')}{\pi/(1-\pi)}$. At a threshold with rates (TPR, FPR), the probability
that a flagged essay really is AI is

$$
\mathrm{PPV} = \frac{\mathrm{TPR}\cdot\pi}{\mathrm{TPR}\cdot\pi + \mathrm{FPR}\cdot(1-\pi)} .
$$

Two groups with the same TPR but different FPR have different PPVs: the same flag is
weaker evidence against a writer from the group with the higher FPR.

---

## 4. Fairness: is a gap between groups real, and what explains it?

The criterion is false-positive-rate parity: $P(\text{flag}\mid\text{human}, G = g)$
should not depend on the group $g$.

### 4.1 Stratified analysis (`fairness.cochran_mantel_haenszel`)

Groups can differ in *what they wrote about*. If English learners were assigned different
prompts and some prompts trigger detectors more, a crude comparison confounds group with
prompt. Stratify into $K$ prompts with tables

| | flagged | not flagged | total |
|---|---|---|---|
| group 1 | $a_k$ | $b_k$ | $n_{1k}$ |
| group 0 | $c_k$ | $d_k$ | $n_{0k}$ |
| total | $m_{1k}$ | $m_{0k}$ | $n_k$ |

Conditional on the margins, under no association within strata, $a_k$ is hypergeometric
with $E[a_k] = n_{1k}m_{1k}/n_k$ and
$\operatorname{Var}[a_k] = n_{1k}n_{0k}m_{1k}m_{0k}/\big(n_k^2(n_k-1)\big)$. The
Cochran-Mantel-Haenszel statistic

$$
\chi^2_{\mathrm{CMH}} = \frac{\big(\big|\sum_k (a_k - E[a_k])\big| - \tfrac12\big)^2}{\sum_k \operatorname{Var}[a_k]} \;\sim\; \chi^2_1
$$

pools evidence across strata without assuming the strata share a baseline rate. The
pooled effect sizes are

$$
\widehat{OR}_{MH} = \frac{\sum_k a_k d_k / n_k}{\sum_k b_k c_k / n_k}, \qquad
\widehat{RR}_{MH} = \frac{\sum_k a_k n_{0k} / n_k}{\sum_k c_k n_{1k} / n_k},
$$

with the Robins-Breslow-Greenland (1986) variance for $\log\widehat{OR}_{MH}$ and the
Greenland-Robins (1985) variance for $\log\widehat{RR}_{MH}$:

$$
\widehat{\operatorname{Var}}\big[\log \widehat{RR}_{MH}\big] =
\frac{\sum_k \big(n_{1k} n_{0k} m_{1k} - a_k c_k n_k\big)/n_k^2}
     {\big(\sum_k a_k n_{0k}/n_k\big)\big(\sum_k c_k n_{1k}/n_k\big)} .
$$

### 4.2 Regression adjustment (`fairness.logistic_regression`)

For continuous covariates (length, essay quality) the audit fits
$\operatorname{logit} P(\text{flag}) = x^\top\beta$ by Newton-Raphson, which for the
logistic likelihood is iteratively reweighted least squares:

$$
\beta \leftarrow \beta + (X^\top W X)^{-1} X^\top (y - p), \qquad W = \operatorname{diag}\big(p_i(1-p_i)\big).
$$

$(X^\top W X)^{-1}$ at the optimum is the inverse Fisher information and gives Wald
standard errors. Comparing the coefficient on group membership before and after adding a
covariate shows how much of the gap that covariate accounts for. This is descriptive, not
causal: essay quality is partly a *consequence* of language proficiency, so adjusting for
it asks "do detectors penalise learners beyond penalising the writing features learners
tend to have?", not "is the detector fair?".

### 4.3 Dose-response (`fairness.cochran_armitage`)

If lower proficiency causes false positives, the rate should fall steadily as proficiency
rises. For ordered groups with doses $x_i$, sizes $n_i$, events $r_i$, and pooled rate
$\bar p$:

$$
T = \sum_i x_i (r_i - n_i \bar p), \qquad
\operatorname{Var}[T] = \bar p(1-\bar p)\Big[\sum_i n_i x_i^2 - \tfrac1N\big(\sum_i n_i x_i\big)^2\Big],
\qquad Z = \frac{T}{\sqrt{\operatorname{Var}[T]}} .
$$

$Z$ is the score test for the slope in a logistic regression on dose, and $Z^2 = N r^2$
where $r$ is the correlation between dose and outcome across individuals.

---

## 5. Conformal guarantees on false accusations

Everything above *measures* false-positive rates. This section *controls* them, with a
guarantee that holds in finite samples for any detector.

### 5.1 The conformal p-value (`conformal.conformal_pvalues`)

Let $S_1..S_n$ be the scores of calibration essays known to be human-written and let
$S_{n+1} = s(X)$ be the score of a new human essay.

**Assumption (exchangeability).** The joint law of $(S_1,\dots,S_{n+1})$ is invariant
under permutations. I.i.d. sampling from one population of writers is sufficient.

Define

$$
p(X) = \frac{1 + \#\{i \le n : S_i \ge S_{n+1}\}}{n+1} .
$$

**Theorem 1 (marginal validity).** For every $\alpha \in (0,1)$,
$P\big(p(X) \le \alpha\big) \le \alpha$. If the scores are almost surely distinct,
$P(p(X) \le \alpha) = \lfloor \alpha(n+1) \rfloor/(n+1)$.

*Proof.* $(n+1)\,p(X)$ is the rank of $S_{n+1}$ among $S_1..S_{n+1}$ counted from the
top, with ties counted against $S_{n+1}$. By exchangeability each of the $n+1$ scores is
equally likely to occupy any position, so with distinct scores the rank is uniform on
$\{1,\dots,n+1\}$ and $P(\text{rank} \le \alpha(n+1)) = \lfloor\alpha(n+1)\rfloor/(n+1) \le \alpha$.
Ties only increase the rank assigned to $S_{n+1}$, making the p-value larger. $\blacksquare$

No property of the detector is used. A useless detector yields a valid guarantee with no
power; a good detector yields the same guarantee with high power.

**Equivalent threshold** (`conformal.conformal_threshold`). With
$k = \lfloor\alpha(n+1)\rfloor$ and $S_{(k)}$ the $k$-th largest calibration score,
$p(X) \le \alpha \iff s(X) > S_{(k)}$. If $n < 1/\alpha - 1$ then $k = 0$ and nothing can
be flagged: **a 0.1% guarantee needs at least 999 known-human essays**.

### 5.2 Group-conditional validity (`conformal.mondrian_pvalues`)

Theorem 1 averages over the population. If a fraction $w$ of writers belong to a group
with FPR $f_1$ and the rest have $f_0$, the guarantee constrains only
$w f_1 + (1-w) f_0 \le \alpha$; with $w = 9\%$, $f_1 = 5\alpha$ and
$f_0 = 0.6\alpha$ satisfy it. Marginal validity is compatible with a group being flagged
at five times the nominal rate.

Mondrian conformal prediction (Vovk et al. 2005) ranks each essay only against
calibration essays from its own group $g$:

$$
p_g(X) = \frac{1 + \#\{i : G_i = g,\; S_i \ge s(X)\}}{n_g + 1}.
$$

**Theorem 2.** If essays are exchangeable *within* each group, then
$P\big(p_G(X) \le \alpha \mid G = g\big) \le \alpha$ for every $g$.

*Proof.* Apply Theorem 1 inside group $g$. $\blacksquare$

This is false-positive-rate parity *by construction*, up to the granularity
$1/(n_g+1)$. The price: each group needs its own $n_g \ge 1/\alpha - 1$ calibration essays,
the group must be known when an essay is scored, and the group with the higher scores
gets a higher threshold, so fewer AI essays submitted by its members are caught.
If the group is unknown, using the *largest* of the group thresholds keeps FPR
$\le \alpha$ for every group at a further cost in power.

### 5.3 How sure are we? The Beta law (`conformal.pac_rank`, `conformal.prob_fpr_below`)

Theorem 1 averages over calibration sets too. A user draws one calibration set and keeps
its threshold, so the relevant quantity is the false-positive rate *of that threshold*,
$\mathrm{FPR}(S_{(k)}) = 1 - F(S_{(k)})$ for score c.d.f. $F$.

**Theorem 3.** For i.i.d. continuous scores,
$\mathrm{FPR}(S_{(k)}) \sim \mathrm{Beta}(k,\; n+1-k)$.

*Proof.* $U_i = 1 - F(S_i)$ are i.i.d. uniform, and the map is decreasing, so the FPR at
the $k$-th largest score is the $k$-th smallest of $n$ uniforms, whose law is
$\mathrm{Beta}(k, n+1-k)$. $\blacksquare$

Its mean is $k/(n+1) \le \alpha$, recovering Theorem 1, but its median is close to
$\alpha$ as well: **the plain conformal threshold exceeds its nominal rate for a third to a half
of all calibration sets** (Table 7c). A "probably approximately correct" threshold instead picks the
largest $k$ with

$$
P\big(\mathrm{Beta}(k, n+1-k) \le \alpha\big) = P\big(\mathrm{Binomial}(n,\alpha) \ge k\big) \ge 1 - \delta ,
$$

so that $\mathrm{FPR} \le \alpha$ holds with probability at least $1-\delta$ over the
calibration draw. This requires $1 - (1-\alpha)^n \ge 1-\delta$, i.e.

$$
n \ge \frac{\log\delta}{\log(1-\alpha)} \approx \frac{\log(1/\delta)}{\alpha} .
$$

For $\alpha = 0.1\%$, $\delta = 5\%$: $n \ge 2{,}995$ human essays **per group**.

### 5.4 The exact law on a finite test set (`conformal.false_positive_count_pmf`)

With $m$ exchangeable human test essays, let $J$ be the number flagged.

**Theorem 4.** $P(J = j) = \dbinom{j+k-1}{j}\dbinom{n-k+m-j}{m-j}\Big/\dbinom{n+m}{m}$,
$\; j = 0,\dots,m$ (negative hypergeometric).

*Proof.* Sort the $n+m$ scores in decreasing order. By exchangeability all
$\binom{n+m}{m}$ placements of the "test" labels are equally likely. $J = j$ exactly when
the $k$-th calibration score sits at position $j+k$: the first $j+k-1$ positions hold $j$
tests and $k-1$ calibration scores ($\binom{j+k-1}{j}$ ways) and the last $n-k+m-j$
positions hold the remaining $m-j$ tests ($\binom{n-k+m-j}{m-j}$ ways). $\blacksquare$

$E[J/m] = k/(n+1)$, and $J/m \to \mathrm{Beta}(k, n+1-k)$ as $m\to\infty$. The audit
checks this law against thousands of random splits of real essays (Figure 7).

### 5.5 Many essays at once: false discovery rate (`conformal.benjamini_hochberg`)

A teacher screens a whole class. Even at $\alpha = 1\%$ per essay, the chance of at least
one false accusation in a class of 30 honest writers is $1 - 0.99^{30} = 26\%$. The
quantity an accused student cares about is the **false discovery rate**: among flagged
essays, what fraction are human?

Benjamini-Hochberg at level $q$: sort the $m$ p-values, find the largest $i$ with
$p_{(i)} \le q\,i/m$, and flag the $i$ smallest. Under independence or positive regression
dependence on a subset (PRDS), $\mathrm{FDR} \le q\,m_0/m \le q$, with $m_0$ the number of
human essays. Conformal p-values that share one calibration set are not independent, but
Bates et al. (2023) prove they are PRDS, so the bound holds. P-values from group-wise
calibration are PRDS within a group and independent across groups, which preserves it.

### 5.6 Covariate shift (`conformal.weighted_conformal_pvalues`)

If test essays come from a population with density ratio
$w(x) = dP_{\text{test}}/dP_{\text{cal}}$ relative to the calibration population, validity
is restored by weighting (Tibshirani et al. 2019):

$$
p_w(X) = \frac{\sum_i w(X_i)\mathbf 1\{S_i \ge s(X)\} + w(X)}{\sum_i w(X_i) + w(X)} .
$$

Group-wise calibration is the special case where $w$ depends only on the group. Without
knowledge of $w$, **nothing is guaranteed off the calibration population**, which Table 7f
demonstrates empirically.

---

## References

- Bao, G., Zhao, Y., Teng, Z., Yang, L., Zhang, Y. (2024). Fast-DetectGPT: efficient zero-shot detection of machine-generated text via conditional probability curvature. *ICLR*.
- Bates, S., Candès, E., Lei, L., Romano, Y., Sesia, M. (2023). Testing for outliers with conformal p-values. *Annals of Statistics* 51(1).
- Benjamini, Y., Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS B* 57(1).
- Benjamini, Y., Yekutieli, D. (2001). The control of the false discovery rate in multiple testing under dependency. *Annals of Statistics* 29(4).
- Clopper, C., Pearson, E. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika* 26(4).
- Crossley, S. et al. (2024). A large-scale corpus for assessing written argumentation: PERSUADE 2.0. *Assessing Writing* 61.
- Crossley, S. et al. (2023). Measuring second language proficiency using the ELLIPSE corpus. *Int. J. Learner Corpus Research* 9(2).
- DeLong, E., DeLong, D., Clarke-Pearson, D. (1988). Comparing the areas under two or more correlated ROC curves. *Biometrics* 44(3).
- Greenland, S., Robins, J. (1985). Estimation of a common effect parameter from sparse follow-up data. *Biometrics* 41(1).
- Hans, A. et al. (2024). Spotting LLMs with Binoculars: zero-shot detection of machine-generated text. *ICML*.
- Hu, X., Chen, P.-Y., Ho, T.-Y. (2023). RADAR: robust AI-text detection via adversarial learning. *NeurIPS*.
- Liang, W., Yuksekgonul, M., Mao, Y., Wu, E., Zou, J. (2023). GPT detectors are biased against non-native English writers. *Patterns* 4(7).
- Mantel, N., Haenszel, W. (1959). Statistical aspects of the analysis of data from retrospective studies of disease. *JNCI* 22(4).
- Murphy, A. (1973). A new vector partition of the probability score. *J. Applied Meteorology* 12(4).
- Platt, J. (1999). Probabilistic outputs for support vector machines. *Advances in Large Margin Classifiers*.
- Robins, J., Breslow, N., Greenland, S. (1986). Estimators of the Mantel-Haenszel variance consistent in both sparse data and large-strata limiting models. *Biometrics* 42(2).
- Sun, X., Xu, W. (2014). Fast implementation of DeLong's algorithm for comparing the areas under correlated ROC curves. *IEEE Signal Processing Letters* 21(11).
- Tibshirani, R., Barber, R., Candès, E., Ramdas, A. (2019). Conformal prediction under covariate shift. *NeurIPS*.
- Vovk, V., Gammerman, A., Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
