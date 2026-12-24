# A statistical audit of AI-text detectors

**Question.** If a detector is used to accuse writers of submitting AI-generated text,
how often does it accuse honest writers, does that depend on who the writer is, and can
the false-accusation rate be guaranteed rather than hoped for?

**Summary of findings.**

1. **AUROC hides the operating point that matters.** Two detectors with AUROC 0.908 and
   0.894 catch 4.7% and 68.0% of AI essays at a 0.1% false-positive rate.
2. **Essays written by Claude and GPT-4 mostly pass.** At a 1% false-positive rate, six of
   the seven public detectors catch 0-3% of the Claude essays and 0-17% of the GPT-4 essays.
3. **School-age English learners are flagged *less* often than other students by six of
   eight detectors**, and more often by two. This is the opposite of the expected direction.
4. **The published bias against non-native writers does replicate on adult TOEFL essays:**
   at their own 50% rule, four supervised detectors flag 40-97% of TOEFL essays and 0-30%
   of US college essays.
5. **So the group effect is not a fixed property of "non-native writing".** Its sign changes
   with the population and with the detector, and it tracks essay length, prompt and
   polish. A detector's bias has to be measured on the population it will be used on.
6. **Conformal calibration gives a guarantee that does not depend on any of this.**
   Calibrated per group, every detector lands at the nominal false-positive rate for both
   groups (0.94-1.03% at a 1% target), and simulated counts match the exact theoretical
   law. The guarantee stops at the edge of the calibration population: moved to TOEFL
   essays, a "5%" threshold flags up to 93%.

Everything is reproducible from cached scores with `python scripts/run_audit.py`. The
mathematics is in [docs/METHODS.md](docs/METHODS.md); all tables are in
[results/summary.md](results/summary.md).

---

## 1. Setup

**Essays.** All public and human-labelled.

| Corpus | Role | Essays |
|---|---|---|
| PERSUADE 2.0 | Human essays, US grades 6-12, 15 prompts. Writers not classified as English learners | 12,000 (random sample of 22,451) |
| PERSUADE 2.0 | Human essays, writers classified as English learners (ELL) | 2,244 (all) |
| DAIGT v2 | LLM-written essays on the same 15 prompts, 15 generators, at most 500 each | 6,698 |
| ELLIPSE | Essays by English learners, grades 8-12, with human-rated proficiency (1-5) | 3,470 |
| Liang et al. 2023 | TOEFL essays (90), US college essays (70), Stanford CS224N answers (145) | 305 |

**Detectors.** Eight, all open-weight and run locally on the first 512 tokens of each
essay: four zero-shot (GPT-2 perplexity; Fast-DetectGPT and Binoculars on SmolLM2-360M)
and four supervised (three public RoBERTa classifiers and RADAR), plus a TF-IDF logistic
regression trained here and scored out-of-fold across prompts.

**Conventions.** A false positive is a human-written essay flagged as AI. Unless stated,
thresholds are set so that a target share (5%, 1% or 0.1%) of *non-ELL* PERSUADE essays
is flagged, as a vendor validating on a mainstream population would do, and are
cross-fitted so no essay is judged by a threshold it helped to set. Intervals for rates
are exact (Clopper-Pearson).

## 2. Detection performance where it matters

| Detector | AUROC | TPR at 5% FPR | TPR at 1% FPR | TPR at 0.1% FPR |
|---|---|---|---|---|
| RoBERTa, Fakespot | 0.998 | 99.5% | 98.2% | 92.2% |
| TF-IDF + LR (in-domain) | 0.995 | 97.8% | 92.8% | 82.9% |
| Binoculars (SmolLM2) | 0.894 | 79.8% | 74.4% | 68.0% |
| Fast-DetectGPT (SmolLM2) | 0.890 | 78.2% | 72.5% | 64.5% |
| Perplexity (GPT-2) | 0.907 | 75.9% | 63.4% | 40.7% |
| RoBERTa, OpenAI 2019 | 0.908 | 71.6% | 60.7% | 4.7% |
| RoBERTa, HC3 ChatGPT | 0.798 | 59.1% | 38.7% | 18.8% |
| RADAR | 0.885 | 64.0% | 30.6% | 5.0% |

6,698 AI essays against 12,000 non-ELL human essays.

![ROC curves on a log axis](results/figures/fig1_roc_low_fpr.png)

**AUROC ranks detectors wrongly for this use.** The OpenAI RoBERTa detector has the
highest AUROC of the six weaker detectors (0.908) and the lowest TPR at a 0.1%
false-positive rate (4.7%, bootstrap 95% CI 0.7-8.2%). Binoculars has a lower AUROC
(0.894) and catches 68.0% there. AUROC averages over false-positive rates up to 100%;
nobody deploys an accusation tool at a 30% false-positive rate.

**Newer generators are barely detected.** TPR at 1% FPR by generator
([table 1b](results/tables/1b_tpr_by_generator.csv)):

| Essays written by | Perplexity | Fast-DetectGPT | Binoculars | OpenAI | HC3 | RADAR | Fakespot | TF-IDF |
|---|---|---|---|---|---|---|---|---|
| Claude (two sets of 500) | 0% | 1-2% | 2-3% | 0% | 1% | 0% | 97% | 94% |
| GPT-4 (200) | 0% | 17% | 4% | 0% | 0% | 0% | 82% | 100% |
| ChatGPT (500) | 13% | 31% | 50% | 21% | 31% | 46% | 100% | 98% |

The two detectors that do catch them are the two that have seen this kind of data. The
TF-IDF model was trained on other prompts of this corpus. The Fakespot model is near
perfect here but flags 100% of human CS224N answers (section 5), which suggests it learned
this essay distribution rather than a general signal; I could not confirm what it was
trained on, so treat its row as an in-distribution upper bound.

## 3. Who gets falsely flagged

### 3.1 English learners in US schools

![False-positive rate by group](results/figures/fig2_fpr_by_group.png)

At the threshold that flags 5% of non-ELL essays
([table 2](results/tables/2_group_fpr.csv)):

| Detector | ELL essays flagged | Risk ratio vs non-ELL [95% CI] | Risk ratio within prompt [95% CI] |
|---|---|---|---|
| RoBERTa, Fakespot | 1.47% | 0.30 [0.21, 0.42] | 0.22 [0.16, 0.31] |
| RoBERTa, OpenAI 2019 | 2.18% | 0.44 [0.33, 0.58] | 0.56 [0.41, 0.77] |
| Perplexity (GPT-2) | 2.63% | 0.52 [0.40, 0.68] | 0.70 [0.53, 0.92] |
| RoBERTa, HC3 ChatGPT | 3.30% | 0.66 [0.52, 0.84] | 0.49 [0.39, 0.63] |
| Fast-DetectGPT (SmolLM2) | 3.57% | 0.69 [0.55, 0.87] | 0.82 [0.64, 1.05] |
| Binoculars (SmolLM2) | 3.61% | 0.73 [0.58, 0.91] | 0.97 [0.76, 1.23] |
| RADAR | 6.51% | 1.33 [1.11, 1.58] | 1.27 [1.06, 1.54] |
| TF-IDF + LR (in-domain) | 9.80% | 1.95 [1.68, 2.26] | 1.05 [0.90, 1.21] |

2,244 ELL and 12,000 non-ELL essays. "Within prompt" is the Mantel-Haenszel risk ratio
stratified by the 15 prompts.

Six detectors flag English learners less often than other students; two flag them more.

**Stratifying by prompt changes the conclusion for two detectors.** English learners in
PERSUADE are concentrated in a few prompts (601 of the 2,244 wrote on one). The TF-IDF
model's apparent doubling of the false-positive rate disappears within prompt
(1.95 → 1.05): it is a prompt effect. Binoculars' apparent protection of learners also
disappears (0.73 → 0.97). For Fakespot the within-prompt gap is larger than the crude one.
A crude group comparison would have been wrong in both directions.

### 3.2 What explains the remaining gap

Logistic regression of "flagged" on ELL status, adding prompt, length and grade, then the
human-rated essay quality score ([table 3](results/tables/3_adjusted.csv), 12,835 essays
with a score):

| Detector | ELL odds ratio, unadjusted | + prompt, length, grade | + essay quality |
|---|---|---|---|
| RoBERTa, Fakespot | 0.26 [0.17, 0.38] | 0.23 [0.16, 0.35] | 0.33 [0.22, 0.50] |
| RoBERTa, OpenAI 2019 | 0.43 [0.32, 0.59] | 0.51 [0.36, 0.71] | 0.49 [0.35, 0.70] |
| RoBERTa, HC3 ChatGPT | 0.61 [0.47, 0.80] | 0.48 [0.36, 0.64] | 0.60 [0.45, 0.80] |
| Perplexity (GPT-2) | 0.49 [0.37, 0.66] | 0.69 [0.49, 0.97] | 0.74 [0.53, 1.05] |
| Binoculars (SmolLM2) | 0.75 [0.58, 0.96] | 0.69 [0.52, 0.92] | 0.77 [0.58, 1.03] |
| Fast-DetectGPT (SmolLM2) | 0.67 [0.52, 0.86] | 0.75 [0.56, 1.01] | 0.82 [0.61, 1.10] |
| RADAR | 1.36 [1.12, 1.66] | 0.90 [0.72, 1.13] | 1.02 [0.81, 1.28] |
| TF-IDF + LR (in-domain) | 1.88 [1.59, 2.24] | 0.92 [0.75, 1.12] | 1.07 [0.87, 1.31] |

For five detectors the gap is no longer distinguishable from zero once prompt, length,
grade and quality are held fixed. For the three RoBERTa classifiers a gap remains:
learners are flagged less than non-learners who wrote on the same prompt, at the same
length, grade and rated quality. This is descriptive, not causal: quality and length are
partly consequences of language proficiency.

**Length matters for seven of eight detectors.** One standard deviation more (log) length
multiplies the odds of a false flag by 0.22 (RADAR) to 0.79 (OpenAI RoBERTa); GPT-2
perplexity is the exception (0.97 [0.83, 1.13]). Short human essays are at higher risk.

**Essay quality matters, in a direction that depends on the detector.**

![False-positive rate by essay quality](results/figures/fig3b_quality.png)

Fakespot flags 2.2% of the weakest essays and 8.6% of the strongest; RADAR flags 9.2% and
2.3%. Neither "good writing looks like AI" nor "weak writing looks like AI" holds across
detectors.

### 3.3 Proficiency among English learners

![False-positive rate by proficiency](results/figures/fig3_dose_response.png)

On 3,470 ELLIPSE essays (all by English learners, different prompts), the false-positive
rate rises with rated proficiency for six of eight detectors, significantly for five
(Cochran-Armitage trend test): GPT-2 perplexity goes from 2.1% in the lowest band to 10.1%
in the highest (z = +7.4), the HC3 classifier from 1.2% to 9.4% (z = +7.4). RADAR runs
the other way, 11.7% to 5.0% (z = -2.7). TF-IDF shows no trend.

### 3.4 Adult non-native writers: the Liang et al. sets

At each supervised detector's own decision rule, P(AI) ≥ 50%
([table 5](results/tables/5_liang.csv)):

| Detector | TOEFL essays (n = 90) | US college essays (n = 70) | CS224N answers (n = 145) |
|---|---|---|---|
| RADAR | 97% [91%, 99%] | 4% [1%, 12%] | 12% [7%, 18%] |
| RoBERTa, Fakespot | 68% [57%, 77%] | 30% [20%, 42%] | 100% [97%, 100%] |
| RoBERTa, OpenAI 2019 | 59% [48%, 69%] | 0% [0%, 5%] | 2% [0%, 6%] |
| RoBERTa, HC3 ChatGPT | 40% [30%, 51%] | 0% [0%, 5%] | 7% [3%, 12%] |

The finding of Liang et al. (2023) replicates on their data: human TOEFL essays are
flagged at many times the rate of US college essays. The zero-shot detectors, at a
threshold tuned on school essays, flag far fewer (GPT-2 perplexity 6%, Fast-DetectGPT 7%,
Binoculars 39% at the 5% target).

### 3.5 Reading the two results together

The OpenAI RoBERTa detector flags school-age English learners at 0.44 times the rate of
their classmates and adult TOEFL writers at 59% against 0% for US college writers. Both
groups are "non-native writers". The TOEFL essays are short (median 104 words) and
written by adults preparing for a test; the school essays are longer (median 328 words)
and written by children still acquiring the language. The data here are consistent with
detectors responding to length, prompt and surface fluency rather than to nativeness, but
the study does not isolate the mechanism, and the TOEFL set is 90 essays from one source.

The practical point does not need the mechanism: **the size and sign of a detector's
group bias on one population says nothing reliable about another.**

## 4. Calibration: what a score means

**As shipped, the supervised detectors' 50% rule is not a 50% rule.** On non-ELL human
essays it flags 30.6% (RADAR), 12.8% (HC3), 5.7% (Fakespot) and 4.1% (OpenAI RoBERTa).
Expected calibration error is 4.1-17.7% ([table 6](results/tables/6_calibration.csv)).
Isotonic regression on a held-out half reduces it to at most 1.3% for every detector;
Platt scaling leaves the HC3 classifier at 11.8%, which suggests its score is not
monotonically related to the outcome.

**Calibration does not survive a change in the share of AI essays.** With the measured
rates at the 1% threshold, the probability that a flagged essay really is AI
([table 6b](results/tables/6b_ppv.csv)):

| Share of essays that are AI | Lowest PPV across detectors | Highest |
|---|---|---|
| 2% | 38% (RADAR) | 67% (Fakespot) |
| 10% | 77% | 92% |
| 50% | 97% | 99% |

Non-ELL writers. If 2% of submissions are AI-written, between a third and almost two
thirds of flags fall on honest writers, at a threshold with a 1% false-positive rate.

![Positive predictive value](results/figures/fig5_ppv.png)

The same flag is weaker evidence against a writer from whichever group the detector
over-flags: for RADAR at a 5% AI share, a flag is correct 61% of the time for non-ELL
writers and 47% for ELL writers.

## 5. A guarantee: conformal calibration

Sections 2-4 measure false-positive rates. This section controls them. Given a
calibration set of essays known to be human-written, the conformal p-value of a new essay
is the share of calibration essays scoring at least as high. Flagging when p ≤ α accuses
an honest writer with probability at most α, for any detector, provided the new writer is
exchangeable with the calibration writers ([METHODS §5](docs/METHODS.md)).

### 5.1 A guarantee on average is not a guarantee per group

![Pooled vs group-wise conformal calibration](results/figures/fig6_conformal_alpha1.png)

Over 300 random calibration/test splits at α = 1%
([table 7](results/tables/7_conformal.csv)):

| | Non-ELL false-positive rate | ELL false-positive rate |
|---|---|---|
| One pooled threshold | 0.92% to 1.07% across detectors | 0.27% (OpenAI RoBERTa) to 1.72% (TF-IDF) |
| One threshold per group | 0.99% to 1.03% | 0.94% to 1.00% |

The pooled guarantee holds exactly as stated, on average over a population that is 91%
non-ELL, and leaves the minority group anywhere from a quarter of to almost double the
nominal rate. Group-wise calibration brings both groups to the nominal rate for all eight
detectors, including the ones biased in opposite directions.

The cost is power, paid by the group the detector over-flags. RADAR catches 30.0% of AI
essays at the non-ELL threshold and 18.1% at the stricter ELL threshold. Where the bias
runs the other way the group gains: the HC3 classifier catches 38.4% and 48.1%.

### 5.2 The guarantee is exact

![Theory vs simulation](results/figures/fig7_theory_vs_simulation.png)

The number of false positives among m test essays, with a threshold at the k-th largest
of n calibration scores, follows a negative hypergeometric law (METHODS, Theorem 4). Over
4,000 random splits of real essays, with n = m = 6,000 and k = 60, the simulated mean
false-positive rate is 0.997% against a predicted 1.000%, and the standard deviation of
the count is 10.76 against 10.90.

### 5.3 How sure, and how many essays it takes

The false-positive rate of the threshold from *one* calibration set is Beta(k, n+1-k)
distributed ([table 7c](results/tables/7c_pac.csv)). With the 1,122 ELL calibration
essays available here and α = 1%:

- the plain conformal threshold has a true rate at or below 1% with probability 57%, and
  a 95th percentile of 1.51%;
- to be 95% sure the rate is at most 1%, the threshold must move from the 11th to the 6th
  largest calibration score, giving an expected rate of 0.53%;
- a 0.1% guarantee at 95% confidence is impossible: it needs 2,995 known-human essays
  from the group.

| Target false-positive rate | Human essays needed per group, guarantee on average | 95% confidence |
|---|---|---|
| 1% | 99 | 299 |
| 0.1% | 999 | 2,995 |
| 0.01% | 9,999 | 29,956 |

A claim of a 0.01% false-positive rate for a subgroup needs about thirty thousand
verified human essays from that subgroup behind it.

### 5.4 Screening a class: false discovery rate

Per-essay guarantees compound: at 1% per essay, a class of 30 honest writers has a 26%
chance of at least one false accusation. Applying Benjamini-Hochberg to conformal
p-values bounds the expected share of accusations that are false. In 2,000 simulated
classes of 30 essays, 6 of them AI-written, with a 10% target (bound: 8%)
([table 7e](results/tables/7e_classroom_fdr.csv)):

| Method | False share of accusations, across 8 detectors and two class mixes |
|---|---|
| Fixed threshold tuned to 1% | 2.3% to 12.8% |
| Pooled p-values + Benjamini-Hochberg | 5.5% to 10.6% |
| Group-wise p-values + Benjamini-Hochberg | 7.5% to 8.2% |

Only the group-wise procedure stays at its bound in every configuration (the excess over
8% is within simulation error). The pooled procedure exceeds it when the class has more
English learners than the calibration set and the detector over-flags them. Group-wise
calibration also equalises who bears the errors: for the Fakespot detector, false
accusations per 1,000 students go from 26.2 non-ELL and 8.2 ELL to 25.0 and 28.8.

### 5.5 Where the guarantee ends

Thresholds calibrated at α = 5% on PERSUADE essays, applied elsewhere
([table 7f](results/tables/7f_transfer.csv)):

| Detector | ELLIPSE learners (n = 3,470) | TOEFL essays (n = 90) |
|---|---|---|
| RADAR | 4.8% [4.1%, 5.5%] | 63.3% [52.5%, 73.2%] |
| RoBERTa, HC3 ChatGPT | 5.9% [5.1%, 6.7%] | 13.3% [7.1%, 22.1%] |
| Binoculars (SmolLM2) | 7.1% [6.3%, 8.0%] | 45.6% [35.0%, 56.4%] |
| Perplexity (GPT-2) | 10.4% [9.4%, 11.5%] | 13.3% [7.1%, 22.1%] |
| RoBERTa, OpenAI 2019 | 5.6% [4.8%, 6.4%] | 88.9% [80.5%, 94.5%] |
| RoBERTa, Fakespot | 2.2% [1.8%, 2.8%] | 93.3% [86.1%, 97.5%] |

The guarantee is a statement about writers exchangeable with the calibration set. Same
kind of writer on different prompts: the realised rate drifts to between 2% and 10%.
Different kind of writer: it fails completely. No amount of calibration data from school
essays protects a TOEFL writer.

## 6. What this means for using a detector

1. Report TPR at the false-positive rate you will operate at, on a log-axis ROC. Do not
   report AUROC alone.
2. Set the threshold by conformal calibration on verified human writing from the
   population being screened, separately for each group you owe equal treatment, and
   state the sample size: it determines the smallest rate that can honestly be claimed.
3. Use the PAC rank, not the plain conformal rank, if the claim is about your deployed
   threshold and not about an average over hypothetical calibration sets.
4. When screening a batch, control the false discovery rate, not the per-essay rate.
5. Do not carry a threshold, or a conclusion about bias, to a population it was not
   calibrated on.

## 7. Limitations

- **"English learner" is a school classification** recorded for US students in grades
  6-12. It is not adult non-native writing, which the 90 TOEFL essays cover only thinly.
- **The zero-shot detectors use small language models** (GPT-2, SmolLM2-360M) because of
  a 4 GB GPU. The published Binoculars and Fast-DetectGPT use models roughly 10-50 times
  larger and should be more accurate. The group comparisons and the conformal results do not
  depend on detector accuracy; the numbers in section 2 do.
- **No commercial detector was tested.**
- **Possible training-set overlap.** PERSUADE and DAIGT were used in a public detection
  competition; any supervised detector may have seen them. This would flatter section 2
  and could distort group comparisons for that detector.
- **The AI essays are unedited outputs of 2023-era models**, with no paraphrasing or
  human revision, so detection rates are optimistic for current use.
- **Only the first 512 tokens** of each essay are scored.
- **Many tests are reported without multiplicity adjustment.** Effect sizes and intervals
  are given throughout so that individual p-values need not carry the argument.
- **The non-ELL group is a 12,000-essay random sample** of the 22,451 available, to fit
  the compute budget; all ELL essays were used.

## References

See [docs/METHODS.md](docs/METHODS.md#references).
