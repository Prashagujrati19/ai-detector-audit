# A statistical audit of AI-text detectors

AI-text detectors are used to accuse people of not writing their own work. This project
audits a set of open-weight detectors the way an accusation tool should be audited:

- **Performance where it matters.** True-positive rate at 1% and 0.1% false-positive
  rate, not AUROC.
- **Who gets falsely flagged.** False-positive rates by writer group (English learners
  vs other students), tested with exact intervals, stratified by essay prompt, and
  related to language proficiency and essay quality.
- **Calibration.** Whether "90% AI" means nine in ten, and what a flag is worth once
  the share of AI essays is realistic.
- **A guarantee.** Conformal calibration that bounds the false-accusation rate in
  finite samples for any detector, per group, with the exact distribution of how far
  the realised rate can stray.

The statistics are implemented from scratch in NumPy and verified against SciPy,
scikit-learn and statsmodels. Full write-up: [REPORT.md](REPORT.md). Derivations and
proofs: [docs/METHODS.md](docs/METHODS.md).

## Results

25,156 essays, eight detectors. Every number below is reproduced by
`python scripts/run_audit.py` and stored in [results/](results/summary.md).

### 1. AUROC hides the operating point that matters

| Detector | AUROC | TPR at 1% FPR | TPR at 0.1% FPR |
|---|---|---|---|
| RoBERTa, Fakespot | 0.998 | 98.2% | 92.2% |
| TF-IDF + LR (in-domain) | 0.995 | 92.8% | 82.9% |
| Binoculars (SmolLM2) | 0.894 | 74.4% | 68.0% |
| Fast-DetectGPT (SmolLM2) | 0.890 | 72.5% | 64.5% |
| Perplexity (GPT-2) | 0.907 | 63.4% | 40.7% |
| RoBERTa, OpenAI 2019 | 0.908 | 60.7% | 4.7% |
| RoBERTa, HC3 ChatGPT | 0.798 | 38.7% | 18.8% |
| RADAR | 0.885 | 30.6% | 5.0% |

The OpenAI RoBERTa detector and Binoculars have nearly the same AUROC and catch 4.7% and
68.0% of AI essays at a 0.1% false-positive rate. Essays written by Claude and GPT-4 are
caught 0-3% and 0-17% of the time by six of the seven public detectors.

![ROC curves on a log axis](results/figures/fig1_roc_low_fpr.png)

### 2. Group bias exists, but not in one direction

Tuned to flag 1% of mainstream students, six detectors flag school-age English learners
*less* often and two flag them more. For two detectors the apparent gap is produced by
which essay prompts the learners were assigned, and vanishes once prompts are compared
like for like (Mantel-Haenszel risk ratio 1.95 → 1.05 for the TF-IDF model).

![False-positive rate by group](results/figures/fig2_fpr_by_group.png)

On adult TOEFL essays the published bias (Liang et al. 2023) does replicate: at their own
50% rule, four supervised detectors flag 40-97% of TOEFL essays and 0-30% of US college
essays. The same detector can under-flag one group of non-native writers and over-flag
another, so bias measured on one population does not transfer to the next.

Whether better writing is flagged more or less also depends on the detector:

![False-positive rate by essay quality](results/figures/fig3b_quality.png)

### 3. A flag is weak evidence when few essays are AI-written

At a threshold with a 1% false-positive rate, if 2% of submissions are AI-written, only
38-67% of flags are correct, depending on the detector. The supervised detectors' own
"50%" rule flags 4-31% of human essays.

### 4. Conformal calibration gives a guarantee, per group, for any detector

One pooled threshold with a 1% guarantee leaves English learners at anywhere from 0.27%
to 1.72%, depending on the detector. One threshold per group puts both groups at
0.94-1.03% for all eight detectors.

![Pooled vs group-wise conformal calibration](results/figures/fig6_conformal_alpha1.png)

The guarantee is exact, not approximate: over 4,000 random splits of real essays the
number of false positives follows the negative hypergeometric law the theory predicts.

![Theory vs simulation](results/figures/fig7_theory_vs_simulation.png)

It also has a price list. The smallest false-positive rate that can be certified depends
only on how many verified human essays you hold for the group:

| Target false-positive rate | Essays needed, guarantee on average | With 95% confidence |
|---|---|---|
| 1% | 99 | 299 |
| 0.1% | 999 | 2,995 |
| 0.01% | 9,999 | 29,956 |

And it has an edge: a threshold certified at 5% on school essays flags up to 93% of TOEFL
essays. The guarantee covers writers exchangeable with the calibration set and nobody else.

### Caveats

"English learner" is a US school classification, not adult non-native writing. Binoculars
and Fast-DetectGPT are run with much smaller language models than their papers use. No
commercial detector was tested. The supervised detectors may have seen these essays in
training. See [REPORT.md §7](REPORT.md#7-limitations).

## Data

All public, all human-labelled; no essay text is stored in this repository.

| Corpus | Used for | Size here | Licence |
|---|---|---|---|
| [PERSUADE 2.0](https://github.com/scrosseye/persuade_corpus_2.0) (Crossley et al. 2024) | Human essays, US grades 6-12, with English-learner status, prompt, grade and a holistic quality score | 12,000 non-learner + 2,244 learner essays | CC BY 4.0 |
| DAIGT v2 | LLM-written essays on the same 15 prompts, from 15 generators | 6,698 essays | see source |
| [ELLIPSE](https://github.com/scrosseye/ELLIPSE-Corpus) (Crossley et al. 2023) | Essays by English learners with human-rated proficiency | 3,470 essays | CC BY 4.0 |
| [Liang et al. 2023](https://huggingface.co/datasets/WxWx/ChatGPT-Detector-Bias) | TOEFL essays and US student writing, the original bias study | 305 human texts | see source |

"English learner" is the US school classification recorded in PERSUADE. It is a proxy
for non-native writing by school-age students, not a measure of every non-native writer.

## Detectors

All run locally with open weights; every detector sees the first 512 tokens of an essay.

| Detector | Type | Model |
|---|---|---|
| Perplexity | zero-shot | GPT-2 |
| Fast-DetectGPT (Bao et al. 2024) | zero-shot | SmolLM2-360M (sampling) + SmolLM2-360M-Instruct (scoring) |
| Binoculars (Hans et al. 2024) | zero-shot | SmolLM2-360M + SmolLM2-360M-Instruct |
| RoBERTa, OpenAI 2019 | supervised | `openai-community/roberta-base-openai-detector` |
| RoBERTa, HC3 | supervised | `Hello-SimpleAI/chatgpt-detector-roberta` |
| RoBERTa, Fakespot | supervised | `fakespot-ai/roberta-base-ai-text-detection-v1` |
| RADAR (Hu et al. 2023) | supervised | `TrustSafeAI/RADAR-Vicuna-7B` |
| TF-IDF + logistic regression | supervised, in-domain | trained here, cross-fitted over prompts |

Binoculars and Fast-DetectGPT are run with much smaller language models than their papers
use (a 4 GB GPU), so their absolute accuracy here understates the published systems.
Commercial detectors are not included.

## Layout

```
src/detaudit/
  special.py       normal and beta distribution functions (continued fractions, no SciPy)
  intervals.py     Clopper-Pearson, Wilson, risk ratios, bootstrap
  roc.py           ROC, AUROC with DeLong's variance, TPR at fixed FPR, partial AUC
  calibration.py   ECE, Brier decomposition, Platt scaling, isotonic regression, prior shift
  fairness.py      Fisher, permutation, Cochran-Mantel-Haenszel, logistic regression, trend test
  conformal.py     conformal p-values, group-wise calibration, PAC thresholds, Benjamini-Hochberg
  detectors.py     the detectors themselves (PyTorch / transformers)
  plots.py         figure style
scripts/
  download_data.py           fetch the public corpora
  build_corpus.py            one tidy table of essays
  score_detectors.py         run every detector (GPU, resumable)
  train_tfidf_detector.py    the in-domain baseline
  run_audit.py               all tables and figures from cached scores
tests/                       one file per module, checked against reference libraries
docs/METHODS.md              the mathematics, with proofs of the conformal results
REPORT.md                    findings
results/                     tables (CSV), figures, and summary.md with every table
data/scores/                 cached detector scores (no essay text)
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[test]"
pytest                                # 121 tests: statistics vs SciPy, scikit-learn, statsmodels; score files

# The audit itself needs only the cached scores in data/scores/:
python scripts/run_audit.py           # rewrites results/tables, results/figures, results/summary.md

# To rebuild the scores from scratch (downloads ~250 MB of data and ~4 GB of models):
pip install -e ".[detectors]"
python scripts/download_data.py
python scripts/build_corpus.py
python scripts/train_tfidf_detector.py
python scripts/score_detectors.py     # resumable; re-run it if the GPU faults
```

## What is not in the repository

- Essay text. `data/corpus_meta.parquet` holds labels and metadata keyed by a hash of
  each essay; the text is rebuilt by the download and build scripts.
- A CI workflow. `pytest` runs locally in a few seconds.
