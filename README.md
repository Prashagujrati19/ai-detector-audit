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
scikit-learn and statsmodels. The derivations are in [docs/METHODS.md](docs/METHODS.md).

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
| Fast-DetectGPT (Bao et al. 2024) | zero-shot | GPT-2, SmolLM2-360M |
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
data/scores/                 cached detector scores (no essay text)
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[test]"
pytest                                # 106 tests against SciPy / scikit-learn / statsmodels

# The audit itself needs only the cached scores in data/scores/:
python scripts/run_audit.py           # writes results/tables, results/figures, results/summary.md

# To rebuild the scores from scratch (downloads ~250 MB of data and ~4 GB of models):
pip install -e ".[detectors]"
python scripts/download_data.py
python scripts/build_corpus.py
python scripts/train_tfidf_detector.py
python scripts/score_detectors.py     # resumable; re-run it if the GPU faults
```

## Status

Detector scoring and the write-up of results are in progress.
