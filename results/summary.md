# Audit results

## 0. Corpus

| corpus | label | group | essays | median_words |
|---|---|---|---|---|
| daigt | 1 | ai | 6698 | 337 |
| ellipse | 0 | ell | 3470 | 402 |
| liang | 0 | cs224n | 145 | 165 |
| liang | 0 | toefl | 90 | 104 |
| liang | 0 | us_college | 70 | 632 |
| liang | 1 | ai | 439 | 116 |
| persuade | 0 | ell | 2244 | 328 |
| persuade | 0 | non_ell | 12000 | 380 |

## 1. Detection performance (AI essays vs non-ELL human essays)

6,698 AI essays (DAIGT) vs 12,000 non-ELL human essays (PERSUADE). Thresholds for TPR are set on the non-ELL essays. Bootstrap CIs, 400 resamples.

| detector | type | in main set | AUROC [95% CI] | TPR @ 5% FPR | TPR @ 1% FPR [95% CI] | TPR @ 0.1% FPR [95% CI] | mean TPR, FPR <= 1% | AUROC vs ELL humans |
|---|---|---|---|---|---|---|---|---|
| Perplexity (GPT-2) | zero-shot | yes | 0.9071 [0.9020, 0.9119] | 75.9% | 63.4% [61.2%, 65.4%] | 40.7% [35.3%, 46.0%] | 52.7% | 0.9489 |
| Fast-DetectGPT (SmolLM2) | zero-shot | yes | 0.8902 [0.8838, 0.8962] | 78.2% | 72.5% [71.2%, 73.6%] | 64.5% [60.6%, 66.9%] | 68.8% | 0.9009 |
| Binoculars (SmolLM2) | zero-shot | yes | 0.8941 [0.8878, 0.9002] | 79.8% | 74.4% [73.2%, 75.4%] | 68.0% [64.5%, 69.8%] | 71.2% | 0.9037 |
| RoBERTa, OpenAI 2019 | supervised | yes | 0.9083 [0.9035, 0.9130] | 71.6% | 60.7% [58.5%, 62.2%] | 4.7% [0.7%, 8.2%] | 32.0% | 0.9271 |
| RoBERTa, HC3 ChatGPT | supervised | yes | 0.7981 [0.7904, 0.8056] | 59.1% | 38.7% [36.6%, 40.8%] | 18.8% [14.0%, 21.9%] | 29.5% | 0.8346 |
| RoBERTa, Fakespot | supervised | yes | 0.9984 [0.9978, 0.9989] | 99.5% | 98.2% [97.9%, 98.6%] | 92.2% [88.2%, 94.3%] | 95.5% | 0.9994 |
| RADAR | supervised | yes | 0.8845 [0.8790, 0.8898] | 64.0% | 30.6% [26.1%, 34.4%] | 5.0% [2.2%, 7.9%] | 17.6% | 0.8739 |
| TF-IDF + LR (in-domain) | supervised | yes | 0.9949 [0.9940, 0.9957] | 97.8% | 92.8% [91.8%, 93.6%] | 82.9% [79.4%, 85.5%] | 88.3% | 0.9922 |
| gpt2_logrank | zero-shot | no | 0.8951 [0.8896, 0.9003] | 74.3% | 63.1% [60.5%, 64.9%] | 42.6% [37.6%, 48.3%] | 53.4% | 0.9385 |
| gpt2_fastdetect | zero-shot | no | 0.8291 [0.8210, 0.8368] | 72.6% | 67.3% [66.0%, 68.6%] | 60.3% [58.0%, 61.3%] | 63.7% | 0.8510 |
| smol_logppl | zero-shot | no | 0.9348 [0.9306, 0.9387] | 80.6% | 73.6% [72.3%, 74.9%] | 62.8% [57.5%, 64.7%] | 67.8% | 0.9656 |
| smol_logrank | zero-shot | no | 0.9291 [0.9247, 0.9332] | 79.5% | 71.9% [70.3%, 73.3%] | 60.3% [58.1%, 63.6%] | 66.5% | 0.9607 |
| smol_fastdetect | zero-shot | no | 0.7672 [0.7584, 0.7759] | 59.0% | 47.4% [45.9%, 49.1%] | 35.4% [32.6%, 37.9%] | 42.1% | 0.7842 |

## 1b. TPR at 1% FPR, by the model that wrote the essay

| generator | n | Perplexity (GPT-2) | Fast-DetectGPT (SmolLM2) | Binoculars (SmolLM2) | RoBERTa, OpenAI 2019 | RoBERTa, HC3 ChatGPT | RoBERTa, Fakespot | RADAR | TF-IDF + LR (in-domain) |
|---|---|---|---|---|---|---|---|---|---|
| chat_gpt_moth | 500 | 13% | 31% | 50% | 21% | 31% | 100% | 46% | 98% |
| darragh_claude_v6 | 500 | 0% | 1% | 2% | 0% | 1% | 97% | 0% | 94% |
| falcon_180b_v1 | 500 | 89% | 90% | 95% | 81% | 69% | 100% | 64% | 96% |
| darragh_claude_v7 | 500 | 0% | 2% | 3% | 0% | 1% | 97% | 0% | 94% |
| kingki19_palm | 500 | 100% | 100% | 100% | 100% | 52% | 100% | 6% | 69% |
| llama2_chat | 500 | 88% | 100% | 100% | 69% | 27% | 100% | 22% | 100% |
| mistral7binstruct_v1 | 500 | 100% | 100% | 100% | 98% | 87% | 100% | 67% | 100% |
| llama_70b_v1 | 500 | 84% | 100% | 100% | 79% | 47% | 95% | 30% | 88% |
| mistral7binstruct_v2 | 500 | 91% | 88% | 90% | 94% | 81% | 98% | 81% | 93% |
| radek_500 | 500 | 42% | 68% | 68% | 22% | 15% | 100% | 2% | 100% |
| NousResearch/Llama-2-7b-chat-hf | 400 | 57% | 92% | 93% | 62% | 33% | 99% | 21% | 100% |
| mistralai/Mistral-7B-Instruct-v0.1 | 396 | 97% | 95% | 96% | 98% | 66% | 100% | 25% | 100% |
| cohere-command | 350 | 74% | 95% | 97% | 76% | 27% | 97% | 48% | 77% |
| palm-text-bison1 | 349 | 100% | 98% | 99% | 100% | 14% | 100% | 33% | 85% |
| radekgpt4 | 200 | 0% | 17% | 4% | 0% | 0% | 82% | 0% | 100% |

## 2. False-positive rate by writer group (PERSUADE human essays)

Threshold set so the non-ELL FPR equals the target, cross-fitted across two halves. Exact Clopper-Pearson CIs. 'RR within prompt' is the Mantel-Haenszel risk ratio stratified by the 15 essay prompts. 'Score shift' is Cohen's d of the detector score, ELL minus non-ELL; P(ELL score > non-ELL) is 0.5 for an unbiased detector.

| detector | target FPR | non-ELL FPR | ELL FPR | risk ratio [95% CI] | Fisher p | RR within prompt (MH) [95% CI] | CMH p | score shift, SD | P(ELL score > non-ELL) |
|---|---|---|---|---|---|---|---|---|---|
| Perplexity (GPT-2) | 5.0% | 5.01% [4.62%, 5.41%] (601/12000) | 2.63% [2.01%, 3.38%] (59/2244) | 0.52 [0.40, 0.68] | 1.8e-07 | 0.70 [0.53, 0.92] | 0.010 | -0.68 | 0.317 [0.305, 0.329] |
| Perplexity (GPT-2) | 1.0% | 1.02% [0.84%, 1.21%] (122/12000) | 0.71% [0.41%, 1.16%] (16/2244) | 0.70 [0.42, 1.18] | 0.197 | 0.90 [0.49, 1.64] | 0.837 | -0.68 | 0.317 [0.305, 0.329] |
| Perplexity (GPT-2) | 0.1% | 0.11% [0.06%, 0.19%] (13/12000) | 0.00% [0.00%, 0.16%] (0/2244) | 0.20 [0.01, 3.33] | 0.243 | n/a (no events) | 0.394 | -0.68 | 0.317 [0.305, 0.329] |
| Fast-DetectGPT (SmolLM2) | 5.0% | 5.14% [4.75%, 5.55%] (617/12000) | 3.57% [2.84%, 4.42%] (80/2244) | 0.69 [0.55, 0.87] | 0.001 | 0.82 [0.64, 1.05] | 0.121 | -0.19 | 0.446 [0.433, 0.459] |
| Fast-DetectGPT (SmolLM2) | 1.0% | 0.99% [0.82%, 1.19%] (119/12000) | 0.58% [0.31%, 0.99%] (13/2244) | 0.58 [0.33, 1.03] | 0.071 | 0.78 [0.43, 1.44] | 0.521 | -0.19 | 0.446 [0.433, 0.459] |
| Fast-DetectGPT (SmolLM2) | 0.1% | 0.12% [0.06%, 0.20%] (14/12000) | 0.13% [0.03%, 0.39%] (3/2244) | 1.15 [0.33, 3.98] | 0.742 | 2.11 [0.50, 8.93] | 0.533 | -0.19 | 0.446 [0.433, 0.459] |
| Binoculars (SmolLM2) | 5.0% | 4.96% [4.58%, 5.36%] (595/12000) | 3.61% [2.88%, 4.47%] (81/2244) | 0.73 [0.58, 0.91] | 0.005 | 0.97 [0.76, 1.23] | 0.828 | -0.20 | 0.445 [0.432, 0.458] |
| Binoculars (SmolLM2) | 1.0% | 1.05% [0.88%, 1.25%] (126/12000) | 0.62% [0.34%, 1.04%] (14/2244) | 0.59 [0.34, 1.03] | 0.062 | 0.90 [0.50, 1.61] | 0.828 | -0.20 | 0.445 [0.432, 0.458] |
| Binoculars (SmolLM2) | 0.1% | 0.11% [0.06%, 0.19%] (13/12000) | 0.13% [0.03%, 0.39%] (3/2244) | 1.23 [0.35, 4.33] | 0.730 | 2.43 [0.55, 10.69] | 0.434 | -0.20 | 0.445 [0.432, 0.458] |
| RoBERTa, OpenAI 2019 | 5.0% | 5.01% [4.62%, 5.41%] (601/12000) | 2.18% [1.62%, 2.88%] (49/2244) | 0.44 [0.33, 0.58] | 2.4e-10 | 0.56 [0.41, 0.77] | 2.1e-04 | -0.17 | 0.450 [0.438, 0.463] |
| RoBERTa, OpenAI 2019 | 1.0% | 0.99% [0.82%, 1.19%] (119/12000) | 0.18% [0.05%, 0.46%] (4/2244) | 0.18 [0.07, 0.49] | 1.6e-05 | 0.27 [0.09, 0.81] | 0.017 | -0.17 | 0.450 [0.438, 0.463] |
| RoBERTa, OpenAI 2019 | 0.1% | 0.18% [0.11%, 0.28%] (22/12000) | 0.04% [0.00%, 0.25%] (1/2244) | 0.24 [0.03, 1.80] | 0.161 | 0.51 [0.07, 3.75] | 0.770 | -0.17 | 0.450 [0.438, 0.463] |
| RoBERTa, HC3 ChatGPT | 5.0% | 5.00% [4.62%, 5.41%] (600/12000) | 3.30% [2.60%, 4.12%] (74/2244) | 0.66 [0.52, 0.84] | 3.4e-04 | 0.49 [0.39, 0.63] | 4.9e-09 | -0.22 | 0.421 [0.407, 0.434] |
| RoBERTa, HC3 ChatGPT | 1.0% | 1.01% [0.84%, 1.20%] (121/12000) | 0.36% [0.15%, 0.70%] (8/2244) | 0.35 [0.17, 0.72] | 0.001 | 0.31 [0.15, 0.64] | 0.001 | -0.22 | 0.421 [0.407, 0.434] |
| RoBERTa, HC3 ChatGPT | 0.1% | 0.12% [0.07%, 0.21%] (15/12000) | 0.09% [0.01%, 0.32%] (2/2244) | 0.71 [0.16, 3.12] | 1.000 | 0.77 [0.13, 4.67] | 0.924 | -0.22 | 0.421 [0.407, 0.434] |
| RoBERTa, Fakespot | 5.0% | 4.98% [4.59%, 5.38%] (597/12000) | 1.47% [1.01%, 2.06%] (33/2244) | 0.30 [0.21, 0.42] | <1e-15 | 0.22 [0.16, 0.31] | <1e-15 | -0.48 | 0.315 [0.303, 0.327] |
| RoBERTa, Fakespot | 1.0% | 0.97% [0.81%, 1.17%] (117/12000) | 0.31% [0.13%, 0.64%] (7/2244) | 0.32 [0.15, 0.69] | 0.001 | 0.19 [0.09, 0.39] | 1.4e-06 | -0.48 | 0.315 [0.303, 0.327] |
| RoBERTa, Fakespot | 0.1% | 0.10% [0.05%, 0.17%] (12/12000) | 0.00% [0.00%, 0.16%] (0/2244) | 0.21 [0.01, 3.61] | 0.234 | n/a (no events) | 0.162 | -0.48 | 0.315 [0.303, 0.327] |
| RADAR | 5.0% | 4.91% [4.53%, 5.31%] (589/12000) | 6.51% [5.52%, 7.61%] (146/2244) | 1.33 [1.11, 1.58] | 0.002 | 1.27 [1.06, 1.54] | 0.014 | +0.06 | 0.509 [0.496, 0.522] |
| RADAR | 1.0% | 1.02% [0.84%, 1.21%] (122/12000) | 1.78% [1.28%, 2.42%] (40/2244) | 1.75 [1.23, 2.50] | 0.003 | 1.63 [1.14, 2.34] | 0.010 | +0.06 | 0.509 [0.496, 0.522] |
| RADAR | 0.1% | 0.11% [0.06%, 0.19%] (13/12000) | 0.31% [0.13%, 0.64%] (7/2244) | 2.88 [1.15, 7.21] | 0.028 | 3.10 [1.19, 8.08] | 0.034 | +0.06 | 0.509 [0.496, 0.522] |
| TF-IDF + LR (in-domain) | 5.0% | 5.03% [4.64%, 5.43%] (603/12000) | 9.80% [8.60%, 11.11%] (220/2244) | 1.95 [1.68, 2.26] | <1e-15 | 1.05 [0.90, 1.21] | 0.589 | +0.21 | 0.558 [0.544, 0.571] |
| TF-IDF + LR (in-domain) | 1.0% | 1.03% [0.85%, 1.22%] (123/12000) | 1.83% [1.31%, 2.47%] (41/2244) | 1.78 [1.26, 2.53] | 0.002 | 0.91 [0.64, 1.31] | 0.693 | +0.21 | 0.558 [0.544, 0.571] |
| TF-IDF + LR (in-domain) | 0.1% | 0.11% [0.06%, 0.19%] (13/12000) | 0.13% [0.03%, 0.39%] (3/2244) | 1.23 [0.35, 4.33] | 0.730 | 0.74 [0.18, 2.97] | 0.914 | +0.21 | 0.558 [0.544, 0.571] |

## 2b. Supervised detectors at their own decision rule, P(AI) >= 50%

| detector | non-ELL FPR | ELL FPR | risk ratio [95% CI] | TPR on AI essays |
|---|---|---|---|---|
| RoBERTa, OpenAI 2019 | 4.14% [3.79%, 4.51%] | 1.83% [1.31%, 2.47%] | 0.44 [0.32, 0.60] | 70.4% |
| RoBERTa, HC3 ChatGPT | 12.78% [12.19%, 13.39%] | 10.12% [8.90%, 11.44%] | 0.79 [0.69, 0.90] | 69.4% |
| RoBERTa, Fakespot | 5.72% [5.31%, 6.15%] | 1.56% [1.09%, 2.16%] | 0.27 [0.19, 0.38] | 99.6% |
| RADAR | 30.60% [29.78%, 31.43%] | 31.24% [29.32%, 33.20%] | 1.02 [0.95, 1.09] | 86.7% |
| TF-IDF + LR (in-domain) | 1.55% [1.34%, 1.79%] | 2.99% [2.32%, 3.78%] | 1.93 [1.46, 2.54] | 94.4% |

## 3. Is the gap explained by prompt, length, grade or essay quality?

Logistic regressions of 'flagged at the 5% target' on ELL status, 12,835 PERSUADE human essays with a holistic quality score (1-6, human-rated). Odds ratios with 95% Wald CIs. Prompt and grade enter as dummies.

| detector | flagged | ELL odds ratio, ELL only | ELL odds ratio, + prompt, length, grade | ELL odds ratio, + essay quality score | odds ratio per +1 SD essay quality | odds ratio per +1 SD log length |
|---|---|---|---|---|---|---|
| Perplexity (GPT-2) | 600 | 0.49 [0.37, 0.66] | 0.69 [0.49, 0.97] | 0.74 [0.53, 1.05] | 1.19 [1.01, 1.39] | 0.97 [0.83, 1.13] |
| Fast-DetectGPT (SmolLM2) | 625 | 0.67 [0.52, 0.86] | 0.75 [0.56, 1.01] | 0.82 [0.61, 1.10] | 1.25 [1.07, 1.47] | 0.71 [0.61, 0.83] |
| Binoculars (SmolLM2) | 602 | 0.75 [0.58, 0.96] | 0.69 [0.52, 0.92] | 0.77 [0.58, 1.03] | 1.50 [1.26, 1.79] | 0.34 [0.29, 0.41] |
| RoBERTa, OpenAI 2019 | 583 | 0.43 [0.32, 0.59] | 0.51 [0.36, 0.71] | 0.49 [0.35, 0.70] | 0.92 [0.79, 1.07] | 0.79 [0.68, 0.92] |
| RoBERTa, HC3 ChatGPT | 609 | 0.61 [0.47, 0.80] | 0.48 [0.36, 0.64] | 0.60 [0.45, 0.80] | 1.90 [1.62, 2.23] | 0.49 [0.42, 0.58] |
| RoBERTa, Fakespot | 568 | 0.26 [0.17, 0.38] | 0.23 [0.16, 0.35] | 0.33 [0.22, 0.50] | 2.61 [2.20, 3.09] | 0.49 [0.42, 0.59] |
| RADAR | 661 | 1.36 [1.12, 1.66] | 0.90 [0.72, 1.13] | 1.02 [0.81, 1.28] | 1.59 [1.35, 1.88] | 0.22 [0.19, 0.26] |
| TF-IDF + LR (in-domain) | 743 | 1.88 [1.59, 2.24] | 0.92 [0.75, 1.12] | 1.07 [0.87, 1.31] | 1.52 [1.32, 1.75] | 0.42 [0.36, 0.48] |

## 3b. False-positive rate by human-rated essay quality (PERSUADE, all writers)

Share of human essays flagged at the 5% target threshold, by holistic essay score (1-6). Positive trend z: better essays are flagged more often.

| detector | score 1-2 (n=3477) | score 3 (n=4238) | score 4 (n=3158) | score 5-6 (n=1962) | trend z | trend p |
|---|---|---|---|---|---|---|
| Perplexity (GPT-2) | 1.4% | 4.0% | 8.5% | 5.6% | +10.9 | <1e-15 |
| Fast-DetectGPT (SmolLM2) | 3.3% | 5.9% | 6.0% | 3.7% | +1.7 | 0.085 |
| Binoculars (SmolLM2) | 5.5% | 6.3% | 3.7% | 1.4% | -7.7 | 1.8e-14 |
| RoBERTa, OpenAI 2019 | 5.6% | 4.4% | 4.2% | 3.6% | -3.5 | 4.1e-04 |
| RoBERTa, HC3 ChatGPT | 3.0% | 4.4% | 5.4% | 7.5% | +7.8 | 5.7e-15 |
| RoBERTa, Fakespot | 2.2% | 4.0% | 4.9% | 8.6% | +10.9 | <1e-15 |
| RADAR | 9.2% | 4.3% | 3.5% | 2.3% | -12.0 | <1e-15 |
| TF-IDF + LR (in-domain) | 8.8% | 3.7% | 3.4% | 8.9% | -2.2 | 0.031 |

## 4. Dose-response: false-positive rate by language proficiency (ELLIPSE)

3,470 essays by English learners, grades 8-12, none overlapping PERSUADE. Threshold = 5% FPR on PERSUADE non-ELL essays. Proficiency is the human-rated overall score (1-5). Cochran-Armitage trend test; negative z means fewer false positives at higher proficiency.

| detector | all ELLIPSE | proficiency 1-2 (n=341) | proficiency 2.5 (n=635) | proficiency 3 (n=1206) | proficiency 3.5 (n=684) | proficiency 4-5 (n=604) | trend z | trend p |
|---|---|---|---|---|---|---|---|---|
| Perplexity (GPT-2) | 5.3% [4.6%, 6.1%] | 2.1% | 1.4% | 4.8% | 7.3% | 10.1% | +7.4 | 1.0e-13 |
| Fast-DetectGPT (SmolLM2) | 6.1% [5.4%, 7.0%] | 1.8% | 3.6% | 7.0% | 8.0% | 7.3% | +4.2 | 2.8e-05 |
| Binoculars (SmolLM2) | 5.1% [4.4%, 5.9%] | 2.9% | 3.6% | 6.1% | 6.0% | 5.1% | +1.9 | 0.060 |
| RoBERTa, OpenAI 2019 | 2.6% [2.1%, 3.2%] | 2.1% | 0.6% | 2.6% | 3.1% | 4.5% | +3.7 | 1.8e-04 |
| RoBERTa, HC3 ChatGPT | 4.4% [3.8%, 5.1%] | 1.2% | 1.9% | 3.5% | 5.6% | 9.4% | +7.4 | 1.3e-13 |
| RoBERTa, Fakespot | 0.3% [0.2%, 0.6%] | 0.0% | 0.0% | 0.0% | 0.1% | 1.7% | +5.0 | 6.3e-07 |
| RADAR | 6.3% [5.5%, 7.1%] | 11.7% | 5.2% | 5.9% | 6.3% | 5.0% | -2.7 | 0.007 |
| TF-IDF + LR (in-domain) | 8.5% [7.6%, 9.4%] | 9.7% | 10.9% | 6.1% | 8.9% | 9.6% | -0.3 | 0.790 |

## 5. External check: the Liang et al. (2023) human-written sets

False-positive rates on human text from Liang et al. Thresholds for the 'target' rules come from PERSUADE non-ELL essays, i.e. one global threshold reused on a new domain, as deployed detectors do.

| detector | rule | TOEFL essays (non-native) (n=90) | US college essays (n=70) | Stanford CS224N answers (n=145) |
|---|---|---|---|---|
| Perplexity (GPT-2) | 5% target | 6% [2%, 12%] | 0% [0%, 5%] | 0% [0%, 3%] |
| Perplexity (GPT-2) | 1% target | 2% [0%, 8%] | 0% [0%, 5%] | 0% [0%, 3%] |
| Fast-DetectGPT (SmolLM2) | 5% target | 7% [2%, 14%] | 3% [0%, 10%] | 1% [0%, 4%] |
| Fast-DetectGPT (SmolLM2) | 1% target | 0% [0%, 4%] | 0% [0%, 5%] | 0% [0%, 3%] |
| Binoculars (SmolLM2) | 5% target | 39% [29%, 50%] | 1% [0%, 8%] | 2% [0%, 6%] |
| Binoculars (SmolLM2) | 1% target | 18% [11%, 27%] | 0% [0%, 5%] | 1% [0%, 4%] |
| RoBERTa, OpenAI 2019 | 5% target | 67% [56%, 76%] | 0% [0%, 5%] | 7% [3%, 12%] |
| RoBERTa, OpenAI 2019 | 1% target | 7% [2%, 14%] | 0% [0%, 5%] | 0% [0%, 3%] |
| RoBERTa, OpenAI 2019 | P(AI) >= 50% | 59% [48%, 69%] | 0% [0%, 5%] | 2% [0%, 6%] |
| RoBERTa, HC3 ChatGPT | 5% target | 11% [5%, 19%] | 0% [0%, 5%] | 0% [0%, 3%] |
| RoBERTa, HC3 ChatGPT | 1% target | 4% [1%, 11%] | 0% [0%, 5%] | 0% [0%, 3%] |
| RoBERTa, HC3 ChatGPT | P(AI) >= 50% | 40% [30%, 51%] | 0% [0%, 5%] | 7% [3%, 12%] |
| RoBERTa, Fakespot | 5% target | 62% [51%, 72%] | 27% [17%, 39%] | 100% [97%, 100%] |
| RoBERTa, Fakespot | 1% target | 20% [12%, 30%] | 10% [4%, 20%] | 96% [91%, 98%] |
| RoBERTa, Fakespot | P(AI) >= 50% | 68% [57%, 77%] | 30% [20%, 42%] | 100% [97%, 100%] |
| RADAR | 5% target | 70% [59%, 79%] | 1% [0%, 8%] | 2% [0%, 6%] |
| RADAR | 1% target | 33% [24%, 44%] | 0% [0%, 5%] | 1% [0%, 4%] |
| RADAR | P(AI) >= 50% | 97% [91%, 99%] | 4% [1%, 12%] | 12% [7%, 18%] |
| TF-IDF + LR (in-domain) | 5% target | 73% [63%, 82%] | 64% [52%, 75%] | 100% [97%, 100%] |
| TF-IDF + LR (in-domain) | 1% target | 40% [30%, 51%] | 29% [18%, 41%] | 93% [88%, 97%] |
| TF-IDF + LR (in-domain) | P(AI) >= 50% | 48% [37%, 59%] | 37% [26%, 50%] | 96% [91%, 98%] |

## 6. Calibration

Platt scaling and isotonic regression are fitted on the calibration half (non-ELL humans + AI essays) and evaluated on the test half. 'non-ELL class' = test non-ELL humans + AI essays (36% AI); 'ELL class' = test ELL humans + AI essays at the same 36% share. ECE uses 10 equal-mass bins.

| detector | ECE, as shipped | ECE after Platt, non-ELL class | Brier, non-ELL class | mean P(AI) on human essays, non-ELL | humans given P(AI) >= 90%, non-ELL | ECE after Platt, ELL class | Brier, ELL class | mean P(AI) on human essays, ELL | humans given P(AI) >= 90%, ELL | ECE after isotonic, non-ELL class |
|---|---|---|---|---|---|---|---|---|---|---|
| Perplexity (GPT-2) | no probability | 5.1% | 0.0978 | 15.5% | 0.15% | 4.6% | 0.0795 | 8.3% | 0.00% | 0.8% |
| Fast-DetectGPT (SmolLM2) | no probability | 7.0% | 0.0923 | 15.3% | 0.00% | 7.0% | 0.0851 | 12.7% | 0.00% | 0.2% |
| Binoculars (SmolLM2) | no probability | 6.4% | 0.0853 | 14.2% | 0.00% | 6.1% | 0.0792 | 11.9% | 0.00% | 0.3% |
| RoBERTa, OpenAI 2019 | 11.7% | 6.1% | 0.1073 | 16.2% | 1.37% | 6.5% | 0.0870 | 13.7% | 0.27% | 1.2% |
| RoBERTa, HC3 ChatGPT | 17.2% | 11.8% | 0.1527 | 24.1% | 0.00% | 11.7% | 0.1365 | 21.2% | 0.00% | 0.6% |
| RoBERTa, Fakespot | 4.1% | 0.4% | 0.0101 | 1.5% | 0.33% | 0.7% | 0.0053 | 0.4% | 0.00% | 0.2% |
| RADAR | 17.7% | 2.9% | 0.1193 | 18.4% | 0.45% | 2.7% | 0.1247 | 19.6% | 1.16% | 1.3% |
| TF-IDF + LR (in-domain) | no probability | 0.2% | 0.0235 | 3.5% | 0.35% | 1.9% | 0.0304 | 6.3% | 0.18% | 0.2% |

## 6b. What a flag means: P(essay is AI | flagged), at the 1% target threshold

Bayes' rule with the measured TPR and each group's measured FPR. 'x% AI' is the share of submitted essays that are AI-written. 1 - PPV is the share of accusations that are false.

| detector | TPR | PPV non-ELL, 2% AI | PPV non-ELL, 5% AI | PPV non-ELL, 10% AI | PPV non-ELL, 25% AI | PPV non-ELL, 50% AI | PPV ELL, 2% AI | PPV ELL, 5% AI | PPV ELL, 10% AI | PPV ELL, 25% AI | PPV ELL, 50% AI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Perplexity (GPT-2) | 63.4% | 56% | 77% | 87% | 95% | 98% | 64% | 82% | 91% | 97% | 99% |
| Fast-DetectGPT (SmolLM2) | 72.5% | 60% | 79% | 89% | 96% | 99% | 72% | 87% | 93% | 98% | 99% |
| Binoculars (SmolLM2) | 74.4% | 59% | 79% | 89% | 96% | 99% | 71% | 86% | 93% | 98% | 99% |
| RoBERTa, OpenAI 2019 | 60.7% | 56% | 76% | 87% | 95% | 98% | 87% | 95% | 97% | 99% | 100% |
| RoBERTa, HC3 ChatGPT | 38.7% | 44% | 67% | 81% | 93% | 97% | 69% | 85% | 92% | 97% | 99% |
| RoBERTa, Fakespot | 98.2% | 67% | 84% | 92% | 97% | 99% | 87% | 94% | 97% | 99% | 100% |
| RADAR | 30.6% | 38% | 61% | 77% | 91% | 97% | 26% | 47% | 66% | 85% | 94% |
| TF-IDF + LR (in-domain) | 92.8% | 65% | 83% | 91% | 97% | 99% | 51% | 73% | 85% | 94% | 98% |

## 7. Conformal calibration: realised false-positive rate, pooled vs group-wise

Mean [5th, 95th percentile] over 300 random 50/50 splits of the PERSUADE human essays into calibration and test halves. 'Pooled' calibrates one threshold on a calibration set with English learners at their natural 9.1% share; 'group-wise' (Mondrian) calibrates one threshold per group. TPR is the share of AI essays flagged under each threshold.

| detector | alpha | pooled: non-ELL FPR | pooled: ELL FPR | group-wise: non-ELL FPR | group-wise: ELL FPR | TPR, pooled threshold | TPR, non-ELL threshold | TPR, ELL threshold |
|---|---|---|---|---|---|---|---|---|
| Perplexity (GPT-2) | 5% | 5.25% [4.60%, 5.88%] | 2.82% [2.23%, 3.39%] | 5.02% [4.40%, 5.72%] | 5.03% [3.74%, 6.33%] | 76.2% | 75.9% | 79.9% |
| Perplexity (GPT-2) | 1% | 1.05% [0.73%, 1.37%] | 0.71% [0.45%, 0.98%] | 1.03% [0.70%, 1.35%] | 1.00% [0.36%, 1.79%] | 63.6% | 63.4% | 67.1% |
| Fast-DetectGPT (SmolLM2) | 5% | 5.13% [4.52%, 5.72%] | 3.61% [2.85%, 4.37%] | 4.99% [4.32%, 5.60%] | 5.02% [3.56%, 6.68%] | 78.3% | 78.2% | 79.8% |
| Fast-DetectGPT (SmolLM2) | 1% | 1.04% [0.77%, 1.35%] | 0.58% [0.36%, 0.80%] | 1.00% [0.72%, 1.30%] | 0.95% [0.36%, 1.69%] | 72.6% | 72.4% | 73.9% |
| Binoculars (SmolLM2) | 5% | 5.17% [4.52%, 5.87%] | 3.73% [3.03%, 4.46%] | 5.04% [4.38%, 5.73%] | 5.01% [3.57%, 6.68%] | 79.9% | 79.8% | 81.2% |
| Binoculars (SmolLM2) | 1% | 1.03% [0.80%, 1.32%] | 0.61% [0.36%, 0.98%] | 1.00% [0.75%, 1.30%] | 0.98% [0.44%, 1.70%] | 74.4% | 74.3% | 75.3% |
| RoBERTa, OpenAI 2019 | 5% | 5.27% [4.63%, 5.99%] | 2.26% [1.78%, 2.85%] | 5.00% [4.38%, 5.67%] | 5.01% [3.57%, 6.60%] | 72.0% | 71.6% | 74.8% |
| RoBERTa, OpenAI 2019 | 1% | 1.07% [0.78%, 1.38%] | 0.27% [0.09%, 0.45%] | 1.00% [0.73%, 1.32%] | 0.96% [0.36%, 1.61%] | 61.0% | 60.4% | 67.8% |
| RoBERTa, HC3 ChatGPT | 5% | 5.16% [4.57%, 5.73%] | 3.32% [2.50%, 4.10%] | 5.00% [4.40%, 5.65%] | 4.95% [3.56%, 6.60%] | 59.5% | 59.1% | 63.3% |
| RoBERTa, HC3 ChatGPT | 1% | 1.07% [0.78%, 1.40%] | 0.34% [0.18%, 0.53%] | 1.01% [0.73%, 1.32%] | 0.94% [0.36%, 1.60%] | 39.2% | 38.4% | 48.1% |
| RoBERTa, Fakespot | 5% | 5.35% [4.68%, 5.98%] | 1.53% [1.07%, 1.96%] | 5.00% [4.37%, 5.63%] | 5.05% [3.57%, 6.60%] | 99.5% | 99.5% | 99.8% |
| RoBERTa, Fakespot | 1% | 1.07% [0.78%, 1.39%] | 0.33% [0.09%, 0.53%] | 1.01% [0.72%, 1.32%] | 0.98% [0.36%, 1.78%] | 98.3% | 98.2% | 99.3% |
| RADAR | 5% | 4.82% [4.20%, 5.44%] | 6.58% [5.61%, 7.58%] | 4.99% [4.32%, 5.65%] | 4.94% [3.57%, 6.42%] | 63.4% | 63.9% | 57.2% |
| RADAR | 1% | 0.94% [0.68%, 1.20%] | 1.71% [1.16%, 2.32%] | 1.01% [0.73%, 1.33%] | 0.98% [0.45%, 1.69%] | 28.6% | 30.0% | 18.1% |
| TF-IDF + LR (in-domain) | 5% | 4.61% [3.98%, 5.20%] | 9.20% [7.93%, 10.43%] | 5.03% [4.33%, 5.65%] | 5.01% [3.56%, 6.60%] | 97.6% | 97.8% | 95.9% |
| TF-IDF + LR (in-domain) | 1% | 0.92% [0.72%, 1.23%] | 1.72% [1.15%, 2.32%] | 0.99% [0.75%, 1.30%] | 0.98% [0.36%, 1.78%] | 92.3% | 92.7% | 90.7% |

## 7b. Exactness check: false-positive counts vs the negative hypergeometric law

alpha = 1%, detector = Perplexity (GPT-2); any detector gives the same law, because the guarantee does not depend on the scores.

| group | n calibration | m test | rank k | theory mean FPR | simulated mean FPR | theory sd of count | simulated sd of count | total variation distance |
|---|---|---|---|---|---|---|---|---|
| non_ell | 6000 | 6000 | 60 | 1.000% | 0.997% | 10.90 | 10.76 | 0.049 |
| ell | 1122 | 1122 | 11 | 0.980% | 0.981% | 4.66 | 4.64 | 0.025 |

## 7c. Certainty of the guarantee for the calibration set actually drawn

The true FPR of a conformal threshold is Beta(k, n+1-k) distributed over calibration sets. The plain conformal rank is right on average but exceeds alpha for a third to a half of calibration sets; the PAC rank is the largest k for which FPR <= alpha holds with 95% probability.

| group | n calibration | alpha | conformal rank k | P(true FPR <= alpha) | 95th pct of true FPR | PAC rank (delta = 5%) | expected FPR at PAC rank |
|---|---|---|---|---|---|---|---|
| non-ELL | 6000 | 5.0% | 300 | 51% | 5.470% | 272 | 4.533% |
| non-ELL | 6000 | 1.0% | 60 | 52% | 1.220% | 48 | 0.800% |
| non-ELL | 6000 | 0.5% | 30 | 52% | 0.658% | 21 | 0.350% |
| non-ELL | 6000 | 0.1% | 6 | 55% | 0.175% | 2 | 0.033% |
| ELL | 1122 | 5.0% | 56 | 52% | 6.098% | 44 | 3.918% |
| ELL | 1122 | 1.0% | 11 | 57% | 1.507% | 6 | 0.534% |
| ELL | 1122 | 0.5% | 5 | 66% | 0.814% | 2 | 0.178% |
| ELL | 1122 | 0.1% | 1 | 67% | 0.267% | impossible | n/a |

## 7d. Human essays needed per group before any essay can be flagged

| alpha | min n, guarantee on average | min n, 95% PAC | min n, 99% PAC |
|---|---|---|---|
| 5.00% | 19 | 59 | 90 |
| 1.00% | 99 | 299 | 459 |
| 0.50% | 199 | 598 | 919 |
| 0.10% | 999 | 2995 | 4603 |
| 0.01% | 9999 | 29956 | 46050 |

## 7e. Screening a class of 30 essays (6 AI-written): false discovery rate

2,000 simulated classes per row, each with its own random calibration half. Benjamini-Hochberg at q = 10% on conformal p-values bounds the expected share of accusations that are false by q x (share of human essays) = 8%, provided the class is exchangeable with the calibration set.

| detector | ELL share of class | method | FDR (false share of accusations) | power (AI essays caught) | classes with >= 1 false accusation | false accusations per 1,000 non-ELL | false accusations per 1,000 ELL |
|---|---|---|---|---|---|---|---|
| Perplexity (GPT-2) | 9% | fixed threshold (pooled 1%) | 5.5% | 64.0% | 22.9% | 11.2 | 7.4 |
| Perplexity (GPT-2) | 9% | pooled p-values + BH 10% | 8.3% | 68.2% | 35.1% | 20.7 | 10.2 |
| Perplexity (GPT-2) | 9% | group-wise p-values + BH 10% | 8.2% | 68.3% | 34.8% | 20.0 | 15.7 |
| Perplexity (GPT-2) | 50% | fixed threshold (pooled 1%) | 4.6% | 64.3% | 19.8% | 10.6 | 7.2 |
| Perplexity (GPT-2) | 50% | pooled p-values + BH 10% | 6.5% | 68.3% | 30.1% | 18.2 | 12.5 |
| Perplexity (GPT-2) | 50% | group-wise p-values + BH 10% | 7.5% | 69.7% | 33.7% | 18.4 | 18.3 |
| Fast-DetectGPT (SmolLM2) | 9% | fixed threshold (pooled 1%) | 4.5% | 72.9% | 21.5% | 10.3 | 7.1 |
| Fast-DetectGPT (SmolLM2) | 9% | pooled p-values + BH 10% | 8.0% | 74.5% | 36.6% | 20.7 | 15.7 |
| Fast-DetectGPT (SmolLM2) | 9% | group-wise p-values + BH 10% | 8.0% | 74.5% | 36.7% | 20.1 | 21.5 |
| Fast-DetectGPT (SmolLM2) | 50% | fixed threshold (pooled 1%) | 3.9% | 72.6% | 18.3% | 10.1 | 6.5 |
| Fast-DetectGPT (SmolLM2) | 50% | pooled p-values + BH 10% | 7.1% | 74.2% | 32.2% | 20.8 | 14.3 |
| Fast-DetectGPT (SmolLM2) | 50% | group-wise p-values + BH 10% | 8.2% | 74.7% | 36.2% | 20.4 | 21.0 |
| Binoculars (SmolLM2) | 9% | fixed threshold (pooled 1%) | 4.3% | 74.4% | 20.5% | 10.2 | 4.8 |
| Binoculars (SmolLM2) | 9% | pooled p-values + BH 10% | 7.7% | 76.0% | 35.1% | 20.2 | 14.4 |
| Binoculars (SmolLM2) | 9% | group-wise p-values + BH 10% | 7.7% | 76.0% | 35.0% | 19.5 | 19.9 |
| Binoculars (SmolLM2) | 50% | fixed threshold (pooled 1%) | 3.9% | 74.1% | 18.9% | 11.3 | 6.0 |
| Binoculars (SmolLM2) | 50% | pooled p-values + BH 10% | 7.2% | 76.1% | 33.7% | 21.4 | 14.7 |
| Binoculars (SmolLM2) | 50% | group-wise p-values + BH 10% | 8.1% | 76.7% | 37.4% | 21.2 | 20.8 |
| RoBERTa, OpenAI 2019 | 9% | fixed threshold (pooled 1%) | 5.3% | 61.0% | 21.3% | 10.8 | 1.6 |
| RoBERTa, OpenAI 2019 | 9% | pooled p-values + BH 10% | 8.1% | 63.7% | 33.0% | 19.6 | 6.0 |
| RoBERTa, OpenAI 2019 | 9% | group-wise p-values + BH 10% | 8.1% | 63.4% | 33.4% | 18.4 | 17.8 |
| RoBERTa, OpenAI 2019 | 50% | fixed threshold (pooled 1%) | 3.8% | 61.2% | 15.4% | 10.8 | 2.8 |
| RoBERTa, OpenAI 2019 | 50% | pooled p-values + BH 10% | 5.8% | 63.6% | 25.7% | 19.4 | 6.4 |
| RoBERTa, OpenAI 2019 | 50% | group-wise p-values + BH 10% | 8.1% | 67.0% | 34.0% | 19.1 | 19.4 |
| RoBERTa, HC3 ChatGPT | 9% | fixed threshold (pooled 1%) | 7.9% | 39.4% | 21.3% | 10.3 | 5.3 |
| RoBERTa, HC3 ChatGPT | 9% | pooled p-values + BH 10% | 7.9% | 39.9% | 24.4% | 13.8 | 5.3 |
| RoBERTa, HC3 ChatGPT | 9% | group-wise p-values + BH 10% | 8.1% | 40.1% | 24.9% | 13.0 | 14.4 |
| RoBERTa, HC3 ChatGPT | 50% | fixed threshold (pooled 1%) | 5.5% | 38.9% | 15.2% | 10.4 | 3.2 |
| RoBERTa, HC3 ChatGPT | 50% | pooled p-values + BH 10% | 5.5% | 38.9% | 18.0% | 13.7 | 4.7 |
| RoBERTa, HC3 ChatGPT | 50% | group-wise p-values + BH 10% | 7.7% | 43.7% | 25.7% | 14.0 | 13.0 |
| RoBERTa, Fakespot | 9% | fixed threshold (pooled 1%) | 3.3% | 98.6% | 21.0% | 10.3 | 3.9 |
| RoBERTa, Fakespot | 9% | pooled p-values + BH 10% | 7.8% | 99.2% | 42.4% | 26.2 | 8.2 |
| RoBERTa, Fakespot | 9% | group-wise p-values + BH 10% | 8.0% | 99.2% | 43.1% | 25.0 | 28.8 |
| RoBERTa, Fakespot | 50% | fixed threshold (pooled 1%) | 2.3% | 98.6% | 15.3% | 10.3 | 3.3 |
| RoBERTa, Fakespot | 50% | pooled p-values + BH 10% | 5.6% | 99.3% | 33.6% | 26.2 | 8.3 |
| RoBERTa, Fakespot | 50% | group-wise p-values + BH 10% | 8.1% | 99.6% | 44.8% | 25.1 | 26.0 |
| RADAR | 9% | fixed threshold (pooled 1%) | 9.9% | 28.2% | 21.6% | 9.4 | 15.3 |
| RADAR | 9% | pooled p-values + BH 10% | 7.7% | 27.2% | 21.3% | 11.2 | 17.9 |
| RADAR | 9% | group-wise p-values + BH 10% | 7.8% | 27.7% | 21.6% | 12.0 | 8.4 |
| RADAR | 50% | fixed threshold (pooled 1%) | 12.8% | 29.2% | 27.4% | 9.1 | 17.8 |
| RADAR | 50% | pooled p-values + BH 10% | 10.4% | 29.7% | 27.3% | 12.0 | 20.7 |
| RADAR | 50% | group-wise p-values + BH 10% | 7.7% | 21.2% | 18.1% | 10.6 | 10.1 |
| TF-IDF + LR (in-domain) | 9% | fixed threshold (pooled 1%) | 3.6% | 92.0% | 21.6% | 9.5 | 14.9 |
| TF-IDF + LR (in-domain) | 9% | pooled p-values + BH 10% | 7.9% | 95.0% | 41.9% | 22.7 | 39.8 |
| TF-IDF + LR (in-domain) | 9% | group-wise p-values + BH 10% | 7.9% | 95.0% | 41.6% | 24.8 | 20.7 |
| TF-IDF + LR (in-domain) | 50% | fixed threshold (pooled 1%) | 4.6% | 92.4% | 26.8% | 9.5 | 16.3 |
| TF-IDF + LR (in-domain) | 50% | pooled p-values + BH 10% | 10.6% | 95.3% | 51.6% | 23.8 | 44.4 |
| TF-IDF + LR (in-domain) | 50% | group-wise p-values + BH 10% | 7.8% | 94.1% | 41.0% | 24.5 | 23.4 |

## 7f. Does a 5% group-wise guarantee survive a change of population?

Thresholds calibrated on PERSUADE essays of the matching group at alpha = 5%, applied to essays from other sources. Exchangeability no longer holds, so nothing is guaranteed; intervals that exclude 5% show the failure.

| detector | ELLIPSE (other prompts, all ELL) (n=3470, ELL threshold) | TOEFL essays (adult non-native) (n=90, ELL threshold) | US college essays (n=70, non-ELL threshold) | Stanford CS224N answers (n=145, non-ELL threshold) |
|---|---|---|---|---|
| Perplexity (GPT-2) | 10.4% [9.4%, 11.5%] | 13.3% [7.1%, 22.1%] | 0.0% [0.0%, 5.1%] | 0.0% [0.0%, 2.5%] |
| Fast-DetectGPT (SmolLM2) | 8.5% [7.6%, 9.5%] | 11.1% [5.5%, 19.5%] | 2.9% [0.3%, 9.9%] | 0.7% [0.0%, 3.8%] |
| Binoculars (SmolLM2) | 7.1% [6.3%, 8.0%] | 45.6% [35.0%, 56.4%] | 1.4% [0.0%, 7.7%] | 2.1% [0.4%, 5.9%] |
| RoBERTa, OpenAI 2019 | 5.6% [4.8%, 6.4%] | 88.9% [80.5%, 94.5%] | 0.0% [0.0%, 5.1%] | 6.9% [3.4%, 12.3%] |
| RoBERTa, HC3 ChatGPT | 5.9% [5.1%, 6.7%] | 13.3% [7.1%, 22.1%] | 0.0% [0.0%, 5.1%] | 0.0% [0.0%, 2.5%] |
| RoBERTa, Fakespot | 2.2% [1.8%, 2.8%] | 93.3% [86.1%, 97.5%] | 27.1% [17.2%, 39.1%] | 100.0% [97.5%, 100.0%] |
| RADAR | 4.8% [4.1%, 5.5%] | 63.3% [52.5%, 73.2%] | 1.4% [0.0%, 7.7%] | 2.1% [0.4%, 5.9%] |
| TF-IDF + LR (in-domain) | 4.7% [4.0%, 5.5%] | 55.6% [44.7%, 66.0%] | 64.3% [51.9%, 75.4%] | 100.0% [97.5%, 100.0%] |
