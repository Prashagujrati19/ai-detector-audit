"""Open-weight AI-text detectors, run locally.

Two families:

* Zero-shot detectors built on the token statistics of a language model:
  log-perplexity, log-rank, Fast-DetectGPT (Bao et al. 2024) and Binoculars
  (Hans et al. 2024). All of them come out of one forward pass, see `lm_token_stats`.
* Supervised detectors: fine-tuned RoBERTa classifiers from the Hugging Face hub.

Every detector returns a score where higher means "more likely AI-generated".
Texts are truncated to their first `max_tokens` tokens for every detector.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

MAX_TOKENS = 512


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _dtype(device: torch.device) -> torch.dtype:
    return torch.float16 if device.type == "cuda" else torch.float32


@functools.lru_cache(maxsize=None)
def _load_lm(name: str):
    device = _device()
    return AutoModelForCausalLM.from_pretrained(name, dtype=_dtype(device)).to(device).eval()


@functools.lru_cache(maxsize=None)
def _load_classifier(repo: str):
    device = _device()
    model = AutoModelForSequenceClassification.from_pretrained(repo, dtype=_dtype(device))
    return model.to(device).eval()


def free_models() -> None:
    """Drop every cached model and hand its VRAM back."""
    _load_lm.cache_clear()
    _load_classifier.cache_clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _length_sorted_batches(lengths: list[int], batch_size: int) -> list[np.ndarray]:
    """Batches of similar-length texts (least padding), longest first so OOM shows early."""
    order = np.argsort(lengths)[::-1]
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]


# --------------------------------------------------------------------------------------
# Zero-shot detectors: token statistics of a causal language model
# --------------------------------------------------------------------------------------

@torch.inference_mode()
def lm_token_stats(
    texts: list[str],
    observer_name: str,
    performer_name: str | None = None,
    max_tokens: int = MAX_TOKENS,
    batch_size: int = 8,
    rows_per_chunk: int = 128,
) -> pd.DataFrame:
    """Per-text sums of token-level statistics under one or two language models.

    Write x_1..x_T for the tokens, q_t(.) for the observer's next-token distribution at
    position t and p_t(.) for the performer's (if given). Summing over t = 2..T:

        ll_obs    sum log q_t(x_t)                    log-likelihood under the observer
        ent_obs   sum H(q_t)                          entropy of the observer
        var_obs   sum Var_{v~q_t}[log q_t(v)]         variance of the observer's log-prob
        logrank   sum log rank_{q_t}(x_t)
        ll_perf   sum log p_t(x_t)                    log-likelihood under the performer
        xent      sum -E_{v~q_t}[log p_t(v)]          cross-entropy, observer -> performer
        var_x     sum Var_{v~q_t}[log p_t(v)]

    The vocabulary-sized logits are never materialised for a whole batch: the transformer
    runs once per batch, then the output head is applied to `rows_per_chunk` token
    positions at a time, which keeps a 150k-word vocabulary inside 4 GB of VRAM.
    """
    device = _device()
    tok = AutoTokenizer.from_pretrained(observer_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    observer = _load_lm(observer_name)
    performer = _load_lm(performer_name) if performer_name else None

    enc = tok(texts, truncation=True, max_length=max_tokens, add_special_tokens=False)["input_ids"]
    lengths = [len(e) for e in enc]
    n = len(texts)
    keys = ["ll_obs", "ent_obs", "var_obs", "logrank"]
    if performer is not None:
        keys += ["ll_perf", "xent", "var_x"]
    out = {k: np.full(n, np.nan) for k in keys}
    out["n_tokens"] = np.array([max(l - 1, 0) for l in lengths], dtype=float)

    def hidden(model, ids, mask):
        return model.base_model(input_ids=ids, attention_mask=mask).last_hidden_state

    for batch in tqdm(_length_sorted_batches(lengths, batch_size), desc=observer_name.split("/")[-1]):
        batch = [i for i in batch if lengths[i] >= 2]
        if not batch:
            continue
        width = max(lengths[i] for i in batch)
        ids = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, i in enumerate(batch):
            ids[row, : lengths[i]] = torch.tensor(enc[i])
            mask[row, : lengths[i]] = 1
        ids, mask = ids.to(device), mask.to(device)

        valid = mask[:, 1:].bool()                       # positions that predict a real token
        targets = ids[:, 1:][valid]                      # (N,)
        seq = torch.arange(len(batch), device=device)[:, None].expand_as(valid)[valid]
        h_obs = hidden(observer, ids, mask)[:, :-1][valid]
        h_perf = hidden(performer, ids, mask)[:, :-1][valid] if performer is not None else None
        head_obs = observer.get_output_embeddings()
        head_perf = performer.get_output_embeddings() if performer is not None else None

        sums = {k: torch.zeros(len(batch), dtype=torch.float64, device=device) for k in keys}
        for start in range(0, targets.numel(), rows_per_chunk):
            sl = slice(start, start + rows_per_chunk)
            tgt = targets[sl, None]
            logits = head_obs(h_obs[sl]).float()
            logq = torch.log_softmax(logits, dim=-1)
            q = logq.exp()
            tgt_logit = logits.gather(1, tgt)
            ll = logq.gather(1, tgt).squeeze(1)
            mean_q = (q * logq).sum(-1)
            stats = {
                "ll_obs": ll,
                "ent_obs": -mean_q,
                "var_obs": (q * logq.square()).sum(-1) - mean_q.square(),
                "logrank": torch.log((logits > tgt_logit).sum(-1).float() + 1.0),
            }
            del logits
            if head_perf is not None:
                logp = torch.log_softmax(head_perf(h_perf[sl]).float(), dim=-1)
                mean_x = (q * logp).sum(-1)
                stats["ll_perf"] = logp.gather(1, tgt).squeeze(1)
                stats["xent"] = -mean_x
                stats["var_x"] = (q * logp.square()).sum(-1) - mean_x.square()
                del logp
            for k, v in stats.items():
                sums[k].index_add_(0, seq[sl], v.double())
        for k in keys:
            out[k][batch] = sums[k].cpu().numpy()

    return pd.DataFrame(out)


def zero_shot_scores(stats: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Turn the sums from `lm_token_stats` into detector scores (higher = more AI-like)."""
    n = stats["n_tokens"].where(stats["n_tokens"] > 0)
    s = pd.DataFrame(index=stats.index)
    # Perplexity: machine text is more predictable, so high mean log-likelihood = AI-like.
    s[f"{prefix}_logppl"] = stats["ll_obs"] / n
    s[f"{prefix}_logrank"] = -stats["logrank"] / n
    # Fast-DetectGPT, analytic form with sampling model = scoring model:
    #   d = (log q(x) - E_{x~q}[log q(x~)]) / sd_{x~q}[log q(x~)]
    s[f"{prefix}_fastdetect"] = (stats["ll_obs"] + stats["ent_obs"]) / np.sqrt(stats["var_obs"])
    if "xent" in stats:
        # Binoculars: B = log PPL_performer(x) / cross-PPL(observer, performer).
        # Low B means machine text, so the AI score is -B.
        s[f"{prefix}_binoculars"] = -(-stats["ll_perf"] / n) / (stats["xent"] / n)
        # Fast-DetectGPT with separate sampling (observer) and scoring (performer) models.
        s[f"{prefix}_fastdetect_x"] = (stats["ll_perf"] + stats["xent"]) / np.sqrt(stats["var_x"])
    return s


# --------------------------------------------------------------------------------------
# Supervised detectors: sequence classifiers
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Classifier:
    name: str        # column name in the score table
    repo: str        # Hugging Face model id
    ai_index: int    # which output logit means "AI-generated"
    note: str = ""


CLASSIFIERS = [
    Classifier(
        "roberta_openai", "openai-community/roberta-base-openai-detector", ai_index=0,
        note="OpenAI's 2019 GPT-2 output detector; labels are {0: Fake, 1: Real}",
    ),
    Classifier(
        "roberta_hc3", "Hello-SimpleAI/chatgpt-detector-roberta", ai_index=1,
        note="trained on HC3 (human vs ChatGPT answers); labels are {0: Human, 1: ChatGPT}",
    ),
    Classifier(
        "roberta_fakespot", "fakespot-ai/roberta-base-ai-text-detection-v1", ai_index=1,
        note="Fakespot / Mozilla, trained on a broad multi-generator mix",
    ),
    Classifier(
        "radar", "TrustSafeAI/RADAR-Vicuna-7B", ai_index=0,
        note="RADAR (Hu et al. 2023), adversarially trained RoBERTa-large; index 0 is AI",
    ),
]


@torch.inference_mode()
def classifier_scores(
    texts: list[str], clf: Classifier, max_tokens: int = MAX_TOKENS, batch_size: int = 32
) -> pd.DataFrame:
    """Log-odds that each text is AI-generated, and the matching probability."""
    device = _device()
    tok = AutoTokenizer.from_pretrained(clf.repo)
    model = _load_classifier(clf.repo)
    if model.config.num_labels != 2:
        raise ValueError(f"{clf.repo} has {model.config.num_labels} labels; expected 2")

    enc = tok(texts, truncation=True, max_length=max_tokens)["input_ids"]
    lengths = [len(e) for e in enc]
    logodds = np.full(len(texts), np.nan)
    for batch in tqdm(_length_sorted_batches(lengths, batch_size), desc=clf.name):
        feats = tok.pad({"input_ids": [enc[i] for i in batch]}, return_tensors="pt").to(device)
        logits = model(**feats).logits.float()
        diff = logits[:, clf.ai_index] - logits[:, 1 - clf.ai_index]
        logodds[batch] = diff.cpu().numpy()

    return pd.DataFrame({clf.name: logodds, f"{clf.name}_prob": 1.0 / (1.0 + np.exp(-logodds))})
