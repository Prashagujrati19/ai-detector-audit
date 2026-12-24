"""Score every essay in data/corpus.parquet with each detector.

Work is checkpointed in shards of 1,000 essays under data/scores/_parts/, so the run
can be interrupted and resumed at any point; a finished family is merged into
data/scores/<family>.parquet. A GPU error poisons the CUDA context for the whole
process, so on any failure the script exits with status 1 and is meant to be re-run:

    python scripts/score_detectors.py                    # everything still missing
    python scripts/score_detectors.py --only gpt2 radar  # a subset
    python scripts/score_detectors.py --limit 200        # smoke test -> data/scores_smoke/

    # unattended, on a GPU shared with other jobs:
    until python scripts/score_detectors.py; do sleep 20; done
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

from detaudit.detectors import (
    CLASSIFIERS,
    classifier_scores,
    free_models,
    lm_token_stats,
    zero_shot_scores,
)

ROOT = Path(__file__).resolve().parents[1]
SHARD = 1000

# name -> (observer, performer). A Binoculars pair must share a tokenizer.
# Model sizes are chosen to fit beside other work on a 4 GB laptop GPU.
LM_FAMILIES = {
    "gpt2": ("openai-community/gpt2", None),
    "qwen": ("Qwen/Qwen2.5-0.5B", None),
    "smol": ("HuggingFaceTB/SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M-Instruct"),
}
# Default run. "qwen" (a 150k-word vocabulary) is several times slower than the rest and
# is opt-in: python scripts/score_detectors.py --only qwen
ORDER = ["gpt2", "roberta_openai", "roberta_hc3", "roberta_fakespot", "smol", "radar"]


def score(fam: str, texts: list[str]) -> pd.DataFrame:
    if fam in LM_FAMILIES:
        observer, performer = LM_FAMILIES[fam]
        stats = lm_token_stats(texts, observer, performer)
        scores = zero_shot_scores(stats, fam)
        scores[f"{fam}_n_tokens"] = stats["n_tokens"]
        return scores
    clf = next(c for c in CLASSIFIERS if c.name == fam)
    return classifier_scores(texts, clf)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="families to run (default: all)")
    ap.add_argument("--limit", type=int, help="score a random sample of this many essays")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    corpus = pd.read_parquet(ROOT / "data" / "corpus.parquet", columns=["text_id", "text"])
    out_dir = ROOT / "data" / "scores"
    if args.limit:
        corpus = corpus.sample(args.limit, random_state=0).reset_index(drop=True)
        out_dir = ROOT / "data" / "scores_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = [corpus.iloc[i : i + SHARD] for i in range(0, len(corpus), SHARD)]

    for fam in (args.only or ORDER):
        if fam not in LM_FAMILIES and fam not in {c.name for c in CLASSIFIERS}:
            ap.error(f"unknown detector family {fam!r}")
        final = out_dir / f"{fam}.parquet"
        if final.exists() and not args.force:
            print(f"[skip] {fam} (already scored)", flush=True)
            continue
        parts_dir = out_dir / "_parts" / fam
        parts_dir.mkdir(parents=True, exist_ok=True)
        t0, done_now = time.time(), 0
        for i, shard in enumerate(shards):
            part = parts_dir / f"{i:04d}.parquet"
            if part.exists() and not args.force:
                continue
            try:
                scores = score(fam, shard["text"].tolist())
            except Exception:  # noqa: BLE001
                print(f"[FAIL] {fam} shard {i}", flush=True)
                traceback.print_exc()
                return 1
            scores.insert(0, "text_id", shard["text_id"].to_numpy())
            scores.to_parquet(part, index=False)
            done_now += len(shard)
            rate = done_now / (time.time() - t0)
            print(f"[part] {fam} {i + 1}/{len(shards)}  {rate:.1f} essays/s", flush=True)
        merged = pd.concat([pd.read_parquet(p) for p in sorted(parts_dir.glob("*.parquet"))])
        if len(merged) != len(corpus) or set(merged["text_id"]) != set(corpus["text_id"]):
            print(f"[FAIL] {fam}: shards do not match the corpus; delete {parts_dir} and re-run")
            return 1
        merged.to_parquet(final, index=False)
        free_models()
        print(f"[done] {fam}: {len(merged):,} essays", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
