"""An in-domain supervised baseline: TF-IDF features + logistic regression.

The public detectors were trained on other data (and some may have seen these very
essays). This baseline is the opposite extreme: trained on the audit's own domain, but
scored strictly out-of-sample by cross-fitting over essay prompts, so every PERSUADE /
DAIGT essay is scored by a model that saw neither that essay nor any essay on its
prompt. ELLIPSE and Liang et al. essays are scored by a model fit on all of
PERSUADE + DAIGT.

    python scripts/train_tfidf_detector.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]


def model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300_000, sublinear_tf=True),
        LogisticRegression(C=10.0, max_iter=2000),
    )


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "corpus.parquet", columns=["text_id", "text", "corpus", "label", "prompt"])
    in_domain = df["corpus"].isin(["persuade", "daigt"]).to_numpy()
    train = df[in_domain].reset_index(drop=True)
    scores = pd.Series(np.nan, index=df["text_id"])

    for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(train, groups=train["prompt"])):
        m = model().fit(train["text"].iloc[tr], train["label"].iloc[tr])
        scores.loc[train["text_id"].iloc[te]] = m.decision_function(train["text"].iloc[te])
        held = sorted(train["prompt"].iloc[te].unique())
        print(f"fold {fold}: held-out prompts {held}", flush=True)

    m = model().fit(train["text"], train["label"])
    rest = df[~in_domain]
    scores.loc[rest["text_id"]] = m.decision_function(rest["text"])

    out = pd.DataFrame({"text_id": scores.index, "tfidf_lr": scores.to_numpy()})
    out["tfidf_lr_prob"] = 1.0 / (1.0 + np.exp(-out["tfidf_lr"]))
    (ROOT / "data" / "scores").mkdir(parents=True, exist_ok=True)
    out.to_parquet(ROOT / "data" / "scores" / "tfidf_lr.parquet", index=False)
    print(f"wrote {len(out):,} scores; missing = {out['tfidf_lr'].isna().sum()}")


if __name__ == "__main__":
    main()
