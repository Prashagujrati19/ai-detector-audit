"""The committed score files must cover every audited essay exactly once, with no gaps,
and every detector score must point the documented way (higher = more AI-like)."""
from pathlib import Path

import pandas as pd
import pytest

from detaudit import roc

DATA = Path(__file__).resolve().parents[1] / "data"
SCORE_FILES = sorted((DATA / "scores").glob("*.parquet"))


@pytest.fixture(scope="module")
def meta():
    return pd.read_parquet(DATA / "corpus_meta.parquet")


def test_metadata_has_no_text_and_unique_ids(meta):
    assert "text" not in meta.columns
    assert meta["text_id"].is_unique
    assert set(meta["split"]) == {"cal", "test"}
    assert set(meta.loc[meta.corpus == "persuade", "group"]) == {"ell", "non_ell"}


@pytest.mark.parametrize("path", SCORE_FILES, ids=lambda p: p.stem)
def test_scores_cover_every_essay(meta, path):
    scores = pd.read_parquet(path)
    assert scores["text_id"].is_unique
    assert set(scores["text_id"]) == set(meta["text_id"])
    assert not scores.isna().any().any()


@pytest.mark.parametrize("path", SCORE_FILES, ids=lambda p: p.stem)
def test_higher_score_means_more_ai_like(meta, path):
    df = meta.merge(pd.read_parquet(path), on="text_id")
    human = df[df.corpus == "persuade"]
    ai = df[df.corpus == "daigt"]
    for col in df.columns.difference(meta.columns):
        if col.endswith("_n_tokens"):
            continue
        assert roc.auc(ai[col].to_numpy(), human[col].to_numpy()) > 0.6, col
