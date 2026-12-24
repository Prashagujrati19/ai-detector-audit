"""Assemble one tidy table of every essay the audit scores.

Output: data/corpus.parquet with one row per essay and the columns below, plus
data/corpus_meta.parquet, the same table without the essay text.

    text_id      stable id
    text         the essay
    corpus       persuade | daigt | ellipse | liang
    label        0 = human-written, 1 = AI-generated
    group        writer group for human text (ell, non_ell, toefl, us_college, ...)
    prompt       essay prompt (PERSUADE / DAIGT / ELLIPSE)
    generator    LLM that wrote the text (AI rows only)
    n_words      whitespace token count
    grade        school grade (PERSUADE / ELLIPSE)
    essay_score  holistic quality score, 1-6 (PERSUADE)
    prof_*       language proficiency scores, 1-5 (ELLIPSE)
    split        cal | test, a fixed 50/50 split used by the headline tables

    python scripts/build_corpus.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "corpus.parquet"

MIN_WORDS = 50          # shorter texts carry too little signal for any detector
AI_CAP_PER_GENERATOR = 500
NON_ELL_SAMPLE = 12_000    # of 22,451; every English-learner essay is kept
SEED = 20261224


def norm(text: str) -> str:
    return " ".join(str(text).split())


def stable_id(prefix: str, text: str) -> str:
    return f"{prefix}_{hashlib.sha1(norm(text).encode('utf-8')).hexdigest()[:12]}"


def load_persuade(rng: np.random.Generator) -> tuple[pd.DataFrame, set[str]]:
    parts = [
        pd.read_csv(RAW / "nlpatunt__D_persuade_2" / f"{s}.csv", low_memory=False)
        for s in ("train", "validation", "test")
    ]
    p = pd.concat(parts, ignore_index=True)
    ell = p["ell_status"].astype("string").str.strip()
    group = ell.map({"Yes": "ell", "No": "non_ell"}).fillna("unknown")
    out = pd.DataFrame(
        {
            "text": p["full_text"].astype(str),
            "corpus": "persuade",
            "label": 0,
            "group": group.astype(str),
            "prompt": p["prompt_name"].astype(str),
            "generator": None,
            "grade": p["grade_level"],
            "essay_score": p["holistic_essay_score"],
            "task": p["task"].astype(str),
        }
    )
    out = out[out["group"] != "unknown"]          # 1,301 essays with no ELL record
    non_ell = out.index[out["group"] == "non_ell"].to_numpy()
    drop = rng.choice(non_ell, len(non_ell) - NON_ELL_SAMPLE, replace=False)
    return out.drop(index=drop).reset_index(drop=True), set(p["full_text"].map(norm))


def load_daigt_ai(rng: np.random.Generator) -> pd.DataFrame:
    d = pd.read_parquet(
        RAW / "Yunij__kaggle-comp-daigt" / "data" / "train-00000-of-00001.parquet",
        columns=["text", "label", "prompt_name", "source"],
    )
    d = d[d["label"] == 1].copy()
    d = d[d["text"].str.split().str.len() >= MIN_WORDS]
    keep = []
    for _, g in d.groupby("source"):
        if len(g) > AI_CAP_PER_GENERATOR:
            g = g.iloc[rng.choice(len(g), AI_CAP_PER_GENERATOR, replace=False)]
        keep.append(g)
    d = pd.concat(keep, ignore_index=True)
    return pd.DataFrame(
        {
            "text": d["text"].astype(str),
            "corpus": "daigt",
            "label": 1,
            "group": "ai",
            "prompt": d["prompt_name"].astype(str),
            "generator": d["source"].astype(str),
        }
    )


def load_ellipse(exclude: set[str]) -> pd.DataFrame:
    e = pd.read_csv(RAW / "scrosseye__ELLIPSE-Corpus" / "ELLIPSE_Final_github_train.csv")
    e = e[~e["full_text"].map(norm).isin(exclude)]  # ~11% of ELLIPSE is also in PERSUADE
    out = pd.DataFrame(
        {
            "text": e["full_text"].astype(str),
            "corpus": "ellipse",
            "label": 0,
            "group": "ell",
            "prompt": e["prompt"].astype(str),
            "generator": None,
            "grade": e["grade"].astype(float),
        }
    )
    for col in ["Overall", "Cohesion", "Syntax", "Vocabulary", "Phraseology", "Grammar", "Conventions"]:
        out[f"prof_{col.lower()}"] = e[col].to_numpy()
    return out


LIANG_GROUPS = {
    "TOEFL_real_91": (0, "toefl", None),
    "TOEFL_gpt4polished_91": (1, "ai", "gpt4_polish_of_toefl"),
    "CollegeEssay_real_70": (0, "us_college", None),
    "CollegeEssay_gpt3_31": (1, "ai", "gpt3.5"),
    "CollegeEssay_gpt3PromptEng_31": (1, "ai", "gpt3.5_prompt_engineered"),
    "CS224N_real_145": (0, "cs224n", None),
    "CS224N_gpt3_145": (1, "ai", "gpt3.5"),
    "CS224N_gpt3PromptEng_145": (1, "ai", "gpt3.5_prompt_engineered"),
}


def load_liang() -> pd.DataFrame:
    rows = json.loads((RAW / "WxWx__ChatGPT-Detector-Bias" / "all_data.json").read_text(encoding="utf-8"))
    out = []
    for r in rows:
        label, group, gen = LIANG_GROUPS[r["domain"]]
        out.append(
            {
                "text": r["text"],
                "corpus": "liang",
                "label": label,
                "group": group,
                "prompt": r["domain"].rsplit("_", 2)[0],
                "generator": gen,
            }
        )
    # Liang et al. keep short texts (TOEFL answers are ~100 words), so no length floor here.
    return pd.DataFrame(out)


def main() -> None:
    rng = np.random.default_rng(SEED)
    persuade, persuade_texts = load_persuade(rng)
    frames = [persuade, load_daigt_ai(rng), load_ellipse(persuade_texts), load_liang()]
    df = pd.concat(frames, ignore_index=True)

    df["text"] = df["text"].str.strip()
    df["n_words"] = df["text"].str.split().str.len()
    df = df[(df["corpus"] == "liang") | (df["n_words"] >= MIN_WORDS)]
    df["text_id"] = [stable_id(c, t) for c, t in zip(df["corpus"], df["text"])]
    df = df.drop_duplicates("text_id").reset_index(drop=True)

    # Fixed 50/50 calibration / test split, stratified by corpus x group.
    df["split"] = "test"
    for _, idx in df.groupby(["corpus", "group"]).groups.items():
        idx = np.array(sorted(idx))
        rng.shuffle(idx)
        df.loc[idx[: len(idx) // 2], "split"] = "cal"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    # Everything except the essay text: small enough to commit, and all the audit needs.
    df.drop(columns=["text"]).to_parquet(OUT.with_name("corpus_meta.parquet"), index=False)
    print(f"wrote {OUT}  ({len(df):,} essays)")
    print(df.groupby(["corpus", "label", "group"]).size().to_string())
    print(df.groupby("corpus")["n_words"].describe().round(0).to_string())


if __name__ == "__main__":
    main()
