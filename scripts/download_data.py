"""Download the public corpora used in the audit.

Everything comes from anonymous Hugging Face dataset repos. Only data files are
fetched (CSV / JSON / Parquet); no dataset loading scripts are executed.

    python scripts/download_data.py
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

# repo id -> files to fetch (None = every data file in the repo)
SOURCES: dict[str, list[str] | None] = {
    # PERSUADE 2.0 (Crossley et al. 2024, CC BY 4.0): ~26k argumentative essays by US
    # students in grades 6-12, with writer demographics including `ell_status`.
    "nlpatunt/D_persuade_2": ["train.csv", "validation.csv", "test.csv"],
    # DAIGT v2: the PERSUADE essays plus ~17k LLM-written essays on the same 15 prompts.
    "Yunij/kaggle-comp-daigt": None,
    # Liang et al. 2023, "GPT detectors are biased against non-native English writers".
    "WxWx/ChatGPT-Detector-Bias": ["all_data.json"],
}

# Plain files fetched over HTTPS: destination folder -> {filename: url}
URLS: dict[str, dict[str, str]] = {
    # ELLIPSE (Crossley et al. 2023, CC BY 4.0): ~6.5k essays by English language
    # learners in grades 8-12, each scored for language proficiency.
    "scrosseye__ELLIPSE-Corpus": {
        "ELLIPSE_Final_github_train.csv": (
            "https://raw.githubusercontent.com/scrosseye/ELLIPSE-Corpus/HEAD/"
            "ELLIPSE_Final_github_train.csv"
        ),
    },
}

DATA_SUFFIXES = (".csv", ".json", ".jsonl", ".parquet", ".tsv", ".md")


def fetch_urls() -> None:
    for folder, files in URLS.items():
        dest = RAW / folder
        dest.mkdir(parents=True, exist_ok=True)
        for name, url in files.items():
            target = dest / name
            if target.exists():
                print(f"[have] {folder}/{name}")
                continue
            print(f"[get ] {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                target.write_bytes(resp.read())


def main() -> int:
    fetch_urls()
    api = HfApi(token=False)
    for repo, wanted in SOURCES.items():
        dest = RAW / repo.replace("/", "__")
        dest.mkdir(parents=True, exist_ok=True)
        try:
            info = api.dataset_info(repo, files_metadata=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[skip] {repo}: {exc!r}"[:300])
            continue
        files = [s for s in info.siblings if s.rfilename.lower().endswith(DATA_SUFFIXES)]
        if wanted is not None:
            files = [s for s in files if s.rfilename in wanted]
        for s in files:
            size_mb = (s.size or 0) / 1e6
            print(f"[get ] {repo}/{s.rfilename}  ({size_mb:.1f} MB)")
            hf_hub_download(
                repo, s.rfilename, repo_type="dataset", local_dir=dest, token=False
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
