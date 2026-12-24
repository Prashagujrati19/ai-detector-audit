"""Run the whole audit from the cached detector scores.

Reads data/corpus_meta.parquet and data/scores/*.parquet (no GPU, no essay text needed); writes

    results/tables/*.csv      every number in the report
    results/figures/*.png     every figure in the report
    results/summary.md        all tables in one readable file

    python scripts/run_audit.py

Terminology: "non_ell" / "ell" are PERSUADE writers not classified / classified as
English language learners by their US school. A false positive is a human-written
essay flagged as AI. FPR targets are set on non-ELL writers, as a vendor validating on
a mainstream population would do.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from detaudit import calibration as cal
from detaudit import conformal as cf
from detaudit import fairness as fair
from detaudit import intervals as iv
from detaudit import plots, roc
from detaudit.special import beta_ppf

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"
SEED = 7

# score column -> display name. Order is the order used in every table and figure.
DETECTORS = {
    "gpt2_logppl": "Perplexity (GPT-2)",
    "smol_fastdetect_x": "Fast-DetectGPT (SmolLM2)",
    "smol_binoculars": "Binoculars (SmolLM2)",
    "roberta_openai": "RoBERTa, OpenAI 2019",
    "roberta_hc3": "RoBERTa, HC3 ChatGPT",
    "roberta_fakespot": "RoBERTa, Fakespot",
    "radar": "RADAR",
    "tfidf_lr": "TF-IDF + LR (in-domain)",
}
KIND = {k: ("zero-shot" if k.split("_")[0] in ("gpt2", "qwen", "smol") else "supervised") for k in DETECTORS}
# other statistics from the same forward passes, reported in table 1 only
EXTRA = ["gpt2_logrank", "gpt2_fastdetect", "smol_logppl", "smol_logrank", "smol_fastdetect",
         "qwen_logppl", "qwen_logrank", "qwen_fastdetect"]
NATURAL_ELL_SHARE = 2244 / (2244 + 22451)      # share of ELL writers in PERSUADE before sampling
TARGETS = (0.05, 0.01, 0.001)

SUMMARY: list[str] = []

# figure -> (title, subtitle). Titles state what this run of the audit showed; if the
# detectors or data change, re-read the tables and revise them.
FIG_TITLES = {
    "fig1": ("Detectors with similar AUROC differ widely below a 1% false-positive rate",
             "ROC curves on a log axis. Each curve separates AI essays from human essays written by one group."),
    "fig2": ("Six detectors flag English learners less often than other students; two flag them more",
             "False-positive rate at the threshold tuned to 1% on non-learners, exact 95% intervals; "
             "the number is the English-learner rate."),
    "fig3": ("Among English learners, most detectors flag the more proficient writers more often",
             "ELLIPSE essays binned by human-rated proficiency, 95% exact intervals. "
             "Dashed line: the 5% rate the threshold gives PERSUADE non-learners."),
    "fig3b": ("Whether better essays are flagged more or less depends on the detector",
              "PERSUADE human essays binned by holistic score, 95% exact intervals. "
              "Dashed line: the 5% rate the threshold gives non-learners overall."),
    "fig4": ("Reliability after Platt scaling, by writer group",
             "Scaling fitted on non-learners and AI essays. Points below the dashed diagonal: "
             "the stated probability of AI is too high."),
    "fig5": ("When few essays are AI-written, a large share of flags are false",
             "Share of flagged essays that are really AI, at the threshold tuned to a 1% false-positive rate on non-learners."),
    "fig6": ("A {a} guarantee on average is not a {a} guarantee for each group",
             "Realised false-positive rate over {reps} random calibration/test splits: mean and 5th-95th percentile range."),
    "fig7": ("Simulated false-positive counts follow the law the theory predicts",
             "alpha = 1%, detector: {det}. Theory: negative hypergeometric distribution of the count."),
}


# ------------------------------------------------------------------------------ utils
def pct(x: float, digits: int = 2) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{digits}f}%"


def ci(interval, digits: int = 2) -> str:
    return f"{pct(interval.estimate, digits)} [{pct(interval.lo, digits)}, {pct(interval.hi, digits)}]"


def ratio(interval) -> str:
    if math.isnan(interval.estimate):
        return "n/a (no events)"
    return f"{interval.estimate:.2f} [{interval.lo:.2f}, {interval.hi:.2f}]"


def pval(p: float) -> str:
    return "<1e-15" if p < 1e-15 else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def emit(name: str, title: str, df: pd.DataFrame, note: str = "") -> None:
    """Save a table as CSV and append it to the markdown summary."""
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=False)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    SUMMARY.append(f"\n## {title}\n\n" + (note + "\n\n" if note else "") + "\n".join(lines) + "\n")
    print(f"[table] {name}: {len(df)} rows", flush=True)


def load() -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_parquet(ROOT / "data" / "corpus_meta.parquet")
    for f in sorted((ROOT / "data" / "scores").glob("*.parquet")):
        df = df.merge(pd.read_parquet(f), on="text_id", how="left", validate="one_to_one")
    have = [d for d in DETECTORS if d in df.columns]
    missing = [d for d in DETECTORS if d not in df.columns]
    if missing:
        print(f"[warn] detectors not scored yet, skipped: {missing}")
    for d in have + [e for e in EXTRA if e in df.columns]:
        if df[d].isna().any():
            raise ValueError(f"{d} has {df[d].isna().sum()} missing scores")
    return df, have


def crossfit_flags(scores: np.ndarray, split: np.ndarray, ref: np.ndarray, target: float) -> np.ndarray:
    """Flag each essay using a threshold set on the reference essays of the OTHER split,
    so no essay is judged by a threshold it helped to set."""
    flags = np.zeros(len(scores), bool)
    for s in ("cal", "test"):
        thr = roc.threshold_at_fpr(scores[(split != s) & ref], target)
        flags[split == s] = scores[split == s] > thr
    return flags


# --------------------------------------------------------- 1. discrimination / low FPR
def section_discrimination(df: pd.DataFrame, dets: list[str]) -> None:
    hum = df[df.corpus == "persuade"]
    ai = df[df.corpus == "daigt"]
    ne, el = hum[hum.group == "non_ell"], hum[hum.group == "ell"]
    rows = []
    for d in dets + [e for e in EXTRA if e in df.columns]:
        pos, neg, neg_el = ai[d].to_numpy(), ne[d].to_numpy(), el[d].to_numpy()
        a, _ = roc.delong(pos, neg)
        t1 = iv.bootstrap(lambda p, n: roc.tpr_at_fpr(p, n, 0.01), pos, neg, n_boot=400, seed=SEED)
        t01 = iv.bootstrap(lambda p, n: roc.tpr_at_fpr(p, n, 0.001), pos, neg, n_boot=400, seed=SEED)
        rows.append({
            "detector": DETECTORS.get(d, d), "type": KIND.get(d, "zero-shot"),
            "in main set": "yes" if d in dets else "no",
            "AUROC [95% CI]": f"{a.estimate:.4f} [{a.lo:.4f}, {a.hi:.4f}]",
            "TPR @ 5% FPR": pct(roc.tpr_at_fpr(pos, neg, 0.05), 1),
            "TPR @ 1% FPR [95% CI]": ci(t1, 1),
            "TPR @ 0.1% FPR [95% CI]": ci(t01, 1),
            "mean TPR, FPR <= 1%": pct(roc.partial_auc(pos, neg, 0.01), 1),
            "AUROC vs ELL humans": f"{roc.auc(pos, neg_el):.4f}",
        })
    emit("1_discrimination", "1. Detection performance (AI essays vs non-ELL human essays)",
         pd.DataFrame(rows),
         f"{len(ai):,} AI essays (DAIGT) vs {len(ne):,} non-ELL human essays (PERSUADE). "
         "Thresholds for TPR are set on the non-ELL essays. Bootstrap CIs, 400 resamples.")

    # per-generator TPR at 1% FPR
    sizes = ai.groupby("generator").size().sort_values(ascending=False)
    gens = sizes[sizes >= 50].index
    rows = []
    for g in gens:
        row = {"generator": g, "n": int((ai.generator == g).sum())}
        for d in dets:
            row[DETECTORS[d]] = pct(roc.tpr_at_fpr(ai.loc[ai.generator == g, d].to_numpy(), ne[d].to_numpy(), 0.01), 0)
        rows.append(row)
    emit("1b_tpr_by_generator", "1b. TPR at 1% FPR, by the model that wrote the essay", pd.DataFrame(rows))

    fig, axes = plots.facet_grid(len(dets), sharex=True, sharey=True)
    for ax, d in zip(axes, dets):
        for g, negs in (("non_ell", ne[d]), ("ell", el[d])):
            fpr, tpr, _ = roc.roc_curve(ai[d].to_numpy(), negs.to_numpy())
            ax.step(np.maximum(fpr, 1e-4), tpr, where="post", color=plots.GROUP_COLOR[g])
        ax.axvline(0.01, color=plots.MUTED, lw=0.8, ls=(0, (3, 3)))
        plots.percent_log_axis(ax, 1e-4, 1, decades_only=True)
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
        ax.set_title(DETECTORS[d])
    axes[0].text(0.012, 0.04, "1% FPR", color=plots.MUTED, fontsize=7.5)
    plots.label_grid(axes, "False-positive rate (log scale)", "True-positive rate")
    fig.tight_layout()
    plots.group_legend(fig)
    plots.save(fig, FIGS / "fig1_roc_low_fpr.png", *FIG_TITLES["fig1"])


# ------------------------------------------------------------ 2. false positives by group
def section_group_fpr(df: pd.DataFrame, dets: list[str]) -> dict:
    hum = df[df.corpus == "persuade"].reset_index(drop=True)
    is_ell = (hum.group == "ell").to_numpy()
    split = hum.split.to_numpy()
    flags: dict = {}
    rows, plot_rows = [], []
    for d in dets:
        s = hum[d].to_numpy()
        a_bias, _ = roc.delong(s[is_ell], s[~is_ell])
        smd = fair.standardized_mean_difference(s[is_ell], s[~is_ell])
        for target in TARGETS:
            f = crossfit_flags(s, split, ~is_ell, target)
            flags[(d, target)] = f
            k1, n1, k0, n0 = int(f[is_ell].sum()), int(is_ell.sum()), int(f[~is_ell].sum()), int((~is_ell).sum())
            cp1, cp0 = iv.clopper_pearson(k1, n1), iv.clopper_pearson(k0, n0)
            rr = iv.risk_ratio(k1, n1, k0, n0)
            cmh = fair.cochran_mantel_haenszel(fair.stratified_tables(f, is_ell, hum.prompt.to_numpy()))
            rows.append({
                "detector": DETECTORS[d], "target FPR": pct(target, 1),
                "non-ELL FPR": f"{ci(cp0)} ({k0}/{n0})",
                "ELL FPR": f"{ci(cp1)} ({k1}/{n1})",
                "risk ratio [95% CI]": ratio(rr),
                "Fisher p": pval(fair.fisher_exact(k1, n1, k0, n0)),
                "RR within prompt (MH) [95% CI]": ratio(cmh.risk_ratio),
                "CMH p": pval(cmh.p_value),
                "score shift, SD": f"{smd:+.2f}",
                "P(ELL score > non-ELL)": f"{a_bias.estimate:.3f} [{a_bias.lo:.3f}, {a_bias.hi:.3f}]",
            })
            if target == 0.01:
                plot_rows.append((d, cp0, cp1))
    emit("2_group_fpr", "2. False-positive rate by writer group (PERSUADE human essays)", pd.DataFrame(rows),
         "Threshold set so the non-ELL FPR equals the target, cross-fitted across two halves. "
         "Exact Clopper-Pearson CIs. 'RR within prompt' is the Mantel-Haenszel risk ratio "
         "stratified by the 15 essay prompts. 'Score shift' is Cohen's d of the detector score, "
         "ELL minus non-ELL; P(ELL score > non-ELL) is 0.5 for an unbiased detector.")

    fig, ax = plt.subplots(figsize=(7.6, 0.52 * len(plot_rows) + 1.1))
    for i, (d, cp0, cp1) in enumerate(plot_rows):
        y = len(plot_rows) - 1 - i
        for cp, g, dy in ((cp0, "non_ell", 0.14), (cp1, "ell", -0.14)):
            lo = max(cp.lo, 2e-4)
            ax.plot([lo, cp.hi], [y + dy, y + dy], color=plots.GROUP_COLOR[g], lw=1.6, solid_capstyle="round")
            ax.plot([max(cp.estimate, 2e-4)], [y + dy], "o", color=plots.GROUP_COLOR[g], ms=7, mec="white", mew=1.2)
        ax.text(max(cp1.hi, cp0.hi) * 1.12, y - 0.14, pct(cp1.estimate, 1), va="center", fontsize=8, color=plots.INK)
    ax.axvline(0.01, color=plots.MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.text(0.01, len(plot_rows) - 0.42, " target: 1%", color=plots.MUTED, fontsize=7.5, va="bottom")
    ax.set_yticks(range(len(plot_rows)), [DETECTORS[d] for d, _, _ in plot_rows][::-1])
    ax.tick_params(axis="y", labelsize=8.5, labelcolor=plots.INK)
    plots.percent_log_axis(ax, 2e-4, 0.7)
    ax.set_ylim(-0.6, len(plot_rows) - 0.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of human-written essays flagged as AI (log scale)")
    fig.tight_layout()
    plots.group_legend(fig)
    plots.save(fig, FIGS / "fig2_fpr_by_group.png", *FIG_TITLES["fig2"])

    # native 50% decision rule of the supervised detectors
    ai = df[df.corpus == "daigt"]
    rows = []
    for d in dets:
        if f"{d}_prob" not in df.columns:
            continue
        p = hum[f"{d}_prob"].to_numpy()
        k1, n1, k0, n0 = int((p[is_ell] >= 0.5).sum()), int(is_ell.sum()), int((p[~is_ell] >= 0.5).sum()), int((~is_ell).sum())
        rows.append({
            "detector": DETECTORS[d],
            "non-ELL FPR": ci(iv.clopper_pearson(k0, n0)), "ELL FPR": ci(iv.clopper_pearson(k1, n1)),
            "risk ratio [95% CI]": ratio(iv.risk_ratio(k1, n1, k0, n0)),
            "TPR on AI essays": pct(float((ai[f"{d}_prob"] >= 0.5).mean()), 1),
        })
    emit("2b_native_threshold", "2b. Supervised detectors at their own decision rule, P(AI) >= 50%", pd.DataFrame(rows))
    return flags


# --------------------------------------------------------------- 3. adjusted analysis
def section_adjusted(df: pd.DataFrame, dets: list[str], flags: dict) -> None:
    hum = df[df.corpus == "persuade"].reset_index(drop=True)
    keep = hum.essay_score.notna().to_numpy()
    h = hum[keep]
    ell = (h.group == "ell").to_numpy().astype(float)
    z = lambda v: (v - v.mean()) / v.std()
    length = z(np.log(h.n_words.to_numpy(float)))
    quality = z(h.essay_score.to_numpy(float))
    prompt_d = pd.get_dummies(h.prompt, drop_first=True).to_numpy(float)
    grade_d = pd.get_dummies(h.grade.fillna(-1).astype(int).astype(str), drop_first=True).to_numpy(float)
    one = np.ones(len(h))
    designs = {
        "ELL only": (np.column_stack([one, ell]), ["const", "ell"]),
        "+ prompt, length, grade": (np.column_stack([one, ell, length, prompt_d, grade_d]), ["const", "ell", "length"]),
        "+ essay quality score": (np.column_stack([one, ell, length, quality, prompt_d, grade_d]),
                                  ["const", "ell", "length", "quality"]),
    }
    rows = []
    for d in dets:
        y = flags[(d, 0.05)][keep].astype(float)
        row = {"detector": DETECTORS[d], "flagged": int(y.sum())}
        for label, (X, names) in designs.items():
            names = names + [f"c{i}" for i in range(X.shape[1] - len(names))]
            fit = fair.logistic_regression(X, y, names=names, ridge=1e-3)
            row[f"ELL odds ratio, {label}"] = ratio(fit.odds_ratio("ell"))
            if "quality" in names:
                row["odds ratio per +1 SD essay quality"] = ratio(fit.odds_ratio("quality"))
                row["odds ratio per +1 SD log length"] = ratio(fit.odds_ratio("length"))
        rows.append(row)
    emit("3_adjusted", "3. Is the gap explained by prompt, length, grade or essay quality?", pd.DataFrame(rows),
         f"Logistic regressions of 'flagged at the 5% target' on ELL status, {int(keep.sum()):,} PERSUADE human essays "
         "with a holistic quality score (1-6, human-rated). Odds ratios with 95% Wald CIs. "
         "Prompt and grade enter as dummies.")


# ------------------------------------------- 3b. false positives by essay quality
def section_quality(df: pd.DataFrame, dets: list[str], flags: dict) -> None:
    hum = df[df.corpus == "persuade"].reset_index(drop=True)
    keep = hum.essay_score.notna().to_numpy()
    score = hum.essay_score.to_numpy()
    levels = [(1, 2, "1-2"), (3, 3, "3"), (4, 4, "4"), (5, 6, "5-6")]
    rows, curves = [], {}
    for d in dets:
        f = flags[(d, 0.05)]
        row = {"detector": DETECTORS[d]}
        events, totals, doses, cps = [], [], [], []
        for lo, hi, label in levels:
            m = keep & (score >= lo) & (score <= hi)
            k, n = int(f[m].sum()), int(m.sum())
            events.append(k), totals.append(n), doses.append(float(score[m].mean()))
            cps.append(iv.clopper_pearson(k, n))
            row[f"score {label} (n={n})"] = pct(k / n, 1)
        zstat, p = fair.cochran_armitage(np.array(events), np.array(totals), np.array(doses))
        row["trend z"], row["trend p"] = f"{zstat:+.1f}", pval(p)
        rows.append(row)
        curves[d] = (doses, cps)
    emit("3b_quality", "3b. False-positive rate by human-rated essay quality (PERSUADE, all writers)", pd.DataFrame(rows),
         "Share of human essays flagged at the 5% target threshold, by holistic essay score (1-6). "
         "Positive trend z: better essays are flagged more often.")

    fig, axes = plots.facet_grid(len(dets), sharex=True, sharey=True)
    for ax, d in zip(axes, dets):
        doses, cps = curves[d]
        ax.vlines(doses, [c.lo for c in cps], [c.hi for c in cps], color=plots.BLUE, lw=1.4)
        ax.plot(doses, [c.estimate for c in cps], "-o", color=plots.BLUE, mec="white", mew=1.2, ms=7)
        ax.axhline(0.05, color=plots.MUTED, lw=0.8, ls=(0, (3, 3)))
        ax.set_title(DETECTORS[d])
        ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    axes[0].set_ylim(0, 1.06 * max(c.hi for _, cps in curves.values() for c in cps))
    plots.label_grid(axes, "Human-rated essay quality (1-6)", "Flagged as AI")
    fig.tight_layout()
    plots.save(fig, FIGS / "fig3b_quality.png", *FIG_TITLES["fig3b"])


# --------------------------------------------------- 4. dose-response on ELLIPSE
def section_dose_response(df: pd.DataFrame, dets: list[str]) -> None:
    ne = df[(df.corpus == "persuade") & (df.group == "non_ell")]
    e = df[df.corpus == "ellipse"]
    bins = [(1.0, 2.0, "1-2"), (2.5, 2.5, "2.5"), (3.0, 3.0, "3"), (3.5, 3.5, "3.5"), (4.0, 5.0, "4-5")]
    rows, curves = [], {}
    for d in dets:
        thr = roc.threshold_at_fpr(ne[d].to_numpy(), 0.05)
        f = (e[d] > thr).to_numpy()
        events, totals, doses, cps = [], [], [], []
        row = {"detector": DETECTORS[d], "all ELLIPSE": ci(iv.clopper_pearson(int(f.sum()), len(f)), 1)}
        for lo, hi, label in bins:
            m = ((e.prof_overall >= lo) & (e.prof_overall <= hi)).to_numpy()
            k, n = int(f[m].sum()), int(m.sum())
            events.append(k), totals.append(n), doses.append(float(e.prof_overall[m].mean()))
            cps.append(iv.clopper_pearson(k, n))
            row[f"proficiency {label} (n={n})"] = pct(k / n, 1)
        zstat, p = fair.cochran_armitage(np.array(events), np.array(totals), np.array(doses))
        row["trend z"], row["trend p"] = f"{zstat:+.1f}", pval(p)
        rows.append(row)
        curves[d] = (doses, cps)
    emit("4_dose_response", "4. Dose-response: false-positive rate by language proficiency (ELLIPSE)", pd.DataFrame(rows),
         f"{len(e):,} essays by English learners, grades 8-12, none overlapping PERSUADE. Threshold = 5% FPR on PERSUADE "
         "non-ELL essays. Proficiency is the human-rated overall score (1-5). Cochran-Armitage trend test; "
         "negative z means fewer false positives at higher proficiency.")

    fig, axes = plots.facet_grid(len(dets), sharex=True, sharey=True)
    for ax, d in zip(axes, dets):
        doses, cps = curves[d]
        est = [c.estimate for c in cps]
        ax.vlines(doses, [c.lo for c in cps], [c.hi for c in cps], color=plots.ORANGE, lw=1.4)
        ax.plot(doses, est, "-o", color=plots.ORANGE, mec="white", mew=1.2, ms=7)
        ax.axhline(0.05, color=plots.MUTED, lw=0.8, ls=(0, (3, 3)))
        ax.set_title(DETECTORS[d])
        ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    axes[0].set_ylim(0, 1.06 * max(c.hi for _, cps in curves.values() for c in cps))
    plots.label_grid(axes, "Rated English proficiency (1-5)", "Flagged as AI")
    fig.tight_layout()
    plots.save(fig, FIGS / "fig3_dose_response.png", *FIG_TITLES["fig3"])


# ------------------------------------------------------- 5. Liang et al. replication
def section_liang(df: pd.DataFrame, dets: list[str]) -> None:
    ne = df[(df.corpus == "persuade") & (df.group == "non_ell")]
    li = df[(df.corpus == "liang") & (df.label == 0)]
    names = {"toefl": "TOEFL essays (non-native)", "us_college": "US college essays", "cs224n": "Stanford CS224N answers"}
    rows = []
    for d in dets:
        for rule in ("5% target", "1% target", "P(AI) >= 50%"):
            if rule.startswith("P") and f"{d}_prob" not in df.columns:
                continue
            row = {"detector": DETECTORS[d], "rule": rule}
            for g, label in names.items():
                sub = li[li.group == g]
                if rule.startswith("P"):
                    f = (sub[f"{d}_prob"] >= 0.5).to_numpy()
                else:
                    f = (sub[d] > roc.threshold_at_fpr(ne[d].to_numpy(), float(rule.split("%")[0]) / 100)).to_numpy()
                row[f"{label} (n={len(sub)})"] = ci(iv.clopper_pearson(int(f.sum()), len(f)), 0)
            rows.append(row)
    emit("5_liang", "5. External check: the Liang et al. (2023) human-written sets", pd.DataFrame(rows),
         "False-positive rates on human text from Liang et al. Thresholds for the 'target' rules come from "
         "PERSUADE non-ELL essays, i.e. one global threshold reused on a new domain, as deployed detectors do.")


# --------------------------------------------------------------------- 6. calibration
def section_calibration(df: pd.DataFrame, dets: list[str], flags: dict) -> None:
    rng = np.random.default_rng(SEED)
    hum, ai = df[df.corpus == "persuade"], df[df.corpus == "daigt"]
    tr = lambda x: x[x.split == "cal"]
    te = lambda x: x[x.split == "test"]
    ne, el = hum[hum.group == "non_ell"], hum[hum.group == "ell"]
    prev = len(te(ai)) / (len(te(ai)) + len(te(ne)))
    n_ai_b = int(round(len(te(el)) * prev / (1 - prev)))
    ai_b = te(ai).iloc[rng.choice(len(te(ai)), n_ai_b, replace=False)]
    rows, curves = [], {}
    for d in dets:
        fit_s = np.r_[tr(ne)[d], tr(ai)[d]]
        fit_y = np.r_[np.zeros(len(tr(ne))), np.ones(len(tr(ai)))]
        a, b = cal.fit_platt(fit_s, fit_y)
        knots, values = cal.fit_isotonic(fit_s, fit_y)
        pops = {
            "A": (np.r_[te(ne)[d], te(ai)[d]], np.r_[np.zeros(len(te(ne))), np.ones(len(te(ai)))]),
            "B": (np.r_[te(el)[d], ai_b[d]], np.r_[np.zeros(len(te(el))), np.ones(len(ai_b))]),
        }
        row = {"detector": DETECTORS[d]}
        if f"{d}_prob" in df.columns and d != "tfidf_lr":
            native = np.r_[te(ne)[f"{d}_prob"], te(ai)[f"{d}_prob"]]
            row["ECE, as shipped"] = pct(cal.reliability(native, pops["A"][1]).ece, 1)
        else:
            row["ECE, as shipped"] = "no probability"
        curves[d] = {}
        for key, (s, y) in pops.items():
            p = cal.apply_platt(s, a, b)
            rel = cal.reliability(p, y, n_bins=10)
            curves[d][key] = rel
            dec = cal.brier_decomposition(p, y, n_bins=10)
            tag = "non-ELL" if key == "A" else "ELL"
            row[f"ECE after Platt, {tag} class"] = pct(rel.ece, 1)
            row[f"Brier, {tag} class"] = f"{dec['brier']:.4f}"
            row[f"mean P(AI) on human essays, {tag}"] = pct(float(p[y == 0].mean()), 1)
            row[f"humans given P(AI) >= 90%, {tag}"] = pct(float((p[y == 0] >= 0.9).mean()), 2)
        row["ECE after isotonic, non-ELL class"] = pct(
            cal.reliability(cal.apply_isotonic(pops["A"][0], knots, values), pops["A"][1], n_bins=10).ece, 1)
        rows.append(row)
    emit("6_calibration", "6. Calibration", pd.DataFrame(rows),
         f"Platt scaling and isotonic regression are fitted on the calibration half (non-ELL humans + AI essays) "
         f"and evaluated on the test half. 'non-ELL class' = test non-ELL humans + AI essays ({prev:.0%} AI); "
         f"'ELL class' = test ELL humans + AI essays at the same {prev:.0%} share. ECE uses 10 equal-mass bins.")

    fig, axes = plots.facet_grid(len(dets), sharex=True, sharey=True)
    for ax, d in zip(axes, dets):
        ax.plot([0, 1], [0, 1], color=plots.MUTED, lw=0.8, ls=(0, (3, 3)))
        for key, g in (("A", "non_ell"), ("B", "ell")):
            rel = curves[d][key]
            ax.plot(rel.mean_pred, rel.frac_pos, "-o", color=plots.GROUP_COLOR[g], mec="white", mew=1.0, ms=6)
        ax.set_title(DETECTORS[d])
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
    axes[0].text(0.03, 0.92, "dashed: perfect calibration", color=plots.MUTED, fontsize=7.5)
    plots.label_grid(axes, "Stated probability of AI", "Share that really is AI")
    fig.tight_layout()
    plots.group_legend(fig)
    plots.save(fig, FIGS / "fig4_reliability.png", *FIG_TITLES["fig4"])

    # positive predictive value: what a flag means, by group and prevalence
    is_ell = (hum.group == "ell").to_numpy()
    rows = []
    prevalences = (0.02, 0.05, 0.10, 0.25, 0.50)
    ppv_curves = {}
    for d in dets:
        f = flags[(d, 0.01)]
        fpr = {"non_ell": f[~is_ell].mean(), "ell": f[is_ell].mean()}
        tpr = roc.tpr_at_fpr(ai[d].to_numpy(), ne[d].to_numpy(), 0.01)
        row = {"detector": DETECTORS[d], "TPR": pct(tpr, 1)}
        for g, tag in (("non_ell", "non-ELL"), ("ell", "ELL")):
            for pi in prevalences:
                row[f"PPV {tag}, {pi:.0%} AI"] = pct(cal.ppv(tpr, fpr[g], pi), 0)
        ppv_curves[d] = (tpr, fpr)
        rows.append(row)
    emit("6b_ppv", "6b. What a flag means: P(essay is AI | flagged), at the 1% target threshold", pd.DataFrame(rows),
         "Bayes' rule with the measured TPR and each group's measured FPR. 'x% AI' is the share of submitted essays "
         "that are AI-written. 1 - PPV is the share of accusations that are false.")

    fig, axes = plots.facet_grid(len(dets), sharex=True, sharey=True)
    grid = np.logspace(-2, np.log10(0.5), 60)
    for ax, d in zip(axes, dets):
        tpr, fpr = ppv_curves[d]
        for g in ("non_ell", "ell"):
            ax.plot(grid, [cal.ppv(tpr, fpr[g], p) for p in grid], color=plots.GROUP_COLOR[g])
        ax.set_xscale("log")
        ax.set_xticks([0.01, 0.03, 0.1, 0.3], ["1%", "3%", "10%", "30%"])
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
        ax.set_title(DETECTORS[d])
    plots.label_grid(axes, "Share of essays that are AI-written", "Flags that are correct")
    fig.tight_layout()
    plots.group_legend(fig)
    plots.save(fig, FIGS / "fig5_ppv.png", *FIG_TITLES["fig5"])


# ----------------------------------------------------------------------- 7. conformal
def natural_pool(ne_scores: np.ndarray, el_scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A pooled calibration set with ELL writers at their natural 9% share."""
    n_el = int(round(len(ne_scores) * NATURAL_ELL_SHARE / (1 - NATURAL_ELL_SHARE)))
    return np.r_[ne_scores, rng.choice(el_scores, min(n_el, len(el_scores)), replace=False)]


def section_conformal(df: pd.DataFrame, dets: list[str]) -> None:
    rng = np.random.default_rng(SEED)
    hum, ai = df[df.corpus == "persuade"], df[df.corpus == "daigt"]
    ne, el = hum[hum.group == "non_ell"], hum[hum.group == "ell"]
    alphas = (0.05, 0.01)
    reps = 300

    # (a) repeated random 50/50 splits: realised FPR by group, pooled vs Mondrian
    rows, sim = [], {}
    for d in dets:
        s_ne, s_el, s_ai = ne[d].to_numpy(), el[d].to_numpy(), ai[d].to_numpy()
        res = {(m, g, a): [] for m in ("pooled", "mondrian") for g in ("non_ell", "ell", "tpr_ne", "tpr_el") for a in alphas}
        for _ in range(reps):
            p_ne, p_el = rng.permutation(len(s_ne)), rng.permutation(len(s_el))
            c_ne, t_ne = s_ne[p_ne[: len(s_ne) // 2]], s_ne[p_ne[len(s_ne) // 2:]]
            c_el, t_el = s_el[p_el[: len(s_el) // 2]], s_el[p_el[len(s_el) // 2:]]
            pool = natural_pool(c_ne, c_el, rng)
            for a in alphas:
                t_pool = cf.conformal_threshold(pool, a)
                t_g = {"non_ell": cf.conformal_threshold(c_ne, a), "ell": cf.conformal_threshold(c_el, a)}
                res[("pooled", "non_ell", a)].append(np.mean(t_ne > t_pool))
                res[("pooled", "ell", a)].append(np.mean(t_el > t_pool))
                res[("pooled", "tpr_ne", a)].append(np.mean(s_ai > t_pool))
                res[("mondrian", "non_ell", a)].append(np.mean(t_ne > t_g["non_ell"]))
                res[("mondrian", "ell", a)].append(np.mean(t_el > t_g["ell"]))
                res[("mondrian", "tpr_ne", a)].append(np.mean(s_ai > t_g["non_ell"]))
                res[("mondrian", "tpr_el", a)].append(np.mean(s_ai > t_g["ell"]))
        sim[d] = {k: np.array(v) for k, v in res.items() if v}
        for a in alphas:
            q = lambda key: f"{pct(sim[d][key].mean())} [{pct(np.quantile(sim[d][key], 0.05))}, {pct(np.quantile(sim[d][key], 0.95))}]"
            rows.append({
                "detector": DETECTORS[d], "alpha": pct(a, 0),
                "pooled: non-ELL FPR": q(("pooled", "non_ell", a)),
                "pooled: ELL FPR": q(("pooled", "ell", a)),
                "group-wise: non-ELL FPR": q(("mondrian", "non_ell", a)),
                "group-wise: ELL FPR": q(("mondrian", "ell", a)),
                "TPR, pooled threshold": pct(sim[d][("pooled", "tpr_ne", a)].mean(), 1),
                "TPR, non-ELL threshold": pct(sim[d][("mondrian", "tpr_ne", a)].mean(), 1),
                "TPR, ELL threshold": pct(sim[d][("mondrian", "tpr_el", a)].mean(), 1),
            })
    emit("7_conformal", "7. Conformal calibration: realised false-positive rate, pooled vs group-wise", pd.DataFrame(rows),
         f"Mean [5th, 95th percentile] over {reps} random 50/50 splits of the PERSUADE human essays into calibration "
         "and test halves. 'Pooled' calibrates one threshold on a calibration set with English learners at their "
         f"natural {NATURAL_ELL_SHARE:.1%} share; 'group-wise' (Mondrian) calibrates one threshold per group. "
         "TPR is the share of AI essays flagged under each threshold.")

    for a in alphas:
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 0.5 * len(dets) + 1.2), sharey=True, sharex=True)
        for ax, method, title in zip(axes, ("pooled", "mondrian"),
                                     ("One threshold for everyone", "One threshold per group (Mondrian)")):
            for i, d in enumerate(dets):
                y = len(dets) - 1 - i
                for g, dy in (("non_ell", 0.14), ("ell", -0.14)):
                    v = sim[d][(method, g, a)]
                    ax.plot(np.quantile(v, [0.05, 0.95]), [y + dy, y + dy], color=plots.GROUP_COLOR[g], lw=1.6,
                            solid_capstyle="round")
                    ax.plot([v.mean()], [y + dy], "o", color=plots.GROUP_COLOR[g], ms=7, mec="white", mew=1.2)
            ax.axvline(a, color=plots.MUTED, lw=0.8, ls=(0, (3, 3)))
            ax.set_title(title)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("Realised false-positive rate (log scale)")
        ends = [np.quantile(sim[d][(m, g, a)], [0.05, 0.95]) for d in dets for m in ("pooled", "mondrian")
                for g in ("non_ell", "ell")]
        lo, hi = min(e[0] for e in ends), max(e[1] for e in ends)
        for ax in axes:
            plots.percent_log_axis(ax, max(0.7 * lo, a / 30), max(4 * a, 1.5 * hi))
        axes[0].text(a, len(dets) - 0.45, f" guarantee: {a:.0%}", color=plots.MUTED, fontsize=7.5, va="bottom")
        axes[0].set_yticks(range(len(dets)), [DETECTORS[d] for d in dets][::-1])
        axes[0].tick_params(axis="y", labelsize=8.5, labelcolor=plots.INK)
        axes[0].set_ylim(-0.6, len(dets) - 0.2)
        fig.tight_layout()
        plots.group_legend(fig)
        plots.save(fig, FIGS / f"fig6_conformal_alpha{int(a * 100)}.png",
                   FIG_TITLES["fig6"][0].format(a=f"{a:.0%}"), FIG_TITLES["fig6"][1].format(reps=reps))

    # (b) theory vs simulation: the exact law of the false-positive count
    d0 = dets[0]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.0))
    rows = []
    for ax, (g, frame) in zip(axes, (("non_ell", ne), ("ell", el))):
        s = frame[d0].to_numpy()
        n, m = len(s) // 2, len(s) - len(s) // 2
        k = cf.conformal_rank(n, 0.01)
        counts = np.empty(4000, int)
        for r in range(len(counts)):
            p = rng.permutation(len(s))
            counts[r] = np.sum(s[p[n:]] > cf.threshold_from_rank(s[p[:n]], k))
        pmf = cf.false_positive_count_pmf(n, k, m)
        emp = np.bincount(counts, minlength=m + 1) / len(counts)
        lo, hi = max(0, counts.min() - 2), counts.max() + 3
        xs = np.arange(lo, hi)
        ax.bar(xs, emp[lo:hi], width=0.8, color=plots.GROUP_COLOR[g], alpha=0.55, label="4,000 random splits")
        ax.plot(xs, pmf[lo:hi], color=plots.INK, lw=1.4, label="exact theory")
        ax.set_title(f"{plots.GROUP_LABEL[g]}: n = {n:,} calibration, {m:,} test")
        ax.set_xlabel("False positives in the test half")
        ax.legend(loc="upper right")
        tv = 0.5 * np.abs(emp - pmf).sum()
        rows.append({"group": g, "n calibration": n, "m test": m, "rank k": k,
                     "theory mean FPR": pct(k / (n + 1), 3), "simulated mean FPR": pct(counts.mean() / m, 3),
                     "theory sd of count": f"{math.sqrt(np.sum(pmf * (np.arange(m + 1) - m * k / (n + 1)) ** 2)):.2f}",
                     "simulated sd of count": f"{counts.std():.2f}",
                     "total variation distance": f"{tv:.3f}"})
    axes[0].set_ylabel("Probability")
    fig.tight_layout()
    plots.save(fig, FIGS / "fig7_theory_vs_simulation.png",
               FIG_TITLES["fig7"][0], FIG_TITLES["fig7"][1].format(det=DETECTORS[d0]))
    emit("7b_theory_check", "7b. Exactness check: false-positive counts vs the negative hypergeometric law", pd.DataFrame(rows),
         f"alpha = 1%, detector = {DETECTORS[d0]}; any detector gives the same law, because the guarantee does not depend on the scores.")

    # (c) how sure are we? Beta law of the realised FPR, and PAC ranks
    rows = []
    for g, n in (("non-ELL", len(ne) // 2), ("ELL", len(el) // 2)):
        for a in (0.05, 0.01, 0.005, 0.001):
            k = cf.conformal_rank(n, a)
            kp = cf.pac_rank(n, a, 0.05)
            rows.append({
                "group": g, "n calibration": n, "alpha": pct(a, 1),
                "conformal rank k": k,
                "P(true FPR <= alpha)": "n/a" if k < 1 else pct(cf.prob_fpr_below(n, k, a), 0),
                "95th pct of true FPR": "n/a" if k < 1 else pct(beta_ppf(0.95, k, n + 1 - k), 3),
                "PAC rank (delta = 5%)": kp if kp else "impossible",
                "expected FPR at PAC rank": pct(kp / (n + 1), 3) if kp else "n/a",
            })
    emit("7c_pac", "7c. Certainty of the guarantee for the calibration set actually drawn", pd.DataFrame(rows),
         "The true FPR of a conformal threshold is Beta(k, n+1-k) distributed over calibration sets. "
         "The plain conformal rank is right on average but exceeds alpha for a third to a half of calibration sets; the PAC rank is the "
         "largest k for which FPR <= alpha holds with 95% probability.")

    rows = [{"alpha": pct(a, 2), "min n, guarantee on average": cf.min_calibration_size(a),
             "min n, 95% PAC": cf.min_calibration_size(a, 0.05), "min n, 99% PAC": cf.min_calibration_size(a, 0.01)}
            for a in (0.05, 0.01, 0.005, 0.001, 0.0001)]
    emit("7d_sample_size", "7d. Human essays needed per group before any essay can be flagged", pd.DataFrame(rows))

    # (d) classrooms: false discovery rate with Benjamini-Hochberg
    # The FDR bound averages over calibration sets, so every simulated class gets a fresh
    # random calibration half; its essays are drawn from the other half.
    rows = []
    m_class, n_ai, n_classes, q = 30, 6, 2000, 0.10
    labels = {"fixed": "fixed threshold (pooled 1%)", "pooled_bh": "pooled p-values + BH 10%",
              "mondrian_bh": "group-wise p-values + BH 10%"}
    for d in dets:
        s_ne, s_el, s_ai = ne[d].to_numpy(), el[d].to_numpy(), ai[d].to_numpy()
        for ell_share in (NATURAL_ELL_SHARE, 0.5):
            acc = {m: {"fdp": [], "power": [], "fa_ne": 0, "fa_el": 0, "any": 0} for m in labels}
            tot_ne = tot_el = 0
            for _ in range(n_classes):
                p_ne, p_el = rng.permutation(len(s_ne)), rng.permutation(len(s_el))
                c_ne, t_ne = s_ne[p_ne[: len(s_ne) // 2]], s_ne[p_ne[len(s_ne) // 2:]]
                c_el, t_el = s_el[p_el[: len(s_el) // 2]], s_el[p_el[len(s_el) // 2:]]
                pool = natural_pool(c_ne, c_el, rng)
                n_h = m_class - n_ai
                n_e = rng.binomial(n_h, ell_share)
                sc = np.r_[rng.choice(t_ne, n_h - n_e, replace=False), rng.choice(t_el, n_e, replace=False),
                           rng.choice(s_ai, n_ai, replace=False)]
                grp = np.r_[np.zeros(n_h - n_e, int), np.ones(n_e, int), np.full(n_ai, 2)]
                tot_ne, tot_el = tot_ne + n_h - n_e, tot_el + n_e
                # an AI essay is ranked within the group of the student who submitted it
                as_ell = np.r_[np.zeros(n_h - n_e, bool), np.ones(n_e, bool), rng.random(n_ai) < ell_share]
                p_mon = np.where(as_ell, cf.conformal_pvalues(c_el, sc), cf.conformal_pvalues(c_ne, sc))
                decisions = {"fixed": sc > cf.conformal_threshold(pool, 0.01),
                             "pooled_bh": cf.benjamini_hochberg(cf.conformal_pvalues(pool, sc), q),
                             "mondrian_bh": cf.benjamini_hochberg(p_mon, q)}
                for mname, rej in decisions.items():
                    fa = rej & (grp < 2)
                    acc[mname]["fdp"].append(fa.sum() / max(rej.sum(), 1))
                    acc[mname]["power"].append(rej[grp == 2].mean())
                    acc[mname]["fa_ne"] += int((rej & (grp == 0)).sum())
                    acc[mname]["fa_el"] += int((rej & (grp == 1)).sum())
                    acc[mname]["any"] += int(fa.any())
            for mname, r in acc.items():
                rows.append({
                    "detector": DETECTORS[d], "ELL share of class": pct(ell_share, 0), "method": labels[mname],
                    "FDR (false share of accusations)": pct(float(np.mean(r["fdp"])), 1),
                    "power (AI essays caught)": pct(float(np.mean(r["power"])), 1),
                    "classes with >= 1 false accusation": pct(r["any"] / n_classes, 1),
                    "false accusations per 1,000 non-ELL": f"{1000 * r['fa_ne'] / max(tot_ne, 1):.1f}",
                    "false accusations per 1,000 ELL": f"{1000 * r['fa_el'] / max(tot_el, 1):.1f}",
                })
    emit("7e_classroom_fdr", "7e. Screening a class of 30 essays (6 AI-written): false discovery rate", pd.DataFrame(rows),
         f"{n_classes:,} simulated classes per row, each with its own random calibration half. Benjamini-Hochberg at "
         f"q = 10% on conformal p-values bounds the expected share of accusations that are false by "
         f"q x (share of human essays) = {q * (m_class - n_ai) / m_class:.0%}, provided the class is exchangeable with "
         "the calibration set.")

    # (e) does the guarantee transfer to new populations?
    li = df[(df.corpus == "liang") & (df.label == 0)]
    targets = {"ELLIPSE (other prompts, all ELL)": (df[df.corpus == "ellipse"], "ell"),
               "TOEFL essays (adult non-native)": (li[li.group == "toefl"], "ell"),
               "US college essays": (li[li.group == "us_college"], "non_ell"),
               "Stanford CS224N answers": (li[li.group == "cs224n"], "non_ell")}
    rows = []
    for d in dets:
        row = {"detector": DETECTORS[d]}
        for label, (frame, g) in targets.items():
            ref = (el if g == "ell" else ne)[d].to_numpy()
            thr = cf.conformal_threshold(ref, 0.05)
            f = (frame[d] > thr).to_numpy()
            row[f"{label} (n={len(frame)}, {'ELL' if g == 'ell' else 'non-ELL'} threshold)"] = ci(
                iv.clopper_pearson(int(f.sum()), len(f)), 1)
        rows.append(row)
    emit("7f_transfer", "7f. Does a 5% group-wise guarantee survive a change of population?", pd.DataFrame(rows),
         "Thresholds calibrated on PERSUADE essays of the matching group at alpha = 5%, applied to essays from other "
         "sources. Exchangeability no longer holds, so nothing is guaranteed; intervals that exclude 5% show the failure.")


def main() -> None:
    plots.use_style()
    df, dets = load()
    counts = df.groupby(["corpus", "label", "group"]).agg(
        essays=("text_id", "size"), median_words=("n_words", "median")).reset_index()
    counts["median_words"] = counts["median_words"].astype(int)
    emit("0_corpus", "0. Corpus", counts)
    section_discrimination(df, dets)
    flags = section_group_fpr(df, dets)
    section_adjusted(df, dets, flags)
    section_quality(df, dets, flags)
    section_dose_response(df, dets)
    section_liang(df, dets)
    section_calibration(df, dets, flags)
    section_conformal(df, dets)
    (ROOT / "results" / "summary.md").write_text("# Audit results\n" + "".join(SUMMARY), encoding="utf-8")
    print("wrote results/summary.md")


if __name__ == "__main__":
    main()
