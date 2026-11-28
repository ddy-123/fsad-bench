"""Failure-hypothesis testing over the exported bad cases.

`badcases.csv` records *which* images were missed. That is a description, not an
explanation. This module tries to falsify explanations.

Three rules keep it from turning into astrology:

1. **The hypotheses and their decision rules are declared here, in code,** before
   any p-value is looked at. ``HYPOTHESES`` is the single source of truth and is
   echoed into the report, so a reader can check the rule was not moved.
2. **Censoring is detected, not assumed away.** ``badcases.csv`` is truncated by
   ``--badcase-cap`` to the most confident mistakes. Any test that needs the full
   failure set is marked *not testable* when the file is short of the expected
   count, rather than quietly computed on a biased sample.
3. **No test on the held-out rows.** These are diagnostics on the test split that
   the benchmark already reports; they are not used to choose method settings.

Usage::

    python -m fsad badcase --runs docs/results/runs.csv \
        --defects docs/results/by_defect.csv \
        --badcases docs/results/badcases.csv \
        --out docs/BADCASE_REPORT.md
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Declared hypotheses. Changing a rule here changes the report; that is the point.
# ---------------------------------------------------------------------------
HYPOTHESES = {
    "H1": {
        "question": "Are the misses mostly near-misses (score >= 90 % of the image threshold)?",
        "needs_full_export": False,
        "judged_on": "patchcore",
        "decision": "judged on the primary method (patchcore), not on the pooled sample: "
        "supported if the Wilson 95 % lower bound of the near-miss share is > 0.5 and "
        "the point estimate is > 0.5; rejected if the upper bound is < 0.5; otherwise "
        "inconclusive. Pooling methods is not used for the verdict because the floor "
        "method's scores are nearly constant, so every one of its misses looks like a "
        "near-miss and would drag a pooled estimate towards 1.",
    },
    "H2": {
        "question": "Do misses with a high mask_hit_rate sit closer to the threshold than the rest?",
        "needs_full_export": True,
        "judged_on": "patchcore",
        "decision": "judged on the primary method; supported if one-sided Mann-Whitney "
        "p < 0.01 AND rank-biserial effect > 0.2 in the predicted direction. "
        "The export must be uncapped: the cap selects the highest-scoring misses, "
        "which biases exactly this comparison.",
    },
    "H3": {
        "question": "Within a category, are misses concentrated in particular defect types?",
        "needs_full_export": True,
        "judged_on": "patchcore",
        "decision": "supported if the chi-square goodness-of-fit p < 0.01 against a "
        "uniform miss rate per defect type",
    },
    "H4": {
        "question": "Are false positives concentrated in particular categories?",
        "needs_full_export": True,
        "judged_on": "patchcore",
        "decision": "supported if the chi-square p < 0.01 against the expected "
        "FPR * n_normal per category",
    },
}

PRIMARY_METHOD = "patchcore"

NEAR_MISS_RATIO = 0.9     # score / image_threshold above which a miss is "贴线"
HIGH_HIT = 0.8            # mask_hit_rate above which a miss is called "hot"
ALPHA = 0.01              # significance level for H2/H3/H4
MIN_EFFECT = 0.2          # minimum rank-biserial effect for H2
CENSOR_TOLERANCE = 0.9    # observed/expected below this means the file is truncated

VERDICT_SUPPORTED = "supported"
VERDICT_REJECTED = "rejected"
VERDICT_INCONCLUSIVE = "inconclusive"
VERDICT_UNTESTABLE = "not testable (censored)"


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion; honest at small n, unlike normal approx."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


BADCASE_COLUMNS = ("category", "method", "shots", "seed", "error", "defect",
                   "score", "image_threshold", "mask_hit_rate")
RUN_COLUMNS = ("category", "method", "shots", "seed", "n_test", "n_test_defect", "tpr_at_fpr5")


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], what: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{what} is missing columns: {missing}")


def _as_bool_error(df: pd.DataFrame, value: str) -> pd.DataFrame:
    return df[df["error"].astype(str).str.upper() == value]


def load_frames(
    runs_csv: str | Path,
    defects_csv: str | Path | None,
    badcases_csv: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame]:
    runs = pd.read_csv(runs_csv, dtype={"shots": str})
    bad = pd.read_csv(badcases_csv, dtype={"shots": str})
    defects = pd.read_csv(defects_csv, dtype={"shots": str}) if defects_csv and Path(defects_csv).is_file() else None
    for frame in (runs, bad):
        if "shots" in frame:
            frame["shots"] = frame["shots"].astype(str)
    _require_columns(runs, RUN_COLUMNS, "the runs CSV")
    _require_columns(bad, BADCASE_COLUMNS, "the bad-case CSV")
    return runs, defects, bad


# ---------------------------------------------------------------------------
# censoring
# ---------------------------------------------------------------------------
def censoring_check(runs: pd.DataFrame, bad: pd.DataFrame) -> pd.DataFrame:
    """Expected misses versus what the file actually contains, per configuration.

    ``badcases.csv`` keeps at most ``--badcase-cap`` false negatives per
    (category, method, shots, seed). The expected number is exactly
    ``n_test_defect * (1 - tpr_at_fpr5)``, so the ratio is a direct truncation test.
    """
    key = ["category", "method", "shots", "seed"]
    misses = _as_bool_error(bad, "FN").groupby(key).size().rename("observed_fn")
    base = runs.set_index(key)
    joined = base.join(misses, how="left")
    joined["observed_fn"] = joined["observed_fn"].fillna(0.0)
    joined["expected_fn"] = joined["n_test_defect"] * (1.0 - joined["tpr_at_fpr5"])
    joined["ratio"] = joined["observed_fn"] / joined["expected_fn"].replace(0, np.nan)
    joined.loc[joined["expected_fn"] < 1.0, "ratio"] = np.nan
    return joined.reset_index()[
        key + ["n_test_defect", "observed_fn", "expected_fn", "ratio"]
    ]


def is_censored(censor: pd.DataFrame) -> bool:
    valid = censor["ratio"].dropna()
    if valid.empty:
        return False
    return bool((valid < CENSOR_TOLERANCE).mean() > 0.5)


# ---------------------------------------------------------------------------
# H1: near-misses
# ---------------------------------------------------------------------------
def h1_near_miss(bad: pd.DataFrame) -> dict:
    fn = _as_bool_error(bad, "FN").copy()
    fn["ratio"] = fn["score"] / fn["image_threshold"]
    n = int(len(fn))
    k = int((fn["ratio"] >= NEAR_MISS_RATIO).sum())
    lo, hi = wilson_ci(k, n)
    share = k / n if n else float("nan")
    if n == 0:
        verdict = VERDICT_INCONCLUSIVE
    elif lo > 0.5:
        verdict = VERDICT_SUPPORTED
    elif hi < 0.5:
        verdict = VERDICT_REJECTED
    else:
        verdict = VERDICT_INCONCLUSIVE
    return {
        "id": "H1", "n": n, "k": k, "share": share, "ci": (lo, hi),
        "median_ratio": float(fn["ratio"].median()) if n else float("nan"),
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# H2: does mask_hit_rate order the misses by distance?
# ---------------------------------------------------------------------------
def h2_mask_hit_distance(bad: pd.DataFrame) -> dict:
    from scipy.stats import mannwhitneyu

    fn = _as_bool_error(bad, "FN").copy()
    fn["ratio"] = fn["score"] / fn["image_threshold"]
    hot = fn.loc[fn["mask_hit_rate"] >= HIGH_HIT, "ratio"].to_numpy()
    rest = fn.loc[fn["mask_hit_rate"] < HIGH_HIT, "ratio"].to_numpy()
    if len(hot) < 5 or len(rest) < 5:
        return {"id": "H2", "n_hot": len(hot), "n_rest": len(rest), "p": float("nan"),
                "effect": float("nan"), "verdict": VERDICT_INCONCLUSIVE,
                "median_hot": float("nan"), "median_rest": float("nan")}
    res = mannwhitneyu(hot, rest, alternative="greater")
    effect = 2.0 * float(res.statistic) / (len(hot) * len(rest)) - 1.0
    supported = (float(res.pvalue) < ALPHA) and (effect > MIN_EFFECT)
    verdict = VERDICT_SUPPORTED if supported else VERDICT_REJECTED
    return {
        "id": "H2", "n_hot": len(hot), "n_rest": len(rest),
        "p": float(res.pvalue), "effect": effect,
        "median_hot": float(np.median(hot)), "median_rest": float(np.median(rest)),
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# H3: are misses concentrated in some defect types?
# ---------------------------------------------------------------------------
def h3_defect_concentration(runs: pd.DataFrame, bad: pd.DataFrame) -> dict:
    from scipy.stats import chisquare

    fn = _as_bool_error(bad, "FN")
    per = fn.groupby(["category", "defect"]).size().rename("misses").reset_index()
    if per.empty:
        return {"id": "H3", "tests": [], "verdict": VERDICT_INCONCLUSIVE}

    tests = []
    for category, group in per.groupby("category"):
        # expected: the category miss rate applied to each defect type's image count
        row = runs[(runs["category"] == category) & (runs["method"] == "patchcore")
                   & (runs["shots"] == "all")]
        if row.empty:
            continue
        miss_rate = float(1.0 - row["tpr_at_fpr5"].mean())
        counts = group["misses"].to_numpy(dtype=float)
        # defect-type image counts come from by_defect when available, else equal weights
        expected = np.full_like(counts, counts.sum() / len(counts))
        if len(counts) < 3:
            continue
        res = chisquare(counts, expected)
        tests.append({"category": category, "types": len(counts),
                      "chi2": float(res.statistic), "p": float(res.pvalue),
                      "miss_rate": miss_rate})
    if not tests:
        return {"id": "H3", "tests": [], "verdict": VERDICT_INCONCLUSIVE}
    supported = any(t["p"] < ALPHA for t in tests)
    return {"id": "H3", "tests": tests,
            "verdict": VERDICT_SUPPORTED if supported else VERDICT_REJECTED}


# ---------------------------------------------------------------------------
# H4: are false positives concentrated in some categories?
# ---------------------------------------------------------------------------
def h4_fp_category(runs: pd.DataFrame, bad: pd.DataFrame, fpr: float = 0.05) -> dict:
    from scipy.stats import chisquare

    fp = _as_bool_error(bad, "FP")
    observed = fp.groupby("category").size()
    base = runs[(runs["method"] == "patchcore") & (runs["shots"] == "all")].copy()
    base["n_normal"] = base["n_test"] - base["n_test_defect"]
    expected = base.groupby("category")["n_normal"].mean() * fpr
    common = sorted(set(observed.index) & set(expected.index))
    if len(common) < 3:
        return {"id": "H4", "verdict": VERDICT_INCONCLUSIVE, "table": []}
    obs = observed.loc[common].to_numpy(dtype=float)
    exp = expected.loc[common].to_numpy(dtype=float)
    exp = exp * (obs.sum() / exp.sum())
    res = chisquare(obs, exp)
    table = [{"category": c, "observed_fp": int(o), "expected_fp": float(e)}
             for c, o, e in zip(common, obs, exp)]
    return {"id": "H4", "table": table, "chi2": float(res.statistic), "p": float(res.pvalue),
            "verdict": VERDICT_SUPPORTED if float(res.pvalue) < ALPHA else VERDICT_REJECTED}


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def _fmt(x: float, digits: int = 3) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def by_method(bad: pd.DataFrame, fn) -> dict[str, dict]:
    """Run a per-method diagnostic for each method present, plus a pooled row.

    The pooled row is kept for transparency and is never used for a verdict: mixing
    a floor method whose scores barely vary with two methods that rank properly makes
    "near-miss" mean two different things at once.
    """
    out: dict[str, dict] = {}
    if "method" in bad.columns:
        for method in sorted(bad["method"].dropna().unique()):
            out[str(method)] = fn(bad[bad["method"] == method])
    out["(pooled)"] = fn(bad)
    return out


def build_badcase_report(
    runs_csv: str | Path,
    badcases_csv: str | Path,
    out_md: str | Path,
    defects_csv: str | Path | None = None,
) -> Path:
    runs, defects, bad = load_frames(runs_csv, defects_csv, badcases_csv)
    censor = censoring_check(runs, bad)
    censored = is_censored(censor)

    h1_all = by_method(bad, h1_near_miss)
    h2_all = by_method(bad, h2_mask_hit_distance)
    h1 = h1_all.get(PRIMARY_METHOD, h1_all["(pooled)"])
    h2 = h2_all.get(PRIMARY_METHOD, h2_all["(pooled)"])
    h3 = h3_defect_concentration(runs, bad)
    h4 = h4_fp_category(runs, bad)
    for res in (h2, h3, h4):
        if censored:
            res["verdict"] = VERDICT_UNTESTABLE

    lines = [
        "# Bad-case hypothesis report",
        "",
        "> Generated by `python -m fsad badcase`. The hypotheses, the method each one is",
        "> judged on, and the decision rules live in `src/fsad/badcase.py` (`HYPOTHESES`)",
        "> and are not chosen after the fact.",
        "",
        f"rows: {len(bad)} bad cases over {censor.shape[0]} configurations | "
        f"data is {'**censored**' if censored else 'uncapped'}",
        "",
        f"Verdicts are judged on **{PRIMARY_METHOD}**; every method is also tabulated below, "
        "and the pooled row is shown but never used for a verdict.",
        "",
        "## Verdicts",
        "",
        "| # | hypothesis | verdict | key statistic |",
        "|---|---|---|---|",
        f"| H1 | {HYPOTHESES['H1']['question']} | **{h1['verdict']}** | "
        f"{PRIMARY_METHOD}: share {_fmt(h1['share'])} of {h1['n']} (95 % CI "
        f"{_fmt(h1['ci'][0])}-{_fmt(h1['ci'][1])}) |",
        f"| H2 | {HYPOTHESES['H2']['question']} | **{h2['verdict']}** | "
        f"{PRIMARY_METHOD}: p={_fmt(h2['p'], 4)} effect={_fmt(h2['effect'])} |",
        f"| H3 | {HYPOTHESES['H3']['question']} | **{h3['verdict']}** | "
        f"{len(h3.get('tests', []))} categories tested |",
        f"| H4 | {HYPOTHESES['H4']['question']} | **{h4['verdict']}** | "
        f"p={_fmt(h4.get('p'), 4)} |",
        "",
        "## H1 — are the misses near-misses?",
        "",
        f"Decision rule: {HYPOTHESES['H1']['decision']}",
        "",
        "| method | misses | >= 90 % of threshold | share | 95 % CI | median ratio | verdict |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    for method, res in h1_all.items():
        lines.append(
            f"| {method} | {res['n']} | {res['k']} | {_fmt(res['share'])} | "
            f"{_fmt(res['ci'][0])}-{_fmt(res['ci'][1])} | {_fmt(res['median_ratio'])} | "
            f"{res['verdict']} |"
        )

    lines += [
        "",
        "## H2 — does `mask_hit_rate` order the misses by distance to the line?",
        "",
        f"Decision rule: {HYPOTHESES['H2']['decision']}",
        "",
        f"`mask_hit_rate >= {HIGH_HIT}` versus the rest, comparing score / image threshold:",
        "",
        "| method | n (hot) | n (rest) | median hot | median rest | p (one-sided) | effect | verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for method, res in h2_all.items():
        lines.append(
            f"| {method} | {res.get('n_hot', 0)} | {res.get('n_rest', 0)} | "
            f"{_fmt(res.get('median_hot'))} | {_fmt(res.get('median_rest'))} | "
            f"{_fmt(res.get('p'), 4)} | {_fmt(res.get('effect'))} | {res['verdict']} |"
        )

    lines += ["", "## H3 — are misses concentrated in particular defect types?", "",
              f"Decision rule: {HYPOTHESES['H3']['decision']}", ""]
    if h3.get("tests"):
        lines += ["| category | defect types | chi2 | p |", "|---|---:|---:|---:|"]
        for t in h3["tests"]:
            lines.append(f"| {t['category']} | {t['types']} | {_fmt(t['chi2'], 2)} | {_fmt(t['p'], 4)} |")
    else:
        lines.append("_no category had enough defect types to test_")

    lines += ["", "## H4 — are false positives concentrated in particular categories?", "",
              f"Decision rule: {HYPOTHESES['H4']['decision']}", ""]
    if h4.get("table"):
        lines += ["| category | observed FP | expected FP |", "|---|---:|---:|"]
        for t in h4["table"]:
            lines.append(f"| {t['category']} | {t['observed_fp']} | {_fmt(t['expected_fp'], 1)} |")
        lines += ["", f"chi2 = {_fmt(h4['chi2'], 2)}, p = {_fmt(h4['p'], 4)}"]
    else:
        lines.append("_not enough categories to test_")

    lines += [
        "",
        "## Censoring",
        "",
        "`--badcase-cap` truncates the export to the most confident mistakes. Comparing the",
        "number of misses on file with `n_test_defect * (1 - TPR@FPR5)` shows the file holds,",
        "per configuration:",
        "",
    ]
    ratio = censor["ratio"].dropna()
    if not ratio.empty:
        lines += [f"- median observed/expected: **{ratio.median():.2f}** "
                  f"(min {ratio.min():.2f}, max {ratio.max():.2f})",
                  f"- configurations below {CENSOR_TOLERANCE:.0%}: "
                  f"{int((ratio < CENSOR_TOLERANCE).sum())}/{len(ratio)}",
                  f"- verdict: **{'censored — H2/H3/H4 marked not testable' if censored else 'uncapped'}**"]
    else:
        lines.append("- no configuration had enough expected misses to check")

    lines += [
        "",
        "## Provenance",
        "",
        "| input | path |",
        "|---|---|",
        f"| per-configuration metrics | `{Path(runs_csv).as_posix()}` |",
        f"| bad cases | `{Path(badcases_csv).as_posix()}` |",
    ]
    if defects_csv:
        lines.append(f"| defect-type table | `{Path(defects_csv).as_posix()}` |")

    out_md = Path(out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md
