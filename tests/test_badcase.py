"""Bad-case hypothesis tests: the verdict logic must be honest at small n."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from fsad.badcase import (
    BADCASE_COLUMNS,
    HYPOTHESES,
    VERDICT_INCONCLUSIVE,
    VERDICT_REJECTED,
    VERDICT_SUPPORTED,
    VERDICT_UNTESTABLE,
    build_badcase_report,
    censoring_check,
    h1_near_miss,
    h2_mask_hit_distance,
    is_censored,
    wilson_ci,
)

CATEGORIES = ("a", "b", "c")
SEEDS = (0, 1)
DEFECTS = ("glue", "thread", "bent", "broken")


def _runs(tpr: float = 0.5, n_defect: int = 100, n_normal: int = 20,
          categories=CATEGORIES, seeds=SEEDS) -> pd.DataFrame:
    rows = []
    for cat in categories:
        for seed in seeds:
            rows.append({"category": cat, "method": "patchcore", "shots": "all", "seed": seed,
                         "n_test": n_defect + n_normal, "n_test_defect": n_defect,
                         "tpr_at_fpr5": tpr, "image_auroc": 0.5})
    return pd.DataFrame(rows)


def _fn_row(category: str, seed: int, defect: str, ratio: float, hit: float) -> dict:
    return {"category": category, "method": "patchcore", "shots": "all", "seed": seed,
            "error": "FN", "defect": defect, "score": 100.0 * ratio,
            "image_threshold": 100.0, "mask_hit_rate": hit, "false_area": 0.01}


def _fp_row(category: str, seed: int) -> dict:
    return {"category": category, "method": "patchcore", "shots": "all", "seed": seed,
            "error": "FP", "defect": "good", "score": 101.0, "image_threshold": 100.0,
            "mask_hit_rate": 0.0, "false_area": 0.05}


def _frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(columns=list(BADCASE_COLUMNS))
    return frame


def _full_export(n_per_config: int = 12, ratio: float = 0.95, hit: float = 0.9,
                 n_fp: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every configuration exports exactly the misses it is expected to have."""
    runs = _runs(tpr=0.0, n_defect=n_per_config)
    rows = []
    for cat in CATEGORIES:
        for seed in SEEDS:
            for i in range(n_per_config):
                rows.append(_fn_row(cat, seed, DEFECTS[i % len(DEFECTS)], ratio,
                                    hit if i % 2 == 0 else 0.1))
    for i in range(n_fp):
        rows.append(_fp_row(CATEGORIES[i % len(CATEGORIES)], i % len(SEEDS)))
    return runs, _frame(rows)


def test_wilson_interval_is_sane_at_the_edges():
    lo, hi = wilson_ci(0, 10)
    assert lo == 0.0 and 0.0 < hi < 0.4
    lo, hi = wilson_ci(10, 10)
    assert hi == 1.0 and lo > 0.6
    lo, hi = wilson_ci(0, 0)
    assert lo != lo  # NaN


def test_censoring_is_detected_when_the_cap_truncates():
    runs = _runs(tpr=0.0, n_defect=100)          # 100 misses expected per configuration
    rows = [_fn_row(cat, seed, "glue", 0.9, 0.9) for cat in CATEGORIES for seed in SEEDS for _ in range(5)]
    censor = censoring_check(runs, _frame(rows))
    assert censor["ratio"].max() == pytest.approx(0.05)
    assert is_censored(censor) is True


def test_censoring_is_absent_when_the_file_is_complete():
    runs, bad = _full_export(n_per_config=12)
    censor = censoring_check(runs, bad)
    assert np.allclose(censor["ratio"].to_numpy(dtype=float), 1.0)
    assert is_censored(censor) is False


def test_h1_supports_near_misses_and_rejects_far_misses():
    near = h1_near_miss(_frame([_fn_row("a", 0, "glue", 0.95, 0.9) for _ in range(40)]))
    assert near["verdict"] == VERDICT_SUPPORTED
    assert near["share"] == 1.0

    far = h1_near_miss(_frame([_fn_row("a", 0, "glue", 0.50, 0.9) for _ in range(40)]))
    assert far["verdict"] == VERDICT_REJECTED
    assert far["share"] == 0.0


def test_h1_is_inconclusive_without_data():
    assert h1_near_miss(_frame([]))["verdict"] == VERDICT_INCONCLUSIVE


def test_h2_rejects_when_mask_hit_does_not_order_the_misses():
    # identical distances in both mask_hit groups: there is nothing to rank
    rows = []
    for i in range(60):
        rows.append(_fn_row("a", 0, "glue", 0.90, 0.9 if i < 30 else 0.1))
    res = h2_mask_hit_distance(_frame(rows))
    assert res["verdict"] == VERDICT_REJECTED
    assert abs(res["median_hot"] - res["median_rest"]) < 1e-9


def test_h2_supports_when_high_hit_misses_sit_closer():
    rows = [_fn_row("a", 0, "glue", 0.99, 0.95) for _ in range(20)]
    rows += [_fn_row("a", 0, "glue", 0.60, 0.10) for _ in range(20)]
    res = h2_mask_hit_distance(_frame(rows))
    assert res["verdict"] == VERDICT_SUPPORTED
    assert res["effect"] > 0.9


def test_censored_data_marks_full_export_tests_untestable(tmp_path):
    runs = _runs(tpr=0.0, n_defect=100)
    rows = [_fn_row(cat, seed, "glue", 0.9, 0.9) for cat in CATEGORIES for seed in SEEDS for _ in range(10)]
    runs_csv, bad_csv = tmp_path / "runs.csv", tmp_path / "bad.csv"
    runs.to_csv(runs_csv, index=False)
    _frame(rows).to_csv(bad_csv, index=False)
    text = build_badcase_report(runs_csv, bad_csv, tmp_path / "rep.md").read_text(encoding="utf-8")
    assert VERDICT_UNTESTABLE in text
    assert "## Verdicts" in text
    assert "censored" in text


def test_uncapped_data_runs_the_full_export_tests(tmp_path):
    runs, bad = _full_export(n_per_config=12, n_fp=3)
    runs_csv, bad_csv = tmp_path / "runs.csv", tmp_path / "bad.csv"
    runs.to_csv(runs_csv, index=False)
    bad.to_csv(bad_csv, index=False)
    text = build_badcase_report(runs_csv, bad_csv, tmp_path / "rep.md").read_text(encoding="utf-8")
    assert VERDICT_UNTESTABLE not in text
    assert "## H3" in text and "## H4" in text
    assert "uncapped" in text


def test_missing_columns_raise_a_useful_error(tmp_path):
    runs_csv, bad_csv = tmp_path / "runs.csv", tmp_path / "bad.csv"
    _runs().to_csv(runs_csv, index=False)
    pd.DataFrame({"category": ["a"], "error": ["FN"]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        build_badcase_report(runs_csv, bad_csv, tmp_path / "rep.md")


def test_h1_verdict_comes_from_the_primary_method_not_the_pool(tmp_path):
    """A floor method with near-constant scores must not decide the pooled verdict."""
    runs = _runs(tpr=0.0, n_defect=40, categories=("a",), seeds=(0,))
    rows = []
    # patchcore: misses far from the threshold -> H1 rejected
    rows += [dict(_fn_row("a", 0, "glue", 0.50, 0.2), method="patchcore") for _ in range(20)]
    # meanfeat: many more misses, all hugging the threshold -> pooled share > 0.5
    rows += [dict(_fn_row("a", 0, "glue", 0.99, 0.1), method="meanfeat") for _ in range(120)]
    runs_csv, bad_csv = tmp_path / "runs.csv", tmp_path / "bad.csv"
    pd.concat([runs, runs.assign(method="meanfeat")], ignore_index=True).to_csv(runs_csv, index=False)
    pd.DataFrame(rows).to_csv(bad_csv, index=False)

    from fsad.badcase import by_method

    bad = pd.read_csv(bad_csv, dtype={"shots": str})
    per = by_method(bad, h1_near_miss)
    assert per["patchcore"]["verdict"] == VERDICT_REJECTED
    assert per["meanfeat"]["verdict"] == VERDICT_SUPPORTED
    assert per["(pooled)"]["share"] > 0.5          # the pool would have said "supported"

    text = build_badcase_report(runs_csv, bad_csv, tmp_path / "rep.md").read_text(encoding="utf-8")
    assert re.search(r"\| H1 \|.*\| \*\*rejected\*\* \|", text)


def test_hypotheses_carry_their_decision_rules():
    for key in ("H1", "H2", "H3", "H4"):
        assert HYPOTHESES[key]["decision"], key
        assert isinstance(HYPOTHESES[key]["needs_full_export"], bool)
