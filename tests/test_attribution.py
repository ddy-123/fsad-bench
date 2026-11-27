"""Attribution layer: per-defect-type AUROC, group tagging, and bad-case export."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fsad.data import build_index, category_group
from fsad.evaluate import badcase_rows, defect_type_rows


@pytest.fixture
def scored(dataset):
    """Synthetic scores that separate defect from normal almost perfectly."""
    index = build_index(dataset, "widget")
    labels = np.array([s.label for s in index.test])
    rng = np.random.default_rng(0)
    scores = np.where(labels == 1, 0.8, 0.2) + rng.normal(0, 0.01, labels.size)
    return index, labels, scores


def test_category_group_uses_the_mvtec_split_and_accepts_overrides():
    assert category_group("bottle") == "object"
    assert category_group("metal_nut") == "object"
    assert category_group("grid") == "texture"
    assert category_group("carpet") == "texture"
    assert category_group("widget") == "unmapped"
    assert category_group("widget", {"widget": "texture"}) == "texture"


def test_defect_type_rows_score_each_type_against_all_normals(scored):
    index, labels, scores = scored
    rows = defect_type_rows("widget", "unmapped", "patchcore", "all", 0, index.test, scores, labels)
    assert len(rows) == 1  # the fixture has one defect type: crack
    row = rows[0]
    assert row["defect"] == "crack"
    assert row["n_defect"] == 4
    assert row["n_normal"] == 4
    assert row["image_auroc"] == pytest.approx(1.0)


def test_defect_type_rows_invert_when_the_scores_do(scored):
    index, labels, scores = scored
    rows = defect_type_rows("widget", "unmapped", "patchcore", "all", 0, index.test, -scores, labels)
    assert rows[0]["image_auroc"] == pytest.approx(0.0)


def test_defect_type_rows_skip_dataset_without_defects(dataset):
    index = build_index(dataset, "widget")
    labels = np.zeros(len(index.train_good), dtype=np.int64)
    rows = defect_type_rows(
        "widget", "unmapped", "patchcore", "all", 0, index.train_good, np.zeros(labels.size), labels
    )
    assert rows == []


def test_badcase_rows_split_false_positives_and_false_negatives(scored):
    index, labels, scores = scored
    scores = scores.copy()
    normal_idx = int(np.where(labels == 0)[0][0])
    defect_idx = int(np.where(labels == 1)[0][0])
    scores[normal_idx] = 0.99  # a normal image that looks anomalous
    scores[defect_idx] = 0.0  # a defect the image score misses

    size = 16
    maps = np.zeros((labels.size, size, size), dtype=np.float32)
    masks = np.zeros((labels.size, size, size), dtype=bool)
    maps[:] = 0.1
    masks[defect_idx, 4:8, 4:8] = True
    maps[defect_idx, 4:8, 4:8] = 0.95  # the defect region *is* hot in pixels

    rows = badcase_rows(
        "widget", "unmapped", "patchcore", "all", 0, index.test, scores, labels, maps, masks, cap=10
    )
    kinds = {row["error"] for row in rows}
    assert kinds == {"FP", "FN"}

    fn = next(row for row in rows if row["error"] == "FN")
    # the pixel map found the defect: this is a scoring failure, not a feature failure
    assert fn["mask_hit_rate"] == pytest.approx(1.0)
    assert fn["score"] < fn["image_threshold"]

    fp = next(row for row in rows if row["error"] == "FP")
    assert fp["score"] >= fp["image_threshold"]
    assert np.isnan(fp["mask_hit_rate"])  # normal images carry no mask


def test_badcase_rows_are_capped(scored):
    index, labels, scores = scored
    flat = np.full(labels.size, 0.5)  # everything lands on the threshold side
    size = 8
    maps = np.zeros((labels.size, size, size), dtype=np.float32)
    masks = np.zeros((labels.size, size, size), dtype=bool)
    rows = badcase_rows(
        "widget", "unmapped", "patchcore", "all", 0, index.test, flat, labels, maps, masks, cap=2
    )
    assert len([r for r in rows if r["error"] == "FP"]) <= 2
    assert len([r for r in rows if r["error"] == "FN"]) <= 2


def test_badcase_rows_need_both_classes(dataset):
    index = build_index(dataset, "widget")
    labels = np.zeros(len(index.train_good), dtype=np.int64)
    maps = np.zeros((labels.size, 8, 8), dtype=np.float32)
    rows = badcase_rows(
        "widget",
        "unmapped",
        "patchcore",
        "all",
        0,
        index.train_good,
        np.zeros(labels.size),
        labels,
        maps,
        np.zeros_like(maps, dtype=bool),
    )
    assert rows == []


def test_sweep_writes_both_attribution_csvs(tiny_cfg, tmp_path):
    from fsad.evaluate import run_sweep

    defect_csv = tmp_path / "by_defect.csv"
    badcase_csv = tmp_path / "badcases.csv"
    run_sweep(
        tiny_cfg,
        out_csv=tmp_path / "runs.csv",
        verbose=False,
        defect_csv=defect_csv,
        badcase_csv=badcase_csv,
    )
    defects = pd.read_csv(defect_csv)
    assert {"category", "group", "method", "shots", "seed", "defect", "image_auroc"} <= set(defects.columns)
    assert defects["image_auroc"].between(0.0, 1.0).all()
    # one defect type x 3 methods x 2 shots x 1 seed
    assert len(defects) == 6

    badcases = pd.read_csv(badcase_csv)
    assert {"error", "image", "score", "image_threshold", "pixel_threshold"} <= set(badcases.columns)
    assert set(badcases["error"]) <= {"FP", "FN"}
    # paths are stored relative to data.root, so nothing leaks an absolute path
    assert not badcases["image"].astype(str).str.contains(":").any()


def test_report_renders_attribution_tables(tiny_cfg, tmp_path):
    from fsad.evaluate import run_sweep
    from fsad.report import build_report

    defect_csv = tmp_path / "by_defect.csv"
    run_sweep(
        tiny_cfg,
        out_csv=tmp_path / "runs.csv",
        verbose=False,
        defect_csv=defect_csv,
        badcase_csv=None,
    )
    out_md = build_report(
        runs_csv=tmp_path / "runs.csv",
        bench_dir=tmp_path,
        out_md=tmp_path / "RESULTS.md",
        fig_dir=tmp_path / "figs",
        defect_csv=defect_csv,
    )
    text = out_md.read_text(encoding="utf-8")
    assert "## Attribution: per defect type" in text
    assert "crack" in text


def test_report_survives_a_missing_defect_csv(tiny_cfg, tmp_path):
    from fsad.evaluate import run_sweep
    from fsad.report import build_report

    run_sweep(tiny_cfg, out_csv=tmp_path / "runs.csv", verbose=False)
    out_md = build_report(
        runs_csv=tmp_path / "runs.csv",
        bench_dir=tmp_path,
        out_md=tmp_path / "R.md",
        fig_dir=tmp_path / "figs",
        defect_csv=tmp_path / "does_not_exist.csv",
    )
    assert "no `by_defect.csv`" in out_md.read_text(encoding="utf-8")


def test_set_override_parsing():
    from fsad.cli import _parse_sets

    assert _parse_sets(["patchcore.coreset_ratio=0.001"]) == {"patchcore.coreset_ratio": 0.001}
    assert _parse_sets(["model.pretrained=false"])["model.pretrained"] is False
    assert _parse_sets(["eval.shots=1,2,all"])["eval.shots"] == [1, 2, "all"]
    assert _parse_sets(["patchcore.coreset_ratio=0.01", "padim.eps=0.1"]) == {
        "patchcore.coreset_ratio": 0.01,
        "padim.eps": 0.1,
    }
    with pytest.raises(SystemExit):
        _parse_sets(["nonsense"])
