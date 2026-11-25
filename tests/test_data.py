"""Dataset indexing, deterministic sampling and the integrity checks that guard
the two mistakes which silently inflate anomaly-detection metrics."""

from __future__ import annotations

import shutil

import pytest

from fsad.data import build_index, check_integrity, k_shot_indices

CATEGORY = "widget"


def test_build_index_counts_and_masks(dataset):
    index = build_index(dataset, CATEGORY)
    assert len(index.train_good) == 8
    assert len(index.test) == 8
    assert sum(s.label for s in index.test) == 4
    assert index.defect_types == ["crack"]
    # every defective test image must carry its mask
    assert all(s.mask is not None for s in index.test if s.label == 1)
    # normal images never get a mask
    assert all(s.mask is None for s in index.test if s.label == 0)


def test_k_shot_is_a_pure_function_of_category_k_seed():
    a = k_shot_indices(50, 4, CATEGORY, 7)
    b = k_shot_indices(50, 4, CATEGORY, 7)
    assert a == b
    assert len(a) == 4
    assert a == sorted(a)
    assert len(set(a)) == 4


def test_k_shot_varies_with_seed_but_not_with_call_order():
    subsets = {tuple(k_shot_indices(50, 4, CATEGORY, seed)) for seed in range(20)}
    assert len(subsets) > 1


def test_k_shot_all_and_oversized_requests():
    assert k_shot_indices(7, "all", CATEGORY, 0) == list(range(7))
    assert k_shot_indices(7, None, CATEGORY, 0) == list(range(7))
    assert k_shot_indices(3, 99, CATEGORY, 0) == [0, 1, 2]
    assert k_shot_indices(0, 1, CATEGORY, 0) == []
    with pytest.raises(ValueError):
        k_shot_indices(10, 0, CATEGORY, 0)


def test_integrity_report_is_clean_on_a_well_formed_dataset(dataset):
    report = check_integrity(dataset, [CATEGORY])
    assert report["errors"] == []
    entry = report["categories"][CATEGORY]
    assert entry["n_train_duplicates"] == 0
    assert entry["n_train_test_overlap"] == 0
    assert entry["n_missing_masks"] == 0


def test_integrity_detects_train_test_leak(dataset):
    leak_src = dataset / CATEGORY / "train" / "good" / "000.png"
    shutil.copyfile(leak_src, dataset / CATEGORY / "test" / "good" / "leak.png")
    report = check_integrity(dataset, [CATEGORY])
    assert any("train/test leak" in msg for msg in report["errors"])


def test_integrity_detects_duplicates_inside_train_good(dataset):
    src = dataset / CATEGORY / "train" / "good" / "000.png"
    shutil.copyfile(src, dataset / CATEGORY / "train" / "good" / "dup.png")
    report = check_integrity(dataset, [CATEGORY])
    assert report["categories"][CATEGORY]["n_train_duplicates"] >= 1
    assert any("duplicate" in msg for msg in report["warnings"])


def test_integrity_detects_defect_without_mask(dataset):
    broke = dataset / CATEGORY / "test" / "bent"
    broke.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(dataset / CATEGORY / "test" / "crack" / "d000.png", broke / "b000.png")
    report = check_integrity(dataset, [CATEGORY])
    assert any("no mask" in msg for msg in report["errors"])


def test_missing_category_is_reported_not_raised(dataset):
    report = check_integrity(dataset, ["does_not_exist"])
    assert report["errors"]
    assert report["categories"] == {}
