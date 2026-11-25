"""Metric correctness.

AUROC is checked against hand-computed Mann-Whitney values, including the tie
case that quantised anomaly maps produce, and PRO against a synthetic map whose
answer is known by construction.
"""

from __future__ import annotations

import numpy as np
import pytest

from fsad.metrics import auroc, pixel_auroc, pro_score, tpr_at_fpr


def test_auroc_perfect_and_inverted():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == pytest.approx(1.0)
    assert auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == pytest.approx(0.0)


def test_auroc_hand_computed_mixed_case():
    # positives sit at rank 2 (score 2.0) and rank 4 (score 4.0)
    # -> U = (2 + 4) - 2*3/2 = 3 -> AUC = 3 / (2*2)
    assert auroc([1.0, 2.0, 3.0, 4.0], [0, 1, 0, 1]) == pytest.approx(0.75)


def test_auroc_ties_get_average_ranks():
    # every score identical: AUC must be exactly 0.5, not the 0.0 a naive
    # rank implementation returns
    assert auroc([1.0] * 6, [0, 0, 0, 1, 1, 1]) == pytest.approx(0.5)


def test_auroc_single_class_is_nan():
    assert np.isnan(auroc([0.1, 0.2], [0, 0]))
    assert np.isnan(auroc([], []))


def test_tpr_at_fpr_threshold_sits_on_the_negatives():
    scores = [1.0, 2.0, 3.0, 4.0, 5.0]
    labels = [0, 0, 0, 1, 1]
    # 95th percentile of negatives ~ 2.9, both positives exceed it
    assert tpr_at_fpr(scores, labels, fpr=0.05) == pytest.approx(1.0)
    # a positive below every negative can never be recovered at a strict FPR
    assert tpr_at_fpr([1.0, 2.0, 3.0], [1, 0, 0], fpr=0.05) == pytest.approx(0.0)


def test_pixel_auroc_pools_pixels():
    maps = np.zeros((1, 4, 4), dtype=np.float32)
    masks = np.zeros((1, 4, 4), dtype=bool)
    maps[0, 0, 0] = 5.0
    masks[0, 0, 0] = True
    assert pixel_auroc(maps, masks) == pytest.approx(1.0)


def test_pro_rewards_a_map_that_fires_only_on_the_defect():
    rng = np.random.default_rng(0)
    maps = rng.uniform(0.0, 0.2, (2, 32, 32)).astype(np.float32)
    masks = np.zeros((2, 32, 32), dtype=bool)
    masks[0, 8:16, 8:16] = True
    maps[0, 8:16, 8:16] = rng.uniform(0.8, 1.0, (8, 8))
    pro = pro_score(maps, masks)
    assert 0.4 < pro <= 1.0

    # an inverted map (normal pixels score high) must be near zero
    assert pro_score(-maps, masks) < 0.1


def test_pro_returns_nan_without_defects():
    maps = np.random.default_rng(1).uniform(size=(2, 8, 8)).astype(np.float32)
    assert np.isnan(pro_score(maps, np.zeros((2, 8, 8), dtype=bool)))


def test_pro_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        pro_score(np.zeros((2, 8, 8), np.float32), np.zeros((2, 8, 9), bool))
