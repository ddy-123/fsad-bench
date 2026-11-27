"""Method contract: coreset properties, exact nearest-neighbour distances, and
the behaviour that makes each method different (PaDiM needs >1 image)."""

from __future__ import annotations

import pytest
import torch

from fsad.methods import (
    MeanFeature,
    PaDiM,
    PatchCore,
    build_method,
    greedy_coreset,
    pairwise_min_dist,
)


def test_pairwise_min_dist_known_values():
    bank = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    queries = torch.tensor([[[0.1, 0.0], [2.0, 0.0]]])
    dist = pairwise_min_dist(queries, bank)
    assert dist.shape == (1, 2)
    assert dist[0, 0].item() == pytest.approx(0.01, abs=1e-6)
    assert dist[0, 1].item() == pytest.approx(1.0, abs=1e-6)


def test_greedy_coreset_returns_unique_indices_and_respects_budget():
    torch.manual_seed(0)
    x = torch.randn(200, 16)
    chosen = greedy_coreset(x, 20, seed=3)
    assert len(chosen) == 20
    assert len(set(chosen.tolist())) == 20
    assert int(chosen.max()) < 200


def test_greedy_coreset_clamps_to_available_points():
    x = torch.randn(5, 4)
    assert len(greedy_coreset(x, 99, seed=0)) == 5


def test_greedy_coreset_is_deterministic_for_a_seed():
    x = torch.randn(50, 8)
    assert greedy_coreset(x, 5, seed=1).tolist() == greedy_coreset(x, 5, seed=1).tolist()


def test_patchcore_scores_zero_when_tested_on_its_own_bank():
    torch.manual_seed(0)
    patches = torch.randn(5, 16, 8)
    method = PatchCore(sampling_ratio=1.0, coreset_ratio=1.0).fit(list(patches))
    image_scores, patch_scores = method.score(patches)
    assert patch_scores.shape == (5, 16)
    assert torch.allclose(image_scores, torch.zeros(5), atol=1e-5)


def test_patchcore_scores_an_unseen_patch_positive():
    torch.manual_seed(0)
    train = [torch.zeros(4, 3)]
    method = PatchCore(sampling_ratio=1.0, coreset_ratio=1.0).fit(train)
    image_scores, _ = method.score(torch.ones(1, 4, 3))
    assert image_scores.shape == (1,)
    assert image_scores.item() > 0.0


def test_aggregate_image_scores_modes_agree_at_the_extremes():
    from fsad.methods import aggregate_image_scores

    torch.manual_seed(0)
    patch_scores = torch.rand(3, 10)
    # max == top1 == topfrac with frac small enough to select a single patch
    assert torch.allclose(aggregate_image_scores(patch_scores, "max"),
                          aggregate_image_scores(patch_scores, "topk", k=1))
    # topfrac=1.0 degenerates to the plain mean over all patches
    assert torch.allclose(aggregate_image_scores(patch_scores, "topfrac", frac=1.0),
                          patch_scores.mean(dim=1))
    # top fraction selects ceil(frac * P) patches: 0.2 * 10 = 2
    expected = torch.sort(patch_scores, dim=1, descending=True).values[:, :2].mean(dim=1)
    assert torch.allclose(aggregate_image_scores(patch_scores, "topfrac", frac=0.2), expected)


def test_aggregate_image_scores_rejects_unknown_mode():
    import pytest

    from fsad.methods import aggregate_image_scores

    with pytest.raises(ValueError):
        aggregate_image_scores(torch.rand(2, 4), "median")


def test_patchcore_bank_stats_are_recorded():
    torch.manual_seed(0)
    method = PatchCore(sampling_ratio=0.5, coreset_ratio=0.5).fit([torch.randn(100, 8)])
    assert method.stats["n_patches_total"] == 100
    assert method.stats["n_patches_sampled"] == 50
    assert 1 <= method.stats["n_bank"] <= 50


def test_patchcore_rejects_bad_ratios():
    with pytest.raises(ValueError):
        PatchCore(sampling_ratio=0.0)
    with pytest.raises(ValueError):
        PatchCore(coreset_ratio=1.5)


def test_padim_one_shot_is_flagged_singular_but_still_scores():
    torch.manual_seed(0)
    method = PaDiM(embed_dim=8).fit([torch.randn(6, 16)])
    assert method.stats["singular"] is True
    image_scores, patch_scores = method.score(torch.randn(2, 6, 16))
    assert patch_scores.shape == (2, 6)
    assert torch.isfinite(image_scores).all()


def test_padim_flags_itself_non_singular_with_enough_images():
    torch.manual_seed(0)
    method = PaDiM(embed_dim=8).fit([torch.randn(6, 16) for _ in range(5)])
    assert method.stats["singular"] is False
    assert method.cov_inv.shape == (6, 8, 8)


def test_meanfeat_is_a_distance_floor():
    train = [torch.zeros(4, 3)]
    method = MeanFeature().fit(train)
    image_scores, _ = method.score(torch.full((1, 4, 3), 2.0))
    assert image_scores.item() == pytest.approx(2.0 * 3**0.5, abs=1e-5)


def test_build_method_dispatch_and_errors(tiny_cfg):
    assert isinstance(build_method("patchcore", tiny_cfg, "cpu", 0), PatchCore)
    assert isinstance(build_method("padim", tiny_cfg, "cpu", 0), PaDiM)
    assert isinstance(build_method("meanfeat", tiny_cfg, "cpu", 0), MeanFeature)
    with pytest.raises(ValueError):
        build_method("fastflow", tiny_cfg, "cpu", 0)
