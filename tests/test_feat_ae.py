"""The feature-space autoencoder (EfficientAD's AE branch) must be runnable and honest."""

from __future__ import annotations

import torch

from fsad.methods import FeatureAutoEncoder, build_method


def _patches(n: int = 6, p: int = 16, d: int = 32, seed: int = 0) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randn(n, p, d).half()


def test_fit_and_score_shapes():
    patches = _patches()
    method = FeatureAutoEncoder(latent=8, steps=20, batch_size=64).fit(list(patches))
    image_scores, patch_scores = method.score(patches)
    assert patch_scores.shape == (6, 16)
    assert image_scores.shape == (6,)
    # image score is the max over patches, as for every other method
    assert torch.allclose(image_scores, patch_scores.max(dim=1).values)


def test_training_actually_reduces_the_reconstruction_error():
    patches = _patches(n=8)
    method = FeatureAutoEncoder(latent=8, steps=60, batch_size=128).fit(list(patches))
    assert method.stats["loss_last"] < method.stats["loss_first"], method.stats


def test_same_seed_gives_identical_scores_and_different_seed_does_not():
    patches = _patches()
    a = FeatureAutoEncoder(latent=8, steps=30, seed=0).fit(list(patches))
    b = FeatureAutoEncoder(latent=8, steps=30, seed=0).fit(list(patches))
    c = FeatureAutoEncoder(latent=8, steps=30, seed=1).fit(list(patches))
    sa, _ = a.score(patches)
    sb, _ = b.score(patches)
    sc, _ = c.score(patches)
    assert torch.equal(sa, sb)
    assert not torch.equal(sa, sc)


def test_it_runs_with_a_single_training_image():
    """k=1 must not crash -- it is expected to be bad, not to be impossible."""
    one = _patches(n=1)
    method = FeatureAutoEncoder(latent=4, steps=10).fit([one[0]])
    scores, patch_scores = method.score(one)
    assert patch_scores.shape == (1, 16)
    assert torch.isfinite(scores).all()


def test_patch_cap_is_recorded_and_respected():
    patches = _patches(n=4, p=100, d=16)
    method = FeatureAutoEncoder(latent=4, steps=5, max_train_patches=50).fit(list(patches))
    assert method.stats["n_patches_total"] == 400
    assert method.stats["n_patches_trained"] == 50


def test_it_is_reachable_from_the_config():
    class Cfg:
        def get(self, key, default=None):
            table = {"feat_ae.latent": 16, "feat_ae.steps": 5}
            return table.get(key, default)

    method = build_method("feat_ae", Cfg(), "cpu", seed=0)
    assert isinstance(method, FeatureAutoEncoder)
    assert method.latent == 16 and method.steps == 5
