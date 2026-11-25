"""Feature extractor contract: shapes, grids, guard rails."""

from __future__ import annotations

import pytest
import torch

from fsad.features import FeatureExtractor


@pytest.fixture(scope="module")
def extractor():
    ex = FeatureExtractor(backbone="resnet18", pretrained=False, patch_size=3)
    ex.warmup(64)
    return ex


def test_patch_grid_matches_backbone_strides(extractor):
    # 64px input, stride-8 stage -> 8x8 = 64 patches
    assert extractor.grid == (8, 8)
    assert extractor.num_patches == 64
    # resnet18 layer2 (128) + layer3 (256)
    assert extractor.out_channels == 384


def test_forward_returns_dense_map_and_patches_flattens_it(extractor):
    x = torch.randn(2, 3, 64, 64)
    feat = extractor(x)
    assert feat.shape == (2, 384, 8, 8)
    patches = extractor.patches(x)
    assert patches.shape == (2, 64, 384)
    assert torch.allclose(patches[0, 0], feat[0, :, 0, 0])


def test_parameters_are_frozen(extractor):
    assert all(not p.requires_grad for p in extractor.parameters())
    assert not extractor.training


def test_patch_size_must_be_odd():
    with pytest.raises(ValueError):
        FeatureExtractor(backbone="resnet18", pretrained=False, patch_size=4)


def test_unknown_layer_rejected():
    with pytest.raises(ValueError):
        FeatureExtractor(backbone="resnet18", pretrained=False, layers=("layer5",))


def test_unknown_backbone_rejected():
    with pytest.raises(ValueError):
        FeatureExtractor(backbone="vgg16", pretrained=False)


def test_patch_size_one_disables_local_averaging():
    ex = FeatureExtractor(backbone="resnet18", pretrained=False, patch_size=1)
    ex.warmup(64)
    assert ex.grid == (8, 8)
