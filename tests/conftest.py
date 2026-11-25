"""Shared fixtures: a tiny MVTec-layout dataset and a CPU-only config."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from fsad.config import load

CATEGORY = "widget"


def _png(path, seed: int, size: int = 32) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(path)


def make_fake_dataset(root, category: str = CATEGORY, n_train: int = 8, n_normal: int = 4, n_defect: int = 4):
    """Write a miniature dataset that follows the MVTec folder layout."""
    cat = root / category
    for i in range(n_train):
        _png(cat / "train" / "good" / f"{i:03d}.png", i)
    for i in range(n_normal):
        _png(cat / "test" / "good" / f"n{i:03d}.png", 100 + i)
    for i in range(n_defect):
        _png(cat / "test" / "crack" / f"d{i:03d}.png", 200 + i)
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[8:16, 8:16] = 255
        out = cat / "ground_truth" / "crack" / f"d{i:03d}_mask.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(out)
    return root


@pytest.fixture
def dataset(tmp_path):
    return make_fake_dataset(tmp_path / "mvtec")


@pytest.fixture
def tiny_cfg(dataset):
    return load(
        None,
        overrides={
            "data.root": str(dataset),
            "data.categories": [CATEGORY],
            "data.image_size": 64,
            "model.backbone": "resnet18",
            "model.pretrained": False,
            "model.batch_size": 4,
            "eval.methods": ["patchcore", "padim", "meanfeat"],
            "eval.shots": [1, "all"],
            "eval.seeds": [0],
            "eval.device": "cpu",
            "eval.pixel_smooth_sigma": 0.0,
            "patchcore.sampling_ratio": 0.5,
            "patchcore.coreset_ratio": 0.1,
            "padim.embed_dim": 16,
            "bench.device": "cpu",
            "bench.warmup": 1,
            "bench.iters": 1,
            "bench.batch_sizes": [1],
        },
    )
