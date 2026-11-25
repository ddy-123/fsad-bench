"""Generate a small synthetic dataset in the MVTec folder layout.

Why this exists: MVTec AD needs a registration form, so nobody can verify that a
clone of this repository even runs before downloading 4.9 GB and accepting a
licence. This script produces a few hundred textured "parts" with painted
defects, in the exact layout the loader expects, so `check -> eval -> report`
can be exercised in about a minute.

The numbers it produces say nothing about real inspection performance. It is a
pipeline smoke test, nothing more.

    python scripts/make_demo_dataset.py --out data/demo
    python -m fsad --config configs/demo_synthetic.yaml check
    python -m fsad --config configs/demo_synthetic.yaml eval
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

DEFECTS = ("scratch", "hole", "stain")
BASE_COLOURS = {
    "demo_metal": (150, 152, 158),
    "demo_fabric": (110, 90, 80),
}


def _texture(rng: np.random.Generator, size: int, base: tuple[int, int, int]) -> np.ndarray:
    """Low-frequency mottling + fine grain, so patches are not identical."""
    coarse = rng.normal(0.0, 1.0, (size // 8 + 2, size // 8 + 2, 3))
    coarse = np.clip((coarse * 0.35 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    smooth = np.asarray(
        Image.fromarray(coarse).resize((size, size), Image.BICUBIC), dtype=np.float64
    )
    img = 0.65 * smooth + 0.35 * np.asarray(base, dtype=np.float64)
    img += rng.normal(0.0, 5.0, (size, size, 3))
    return np.clip(img, 0.0, 255.0)


def _paint_defect(
    rng: np.random.Generator, img: np.ndarray, kind: str
) -> tuple[np.ndarray, np.ndarray]:
    size = img.shape[0]
    mask = np.zeros((size, size), dtype=bool)
    cy, cx = (int(v) for v in rng.integers(size // 4, 3 * size // 4, 2))
    radius = int(rng.integers(max(2, size // 14), max(3, size // 8)))
    yy, xx = np.ogrid[:size, :size]

    if kind == "hole":
        blob = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius**2
        img[blob] = img[blob] * 0.12
    elif kind == "scratch":
        blob = (np.abs(yy - cy) <= max(1, size // 64)) & (np.abs(xx - cx) <= radius * 3)
        img[blob] = np.array([235.0, 55.0, 55.0])
    else:  # stain
        blob = (yy - cy) ** 2 + (xx - cx) ** 2 <= (radius * 1.6) ** 2
        img[blob] = img[blob] * 0.45 + np.array([205.0, 200.0, 120.0]) * 0.55
        # soft edge so the anomaly map is not a perfect step function
        alpha = np.clip(1.0 - np.hypot(yy - cy, xx - cx) / (radius * 1.9), 0.0, 1.0) * 0.15
        img = img * (1.0 - alpha[..., None]) + img * alpha[..., None]
    mask |= blob
    return img, mask


def _save(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path)


def build(
    out: Path,
    categories: list[str],
    size: int,
    n_train: int,
    n_test_good: int,
    n_per_defect: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    for category in categories:
        base = BASE_COLOURS.get(category, (130, 130, 130))
        cat = out / category
        for i in range(n_train):
            _save(cat / "train" / "good" / f"train_{i:03d}.png", _texture(rng, size, base))
        for i in range(n_test_good):
            _save(cat / "test" / "good" / f"good_{i:03d}.png", _texture(rng, size, base))
        for kind in DEFECTS:
            for i in range(n_per_defect):
                img, mask = _paint_defect(rng, _texture(rng, size, base), kind)
                _save(cat / "test" / kind / f"{kind}_{i:03d}.png", img)
                _save(cat / "ground_truth" / kind / f"{kind}_{i:03d}_mask.png", mask * 255)
        print(f"  {category}: {n_train} train / {n_test_good + len(DEFECTS) * n_per_defect} test")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/demo")
    parser.add_argument("--categories", nargs="+", default=["demo_metal", "demo_fabric"])
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--n-train", type=int, default=24)
    parser.add_argument("--n-test-good", type=int, default=12)
    parser.add_argument("--n-per-defect", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out)
    print(f"writing synthetic dataset -> {out}")
    build(
        out,
        args.categories,
        args.size,
        args.n_train,
        args.n_test_good,
        args.n_per_defect,
        args.seed,
    )
    print("next: python -m fsad --config configs/demo_synthetic.yaml check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
