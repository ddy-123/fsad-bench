"""Small shared helpers: stable seeding, device selection, image IO, timing."""

from __future__ import annotations

import hashlib
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_from(*parts: object) -> int:
    """Derive a stable 32-bit seed from arbitrary parts.

    Used so that a k-shot subset depends only on
    (category, k, seed) -- never on dict ordering, file mtimes or hash randomisation.
    """
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**32 - 1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(spec: str | torch.device | None = "auto") -> torch.device:
    if isinstance(spec, torch.device):
        return spec
    if spec in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def load_image(path: str | Path, size: int) -> Image.Image:
    """Open as RGB and resize to (size, size)."""
    with Image.open(path) as im:
        return im.convert("RGB").resize((size, size), Image.BILINEAR)


def load_mask(path: str | Path, size: int) -> np.ndarray:
    """Open a ground-truth mask, resize with NEAREST, return bool (H, W)."""
    with Image.open(path) as im:
        mask = im.convert("L").resize((size, size), Image.NEAREST)
    return np.asarray(mask, dtype=np.uint8) > 0


def image_to_tensor(im: Image.Image) -> torch.Tensor:
    """PIL RGB -> normalised float32 CHW tensor."""
    arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


class Timer:
    """Context manager returning elapsed milliseconds in ``.ms``."""

    def __init__(self) -> None:
        self.ms = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.ms = (time.perf_counter() - self._t0) * 1000.0


def human_mb(num_bytes: float) -> float:
    return round(num_bytes / (1024**2), 1)


def peak_gpu_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return human_mb(torch.cuda.max_memory_allocated(device))
    return float("nan")


def reset_gpu_peak(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
