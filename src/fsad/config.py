"""Config loading.

A run must be fully described by (config file + CLI overrides), so the config is
a plain nested dict with a small dotted-path accessor, deep-merged over DEFAULTS.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "data": {
        "root": "data/mvtec",
        "categories": ["bottle", "metal_nut", "screw", "transistor", "grid"],
        "image_size": 256,
    },
    "model": {
        "backbone": "wide_resnet50_2",
        "layers": ["layer2", "layer3"],
        "pretrained": True,
        "patch_size": 3,
        # Pinned so that `pretrained: false` is still reproducible: a randomly
        # initialised backbone would otherwise differ on every process start and
        # silently break the benchmark's central claim.
        "init_seed": 0,
        "max_train_patches": 500_000,
        "batch_size": 8,
    },
    "eval": {
        "methods": ["patchcore", "padim", "meanfeat"],
        "shots": [1, 2, 4, 8, 16, "all"],
        "seeds": [0, 1, 2],
        "device": "auto",
        "pro": False,
        # PatchCore's published pixel metrics Gaussian-filter the upsampled map;
        # sigma=0 keeps the raw blocky map (use it to see the difference).
        "pixel_smooth_sigma": 4.0,
        # category -> texture/object. MVTec's split is built into data.py;
        # override here for a custom dataset so the group table is not all
        # "unmapped".
        "groups": {},
    },
    "patchcore": {"sampling_ratio": 0.1, "coreset_ratio": 0.01},
    "padim": {"embed_dim": 100, "eps": 0.01},
    "bench": {
        "device": "auto",
        "warmup": 5,
        "iters": 20,
        "batch_sizes": [1, 8, 32],
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


class Config:
    """Nested-dict config with ``cfg.get("eval.shots")`` access."""

    def __init__(self, data: dict[str, Any] | None = None):
        self._d = deep_merge(DEFAULTS, data or {})

    def get(self, path: str, default: Any = None) -> Any:
        cur: Any = self._d
        for part in path.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def set(self, path: str, value: Any) -> None:
        parts = path.split(".")
        cur = self._d
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = value

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._d)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self._d, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return path

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Config({yaml.safe_dump(self._d, sort_keys=False).strip()})"


def load(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Load a YAML config, if any, on top of DEFAULTS, then apply flattened overrides.

    ``overrides`` uses dotted keys, e.g. ``{"eval.seeds": [0]}``.
    """
    raw: dict[str, Any] = {}
    if path is not None:
        text = Path(path).read_text(encoding="utf-8")
        raw = yaml.safe_load(text) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"config root must be a mapping: {path}")
    cfg = Config(raw)
    for key, value in (overrides or {}).items():
        if value is not None:
            cfg.set(key, value)
    return cfg
