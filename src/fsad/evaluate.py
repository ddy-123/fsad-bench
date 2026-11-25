"""Sweep driver: category x method x shots x seed -> one row of results.

Everything that could make a number irreproducible is pinned here:
the k-shot subset (pure function of category/k/seed), the coreset seed, the
resize rule, and the smoothing applied before pixel metrics.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fsad.data import Sample, build_index, k_shot_indices
from fsad.features import FeatureExtractor
from fsad.methods import build_method
from fsad.metrics import auroc, pixel_auroc, pro_score, tpr_at_fpr
from fsad.utils import (
    Timer,
    human_mb,
    image_to_tensor,
    load_image,
    load_mask,
    peak_gpu_mb,
    reset_gpu_peak,
    resolve_device,
    set_seed,
)


def build_extractor(cfg, device: torch.device) -> FeatureExtractor:
    # Pin the RNG *before* construction. With `pretrained: false` the backbone is
    # randomly initialised, so without this every run would silently use a
    # different network and the same config would produce different numbers.
    set_seed(int(cfg.get("model.init_seed", 0)))
    extractor = FeatureExtractor(
        backbone=cfg.get("model.backbone", "wide_resnet50_2"),
        layers=tuple(cfg.get("model.layers", ["layer2", "layer3"])),
        pretrained=bool(cfg.get("model.pretrained", True)),
        patch_size=int(cfg.get("model.patch_size", 3)),
    ).to(device)
    extractor.warmup(int(cfg.get("data.image_size", 256)), device)
    return extractor


@torch.no_grad()
def extract_features(
    extractor: FeatureExtractor,
    samples: list[Sample],
    image_size: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.float16,
    label: str = "",
) -> torch.Tensor:
    """``-> (N, P, D)`` patch descriptors, cast to ``dtype`` and kept on CPU."""
    if not samples:
        raise ValueError("no samples to extract")
    chunks: list[torch.Tensor] = []
    n = len(samples)
    for start in range(0, n, batch_size):
        batch = samples[start : start + batch_size]
        images = torch.stack([image_to_tensor(load_image(s.path, image_size)) for s in batch]).to(device)
        patches = extractor.patches(images)  # (B, P, D)
        chunks.append(patches.to("cpu", dtype=dtype))
        if label and (start // batch_size) % 10 == 0:
            print(f"  [{label}] {min(start + batch_size, n)}/{n}", flush=True)
    return torch.cat(chunks, dim=0)


def load_masks(samples: list[Sample], image_size: int) -> np.ndarray:
    """``-> (N, S, S)`` bool; normal images get an all-False mask."""
    out = np.zeros((len(samples), image_size, image_size), dtype=bool)
    for i, sample in enumerate(samples):
        if sample.label == 1 and sample.mask is not None:
            out[i] = load_mask(sample.mask, image_size)
    return out


def patch_scores_to_maps(
    patch_scores: torch.Tensor, image_size: int, sigma: float = 4.0
) -> np.ndarray:
    """Upsample the patch grid to image resolution and optionally blur it.

    PatchCore's published pixel metrics apply a Gaussian filter to the upsampled
    map; without it, 32x32 blockiness dominates the pixel AUROC.
    """
    n, p = patch_scores.shape
    side = int(round(math.sqrt(p)))
    if side * side != p:
        raise ValueError(f"patch count {p} is not a square grid; square inputs are required")
    maps = patch_scores.float().view(n, 1, side, side)
    maps = F.interpolate(maps, size=(image_size, image_size), mode="bilinear", align_corners=False)
    arr = maps.squeeze(1).cpu().numpy().astype(np.float32)
    if sigma and sigma > 0:
        from scipy.ndimage import gaussian_filter

        arr = np.stack([gaussian_filter(a, sigma=float(sigma)) for a in arr])
    return arr


def subsample_balanced(samples: list[Sample], limit: int) -> list[Sample]:
    """Keep at most ``limit`` test images while preserving normal/defect balance."""
    if limit <= 0 or len(samples) <= limit:
        return samples
    normal = [s for s in samples if s.label == 0]
    defect = [s for s in samples if s.label == 1]
    half = max(1, limit // 2)
    picked = normal[:half] + defect[: max(1, limit - len(normal[:half]))]
    return sorted(picked, key=lambda s: (s.label, s.path.name))


def _fmt_k(k) -> str:
    return "all" if k is None or (isinstance(k, str) and str(k).lower() == "all") else str(k)


def run_sweep(
    cfg,
    out_csv: str | Path,
    categories: list[str] | None = None,
    methods: list[str] | None = None,
    shots: list | None = None,
    seeds: list[int] | None = None,
    limit_test: int = 0,
    verbose: bool = True,
) -> list[dict]:
    """Execute the full grid and write one CSV row per (category, method, shots, seed)."""
    device = resolve_device(cfg.get("eval.device", "auto"))
    root = Path(cfg.get("data.root"))
    image_size = int(cfg.get("data.image_size", 256))
    batch_size = int(cfg.get("model.batch_size", 8))
    smooth_sigma = float(cfg.get("eval.pixel_smooth_sigma", 4.0))
    want_pro = bool(cfg.get("eval.pro", False))

    categories = categories or list(cfg.get("data.categories"))
    methods = methods or list(cfg.get("eval.methods"))
    shots = shots if shots is not None else list(cfg.get("eval.shots"))
    seeds = seeds if seeds is not None else list(cfg.get("eval.seeds"))

    if verbose:
        print(
            f"[fsad] device={device} image_size={image_size} "
            f"categories={categories} methods={methods} shots={shots} seeds={seeds}",
            flush=True,
        )

    extractor = build_extractor(cfg, device)
    if verbose:
        print(f"[fsad] extractor: {extractor.describe()}", flush=True)

    rows: list[dict] = []
    for category in categories:
        try:
            index = build_index(root, category)
        except FileNotFoundError as exc:
            print(f"[fsad] skip {category}: {exc}", flush=True)
            continue

        test_samples = subsample_balanced(index.test, limit_test)
        if not index.train_good or not test_samples:
            print(f"[fsad] skip {category}: empty train or test split", flush=True)
            continue

        if verbose:
            print(
                f"[fsad] {category}: {len(index.train_good)} normal train, "
                f"{len(test_samples)} test ({sum(s.label for s in test_samples)} defective)",
                flush=True,
            )

        train_feats = extract_features(
            extractor, index.train_good, image_size, batch_size, device, label=f"{category}/train"
        )
        test_feats = extract_features(
            extractor, test_samples, image_size, batch_size, device, label=f"{category}/test"
        )
        labels = np.array([s.label for s in test_samples], dtype=np.int64)
        masks = load_masks(test_samples, image_size)

        for method_name in methods:
            for k in shots:
                for seed in seeds:
                    set_seed(seed)
                    chosen = k_shot_indices(len(index.train_good), k, category, seed)
                    train_sub = [train_feats[i] for i in chosen]

                    method = build_method(method_name, cfg, device, seed)
                    reset_gpu_peak(device)
                    with Timer() as fit_timer:
                        method.fit(train_sub)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    with Timer() as score_timer:
                        image_scores, patch_scores = method.score(test_feats)
                    if device.type == "cuda":
                        torch.cuda.synchronize()

                    scores_np = image_scores.detach().cpu().numpy().astype(np.float64)
                    maps = patch_scores_to_maps(patch_scores.detach(), image_size, smooth_sigma)

                    row = {
                        "category": category,
                        "method": method_name,
                        "shots": _fmt_k(k),
                        "seed": seed,
                        "n_train_used": len(chosen),
                        "n_test": len(test_samples),
                        "n_test_defect": int(labels.sum()),
                        "image_auroc": auroc(scores_np, labels),
                        "pixel_auroc": pixel_auroc(maps, masks),
                        "tpr_at_fpr5": tpr_at_fpr(scores_np, labels, 0.05),
                        "pro": pro_score(maps, masks) if want_pro else float("nan"),
                        "fit_ms": round(fit_timer.ms, 1),
                        "score_ms": round(score_timer.ms, 1),
                        "ms_per_image": round(score_timer.ms / max(len(test_samples), 1), 2),
                        "peak_gpu_mb": peak_gpu_mb(device),
                        **{f"m_{key}": value for key, value in method.describe().items() if key != "method"},
                    }
                    rows.append(row)
                    if verbose:
                        print(
                            f"  {category:>12} {method_name:>9} k={row['shots']:>3} seed={seed} "
                            f"iAUROC={row['image_auroc']:.4f} pAUROC={row['pixel_auroc']:.4f} "
                            f"tpr@fpr5={row['tpr_at_fpr5']:.4f} "
                            f"({row['ms_per_image']:.1f} ms/img)",
                            flush=True,
                        )

        del train_feats, test_feats
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _write_csv(rows, out_csv)
    if verbose:
        print(f"[fsad] wrote {len(rows)} rows -> {out_csv}", flush=True)
    return rows


def _write_csv(rows: list[dict], out_csv: str | Path) -> Path | None:
    if not rows:
        return None
    import pandas as pd

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8")
    return out_csv


def summarise(rows: list[dict]) -> str:
    """Human-readable one-shot summary (used by `fsad eval` at the end)."""
    if not rows:
        return "no rows"
    import pandas as pd

    df = pd.DataFrame(rows)
    wide = (
        df.groupby(["method", "shots"], sort=False)["image_auroc"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    n_cat = df["category"].nunique()
    n_seed = df["seed"].nunique()
    lines = [f"image AUROC by method x shots (mean +- std over {n_cat} categories x {n_seed} seeds)"]
    for _, r in wide.iterrows():
        lines.append(f"  {r['method']:>9} k={r['shots']:>3}  {r['mean']:.4f} +- {r['std']:.4f}  (n={int(r['count'])})")
    return "\n".join(lines)


def wall_time() -> float:  # pragma: no cover - convenience
    return time.perf_counter()
