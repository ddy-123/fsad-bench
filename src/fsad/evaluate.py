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

from fsad.data import Sample, build_index, category_group, k_shot_indices
from fsad.features import FeatureExtractor
from fsad.methods import aggregate_image_scores, build_method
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


def _relative(path: Path, root: Path | None) -> str:
    if root is None:
        return str(path)
    try:
        return str(Path(path).relative_to(root))
    except ValueError:
        return str(path)


def defect_type_rows(
    category: str,
    group: str,
    method_name: str,
    shots: str,
    seed: int,
    samples: list[Sample],
    scores: np.ndarray,
    labels: np.ndarray,
) -> list[dict]:
    """One-vs-normal AUROC for every defect type of a category.

    A category-level AUROC cannot tell "the model misses scratches" from "the
    model misses stains": the two are averaged together. Splitting by defect type
    is what turns a score into an attribution.
    """
    rows: list[dict] = []
    normal = labels == 0
    if not normal.any():
        return rows
    defect_names = sorted({s.defect for s in samples if s.label == 1})
    for defect in defect_names:
        is_defect = np.array([s.label == 1 and s.defect == defect for s in samples], dtype=bool)
        if not is_defect.any():
            continue
        selected = is_defect | normal
        rows.append(
            {
                "category": category,
                "group": group,
                "method": method_name,
                "shots": shots,
                "seed": seed,
                "defect": defect,
                "n_defect": int(is_defect.sum()),
                "n_normal": int(normal.sum()),
                "image_auroc": auroc(scores[selected], is_defect[selected]),
            }
        )
    return rows


def badcase_rows(
    category: str,
    group: str,
    method_name: str,
    shots: str,
    seed: int,
    samples: list[Sample],
    scores: np.ndarray,
    labels: np.ndarray,
    maps: np.ndarray,
    masks: np.ndarray,
    root: Path | None = None,
    fpr: float = 0.05,
    cap: int = 10,
) -> list[dict]:
    """The images that fail at a fixed-FPR operating point, with pixel diagnostics.

    Two thresholds are used on purpose and they are not the same thing:

    * ``image_threshold`` is the 95th percentile of **normal image scores** -- it
      decides which images are called defects, and therefore which cases are FP/FN.
    * ``pixel_threshold`` is the 95th percentile of **normal image pixels** -- it
      is the only dimensionally consistent way to ask "was the defect region
      actually hot, or did the image score just get diluted by the background".
      Comparing a pixel map against an image-level threshold would be a category error.

    Hence ``mask_hit_rate``: a missed defect whose mask is mostly above the pixel
    threshold is a *scoring/aggregation* failure, not a *feature* failure. That
    distinction is the whole point of exporting the file.
    """
    normal = labels == 0
    if not normal.any() or not (labels == 1).any():
        return []
    image_thr = float(np.quantile(scores[normal], 1.0 - fpr))
    pixel_thr = float(np.quantile(maps[normal], 1.0 - fpr))

    fps = np.where(normal & (scores >= image_thr))[0]
    fns = np.where(~normal & (scores < image_thr))[0]
    # most confident mistakes first -- they are the ones worth looking at
    fps = fps[np.argsort(-scores[fps])][:cap]
    fns = fns[np.argsort(scores[fns])][:cap]

    rows: list[dict] = []
    for idx, kind in [(int(i), "FP") for i in fps] + [(int(i), "FN") for i in fns]:
        mask = masks[idx]
        row = {
            "category": category,
            "group": group,
            "method": method_name,
            "shots": shots,
            "seed": seed,
            "error": kind,
            "image": _relative(samples[idx].path, root),
            "defect": samples[idx].defect,
            "score": round(float(scores[idx]), 6),
            "image_threshold": round(image_thr, 6),
            "pixel_threshold": round(pixel_thr, 6),
            "false_area": round(float((maps[idx][~mask] >= pixel_thr).mean()), 4)
            if (~mask).any()
            else float("nan"),
            "mask_hit_rate": round(float((maps[idx][mask] >= pixel_thr).mean()), 4)
            if mask.any()
            else float("nan"),
        }
        rows.append(row)
    return rows



def run_sweep(
    cfg,
    out_csv: str | Path,
    categories: list[str] | None = None,
    methods: list[str] | None = None,
    shots: list | None = None,
    seeds: list[int] | None = None,
    limit_test: int = 0,
    verbose: bool = True,
    defect_csv: str | Path | None = None,
    badcase_csv: str | Path | None = None,
    badcase_cap: int = 10,
) -> list[dict]:
    """Execute the full grid and write one CSV row per (category, method, shots, seed).

    Optionally also writes the two attribution artefacts:
    ``defect_csv``  -- one-vs-normal AUROC per defect type;
    ``badcase_csv`` -- false positives / false negatives at a fixed-FPR point.
    """
    device = resolve_device(cfg.get("eval.device", "auto"))
    root = Path(cfg.get("data.root"))
    image_size = int(cfg.get("data.image_size", 256))
    batch_size = int(cfg.get("model.batch_size", 8))
    smooth_sigma = float(cfg.get("eval.pixel_smooth_sigma", 4.0))
    want_pro = bool(cfg.get("eval.pro", False))
    group_overrides = cfg.get("eval.groups") or {}
    agg_mode = str(cfg.get("eval.image_agg", "max"))
    agg_frac = float(cfg.get("eval.image_agg_frac", 0.01))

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
    defect_all: list[dict] = []
    badcase_all: list[dict] = []
    for category in categories:
        try:
            index = build_index(root, category)
        except FileNotFoundError as exc:
            print(f"[fsad] skip {category}: {exc}", flush=True)
            continue

        group = category_group(category, group_overrides)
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
                        _, patch_scores = method.score(test_feats)
                        # Image score is a protocol-level aggregation over the patch
                        # map, applied the same way to all three methods, so a
                        # difference between methods cannot come from a different
                        # read-out rule.
                        image_scores = aggregate_image_scores(
                            patch_scores.detach(), mode=agg_mode, frac=agg_frac
                        )
                    if device.type == "cuda":
                        torch.cuda.synchronize()

                    scores_np = image_scores.detach().cpu().numpy().astype(np.float64)
                    maps = patch_scores_to_maps(patch_scores.detach(), image_size, smooth_sigma)

                    row = {
                        "category": category,
                        "method": method_name,
                        "shots": _fmt_k(k),
                        "seed": seed,
                        "image_agg": agg_mode,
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

                    shots_label = row["shots"]
                    if defect_csv is not None:
                        defect_all.extend(
                            defect_type_rows(
                                category,
                                group,
                                method_name,
                                shots_label,
                                seed,
                                test_samples,
                                scores_np,
                                labels,
                            )
                        )
                    if badcase_csv is not None:
                        badcase_all.extend(
                            badcase_rows(
                                category,
                                group,
                                method_name,
                                shots_label,
                                seed,
                                test_samples,
                                scores_np,
                                labels,
                                maps,
                                masks,
                                root=root,
                                cap=badcase_cap,
                            )
                        )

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
    if defect_csv is not None:
        _write_csv(defect_all, defect_csv)
    if badcase_csv is not None:
        _write_csv(badcase_all, badcase_csv)
    if verbose:
        print(f"[fsad] wrote {len(rows)} rows -> {out_csv}", flush=True)
        if defect_csv is not None:
            print(f"[fsad] wrote {len(defect_all)} defect-type rows -> {defect_csv}", flush=True)
        if badcase_csv is not None:
            print(f"[fsad] wrote {len(badcase_all)} bad cases -> {badcase_csv}", flush=True)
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
