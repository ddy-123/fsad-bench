"""Metrics.

Deliberate choices, because these decide whether a reported number means anything:

* AUROC is threshold-free, so it cannot answer "what does it cost at 1% false
  alarms". We therefore also report TPR@FPR, which is what a line engineer asks.
* AUROC is computed rank-based with explicit average ranks for ties; quantised
  anomaly maps produce many ties and get_roc_auc_score-style shortcuts drift.
* Pixel AUROC pools every pixel of the category, so a large defect contributes
  more than a small one. PRO (per-region overlap) is provided to counter that,
  because on a line a 40 px scratch matters as much as a 4000 px dent.
"""

from __future__ import annotations

import numpy as np


def _as_1d(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=np.float32).ravel()
    y = np.asarray(labels).ravel()
    if y.dtype != bool:
        y = y.astype(bool)
    if s.size != y.size:
        raise ValueError(f"scores/labels length mismatch: {s.size} vs {y.size}")
    return s, y


def auroc(scores, labels) -> float:
    """Rank-based ROC AUC with average ranks for ties (Mann-Whitney U)."""
    s, y = _as_1d(scores, labels)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    # 1-based ranks of a tied block run from cum-count+1 to cum; average them.
    avg_rank = (cum - counts + 1 + cum) / 2.0
    ranks = avg_rank[inverse]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def tpr_at_fpr(scores, labels, fpr: float = 0.05) -> float:
    """Recall achievable when the threshold is set to allow ``fpr`` false alarms.

    This is the number to quote next to a fixed-FPR operating point; AUROC alone
    hides it.
    """
    s, y = _as_1d(scores, labels)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    threshold = float(np.quantile(s[~y], 1.0 - fpr))
    return float((s[y] >= threshold).mean())


def pr_auc_rare_positive(scores, labels, fpr: float = 0.05) -> float:
    """Alias kept for readability in reports: TPR at a fixed FPR budget."""
    return tpr_at_fpr(scores, labels, fpr=fpr)


def pro_score(
    anomaly_maps: np.ndarray,
    gt_masks: np.ndarray,
    fpr_limit: float = 0.3,
    num_thresholds: int = 50,
) -> float:
    """Per-region overlap area under the PRO curve, normalised by ``fpr_limit``.

    Each connected defect region contributes equally (overlap = |pred & region| /
    |region|), then the mean over regions is integrated against the pixel-level
    false-positive rate up to ``fpr_limit`` -- the standard PRO protocol.

    Normal (defect-free) images contribute to the FPR axis only. They are not
    averaged into the overlap, otherwise PRO would be diluted by the
    normal/defect ratio of the test split and could never approach 1.

    Args:
        anomaly_maps: ``(N, H, W)`` float, higher = more anomalous.
        gt_masks: ``(N, H, W)`` bool.
    """
    from scipy import ndimage

    maps = np.asarray(anomaly_maps, dtype=np.float32)
    masks = np.asarray(gt_masks).astype(bool)
    if maps.shape != masks.shape:
        raise ValueError(f"shape mismatch: {maps.shape} vs {masks.shape}")

    n = maps.shape[0]
    hi, lo = float(maps.max()), float(maps.min())
    if not np.isfinite(hi - lo) or hi - lo <= 0:
        return float("nan")
    thresholds = np.linspace(hi, lo, num_thresholds, dtype=np.float32)

    overlap_sum = np.zeros(num_thresholds, dtype=np.float64)
    fp_sum = np.zeros(num_thresholds, dtype=np.float64)
    normal_pixels = 0
    defect_images = 0

    for i in range(n):
        mask = masks[i]
        labels, n_regions = ndimage.label(mask)
        areas = np.bincount(labels.ravel())[1:] if n_regions else np.empty(0)
        normal_pixels += int((~mask).sum())
        if n_regions:
            defect_images += 1
        for t, thr in enumerate(thresholds):
            pred = maps[i] >= thr
            fp_sum[t] += int(np.count_nonzero(pred & ~mask))
            if n_regions:
                inter = np.bincount(labels[pred], minlength=n_regions + 1)[1:]
                overlap_sum[t] += float((inter / areas).mean())
    if normal_pixels == 0 or defect_images == 0:
        return float("nan")

    fpr = fp_sum / normal_pixels
    per_image_overlap = overlap_sum / defect_images

    order = np.argsort(fpr)
    fpr_sorted = fpr[order]
    ov_sorted = per_image_overlap[order]
    keep = fpr_sorted <= fpr_limit
    if keep.sum() < 2:
        return float("nan")
    return float(np.trapezoid(ov_sorted[keep], fpr_sorted[keep]) / fpr_limit)


def pixel_auroc(patch_scores: np.ndarray, masks: np.ndarray) -> float:
    """Pooled pixel-level AUROC over a whole category."""
    return auroc(np.asarray(patch_scores, dtype=np.float32).ravel(), np.asarray(masks).ravel())
