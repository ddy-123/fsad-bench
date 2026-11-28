"""Anomaly-detection methods, implemented from scratch.

Three methods, all trained on normal images only ("few-shot cold start"):
  * :class:`PatchCore` -- non-parametric nearest-neighbour memory bank with a
    greedy k-center coreset. Works with a single normal image.
  * :class:`PaDiM`     -- per-position multivariate Gaussian, Mahalanobis score.
    Needs more than one image to estimate a covariance.
  * :class:`MeanFeature` -- floor baseline: L2 distance to the global mean patch.

Nothing here imports anomalib on purpose: the point of the project is that the
feature-level and coreset-level choices are visible and attributable, which a
library call hides.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn

from fsad.utils import human_mb, seed_from

PIXEL_CHUNK_ELEMS = 5e7  # caps the (queries x bank) distance matrix at ~200 MB fp32


# --------------------------------------------------------------------------
# shared primitives
# --------------------------------------------------------------------------
@torch.no_grad()
def pairwise_min_dist(queries: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    """For every query patch, distance to its nearest bank patch.

    Args:
        queries: ``(N, P, D)``
        bank: ``(M, D)``
    Returns:
        ``(N, P)`` squared Euclidean distances (PatchCore's published score).
    """
    if queries.dim() != 3:
        raise ValueError(f"queries must be (N, P, D), got {tuple(queries.shape)}")
    n, p, d = queries.shape
    m = bank.shape[0]
    per_chunk = max(1, min(n, int(PIXEL_CHUNK_ELEMS // max(p * m, 1))))
    out = []
    for start in range(0, n, per_chunk):
        block = queries[start : start + per_chunk].reshape(-1, d)
        # cdist returns the Euclidean norm; PatchCore scores with the *squared*
        # distance. Squaring also removes the ~1e-3 cancellation noise that the
        # matmul-based cdist leaves on exact matches, so identical patches score 0.
        dist = torch.cdist(block, bank)
        dist = (dist * dist).clamp_min_(0.0)
        out.append(dist.min(dim=1).values.view(-1, p))
    return torch.cat(out, dim=0)


@torch.no_grad()
def greedy_coreset(x: torch.Tensor, n_centers: int, seed: int) -> torch.Tensor:
    """Greedy k-center subset selection (the coreset step of PatchCore).

    Iteratively adds the point whose distance to the already-chosen set is
    largest. O(n_centers * n * d) distance work, no approximation.
    """
    n = x.shape[0]
    n_centers = max(1, min(int(n_centers), n))
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    first = int(torch.randint(0, n, (1,), generator=generator).item())

    dist = torch.cdist(x, x[first].view(1, -1)).view(-1)
    chosen = torch.empty(n_centers, dtype=torch.long, device=x.device)
    chosen[0] = first
    dist[first] = float("-inf")

    for i in range(1, n_centers):
        nxt = int(torch.argmax(dist).item())
        chosen[i] = nxt
        new = torch.cdist(x, x[nxt].view(1, -1)).view(-1)
        dist = torch.minimum(dist, new)
        dist[nxt] = float("-inf")  # never reselect; also protects exact duplicates
    return chosen


def _stack_train(train_patches: Sequence[torch.Tensor], device: torch.device) -> torch.Tensor:
    """``[ (P, D) or (1, P, D) ]`` -> ``(N, P, D)`` float32 on ``device``."""
    tensors = []
    for t in train_patches:
        t = t.float().to(device)
        if t.dim() == 3:
            t = t[0]
        if t.dim() != 2:
            raise ValueError(f"expected (P, D) per image, got {tuple(t.shape)}")
        tensors.append(t)
    if not tensors:
        raise ValueError("no training patches supplied")
    if len({t.shape for t in tensors}) != 1:
        raise ValueError("all training images must share the same patch grid")
    return torch.stack(tensors, dim=0)


class BaseMethod:
    name = "base"

    def fit(self, train_patches: Sequence[torch.Tensor]) -> "BaseMethod":  # pragma: no cover
        raise NotImplementedError

    def score(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(image_scores (N,), patch_scores (N, P))``; higher = more anomalous."""
        raise NotImplementedError

    def describe(self) -> dict:  # pragma: no cover
        return {"method": self.name}


def aggregate_image_scores(
    patch_scores: torch.Tensor,
    mode: str = "max",
    frac: float = 0.01,
    k: int = 5,
) -> torch.Tensor:
    """Collapse a patch-score map into one image score.

    Aggregation is a *protocol* choice, applied identically to every method, not a
    per-method detail -- which is why it lives here and is called from
    ``evaluate.run_sweep`` rather than inside each ``score()``.

    ``max`` is the classic choice and is kept as the reference. It is also the
    least robust one: a single idiosyncratic patch decides the image score, so a
    few unusual normal images can lift the whole threshold. ``topfrac`` averages
    the highest ``frac`` of patches, which is what ``docs/RESULTS.md`` §2 reports
    as the shipped default (0.01 -> the top 1 % of the grid, 11 of 1024 patches).
    """
    if mode == "max":
        return patch_scores.max(dim=1).values
    n_patches = int(patch_scores.shape[1])
    if mode == "topfrac":
        n = max(1, int(math.ceil(float(frac) * n_patches)))
    elif mode == "topk":
        n = max(1, int(k))
    else:
        raise ValueError(f"unknown aggregation mode {mode!r}; use max, topfrac or topk")
    n = min(n, n_patches)
    return torch.sort(patch_scores, dim=1, descending=True).values[:, :n].mean(dim=1)


# --------------------------------------------------------------------------
# PatchCore
# --------------------------------------------------------------------------
class PatchCore(BaseMethod):
    name = "patchcore"

    def __init__(
        self,
        sampling_ratio: float = 0.1,
        coreset_ratio: float = 0.01,
        max_train_patches: int = 500_000,
        seed: int = 0,
        device: torch.device | str = "cpu",
    ) -> None:
        if not 0.0 < sampling_ratio <= 1.0:
            raise ValueError(f"sampling_ratio must be in (0, 1], got {sampling_ratio}")
        if not 0.0 < coreset_ratio <= 1.0:
            raise ValueError(f"coreset_ratio must be in (0, 1], got {coreset_ratio}")
        self.sampling_ratio = float(sampling_ratio)
        self.coreset_ratio = float(coreset_ratio)
        self.max_train_patches = int(max_train_patches)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.bank: torch.Tensor | None = None
        self.stats: dict = {}

    @torch.no_grad()
    def fit(self, train_patches: Sequence[torch.Tensor]) -> "PatchCore":
        # Cap and subsample on the host, then move the survivors to the device.
        # Concatenating every patch on the GPU first defeats max_train_patches
        # entirely: a 512 px grid run needs 6.2 GiB for the cat alone and dies
        # before the cap is ever applied. The RNG call sequence is unchanged, so
        # the selected patches are bit-identical to the previous implementation.
        dim = int(train_patches[0].shape[-1])
        x = torch.cat([t.float().reshape(-1, dim) for t in train_patches], dim=0)
        n_raw = x.shape[0]
        generator = torch.Generator(device="cpu").manual_seed(self.seed)

        if n_raw > self.max_train_patches:
            keep = torch.randperm(n_raw, generator=generator)[: self.max_train_patches]
            x = x[keep]
        n_capped = x.shape[0]

        if self.sampling_ratio < 1.0:
            n_keep = max(1, int(round(n_capped * self.sampling_ratio)))
            idx = torch.randperm(n_capped, generator=generator)[:n_keep]
            x = x[idx]
        n_sampled = x.shape[0]

        x = x.to(self.device)
        n_centers = max(1, int(round(n_sampled * self.coreset_ratio)))
        chosen = greedy_coreset(x, n_centers, seed_from("coreset", self.seed))
        self.bank = x[chosen].contiguous()
        x = None

        self.stats = {
            "n_patches_total": int(n_raw),
            "n_patches_capped": int(n_capped),
            "n_patches_sampled": int(n_sampled),
            "n_bank": int(self.bank.shape[0]),
            "bank_mb": human_mb(self.bank.numel() * self.bank.element_size()),
        }
        return self

    @torch.no_grad()
    def score(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.bank is None:
            raise RuntimeError("call fit() before score()")
        patch_scores = pairwise_min_dist(patches.float().to(self.device), self.bank)
        return patch_scores.max(dim=1).values, patch_scores

    def describe(self) -> dict:
        return {
            "method": self.name,
            "sampling_ratio": self.sampling_ratio,
            "coreset_ratio": self.coreset_ratio,
            **self.stats,
        }


# --------------------------------------------------------------------------
# PaDiM
# --------------------------------------------------------------------------
class PaDiM(BaseMethod):
    name = "padim"

    def __init__(
        self,
        embed_dim: int = 100,
        eps: float = 0.01,
        seed: int = 0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.embed_dim = int(embed_dim)
        self.eps = float(eps)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.mu: torch.Tensor | None = None
        self.cov_inv: torch.Tensor | None = None
        self.dims: torch.Tensor | None = None
        self.stats: dict = {}

    @torch.no_grad()
    def fit(self, train_patches: Sequence[torch.Tensor]) -> "PaDiM":
        x = _stack_train(train_patches, self.device)  # (N, P, D)
        n, p, d = x.shape

        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        k = min(self.embed_dim, d)
        dims = torch.randperm(d, generator=generator)[:k].to(x.device)
        x = x[:, :, dims]

        self.mu = x.mean(dim=0)  # (P, k)
        delta = x - self.mu.unsqueeze(0)
        # (P, k, k) covariance per patch position
        cov = torch.einsum("npd,npe->pde", delta, delta) / max(n - 1, 1)
        eye = torch.eye(k, device=x.device, dtype=x.dtype)
        cov = cov + self.eps * eye
        self.cov_inv = torch.linalg.inv(cov)
        self.dims = dims

        self.stats = {
            "n_train_images": int(n),
            "embed_dim": int(k),
            "singular": bool(n <= 1),
            "stats_mb": human_mb(
                (self.mu.numel() + self.cov_inv.numel()) * self.cov_inv.element_size()
            ),
        }
        return self

    @torch.no_grad()
    def score(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mu is None or self.cov_inv is None or self.dims is None:
            raise RuntimeError("call fit() before score()")
        x = patches.float().to(self.device)[:, :, self.dims]
        delta = x - self.mu.unsqueeze(0)  # (N, P, k)
        tmp = torch.einsum("pde,npe->npd", self.cov_inv, delta)
        dist2 = (delta * tmp).sum(dim=-1).clamp_min(0.0)
        patch_scores = dist2.sqrt()
        return patch_scores.max(dim=1).values, patch_scores

    def describe(self) -> dict:
        return {
            "method": self.name,
            "embed_dim": self.embed_dim,
            "eps": self.eps,
            **self.stats,
        }


# --------------------------------------------------------------------------
# floor baseline
# --------------------------------------------------------------------------
class MeanFeature(BaseMethod):
    """L2 distance from each patch to the global mean normal patch.

    Intentionally weak: it exists so that a reader can tell how much of
    PatchCore's number comes from nearest-neighbour memory and how much would
    come from *any* descriptor at all.
    """

    name = "meanfeat"

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        self.mean: torch.Tensor | None = None
        self.stats: dict = {}

    @torch.no_grad()
    def fit(self, train_patches: Sequence[torch.Tensor]) -> "MeanFeature":
        bank = torch.cat(
            [t.float().to(self.device).reshape(-1, t.shape[-1]) for t in train_patches], dim=0
        )
        self.mean = bank.mean(dim=0)
        self.stats = {"n_patches_total": int(bank.shape[0])}
        return self

    @torch.no_grad()
    def score(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mean is None:
            raise RuntimeError("call fit() before score()")
        x = patches.float().to(self.device)
        patch_scores = torch.cdist(x, self.mean.view(1, -1)).squeeze(-1).view(x.shape[0], -1)
        return patch_scores.max(dim=1).values, patch_scores

    def describe(self) -> dict:
        return {"method": self.name, **self.stats}


class FeatureAutoEncoder(BaseMethod):
    """The autoencoder branch of EfficientAD, transplanted into feature space.

    Deliberately *not* called EfficientAD. Three deviations, all of which matter when
    reading its numbers:

    * **Feature space, not pixels.** EfficientAD trains a student network end to end on
      images; this trains a small MLP to reconstruct normal patch descriptors. That keeps
      the benchmark's ``fit(patches)`` contract, costs seconds per configuration instead
      of minutes, and makes the method comparable with the other three on the same
      descriptors.
    * **No student-teacher distillation.** Only the autoencoder half is implemented; the
      student/teacher branch and its hard-feature-mining penalty are not.
    * **Train-set normalisation.** The published recipe normalises the anomaly map with
      quantiles taken from the *test* split. This protocol does not fit anything on test
      data, so the reconstruction error is reported raw.

    Consequence worth knowing in advance: a reconstruction model fitted on one image
    simply memorises that image, so at ``k = 1`` this method should be expected to be
    worse than the memory-bank methods rather than better.
    """

    name = "feat_ae"

    def __init__(
        self,
        latent: int = 64,
        steps: int = 300,
        lr: float = 1e-3,
        batch_size: int = 1024,
        max_train_patches: int = 50_000,
        seed: int = 0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.latent = int(latent)
        self.steps = int(steps)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.max_train_patches = int(max_train_patches)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.model: nn.Sequential | None = None
        self.mu: torch.Tensor | None = None
        self.sd: torch.Tensor | None = None
        self.stats: dict = {}

    def fit(self, train_patches: Sequence[torch.Tensor]) -> "FeatureAutoEncoder":
        torch.manual_seed(self.seed)
        dim = int(train_patches[0].shape[-1])
        x = torch.cat([t.float().reshape(-1, dim) for t in train_patches], dim=0)
        n_total = int(x.shape[0])
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        if n_total > self.max_train_patches:
            keep = torch.randperm(n_total, generator=generator)[: self.max_train_patches]
            x = x[keep]
        x = x.to(self.device)

        self.mu = x.mean(dim=0)
        self.sd = x.std(dim=0).clamp_min(1e-6)
        z = (x - self.mu) / self.sd

        self.model = nn.Sequential(
            nn.Linear(dim, self.latent),
            nn.ReLU(inplace=True),
            nn.Linear(self.latent, dim),
        ).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        n = int(z.shape[0])
        first = last = float("nan")
        for step in range(self.steps):
            idx = torch.randint(n, (min(self.batch_size, n),), generator=generator).to(self.device)
            batch = z[idx]
            loss = torch.nn.functional.mse_loss(self.model(batch), batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step == 0:
                first = float(loss.detach())
            last = float(loss.detach())

        self.stats = {
            "n_patches_total": n_total,
            "n_patches_trained": n,
            "latent": self.latent,
            "steps": self.steps,
            "loss_first": round(first, 6),
            "loss_last": round(last, 6),
        }
        return self

    @torch.no_grad()
    def score(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.model is None or self.mu is None or self.sd is None:
            raise RuntimeError("call fit() before score()")
        x = patches.float().to(self.device)
        shape = x.shape
        z = (x.reshape(-1, shape[-1]) - self.mu) / self.sd
        recon = self.model(z)
        err = (recon - z).pow(2).mean(dim=-1).view(shape[0], -1)
        return err.max(dim=1).values, err

    def describe(self) -> dict:
        return {"method": self.name, **self.stats}


METHODS = {
    "patchcore": PatchCore,
    "padim": PaDiM,
    "meanfeat": MeanFeature,
    "feat_ae": FeatureAutoEncoder,
}


def build_method(name: str, cfg, device: torch.device | str, seed: int) -> BaseMethod:
    """Instantiate a method from config."""
    device = torch.device(device) if not isinstance(device, torch.device) else device
    if name == "patchcore":
        return PatchCore(
            sampling_ratio=cfg.get("patchcore.sampling_ratio", 0.1),
            coreset_ratio=cfg.get("patchcore.coreset_ratio", 0.01),
            max_train_patches=cfg.get("model.max_train_patches", 500_000),
            seed=seed,
            device=device,
        )
    if name == "padim":
        return PaDiM(
            embed_dim=cfg.get("padim.embed_dim", 100),
            eps=cfg.get("padim.eps", 0.01),
            seed=seed,
            device=device,
        )
    if name == "meanfeat":
        return MeanFeature(device=device)
    if name == "feat_ae":
        return FeatureAutoEncoder(
            latent=cfg.get("feat_ae.latent", 64),
            steps=cfg.get("feat_ae.steps", 300),
            lr=cfg.get("feat_ae.lr", 1e-3),
            batch_size=cfg.get("feat_ae.batch_size", 1024),
            max_train_patches=cfg.get("feat_ae.max_train_patches", 50_000),
            seed=seed,
            device=device,
        )
    raise ValueError(f"unknown method {name!r}; choose from {sorted(METHODS)}")
