"""Frozen pretrained backbone -> dense patch descriptors.

A single forward pass yields a ``(B, C, H, W)`` descriptor map. Patches are
``H*W`` positions with a ``C``-d descriptor, where ``C`` is the concatenation of
the selected intermediate feature maps (layer2 + layer3 by default: 512 + 1024 =
1536 at 256x256 input, i.e. a 32x32 patch grid for PatchCore's 3x3
neighbourhood averaging).

This module is deliberately the only place that touches torchvision, and it
returns a plain tensor map so it can be exported to ONNX unchanged
(see :mod:`fsad.bench`).
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

STAGE_NAMES = ("layer1", "layer2", "layer3", "layer4")

_BACKBONES = {
    "wide_resnet50_2": ("torchvision.models", "wide_resnet50_2", "Wide_ResNet50_2_Weights"),
    "resnet50": ("torchvision.models", "resnet50", "ResNet50_Weights"),
    "resnet18": ("torchvision.models", "resnet18", "ResNet18_Weights"),
}


def _build_backbone(name: str, pretrained: bool) -> nn.Module:
    if name not in _BACKBONES:
        raise ValueError(f"unsupported backbone {name!r}; choose from {sorted(_BACKBONES)}")
    import torchvision.models as tvm

    factory = getattr(tvm, name)
    weights = None
    if pretrained:
        # Prefer the stronger V2 recipe when the torchvision build ships it.
        weights_cls_name = _BACKBONES[name][2]
        weights_cls = getattr(tvm, weights_cls_name, None)
        for attr in ("IMAGENET1K_V2", "IMAGENET1K_V1"):
            weights = getattr(weights_cls, attr, None) if weights_cls is not None else None
            if weights is not None:
                break
        if weights is None:
            raise RuntimeError(
                f"pretrained weights unavailable for {name} in this torchvision build; "
                "run with model.pretrained=false to test the pipeline"
            )
    return factory(weights=weights)


class FeatureExtractor(nn.Module):
    """Backbone trunk returning a locally-averaged patch descriptor map.

    Args:
        backbone: one of ``wide_resnet50_2`` (default, what PatchCore uses),
            ``resnet50``, ``resnet18`` (kept for fast CPU tests).
        layers: intermediate stages to concatenate, finest first-agnostic.
        patch_size: odd kernel for 3x3 local neighbourhood averaging; ``1``
            disables it (useful as an ablation).
    """

    def __init__(
        self,
        backbone: str = "wide_resnet50_2",
        layers: Sequence[str] = ("layer2", "layer3"),
        pretrained: bool = True,
        patch_size: int = 3,
    ) -> None:
        super().__init__()
        if patch_size < 1 or patch_size % 2 == 0:
            raise ValueError(f"patch_size must be a positive odd integer, got {patch_size}")
        selected = tuple(layers)
        if not selected or any(name not in STAGE_NAMES for name in selected):
            raise ValueError(f"layers must be a subset of {STAGE_NAMES}, got {layers}")

        self.backbone_name = backbone
        self.selected = selected
        self.patch_size = patch_size
        self._last_stage = max(STAGE_NAMES.index(n) for n in selected)

        net = _build_backbone(backbone, pretrained)
        self.prelude = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        for name in STAGE_NAMES:
            setattr(self, name, getattr(net, name))

        # AvgPool2d with count_include_pad=False keeps the response scale honest
        # at the border, which matters because border patches are often defects.
        self.pool = (
            nn.AvgPool2d(patch_size, stride=1, padding=patch_size // 2, count_include_pad=False)
            if patch_size > 1
            else nn.Identity()
        )
        self.out_channels: int | None = None
        self.grid: tuple[int, int] | None = None

        for param in self.parameters():
            param.requires_grad_(False)
        self.eval()

    # -- core ------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, 3, S, S)`` normalised images -> ``(B, C, H, W)`` patch map."""
        f = self.prelude(x)
        feats: list[torch.Tensor] = []
        for idx, name in enumerate(STAGE_NAMES):
            f = getattr(self, name)(f)
            if name in self.selected:
                feats.append(f)
            if idx == self._last_stage:
                break

        # Bring every selected map to the resolution of the finest one. The
        # interpolation is unconditional (a no-op when sizes already match) so
        # the traced ONNX graph has no data-dependent branch.
        size = feats[0].shape[-2:]
        aligned = [F.interpolate(feat, size=size, mode="bilinear", align_corners=False) for feat in feats]
        out = torch.cat(aligned, dim=1)
        out = self.pool(out)

        if self.out_channels is None:
            self.out_channels = out.shape[1]
            self.grid = (out.shape[2], out.shape[3])
        return out

    def patches(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, 3, S, S)`` -> ``(B, H*W, C)`` patch descriptors."""
        with torch.no_grad():
            feat = self.forward(x)
        return feat.flatten(2).transpose(1, 2).contiguous()

    # -- metadata --------------------------------------------------------
    @property
    def num_patches(self) -> int:
        if self.grid is None:
            raise RuntimeError("call the extractor once (or .warmup) to resolve the patch grid")
        return self.grid[0] * self.grid[1]

    @torch.no_grad()
    def warmup(self, image_size: int, device: torch.device | str = "cpu") -> "FeatureExtractor":
        """One dummy forward so ``out_channels`` / ``grid`` / ``num_patches`` are known."""
        self.to(device)
        self.forward(torch.zeros(1, 3, image_size, image_size, device=device))
        return self

    def describe(self) -> dict:
        return {
            "backbone": self.backbone_name,
            "layers": list(self.selected),
            "patch_size": self.patch_size,
            "out_channels": self.out_channels,
            "grid": list(self.grid) if self.grid else None,
            "num_patches": self.num_patches if self.grid else None,
        }
