"""The tile classifier: an ImageNet backbone fine-tuned for one yes/no question.

Preprocessing is part of the model. ``forward`` takes tiles at their native size as RGB
floats in ``[0, 1]`` and does the upscaling and ImageNet normalisation itself. Because
those steps are exported into the ONNX graph, the Rust side only has to crop pixels and
divide by 255 -- there is no second copy of the preprocessing to keep in sync.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ARCHITECTURES = ("resnet18", "mobilenet_v3_small")

# Side length the backbone sees. The tiles (20 px and 80 px) are far smaller than the
# 224 px ImageNet crops the backbones were trained on, and a ResNet shrinks its input 32x,
# so tiles are upscaled first to leave the last layers something to work with.
DEFAULT_INPUT_SIZE = {"planes": 64, "ships": 96}


def _build_backbone(arch: str, pretrained: bool) -> nn.Module:
    """Return the backbone with its classification head replaced by a single logit."""
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet18(weights=weights)
        net.fc = nn.Linear(net.fc.in_features, 1)
        return net
    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.mobilenet_v3_small(weights=weights)
        last = net.classifier[-1]
        net.classifier[-1] = nn.Linear(last.in_features, 1)
        return net
    raise ValueError(f"unknown architecture {arch!r}; choose from {ARCHITECTURES}")


def _head_module(arch: str, backbone: nn.Module) -> nn.Module:
    if arch == "resnet18":
        return backbone.fc
    if arch == "mobilenet_v3_small":
        return backbone.classifier[-1]
    raise ValueError(f"unknown architecture {arch!r}; choose from {ARCHITECTURES}")


class TileClassifier(nn.Module):
    """Binary tile classifier. Input ``(N, 3, H, W)`` in ``[0, 1]``, output ``(N,)`` logits."""

    def __init__(self, arch: str = "resnet18", input_size: int = 64, pretrained: bool = True):
        super().__init__()
        self.arch = arch
        self.input_size = input_size
        self.backbone = _build_backbone(arch, pretrained)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, tiles: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            tiles, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False
        )
        x = (x - self.mean) / self.std
        return self.backbone(x).squeeze(1)

    def head_parameters(self) -> list[nn.Parameter]:
        """Parameters of the freshly initialised output layer."""
        return list(_head_module(self.arch, self.backbone).parameters())

    def body_parameters(self) -> list[nn.Parameter]:
        """Parameters of the pretrained layers (everything except the head)."""
        head_ids = {id(p) for p in self.head_parameters()}
        return [p for p in self.backbone.parameters() if id(p) not in head_ids]


class ProbabilityModel(nn.Module):
    """Wraps a :class:`TileClassifier` so that it outputs probabilities. Used for export."""

    def __init__(self, classifier: TileClassifier):
        super().__init__()
        self.classifier = classifier

    def forward(self, tiles: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.classifier(tiles))
