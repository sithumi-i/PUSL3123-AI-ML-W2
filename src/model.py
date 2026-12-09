"""CNN architectures for 48x48 greyscale facial expression classification."""

from __future__ import annotations

import torch
from torch import nn

from src.config import IMAGE_SIZE, NUM_CHANNELS


class BaselineCNN(nn.Module):
    """Plain VGG-style CNN used as the Task 1 baseline.

    Architecture (default arguments)::

        Input 1x48x48
        [Conv3x3(32)  -> ReLU -> MaxPool2x2]   -> 32x24x24
        [Conv3x3(64)  -> ReLU -> MaxPool2x2]   -> 64x12x12
        [Conv3x3(128) -> ReLU -> MaxPool2x2]   -> 128x6x6
        Flatten -> FC(4608 -> 256) -> ReLU -> FC(256 -> 7)

    Design rationale:
    * Each 2x2 max-pool halves the spatial size while the channel count doubles,
      keeping representational capacity roughly balanced across blocks.
    * Three blocks give a receptive field large enough to cover facial parts
      (eyes, mouth, brows) without being too deep to train without batch norm.
    * The baseline intentionally has no batch norm or dropout; those are Task 2
      improvement strategies, exposed as arguments so the ablations reuse this class.
    * Outputs raw logits, since CrossEntropyLoss applies log-softmax internally.
    """

    def __init__(self, num_classes: int = 7, channels: tuple[int, ...] = (32, 64, 128),
                 fc_units: int = 256, dropout: float = 0.0, batch_norm: bool = False):
        super().__init__()

        blocks = []
        in_channels = NUM_CHANNELS
        for out_channels in channels:
            blocks.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1,
                                    bias=not batch_norm))
            if batch_norm:
                blocks.append(nn.BatchNorm2d(out_channels))
            blocks += [nn.ReLU(inplace=True), nn.MaxPool2d(kernel_size=2)]
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)

        feature_size = IMAGE_SIZE // (2 ** len(channels))
        flattened = in_channels * feature_size * feature_size

        head = [nn.Flatten()]
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        head += [nn.Linear(flattened, fc_units), nn.ReLU(inplace=True)]
        if dropout > 0:
            head.append(nn.Dropout(dropout))
        head.append(nn.Linear(fc_units, num_classes))
        self.classifier = nn.Sequential(*head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
