"""Untrained CNN: four convolution blocks with random weights, the reference without any pretraining.

Network, channels and pooling: un-CNN, configuration "robust" (https://github.com/epics-lab/untrained-cnn, MIT), as in its
entry in BrainFMBench (https://github.com/epics-lab/BrainFMBench, code MIT).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from torch import nn

from .base import Encoder

GRID = (91, 109, 91)


class Separable(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv3d(cin, cin, 3, padding=1, groups=cin)
        self.pointwise = nn.Conv3d(cin, cout, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class RandomNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks, cin = nn.ModuleList(), 3
        for i, cout in enumerate((64, 128, 256, 512)):
            conv = Separable if i else lambda a, b: nn.Conv3d(a, b, 3, padding=1)
            self.blocks.append(nn.Sequential(conv(cin, cout), nn.GroupNorm(8, cout), nn.ReLU(),
                                             conv(cout, cout), nn.GroupNorm(8, cout), nn.ReLU(), nn.AvgPool3d(2)))
            cin = cout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = []
        for block in self.blocks:
            x = block(x)
            out += [F.adaptive_avg_pool3d(x, 2).flatten(1), covariance(x[:, :32])]
        return torch.cat(out, dim=1)


def covariance(maps: torch.Tensor) -> torch.Tensor:
    """Covariance of the channels over space, upper triangle without the diagonal."""
    x = maps.flatten(2)
    x = x - x.mean(dim=2, keepdim=True)
    i, j = torch.triu_indices(x.shape[1], x.shape[1], offset=1, device=x.device)
    return (torch.bmm(x, x.transpose(1, 2)) / (x.shape[2] - 1))[:, i, j]


class UntrainedCNN(Encoder):
    """Whole volume at 91 x 109 x 91 voxels in three channels: robustly scaled, median-filtered, and edge strength.

    From each block it reads the channel means on a grid of 2 x 2 x 2 and the covariance of the first 32 channels. The
    network runs in single precision.
    """

    dim = 8 * (64 + 128 + 256 + 512) + 4 * (32 * 31 // 2)

    def build(self, weights: str | None) -> nn.Module:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            return RandomNet()

    def features(self, volume, mask):
        return self.network(self.tensor(self.channels(volume))[None])[0]

    @staticmethod
    def channels(volume: np.ndarray) -> np.ndarray:
        image = volume
        if image.shape != GRID:
            image = ndi.zoom(image, [g / n for g, n in zip(GRID, image.shape)], order=1).astype(np.float32)
        bright = image > np.percentile(image, 5)
        values = np.clip(image[bright], *np.percentile(image[bright], [2, 98]))
        q25, q75 = np.percentile(values, [25, 75])
        scaled = np.zeros(GRID, dtype=np.float32)
        scaled[bright] = (values - float(np.median(values))) / (float(q75 - q25) + 1e-8)
        edges = np.sqrt(sum(ndi.sobel(scaled, axis=a) ** 2 for a in range(3)))
        return np.stack([scaled, unit_range(ndi.median_filter(scaled, size=3)), unit_range(edges)])


def unit_range(x: np.ndarray) -> np.ndarray:
    low, high = float(x.min()), float(x.max())
    return (x - low) / (high - low) if high - low >= 1e-8 else np.zeros_like(x)
