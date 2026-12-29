"""Residual encoders: nnFoundation CNN, OpenMind ResEnc-L and AMAES ResEnc-B.

One network with three kinds of released files (https://huggingface.co/MIC-DKFZ and https://huggingface.co/FOMO-MRI). It is
rebuilt here from the names and shapes of the encoder's tensors in these files, and keeps their names. The readout of the
nnFoundation CNN follows its authors' entry in BrainFMBench (https://github.com/epics-lab/BrainFMBench).
"""
from __future__ import annotations

from collections import OrderedDict
from itertools import product

import torch
import torch.nn.functional as F
from torch import nn

from ..inputs import crop, head_centre
from .base import Encoder, read_weights, strip_prefix, zscore

WIDTH = (32, 64, 128, 256, 320, 320)  # channels of the six stages
DEPTH = (1, 3, 4, 6, 6, 6)  # residual blocks in each stage


def convolution(before: int, after: int, kernel: int = 3, stride: int = 1, bias: bool = True) -> nn.Sequential:
    """Convolution, then instance normalisation."""
    conv = nn.Conv3d(before, after, kernel, stride=stride, padding=(kernel - 1) // 2, bias=bias)
    return nn.Sequential(OrderedDict(conv=conv, norm=nn.InstanceNorm3d(after, affine=True)))


class Block(nn.Module):
    """Two convolutions beside a shortcut. The shortcut pools where the block shrinks the grid, and widens where it adds channels."""

    def __init__(self, before: int, after: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1, self.conv2 = convolution(before, after, stride=stride), convolution(after, after)
        self.skip = nn.Sequential()
        if stride > 1:
            self.skip.append(nn.AvgPool3d(stride))
        if after > before:
            self.skip.append(convolution(before, after, kernel=1, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.leaky_relu(self.conv1(x))
        return F.leaky_relu(self.conv2(y) + self.skip(x))


class ResidualEncoder(nn.Module):
    """The first `stages` of the six. Each one after the first halves the grid. Returns the maps of every stage."""

    def __init__(self, stages: int = 6) -> None:
        super().__init__()
        self.stem = nn.Sequential(OrderedDict(convs=nn.Sequential(convolution(1, WIDTH[0]))))
        self.stages = nn.ModuleList()
        for before, after, depth in zip((None, *WIDTH), WIDTH[:stages], DEPTH):
            first = Block(before, after, stride=2) if before else Block(after, after)
            blocks = nn.Sequential(first, *[Block(after, after) for _ in range(depth - 1)])
            self.stages.append(nn.Sequential(OrderedDict(blocks=blocks)))

    def load(self, saved: dict) -> None:
        """Take the tensors of this network out of the encoder of a released file."""
        self.load_state_dict({name: saved[name] for name in self.state_dict()})

    def forward(self, cube: torch.Tensor) -> list[torch.Tensor]:
        x = F.leaky_relu(self.stem(cube[None, None]))
        maps = []
        for stage in self.stages:
            x = stage(x)
            maps.append(x[0])
        return maps


class NNFoundationCNN(Encoder):
    """Crop of 192 voxels, z-score; stages 2 to 4, each averaged over the head voxels in the eight octants of the crop."""

    size, dim = 192, 8 * (64 + 128 + 256)

    def build(self, weights: str | None) -> nn.Module:
        network = ResidualEncoder(stages=4)
        if weights:
            network.load(strip_prefix(read_weights(weights)["network_weights"], "encoder."))
        return network

    def features(self, volume, mask):
        centre = head_centre(mask)
        image, head = (self.tensor(crop(array, centre, self.size)) for array in (volume, mask))
        with self.bfloat16():
            maps = self.network(zscore(image))
        return torch.cat([octant_means(m.float(), head) for m in maps[1:]])


def octant_means(maps: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
    """The mean of every channel in each octant of the cube. A voxel of the map counts by its share of head."""
    cells = maps.shape[-1]
    share = F.avg_pool3d(head[None], len(head) // cells)[0]
    halves, means = (slice(0, cells // 2), slice(cells // 2, cells)), []
    for z, y, x in product(halves, repeat=3):
        weight = share[x, y, z]
        means.append((maps[:, x, y, z] * weight).sum(dim=(1, 2, 3)) / weight.sum().clamp(min=1e-6))
    return torch.cat(means)


class ResEncL(Encoder):
    """Crop of 160 voxels, z-score; mean of the last stage."""

    size, dim = 160, WIDTH[-1]

    def build(self, weights: str | None) -> nn.Module:
        network = ResidualEncoder()
        if weights:
            network.load(self.saved(read_weights(weights)))
        return network

    @staticmethod
    def saved(checkpoint: dict) -> dict:
        return strip_prefix(checkpoint["network_weights"], "encoder.")

    def image(self, volume, mask) -> torch.Tensor:
        return zscore(self.tensor(crop(volume, head_centre(mask), self.size)))

    def features(self, volume, mask):
        with self.bfloat16():
            last = self.network(self.image(volume, mask))[-1]
        return last.float().mean(dim=(1, 2, 3))


class AMAES(ResEncL):
    """z-score of the whole volume, then a crop of 160 voxels; mean of the last stage."""

    @staticmethod
    def saved(checkpoint: dict) -> dict:
        state = strip_prefix(checkpoint["state_dict"], "model.encoder.")
        return {name.replace("norm_op", "norm").replace("stem.conv1", "stem.convs.0"): value for name, value in state.items()}

    def image(self, volume, mask) -> torch.Tensor:
        whole = zscore(self.tensor(volume)).cpu().numpy()
        return self.tensor(crop(whole, head_centre(mask), self.size))


class LikeTheCNN:
    """The readout of the nnFoundation CNN for a network that has its own: stages 2 to 4, each averaged over the head in the eight octants."""

    dim = NNFoundationCNN.dim

    def features(self, volume, mask):
        head = self.tensor(crop(mask, head_centre(mask), self.size))
        with self.bfloat16():
            maps = self.network(self.image(volume, mask))
        return torch.cat([octant_means(m.float(), head) for m in maps[1:4]])


class ResEncLOctants(LikeTheCNN, ResEncL):
    pass


class AMAESOctants(LikeTheCNN, AMAES):
    pass
