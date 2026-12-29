"""MedicalNet (Med3D) ResNet-18, -34 and -50, pretrained on 23 segmentation datasets.

Network and weights: Tencent MedicalNet (https://github.com/Tencent/MedicalNet, MIT).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .base import Encoder, read_weights, resize, zscore


class Pad(nn.Module):
    """Shortcut without weights: keep every `stride`-th voxel and add empty channels."""

    def __init__(self, channels: int, stride: int) -> None:
        super().__init__()
        self.channels, self.stride = channels, stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.avg_pool3d(x, kernel_size=1, stride=self.stride)
        return F.pad(x, (0, 0, 0, 0, 0, 0, 0, self.channels - x.shape[1]))


class Basic(nn.Module):
    expansion = 1

    def __init__(self, cin: int, width: int, stride: int, dilation: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(cin, width, 3, stride, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm3d(width)
        self.conv2 = nn.Conv3d(width, width, 3, padding=dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm3d(width)
        self.downsample = Pad(width, stride) if stride != 1 or cin != width else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(y)) + self.downsample(x))


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, cin: int, width: int, stride: int, dilation: int) -> None:
        super().__init__()
        cout = 4 * width
        self.conv1 = nn.Conv3d(cin, width, 1, bias=False)
        self.bn1 = nn.BatchNorm3d(width)
        self.conv2 = nn.Conv3d(width, width, 3, stride, padding=dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm3d(width)
        self.conv3 = nn.Conv3d(width, cout, 1, bias=False)
        self.bn3 = nn.BatchNorm3d(cout)
        self.downsample = nn.Identity()
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv3d(cin, cout, 1, stride, bias=False), nn.BatchNorm3d(cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        y = F.relu(self.bn2(self.conv2(y)))
        return F.relu(self.bn3(self.conv3(y)) + self.downsample(x))


class ResNet(nn.Module):
    """Returns the map of layer 4. Layers 3 and 4 are dilated instead of strided."""

    def __init__(self, block: type[nn.Module], depths: tuple[int, int, int, int]) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(1, 64, 7, 2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        cin = 64
        for i, (n, width, stride, dilation) in enumerate(zip(depths, (64, 128, 256, 512), (1, 2, 1, 1), (1, 1, 2, 4)), 1):
            layer = [block(cin, width, stride, dilation)]
            cin = width * block.expansion
            layer += [block(cin, width, 1, dilation) for _ in range(n - 1)]
            setattr(self, f"layer{i}", nn.Sequential(*layer))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool3d(F.relu(self.bn1(self.conv1(x))), 3, 2, padding=1)
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


class MedicalNet18(Encoder):
    """Whole volume at 128 voxels per side, z-score above the 5th percentile, zero below; mean of layer 4."""

    dim, size, block, depths = 512, (128, 128, 128), Basic, (2, 2, 2, 2)

    def build(self, weights: str | None) -> nn.Module:
        network = ResNet(self.block, self.depths)
        if weights:
            state = {k.removeprefix("module."): v for k, v in read_weights(weights)["state_dict"].items()}
            network.load_state_dict({k: v for k, v in state.items() if not k.startswith("conv_seg")})
        return network

    def features(self, volume, mask):
        image = resize(self.tensor(volume), self.size)
        rank = round(0.05 * (image.numel() - 1)) + 1
        image = zscore(image, image > image.flatten().kthvalue(rank).values)
        with self.bfloat16():
            maps = self.network(image[None, None])
        return F.adaptive_avg_pool3d(maps.float(), 1).flatten()


class MedicalNet34(MedicalNet18):
    depths = (3, 4, 6, 3)


class MedicalNet50(MedicalNet18):
    dim, block, depths = 2048, Bottleneck, (3, 4, 6, 3)
