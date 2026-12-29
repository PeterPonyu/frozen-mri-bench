"""SwinBrain: the Swin transformer from the Swin UNETR of MONAI (Apache-2.0).

Weights: https://github.com/MAI-Lab-West-China-Hospital/SwinBrain
"""
from __future__ import annotations

import warnings

import torch.nn.functional as F
from torch import nn

from .base import Encoder, read_weights, resize, strip_prefix


def swin_unetr(size: tuple[int, int, int], channels: int, width: int) -> nn.Module:
    """Swin UNETR as it was up to MONAI 1.4.

    Up to that release the layer that merges eight neighbouring patches took two of them twice and left two out. MONAI 1.5
    corrected this. SwinBrain was trained with the old layer and gives other features with the new one.
    """
    import monai

    if tuple(int(n) for n in monai.__version__.split(".")[:2]) >= (1, 5):
        raise RuntimeError(f"SwinBrain needs MONAI below 1.5 (tested with 1.3.2), found {monai.__version__}. "
                           "Release 1.5 changed the patch merging of the Swin transformer, and the features would differ.")
    from monai.networks.nets import SwinUNETR

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # `img_size` is announced as deprecated
        return SwinUNETR(img_size=size, in_channels=channels, out_channels=channels, feature_size=width, spatial_dims=3)


class SwinBrain(Encoder):
    """Whole volume at 128 x 128 x 64 voxels, z-score, three equal channels; mean of the last Swin stage after the
    convolution block that follows it (`encoder10`, the bottleneck of the U-Net)."""

    dim, size = 384, (128, 128, 64)

    def build(self, weights: str | None) -> nn.Module:
        network = swin_unetr(self.size, channels=3, width=24)
        if weights:
            network.load_state_dict(strip_prefix(read_weights(weights), "module."))
        return network

    def features(self, volume, mask):
        image = resize(self.tensor(volume), self.size)
        image = (image - image.mean()) / (image.std() + 1e-6)
        with self.bfloat16():
            stages = self.network.swinViT(image.expand(1, 3, *self.size))
            bottleneck = self.network.encoder10(stages[4])
        return F.adaptive_avg_pool3d(bottleneck.float(), 1).flatten()
