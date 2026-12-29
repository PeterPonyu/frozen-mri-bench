"""3D-Neuro-SimCLR: a 3D ResNet-18 trained with SimCLR, built with MONAI (Apache-2.0).

Weights: https://github.com/emilykaczmarek/3D-Neuro-SimCLR (code MIT). The fixed box and the normalisation follow the
project and its entry in BrainFMBench (https://github.com/epics-lab/BrainFMBench, code MIT).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .base import Encoder, read_weights, resize, strip_prefix

BOX = (slice(10, 160), slice(19, 211), slice(1, 193))  # superior, anterior and right axis of a 1 mm template grid


class NeuroSimCLR(Encoder):
    """Grid of 150 x 192 x 192 voxels, z-score inside the head, zero outside; mean of layer 4.

    The encoder was trained on one fixed box of a template grid. The box is kept for volumes that are large enough to hold
    it. At 1.0 mm in native space this is rare, and all other volumes are resized as a whole.
    """

    dim, size = 512, (150, 192, 192)

    def build(self, weights: str | None) -> nn.Module:
        from monai.networks.nets import resnet18

        network = resnet18(spatial_dims=3, n_input_channels=1, feed_forward=False)
        if weights:
            state = strip_prefix(read_weights(weights)["model_state_dict"], "module.encoder.")
            network.load_state_dict({k: v for k, v in state.items() if "projector" not in k})
        return network

    def features(self, volume, mask):
        image, head = np.transpose(volume, (2, 1, 0)), np.transpose(mask, (2, 1, 0))
        if all(n >= b.stop for n, b in zip(image.shape, BOX)) or image.shape == (182, 218, 182):
            image, head = image[BOX], head[BOX]
        image, head = self.tensor(image), self.tensor(head)
        if image.shape != self.size:
            image = resize(image, self.size)
            head = F.interpolate(head[None, None], size=self.size, mode="nearest")[0, 0]
        image = image * head
        n = head.sum()
        mean = image.sum() / n
        variance = ((image ** 2).sum() / n - mean ** 2).clamp(min=0.0)
        image = (image - mean) / torch.sqrt(variance + 1e-12) * head
        net = self.network
        with self.bfloat16():
            x = net.maxpool(net.act(net.bn1(net.conv1(image[None, None]))))
            x = net.layer4(net.layer3(net.layer2(net.layer1(x))))
        return net.avgpool(x.float()).flatten()
