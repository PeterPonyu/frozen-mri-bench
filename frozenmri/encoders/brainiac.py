"""BrainIAC: a 3D ViT-B with patches of 16 voxels, built with MONAI (Apache-2.0).

Weights: https://github.com/AIM-KannLab/BrainIAC. Input and readout follow the entry in BrainFMBench
(https://github.com/epics-lab/BrainFMBench, code MIT).
"""
from __future__ import annotations

from torch import nn

from .base import Encoder, read_weights, resize, strip_prefix


class BrainIAC(Encoder):
    """Whole volume at 96 voxels per side, z-score; first output token.

    The network has no class token. The first token belongs to the patch in one corner of the volume. The project's own
    code reads it, and so does this wrapper.
    """

    dim, size = 768, (96, 96, 96)

    def build(self, weights: str | None) -> nn.Module:
        from monai.networks.nets import ViT

        network = ViT(1, self.size, 16, hidden_size=self.dim, mlp_dim=4 * self.dim, num_heads=12, num_layers=12)
        if weights:
            checkpoint = read_weights(weights)
            checkpoint = checkpoint.get("state_dict", checkpoint)
            state = strip_prefix(checkpoint, "backbone.") or checkpoint
            missing, unexpected = network.load_state_dict(state, strict=False)
            missing = [k for k in missing if "norm_cross_attn" not in k]  # layers that newer MONAI versions add and do not use here
            if missing or unexpected:
                raise RuntimeError(f"the weights do not fit: missing {missing[:3]}, unexpected {unexpected[:3]}")
        return network

    def features(self, volume, mask):
        image = resize(self.tensor(volume), self.size)
        image = (image - image.mean()) / (image.std(unbiased=False) + 1e-6)
        with self.bfloat16():
            tokens, _ = self.network(image[None, None])
        return tokens[0, 0]
