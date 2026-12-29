"""nnFoundation ViT and OpenMind Primus-M: transformers on patches of 8 voxels with rotary position embedding.

The released files (https://huggingface.co/MIC-DKFZ) hold an encoder and a decoder. The encoder is rebuilt here from the names
and shapes of its tensors, with the transformer blocks of timm. Depth and readout of the nnFoundation ViT follow its authors'
entry in BrainFMBench (https://github.com/epics-lab/BrainFMBench).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from timm.models.eva import EvaBlock
from torch import nn

from ..inputs import crop, head_centre
from .base import Encoder, read_weights, zscore

PATCH = 8
BLOCK = dict(mlp_ratio=8 / 3, swiglu_mlp=True, scale_mlp=True, qkv_fused=False, scale_attn_inner=True, num_prefix_tokens=0, init_values=0.1,
             norm_layer=nn.LayerNorm)  # PyTorch's, with an epsilon of 1e-5; that of timm has 1e-6


class PatchTransformer(nn.Module):
    """Tokens of a cube with `side` patches along every edge, after `depth` blocks."""

    def __init__(self, side: int, width: int, heads: int, depth: int) -> None:
        super().__init__()
        self.side, self.head_width = side, width // heads
        self.embed = nn.Conv3d(1, width, PATCH, stride=PATCH)
        self.position = nn.Parameter(torch.zeros(1, side**3, width))
        self.blocks = nn.ModuleList([EvaBlock(width, heads, **BLOCK) for _ in range(depth)])
        self.register_buffer("turn", rotary(side, side, self.head_width), persistent=False)

    def load(self, path: str) -> None:
        """Take the tensors of this network out of a released file."""
        saved = read_weights(path)["network_weights"]
        root = "encoder." if "encoder.eva.pos_embed" in saved else ""  # SimCLR and VoCo files have a longer name for everything
        source = {"embed": "down_projection.proj", "position": "eva.pos_embed", "blocks": "eva.blocks"}
        state = {}
        for name in self.state_dict():
            part, dot, rest = name.partition(".")
            state[name] = saved[root + source[part] + dot + rest]
        trained = round(state["position"].shape[1] ** (1 / 3))
        if trained != self.side:
            state["position"] = stretch(state["position"], trained, self.side)
            self.turn = rotary(self.side, trained, self.head_width)
        self.load_state_dict(state)

    def forward(self, cube: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(cube[None, None]).flatten(2).mT + self.position
        for block in self.blocks:
            tokens = block(tokens, rope=self.turn.to(tokens.dtype))
        return tokens[0]


def rotary(side: int, trained: int, head_width: int) -> torch.Tensor:
    """Sine and cosine of the angles that turn queries and keys: one row per token, a third of the channels per axis.

    Positions count patches. A network trained on cubes of `trained` patches keeps its range of positions in a larger cube,
    in smaller steps.
    """
    bands = head_width // 6
    frequency = 1 / 10000 ** (torch.arange(bands) / bands)
    steps = torch.arange(side) / side * trained
    angle = (torch.cartesian_prod(steps, steps, steps)[..., None] * frequency).flatten(1).repeat_interleave(2, dim=1)
    return torch.cat([angle.sin(), angle.cos()], dim=1)


def stretch(position: torch.Tensor, trained: int, side: int) -> torch.Tensor:
    """Interpolate learnt positions to a larger cube. SimCLR and VoCo were trained on cubes of 64 voxels."""
    cube = position.float().mT.unflatten(2, (trained,) * 3)
    return F.interpolate(cube, size=(side,) * 3, mode="trilinear").flatten(2).mT


class NNFoundationViT(Encoder):
    """Crop of 192 voxels, z-score; block 30 of 40, mean over the tokens that touch the head."""

    size, dim, heads, depth = 192, 1056, 16, 30

    def build(self, weights: str | None) -> nn.Module:
        network = PatchTransformer(self.size // PATCH, self.dim, self.heads, self.depth)
        if weights:
            network.load(weights)
        return network

    def features(self, volume, mask):
        centre = head_centre(mask)
        image, head = (self.tensor(crop(array, centre, self.size)) for array in (volume, mask))
        with self.bfloat16():
            tokens = self.network(zscore(image))
        touches = F.max_pool3d(head[None], PATCH).flatten() > 0
        return tokens.float()[touches].mean(dim=0)


class PrimusM(NNFoundationViT):
    """Crop of 160 voxels, z-score; last of 16 blocks, mean over the tokens that touch the head."""

    size, dim, heads, depth = 160, 864, 12, 16
