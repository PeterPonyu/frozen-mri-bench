"""DINOv3D-Neuro: a 3D vision transformer of the DINOv3 kind with rotary position embedding along three axes.

Weights: https://huggingface.co/huggingbrain/Dinov3d-Neuro. The network below is written to match the names and shapes of
the released weights.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..inputs import crop, head_centre
from .base import Encoder, read_weights, strip_prefix, zscore

DIM, HEADS, DEPTH, PATCH = 792, 12, 12, 16


class Rotary(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        n = DIM // HEADS // 6
        self.register_buffer("periods", 100.0 ** (torch.arange(n, dtype=torch.float32) / n))

    def forward(self, grid: torch.Size) -> tuple[torch.Tensor, torch.Tensor]:
        axes = [2.0 * (torch.arange(0.5, n, device=self.periods.device) / n) - 1.0 for n in grid]
        positions = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).flatten(0, 2)
        angles = (2.0 * math.pi * positions[:, :, None] / self.periods).flatten(1).tile(2)
        return angles.sin(), angles.cos()


class Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(DIM, 3 * DIM)
        self.proj = nn.Linear(DIM, DIM)

    def forward(self, x: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, HEADS, DIM // HEADS).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(rotate(q, rotary), rotate(k, rotary), v)
        return self.proj(x.transpose(1, 2).reshape(b, n, DIM))


def rotate(x: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Apply the rotary embedding to the patch tokens. The class token in front has no position."""
    sin, cos = (r.to(x.dtype) for r in rotary)
    token, patches = x[:, :, :-len(sin)], x[:, :, -len(sin):]
    a, b = patches.chunk(2, dim=-1)
    return torch.cat([token, patches * cos + torch.cat([-b, a], dim=-1) * sin], dim=2)


class Scale(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(DIM))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1, self.attn, self.ls1 = nn.LayerNorm(DIM, eps=1e-6), Attention(), Scale()
        self.norm2, self.ls2 = nn.LayerNorm(DIM, eps=1e-6), Scale()
        self.mlp = nn.ModuleDict({"fc1": nn.Linear(DIM, 4 * DIM), "fc2": nn.Linear(4 * DIM, DIM)})

    def forward(self, x: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x), rotary))
        return x + self.ls2(self.mlp["fc2"](F.gelu(self.mlp["fc1"](self.norm2(x)))))


class DinoNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, DIM))
        self.patch_embed = nn.ModuleDict({"proj": nn.Conv3d(1, DIM, PATCH, PATCH)})
        self.rope_embed = Rotary()
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.norm = nn.LayerNorm(DIM, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.patch_embed["proj"](x)
        rotary = self.rope_embed(patches.shape[2:])
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), patches.flatten(2).transpose(1, 2)], dim=1)
        for block in self.blocks:
            x = block(x, rotary)
        return self.norm(x)


class DINOv3DNeuro(Encoder):
    """Crop of 192 voxels, z-score of the non-zero voxels; class token."""

    size, dim = 192, DIM

    def build(self, weights: str | None) -> nn.Module:
        network = DinoNet()
        if weights:
            state = strip_prefix(read_weights(weights)["teacher"], "backbone.")
            state.pop("mask_token", None)  # used only in pretraining
            network.load_state_dict(state)
        return network

    def features(self, volume, mask):
        image = self.tensor(crop(volume, head_centre(mask), self.size))
        with self.bfloat16():
            return self.network(zscore(image, image != 0)[None, None])[0, 0]
