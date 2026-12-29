"""What the wrappers share. A wrapper maps one scan to one feature vector."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Encoder:
    """A frozen network together with the way it is fed and read.

    A subclass states the length of its vector in `dim`, returns its network with weights from `build`, and turns a scan
    into a vector in `features`. The scan is the output of `inputs.load_scan`: a float32 volume in right-anterior-superior
    order at 1.0 mm, and a boolean head mask of the same shape.
    """

    dim: int

    def __init__(self, weights: str | None = None, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.network = self.build(weights).eval().requires_grad_(False).to(self.device)

    def build(self, weights: str | None) -> nn.Module:
        raise NotImplementedError

    def features(self, volume: np.ndarray, mask: np.ndarray) -> torch.Tensor:
        raise NotImplementedError

    @torch.inference_mode()
    def __call__(self, volume: np.ndarray, mask: np.ndarray) -> np.ndarray:
        vector = self.features(volume, mask).float().cpu().numpy()
        if vector.shape != (self.dim,):
            raise ValueError(f"{type(self).__name__} returned shape {vector.shape}, expected ({self.dim},)")
        return vector

    def tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).to(self.device)

    def bfloat16(self) -> torch.autocast:
        """Context in which the network runs: bfloat16 on a GPU, single precision on a CPU."""
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")


def zscore(x: torch.Tensor, where: torch.Tensor | None = None) -> torch.Tensor:
    """Zero mean and unit variance. With `where`, over these voxels only, and zero elsewhere."""
    values = x if where is None else x[where]
    z = (x - values.mean()) / values.std(unbiased=False).clamp(min=1e-8)
    return z if where is None else torch.where(where, z, torch.zeros_like(z))


def resize(x: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    """Trilinear interpolation of one volume to a fixed grid."""
    return F.interpolate(x[None, None], size=shape, mode="trilinear", align_corners=False)[0, 0]


def read_weights(path: str) -> dict:
    """Contents of a checkpoint. Only tensors and plain containers are loaded, so a file cannot run code."""
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(path)
    return torch.load(path, map_location="cpu", weights_only=True)


def strip_prefix(state: dict, prefix: str) -> dict:
    """The entries of a state dictionary that start with `prefix`, without it."""
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
