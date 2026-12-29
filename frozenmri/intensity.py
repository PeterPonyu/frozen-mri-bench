"""Optional intensity steps, applied to the scan before an encoder's own normalisation.

`quantile`, `robust-range` and `white-stripe` rescale the intensities inside the head and set the rest to zero. With `field+`
in front, a smooth intensity field is divided out first. The main ranking uses none of them.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

SIGMA = 10  # voxels, width of the low-pass filter


def apply(step: str, volume: np.ndarray, mask: np.ndarray, device: str = "cpu") -> np.ndarray:
    field, _, name = step.rpartition("+")
    if name not in RESCALE or field not in ("", "field"):
        raise ValueError(f"unknown intensity step {step!r}, expected one of {', '.join(STEPS)}")
    if field:
        volume = divide_field(volume, mask, device)
    out = np.zeros_like(volume)
    out[mask] = RESCALE[name](volume[mask], device)
    return out


def divide_field(volume: np.ndarray, mask: np.ndarray, device: str) -> np.ndarray:
    """Divide by a field that varies slowly over the head: a low-pass filter on the logarithm of the intensities."""
    image, head = torch.from_numpy(volume).to(device), torch.from_numpy(mask).to(device)
    log = torch.where(head, torch.log(image / (_percentiles(image[head], 50)[0] + 1e-6) + 0.05), 0.0)
    field = _blur(log) / _blur(head.float()).clamp(min=1e-4)
    return torch.where(head, torch.exp(log - field), 0.0).cpu().numpy()


def _blur(x: torch.Tensor) -> torch.Tensor:
    r = 4 * SIGMA
    kernel = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) / SIGMA) ** 2)
    kernel, x = kernel / kernel.sum(), x[None, None]
    for axis in range(3):
        pad, shape = [0] * 6, [1] * 5
        pad[4 - 2 * axis] = pad[5 - 2 * axis] = r
        shape[2 + axis] = len(kernel)
        x = F.conv3d(F.pad(x, pad, mode="reflect"), kernel.view(shape))
    return x[0, 0]


def _percentiles(values: torch.Tensor, *q: float) -> list[torch.Tensor]:
    values, out = values.sort().values, []
    for p in q:
        position = p / 100 * (len(values) - 1)
        low = int(position)
        high = min(low + 1, len(values) - 1)
        out.append(values[low] * (1 - (position - low)) + values[high] * (position - low))
    return out


def quantile(values: np.ndarray, device: str) -> np.ndarray:
    """Replace each intensity by its rank, spread evenly over a range with zero mean and unit variance.

    Voxels of equal intensity get neighbouring ranks in the order of the sort, which is not the same on a GPU and a CPU.
    """
    order = torch.from_numpy(values).to(device).argsort()
    ranks = torch.empty(len(values), device=device)
    ranks[order] = torch.linspace(-1.732, 1.732, len(values), device=device)
    return ranks.cpu().numpy()


def robust_range(values: np.ndarray, device: str) -> np.ndarray:
    """Median and interquartile range after clipping at the 2nd and 98th percentiles."""
    low, q25, median, q75, high = (float(p) for p in _percentiles(torch.from_numpy(values).to(device), 2, 25, 50, 75, 98))
    return (np.clip(values, low, high) - median) / (q75 - q25 + 1e-6)


def white_stripe(values: np.ndarray, device: str) -> np.ndarray:
    """Centre on the most frequent intensity of bright tissue, mostly white matter in a T1-weighted scan."""
    low, q70, q95, high = (float(p) for p in _percentiles(torch.from_numpy(values).to(device), 2, 70, 95, 99))
    values = np.clip(values, low, high)
    bright = values[(values >= q70) & (values <= q95)]
    counts, edges = np.histogram(bright, bins=32)
    peak = float(0.5 * (edges[counts.argmax()] + edges[counts.argmax() + 1]))
    return (values - peak) / (3.0 * (float(bright.std()) + 1e-6) + 1e-6)


RESCALE = {"quantile": quantile, "robust-range": robust_range, "white-stripe": white_stripe}
STEPS = (*RESCALE, *(f"field+{name}" for name in RESCALE))
