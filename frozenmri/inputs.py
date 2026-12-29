"""From a NIfTI file to the volume and head mask that every encoder receives.

1. Read the first 3D volume and order its axes right, anterior, superior.
2. Refuse a scan that covers less than 140 mm along any axis.
3. Resample to 1.0 mm (trilinear) if a voxel dimension differs from 1.0 mm by more than 0.02 mm. Negative values become 0.
4. Find the head: Otsu's threshold on 256 bins, largest connected component, holes filled.
5. Centre every crop 82 mm below the top of the head.

Skull and neck stay in the image, and nothing is aligned to a template.
"""
from __future__ import annotations

import nibabel as nib
import numpy as np
from nibabel.processing import resample_to_output
from scipy import ndimage as ndi

MIN_COVERAGE = 140.0  # mm
SPACING_TOLERANCE = 0.02  # mm
MIN_HEAD = 1000  # voxels
CENTRE_DEPTH = 82  # voxels below the top of the head
VAULT = 100  # upper voxels of the head whose centroid gives the centre from left to right and from back to front


class UnusableScan(ValueError):
    """The scan fails a check of the protocol. `reason` is "coverage" or "mask"."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def load_scan(path, resample: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return the volume (float32) and its head mask. With `resample=False` the stored voxels are kept."""
    image = nib.as_closest_canonical(nib.load(path))
    if len(image.shape) == 4:
        image = nib.Nifti1Image(image.get_fdata(dtype=np.float32)[..., 0], image.affine)
    if len(image.shape) != 3:
        raise ValueError(f"expected a 3D volume, got shape {image.shape}")
    spacing = [float(z) for z in image.header.get_zooms()[:3]]
    coverage = min(n * z for n, z in zip(image.shape, spacing))
    if coverage < MIN_COVERAGE:
        raise UnusableScan("coverage", f"the scan covers only {coverage:.0f} mm along one axis")
    if resample and any(abs(z - 1.0) > SPACING_TOLERANCE for z in spacing):
        image = resample_to_output(image, voxel_sizes=(1.0, 1.0, 1.0), order=1, mode="constant", cval=0.0)
    volume = np.nan_to_num(image.get_fdata(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    volume = np.maximum(volume, 0.0)
    mask = head_mask(volume)
    if mask.sum() < MIN_HEAD:
        raise UnusableScan("mask", "no head found in the scan")
    return volume, mask


def head_mask(volume: np.ndarray) -> np.ndarray:
    """Head against background, as a boolean volume."""
    positive = volume[volume > 0]
    if positive.size < MIN_HEAD:
        return np.zeros(volume.shape, dtype=bool)
    low, high = float(np.percentile(positive, 1.0)), float(np.percentile(positive, 99.5))
    if high <= low + 1e-8:
        return volume > low
    counts, edges = np.histogram(np.clip(positive, low, high), bins=256, range=(low, high))
    mask = volume > _otsu(counts.astype(np.float64), 0.5 * (edges[:-1] + edges[1:]))
    if mask.sum() < MIN_HEAD:
        return mask
    labels, n = ndi.label(mask)
    if n > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == sizes.argmax()
    return ndi.binary_fill_holes(mask)


def _otsu(counts: np.ndarray, centres: np.ndarray) -> float:
    """Bin centre with the largest variance between the two classes."""
    below = np.cumsum(counts)
    above = below[-1] - below
    total = np.cumsum(counts * centres)
    ok = (below > 0) & (above > 0)
    variance = np.zeros_like(below)
    variance[ok] = below[ok] * above[ok] * (total[ok] / below[ok] - (total[-1] - total[ok]) / above[ok]) ** 2
    return float(centres[variance.argmax()])


def head_centre(mask: np.ndarray) -> np.ndarray:
    """Centre of the crops in voxels. It is the same for every crop size.

    A crop of 160 voxels then covers the head from 3 to 162 mm below its top.
    """
    top = int(np.flatnonzero(mask.any(axis=(0, 1)))[-1])
    columns = mask[:, :, max(top - VAULT + 1, 0):top + 1].sum(axis=2, dtype=np.int64)
    n = float(columns.sum())
    x = float(np.dot(columns.sum(axis=1), np.arange(mask.shape[0], dtype=np.float64))) / n
    y = float(np.dot(columns.sum(axis=0), np.arange(mask.shape[1], dtype=np.float64))) / n
    return np.array([x, y, top - CENTRE_DEPTH], dtype=np.float64)


def crop(volume: np.ndarray, centre: np.ndarray, size: int) -> np.ndarray:
    """Cube of `size` voxels around `centre`, filled with zeros outside the volume."""
    start = [int(round(float(c))) - size // 2 for c in centre]
    source = tuple(slice(max(a, 0), min(a + size, n)) for a, n in zip(start, volume.shape))
    target = tuple(slice(s.start - a, s.stop - a) for s, a in zip(source, start))
    out = np.zeros((size,) * 3, dtype=volume.dtype)
    out[target] = volume[source]
    return out
