"""Made-up heads, to try the commands and to test the code. They look roughly like T1-weighted scans and show no person."""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


def head(seed: int = 0, shape=(180, 220, 230), spacing=(1.0, 1.0, 1.0), scale: float = 1.0) -> np.ndarray:
    """Scalp, dark skull, folded brain, neck and noise, in right-anterior-superior order."""
    rng = np.random.default_rng(seed)
    x, y, z = np.meshgrid(*[(np.arange(n) - n / 2) * s / scale for n, s in zip(shape, spacing)], indexing="ij", sparse=True)
    shell = np.sqrt((x / 74) ** 2 + (y / 93) ** 2 + ((z - 14) / 88) ** 2)  # 1 at the skin
    a, b, c = rng.uniform(0, 2 * np.pi, 3)
    folds = np.cos(x / 5 + 2 * np.sin(y / 9 + a)) * np.cos(y / 6 + b) * np.cos(z / 5.5 + c)
    volume = np.zeros(shape, dtype=np.float32)
    neck = (np.hypot(x / 52, (y + 12) / 58) < 1) & (z < -20)
    volume[np.broadcast_to(neck, shape)] = 420
    volume[shell < 1] = 700
    volume[shell < 0.94] = 90
    brain = shell < 0.88
    volume[brain] = (560 + 180 * folds + 120 * (shell < 0.5))[brain]
    stem = (np.hypot(x / 14, (y + 12) / 14) < 1) & (z < -40)  # joins brain and neck, so that the head is one piece
    volume[np.broadcast_to(stem, shape)] = 600
    volume *= 1 + 0.15 * np.sin(x / 80 + a) + 0.1 * np.cos(y / 90)
    return np.abs(volume + rng.normal(0, 14, shape).astype(np.float32))


def save(path, volume: np.ndarray, spacing=(1.0, 1.0, 1.0), axes: str = "RAS") -> None:
    """Write a volume given in right-anterior-superior order with its axes stored in another order."""
    image = nib.Nifti1Image(np.round(volume).astype(np.int16), np.diag([*spacing, 1.0]))
    transform = nib.orientations.ornt_transform(nib.io_orientation(image.affine), nib.orientations.axcodes2ornt(axes))
    nib.save(image.as_reoriented(transform), path)


def cohort(folder: Path, people: int = 24, voxel: float = 2.0, seed: int = 0) -> Path:
    """Write the heads of made-up children at four sites, and the table that `frozenmri splits own` reads. Heads grow with age."""
    folder.mkdir(parents=True, exist_ok=True)
    ages, rows = np.random.default_rng(seed).uniform(6, 18, people), []
    shape = tuple(round(mm / voxel) for mm in (180, 220, 232))
    for i, age in enumerate(ages):
        path = (folder / f"head{i:02d}.nii.gz").resolve()
        save(path, head(i, shape, (voxel,) * 3, scale=0.8 + age / 60), (voxel,) * 3)
        rows.append(dict(scan_id=f"head{i:02d}", site="ABCD"[i % 4], path=str(path), age=round(age, 2), male=i // 4 % 2))
    pd.DataFrame(rows).to_csv(folder / "scans.csv", index=False)
    return folder / "scans.csv"
