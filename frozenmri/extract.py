"""Run frozen encoders over the scans of a table and store one feature file per encoder."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import __version__, intensity, registry
from .inputs import load_scan


class Scans(torch.utils.data.Dataset):
    def __init__(self, paths: list[str], resample: bool) -> None:
        self.paths, self.resample = paths, resample

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        return load_scan(self.paths[i], self.resample)


def extract(table: pd.DataFrame, names: list[str], out: Path, weights: str | None = None, device: str | None = None,
            stored_voxels: bool = False, step: str | None = None, workers: int = 4, pick_kernels: bool = False,
            save_every: int = 200) -> None:
    """Write `<out>/<name>.npz` for every encoder in `names`. Scans that a file already holds are not read again.

    With `pick_kernels`, the GPU library times several convolution kernels and takes the fastest. The features of the study
    were made in this way. The choice can differ from run to run, and the features then differ slightly.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = pick_kernels
    table = table[table["status"] == "ok"]
    out.mkdir(parents=True, exist_ok=True)
    settings = {"voxels": "stored" if stored_voxels else "1.0 mm", "intensity_step": step or "none",
                "kernels": "picked" if pick_kernels else "fixed"}
    encoders, files = {}, {}
    for name in names:
        file = files[name] = FeatureFile(out / f"{file_stem(name)}.npz", settings)
        if set(table["scan_id"]) <= set(file.rows):
            print(f"{name}: complete")
            continue
        path = registry.weights_file(name, weights)
        digest = registry.sha256(path) if path else ""
        if file.rows and file.info["weights_sha256"] != digest:
            raise ValueError(f"{file.path} was made with other weights")
        row = registry.row_of(name)
        if row in registry.table().index and digest != registry.table().loc[row, "weights_sha256"]:
            print(f"{name}: these weights are not the file that was evaluated in the study")
        file.info |= {"encoder": name, "version": __version__, "weights_sha256": digest}
        encoders[name] = registry.build(name, weights, device)
        file.info["parameters"] = sum(p.numel() for p in encoders[name].network.parameters())
    todo = table[[any(i not in files[n].rows for n in encoders) for i in table["scan_id"]]] if encoders else table[:0]
    scans = torch.utils.data.DataLoader(Scans(todo["path"].tolist(), not stored_voxels), batch_size=None, num_workers=workers)
    for k, (scan_id, (volume, mask)) in enumerate(zip(todo["scan_id"], scans), 1):
        volume, mask = volume.numpy(), mask.numpy()
        if step:
            volume = intensity.apply(step, volume, mask, device)
        for name, encoder in encoders.items():
            if scan_id not in files[name].rows:
                start = time.perf_counter()
                files[name].rows[scan_id] = np.asarray(encoder(volume, mask), dtype=np.float32)
                files[name].seconds.append(time.perf_counter() - start)
        if k % save_every == 0 or k == len(todo):
            for name in encoders:
                files[name].save()
            print(f"{k} of {len(todo)} scans", flush=True)


class FeatureFile:
    """Feature vectors by scan, with a note on how they were made."""

    def __init__(self, path: Path, settings: dict[str, str]) -> None:
        self.path, self.info, self.rows, self.seconds = path, dict(settings), {}, []
        if path.exists():
            with np.load(path) as saved:
                self.info = json.loads(str(saved["info"]))
                self.rows = dict(zip(saved["scan_id"].tolist(), saved["features"]))
            if (stored := {k: self.info[k] for k in settings}) != settings:
                raise ValueError(f"{path} was made with other settings: {stored}")

    def save(self) -> None:
        if self.seconds:
            self.info["seconds_per_scan"] = round(float(np.median(self.seconds)), 4)
        part = self.path.with_suffix(".part")
        with open(part, "wb") as file:
            np.savez_compressed(file, scan_id=np.array(list(self.rows)), features=np.stack(list(self.rows.values())),
                                info=np.array(json.dumps(self.info)))
        os.replace(part, self.path)


def file_stem(name: str) -> str:
    """Name of the feature file. An encoder given as `file.py:Class` is stored under the name of the class."""
    return name.rpartition(":")[2]
