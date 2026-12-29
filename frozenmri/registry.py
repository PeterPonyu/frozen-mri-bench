"""The registry of encoders. The facts are in registry.csv, one row per encoder; this module builds an encoder from its row."""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .encoders import Encoder

OCTANTS = "@octants"  # after the name of a residual encoder: read it like the nnFoundation CNN


@lru_cache(maxsize=1)
def table() -> pd.DataFrame:
    """The registry, indexed by the name of the encoder."""
    return pd.read_csv(Path(__file__).with_name("registry.csv"), index_col="name", keep_default_na=False)


def row_of(name: str) -> str:
    """The row of the registry that a name belongs to: the name without the mark for another readout."""
    return name.removesuffix(OCTANTS)


def build(name: str, weights: str | Path | None = None, device: str | None = None) -> Encoder:
    """Build an encoder with its weights.

    `name` is a row of the registry, or `path/to/file.py:Class` for an encoder of your own. `weights` is a file, or a folder
    that holds the file under the name of the encoder, for example `nnfoundation-vit.pth`. With `@octants` after its name, a
    ResEnc-L or AMAES encoder is read like the nnFoundation CNN.
    """
    row = row_of(name)
    module, _, cls = (table().loc[row, "encoder"] if row in table().index else name).rpartition(":")
    if row != name and row in table().index:
        cls += "Octants"
        if cls not in ("ResEncLOctants", "AMAESOctants"):
            raise KeyError(f"{row} has no second readout; {OCTANTS} is for the four ResEnc-L encoders and AMAES")
    if not module:
        raise KeyError(f"unknown encoder {name!r}; `frozenmri encoders` lists the registry")
    if module.endswith(".py"):
        spec = importlib.util.spec_from_file_location(Path(module).stem, module)
        source = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(source)
    else:
        source = importlib.import_module(f".encoders.{module}", __package__)
    return getattr(source, cls)(weights=weights_file(name, weights), device=device)


def weights_file(name: str, weights: str | Path | None) -> str | None:
    """Path of the weight file, or None for an encoder without one."""
    name = row_of(name)
    if name in table().index and not table().loc[name, "weights_page"]:
        return None
    if weights is None:
        if name in table().index:
            raise FileNotFoundError(f"{name} needs its weights: {table().loc[name, 'weights_page']}")
        return None
    path = Path(weights)
    if path.is_dir():
        found = [p for p in sorted(path.iterdir()) if p.is_file() and p.stem == name]
        if len(found) != 1:
            raise FileNotFoundError(f"expected one file named {name}.* in {path}, found {len(found)}")
        path = found[0]
    return str(path)


def sha256(path: str | Path) -> str:
    """Checksum of a weight file, to compare with the registry."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()
