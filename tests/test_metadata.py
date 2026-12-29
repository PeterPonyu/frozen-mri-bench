"""The descriptions must match the files that they describe."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import frozenmri
from frozenmri import registry, score

ROOT = Path(__file__).parent.parent
SCORES = sorted((ROOT / "published").glob("*.csv"))
CROISSANT = json.loads((ROOT / "croissant.json").read_text())


def test_croissant_describes_every_data_file():
    data = [ROOT / "frozenmri" / "registry.csv", *SCORES]
    assert len(data) == len(CROISSANT["distribution"]) == len(CROISSANT["recordSet"])
    for path, file, records in zip(data, CROISSANT["distribution"], CROISSANT["recordSet"]):
        assert ROOT / file["contentUrl"] == path and file["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert [f["source"]["extract"]["column"] for f in records["field"]] == pd.read_csv(path, nrows=0).columns.tolist()


def test_version_is_the_same_everywhere():
    project = re.search(r'^version = "(.+)"', (ROOT / "pyproject.toml").read_text(), re.M)[1]
    assert CROISSANT["version"] == frozenmri.__version__ == project


def test_every_family_has_a_card():
    cards = re.findall(r"^## (\S+)", (ROOT / "MODEL_CARDS.md").read_text(), re.M)
    assert {f.split()[0] for f in registry.table()["family"]} == set(cards)


def test_readme_shows_the_example():
    example = (ROOT / "examples" / "new_encoder.py").read_text().split('"""\n', 1)[1]
    assert f"```python\n{example}```" in (ROOT / "README.md").read_text()


def test_published_scores():
    for path in SCORES:
        table = pd.read_csv(path)
        assert set(table["encoder"]) == set(registry.table().index) and table["rank"].tolist() == list(range(1, 21))
        assert np.allclose(table.filter(like="site:").mean(axis=1), table["error"], atol=1e-5)
        if "after_ten" in table:
            assert np.allclose(table.filter(like="after_ten:").mean(axis=1), table["after_ten"], atol=1e-5)
    hbn, abide1 = (pd.read_csv(ROOT / "published" / f"{name}.csv") for name in ("hbn", "abide1"))
    agreement = score.agree(hbn, abide1, leave_out=["brainiac"]).iloc[0]
    shown = re.search(r"^ *abide1 as scored +(\d+) +(\d+) +(\S+)", (ROOT / "README.md").read_text(), re.M).groups()
    assert shown == ("19", "18", f"{agreement['rho']:.2f}")
