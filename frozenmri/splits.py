"""Build the table of a cohort from locally downloaded files. Every site is one held-out fold.

The table has one row per person: scan_id, site, path, age (years), male (1 or 0), case (1 patient, 0 control), status and
duplicate. `status` is "ok", or the reason why the input protocol refuses the scan. `duplicate` numbers the groups of scans
with identical voxels and is 0 for all others. The table names people and files. Keep it private.
"""
from __future__ import annotations

import hashlib
import os
import re
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from .inputs import UnusableScan, load_scan

COLUMNS = ["scan_id", "site", "path", "age", "male", "case", "status", "duplicate"]
HBN_SITES = ("SI", "RU", "CBIC", "CUNY")
HBN_SCANS = ("acq-VNavNorm", "acq-MPRAGE", "acq-VNav", "")  # order of preference if a person has several T1w scans


def build(cohort: str, source: Path, workers: int = 4) -> pd.DataFrame:
    """`cohort` is hbn, abide1 or adhd200 with its download folder, or "own" with a CSV of scan_id, site, path and age."""
    table = {"hbn": hbn, "abide1": abide1, "adhd200": adhd200, "own": own}[cohort](Path(source))
    if table["scan_id"].duplicated().any():
        raise ValueError("a scan_id occurs more than once")
    table = table.reindex(columns=COLUMNS[:6]).sort_values("scan_id").reset_index(drop=True)
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        table["status"], digests = zip(*pool.map(check, table["path"], chunksize=8))
    digests = pd.Series(digests)
    repeated = digests[digests.notna() & digests.duplicated(keep=False)]
    table["duplicate"] = (repeated.groupby(repeated).ngroup() + 1).reindex(table.index, fill_value=0)
    return table


def check(path: str) -> tuple[str, str | None]:
    """Status of a scan under the input protocol, and a fingerprint of its voxels."""
    try:
        voxels = np.asarray(nib.as_closest_canonical(nib.load(path)).dataobj, dtype=np.float32)
        digest = hashlib.sha256(str(voxels.shape).encode() + voxels.tobytes()).hexdigest()
    except Exception as error:  # a truncated or damaged file
        print(f"cannot read {path}: {error}")
        return "unreadable", None
    try:
        load_scan(path)
    except UnusableScan as refused:
        return refused.reason, digest
    return "ok", digest


def write(table: pd.DataFrame, path: Path) -> None:
    """Write the table so that only its owner can read it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", newline="") as file:
        table.to_csv(file, index=False)


def read(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path, dtype={"scan_id": str, "site": str, "path": str})
    if lost := {"scan_id", "site", "path", "age", "status", "duplicate"} - set(table.columns):
        raise ValueError(f"{path} lacks {', '.join(sorted(lost))}; build it with `frozenmri splits`")
    return table


def own(source: Path) -> pd.DataFrame:
    """A cohort of your own: a CSV with scan_id, site, path and age, and optionally male and case."""
    return pd.read_csv(source, dtype={"scan_id": str, "site": str, "path": str})


def hbn(root: Path) -> pd.DataFrame:
    """Healthy Brain Network: `Site-<name>/sub-*/anat/*_T1w.nii.gz` with one participant table per site.

    The tables of the releases, `HBN_R*_Pheno.csv`, give the sex of children for whom the table of the site does not.
    """
    root, released = root / "MRI" if (root / "MRI").is_dir() else root, {}
    for file in sorted({*root.glob("HBN_R*_Pheno.csv"), *root.parent.glob("HBN_R*_Pheno.csv")}):
        people = pd.read_csv(file, encoding="utf-8-sig")
        released |= {f"sub-{who}": female for who, female in zip(people["EID"].astype(str).str.strip(), people["Sex"]) if female in (0, 1)}
    rows = {}
    for site in HBN_SITES:
        folder = root / f"Site-{site}"
        names = [f"MRI_{site}_participants.csv", "participants.tsv"]
        found = [folder / n for n in (names[::-1] if site == "SI" else names) if (folder / n).is_file()]
        if not found:
            raise FileNotFoundError(f"no participant table in {folder}")
        people = pd.read_csv(found[0], sep=None, engine="python", encoding="utf-8-sig")
        people.columns = people.columns.str.strip().str.lower()
        person = _first(people, "participant_id", "anonymized_id", "subject_id", "eid")
        sex = pd.to_numeric(_first(people, "sex", "gender"), errors="coerce")  # 0 male, 1 female
        for who, age, female in zip(person.astype(str), pd.to_numeric(_first(people, "age"), errors="coerce"), sex):
            who = "sub-" + who.strip().removeprefix("sub-")
            scan = _hbn_scan(folder / who / "anat")
            if who not in rows and scan and np.isfinite(age):
                female = female if female in (0, 1) else released.get(who)
                rows[who] = dict(scan_id=who, site=site, path=str(scan), age=age, male={0: 1, 1: 0}.get(female))
    return pd.DataFrame(rows.values())


def _first(table: pd.DataFrame, *names: str) -> pd.Series:
    """The first of these columns that the table has."""
    for name in names:
        if name in table:
            return table[name]
    raise KeyError(f"expected one of the columns {', '.join(names)}")


def _hbn_scan(folder: Path) -> Path | None:
    scans = sorted(folder.glob("*_T1w.nii.gz"))
    return min(scans, key=lambda p: next(i for i, kind in enumerate(HBN_SCANS) if kind in p.name)) if scans else None


def _indi_scans(root: Path) -> pd.DataFrame:
    """The first T1w scan of every participant in `RawDataBIDS/<site>/sub-*/`."""
    rows = {}
    for path in sorted((root / "RawDataBIDS").glob("*/sub-*/**/anat/*_T1w.nii.gz")):
        site, person = path.relative_to(root / "RawDataBIDS").parts[:2]
        rows.setdefault(str(int(person.removeprefix("sub-"))), dict(site=site, path=str(path)))
    if not rows:
        raise FileNotFoundError(f"no T1w scans under {root / 'RawDataBIDS'}")
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("scan_id").reset_index()


def abide1(root: Path) -> pd.DataFrame:
    """ABIDE-I: the BIDS folders and the phenotype table `Phenotypic_V1_0b.csv`. Sites are named as in the table."""
    names = [root / "Phenotypic_V1_0b.csv", root / "Phenotypic_V1_0b_preprocessed1.csv"]
    people = pd.read_csv(next((n for n in names if n.is_file()), names[0]))
    people["scan_id"] = people["SUB_ID"].astype(int).astype(str)
    people = people.drop_duplicates("scan_id").rename(columns={"AGE_AT_SCAN": "age", "SITE_ID": "site"})
    people = people[people["age"].between(3, 90)]
    people["male"], people["case"] = people["SEX"].map({1: 1, 2: 0}), people["DX_GROUP"].map({1: 1, 2: 0})
    return _indi_scans(root).drop(columns="site").merge(people[["scan_id", "site", "age", "male", "case"]], on="scan_id")


def adhd200(root: Path) -> pd.DataFrame:
    """ADHD-200: the BIDS folders and the phenotype tables of the sites, `RawData/<site>/*.csv` or `pheno/*.csv`."""
    files = sorted((root / "pheno").glob("*.csv")) or sorted((root / "RawData").glob("*/*.csv"))
    rows = {}
    for file in files:
        people = pd.read_csv(file, encoding="utf-8-sig")
        people.columns = people.columns.str.strip().str.lower()
        key = next((c for c in people if "scandir" in c or "sub" in c), None)
        if key is None:
            print(f"{file.name}: skipped, because no column names the participant")
            continue
        for who, age, sex, dx in zip(people[key], *(pd.to_numeric(people[c], errors="coerce") for c in ("age", "gender", "dx"))):
            number = re.search(r"\d+", str(who))
            if number and 3 <= age <= 40:
                case = float(dx > 0) if dx >= 0 else None  # negative codes and gaps: diagnosis withheld
                rows.setdefault(str(int(number[0])), dict(age=age, male={1: 1, 0: 0}.get(sex), case=case))
    if not rows:
        raise FileNotFoundError(f"no phenotype tables under {root}")
    people = pd.DataFrame.from_dict(rows, orient="index").rename_axis("scan_id").reset_index()
    return _indi_scans(root).merge(people, on="scan_id")
