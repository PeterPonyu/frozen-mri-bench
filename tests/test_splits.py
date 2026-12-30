import shutil

import pandas as pd
import pytest

from frozenmri import splits
from frozenmri.synthetic import head, save


@pytest.fixture(scope="module")
def scans(tmp_path_factory):
    """Four small files: three heads with coarse voxels and one that misses part of the head."""
    folder = tmp_path_factory.mktemp("scans")
    for i in range(3):
        save(folder / f"{i}.nii.gz", head(i, (45, 55, 58), (4, 4, 4)), (4, 4, 4))
    save(folder / "slab.nii.gz", head(0, (45, 55, 30), (4, 4, 4)), (4, 4, 4))
    return folder


def put(scans, source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(scans / f"{source}.nii.gz", target)


def test_hbn(scans, tmp_path):
    people = {"SI": [("A1", 9.5, 0, 0), ("A2", 11, 1, 1)], "RU": [("B1", 8, 1, 2), ("B2", "", 0, 2)], "CBIC": [("C1", 7, "", 1)],
              "CUNY": [("D1", 12, 0, "slab")]}
    for site, rows in people.items():
        folder = tmp_path / "MRI" / f"Site-{site}"
        for who, _, _, scan in rows:
            put(scans, scan, folder / f"sub-{who}" / "anat" / f"sub-{who}_acq-VNavNorm_T1w.nii.gz")
        lines = ["participant_id\tSex\tAge", *(f"sub-{who}\t{sex}\t{age}" for who, age, sex, _ in rows)]
        (folder / "participants.tsv").write_text("\n".join(lines))
    put(scans, 2, tmp_path / "MRI" / "Site-SI" / "sub-A1" / "anat" / "sub-A1_acq-VNav_T1w.nii.gz")  # less preferred
    table = splits.build("hbn", tmp_path, workers=2).set_index("scan_id")
    assert list(table.index) == ["sub-A1", "sub-A2", "sub-B1", "sub-C1", "sub-D1"]  # B2 has no age
    assert "VNavNorm" in table.loc["sub-A1", "path"]
    assert table["status"].tolist() == ["ok", "ok", "ok", "ok", "coverage"]
    assert table["duplicate"].tolist() == [0, 1, 0, 1, 0]
    assert table["male"].fillna(-1).tolist() == [1, 0, 0, -1, 1]
    (tmp_path / "MRI" / "HBN_R9_Pheno.csv").write_text("EID,Sex,Age\nC1,1,7.0\nA1,1,9.5\n", encoding="utf-8-sig")
    table = splits.build("hbn", tmp_path, workers=2).set_index("scan_id")
    assert table["male"].tolist() == [1, 0, 0, 0, 1]  # the release fills in C1; the table of the site decides for A1


def test_abide1(scans, tmp_path):
    for site, who, scan in (("Yale", "0000001", 0), ("Yale", "0000002", 1), ("NYU", "0000003", 2)):
        put(scans, scan, tmp_path / "RawDataBIDS" / site / f"sub-{who}" / "anat" / f"sub-{who}_T1w.nii.gz")
    people = {"SITE_ID": ["YALE", "YALE", "NYU"], "SUB_ID": [1, 2, 3], "DX_GROUP": [1, 2, 2],
              "AGE_AT_SCAN": [9.1, 12, -9999], "SEX": [1, 2, 1]}
    pd.DataFrame(people).to_csv(tmp_path / "Phenotypic_V1_0b.csv", index=False)
    table = splits.build("abide1", tmp_path, workers=1)
    assert table[["scan_id", "site", "male", "case"]].values.tolist() == [["1", "YALE", 1, 1], ["2", "YALE", 0, 0]]


def test_adhd200(scans, tmp_path, capsys):
    for site, who, run, scan in (("KKI", "1111111", 2, 0), ("KKI", "1111111", 1, 1), ("OHSU", "2222222", 1, 2), ("Peking_1", "3333333", 1, 0)):
        put(scans, scan, tmp_path / "RawDataBIDS" / site / f"sub-{who}" / "ses-1" / "anat" / f"sub-{who}_ses-1_run-{run}_T1w.nii.gz")
    (tmp_path / "pheno").mkdir()
    (tmp_path / "pheno" / "KKI.csv").write_text("ScanDir ID,Gender,Age,DX\n1111111,0,12.4,3\n")
    (tmp_path / "pheno" / "OHSU.csv").write_text("ScanDir ID,Gender,Age,DX\n2222222,1,8.8,-999\n")
    (tmp_path / "pheno" / "Peking_1_test.csv").write_text("ID,Gender,Age,DX\n3333333,1,10,0\n")  # as in the release
    table = splits.build("adhd200", tmp_path, workers=1).set_index("scan_id")
    assert sorted(table.index) == ["1111111", "2222222"] and "Peking_1_test.csv: skipped" in capsys.readouterr().out
    assert "run-1" in table.loc["1111111", "path"]
    assert table.loc["1111111", ["male", "case"]].tolist() == [0, 1] and pd.isna(table.loc["2222222", "case"])


def test_table_is_private_and_complete(scans, tmp_path):
    people = {"scan_id": ["01", "02"], "site": ["x", "y"], "path": [str(scans / f"{i}.nii.gz") for i in (0, 1)], "age": [10, 11]}
    pd.DataFrame(people).to_csv(tmp_path / "own.csv", index=False)
    splits.write(splits.build("own", tmp_path / "own.csv", workers=1), tmp_path / "out.csv")
    assert (tmp_path / "out.csv").stat().st_mode & 0o077 == 0
    assert splits.read(tmp_path / "out.csv")["scan_id"].tolist() == ["01", "02"]
    with pytest.raises(ValueError, match="frozenmri splits"):
        splits.read(tmp_path / "own.csv")


def test_damaged_file_is_reported(tmp_path):
    (tmp_path / "bad.nii.gz").write_bytes(b"not an image")
    assert splits.check(str(tmp_path / "bad.nii.gz")) == ("unreadable", None)
