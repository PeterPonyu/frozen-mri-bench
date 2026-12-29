"""The whole route on made-up heads: table, features, scores, agreement."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from frozenmri import score
from frozenmri.cli import main
from frozenmri.synthetic import cohort as make_cohort

EXAMPLE = str(Path(__file__).parent.parent / "examples" / "new_encoder.py") + ":SmallCNN"
NOISE = str(Path(__file__).with_name("noise.py")) + ":Noise"


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    """24 heads at four sites with coarse voxels. The share of scalp and brain, and so the features, follow age."""
    folder = tmp_path_factory.mktemp("cohort")
    make_cohort(folder, voxel=4)
    main(["splits", "own", str(folder / "scans.csv"), "--out", str(folder / "table.csv"), "--workers", "2"])
    main(["extract", "--table", str(folder / "table.csv"), "--encoder", EXAMPLE, NOISE, "--out", str(folder / "features"),
          "--device", "cpu", "--stored-voxels", "--workers", "2"])
    return folder


def test_feature_files(cohort, capsys):
    with np.load(cohort / "features" / "SmallCNN.npz") as saved:
        assert saved["features"].shape == (24, 64) and '"voxels": "stored"' in str(saved["info"])
    again = ["extract", "--table", str(cohort / "table.csv"), "--encoder", EXAMPLE, "--out", str(cohort / "features"), "--device", "cpu"]
    main([*again, "--stored-voxels"])
    assert "complete" in capsys.readouterr().out
    for other in ([], ["--stored-voxels", "--pick-kernels"]):
        with pytest.raises(ValueError, match="other settings"):
            main([*again, *other])


def test_scores_and_agreement(cohort, capsys):
    run = ["score", "--table", str(cohort / "table.csv"), "--features", str(cohort / "features"), "--workers", "2"]
    main([*run, "--out", str(cohort / "age.csv")])
    scores = pd.read_csv(cohort / "age.csv").set_index("encoder")
    age = pd.read_csv(cohort / "table.csv")["age"]
    assert scores.index.tolist() == ["SmallCNN", "Noise"] and scores["rank"].tolist() == [1, 2]
    assert scores.loc["SmallCNN", "error"] < 0.6 * np.abs(age - age.mean()).mean()
    assert np.allclose(scores["error"], scores.filter(like="site:").mean(axis=1), atol=1e-4)
    assert "after_ten" not in scores  # no site has 25 scans
    assert ((scores["error_low"] < scores["error"]) & (scores["error"] < scores["error_high"])).all()
    capsys.readouterr()
    main(["agree", str(cohort / "age.csv"), str(cohort / "age.csv")])
    assert capsys.readouterr().out.splitlines()[1].split() == ["age", "as", "scored", "2", "4", "1.00", "NaN", "NaN"]  # too few sites to resample
    more_sites = {f"site:{i}": [1, 2] for i in range(6)}
    pd.DataFrame({"encoder": ["SmallCNN", "Noise"], **more_sites}).to_csv(cohort / "other.csv", index=False)
    main(["agree", str(cohort / "age.csv"), str(cohort / "age.csv"), str(cohort / "other.csv")])
    assert capsys.readouterr().out.splitlines()[2].split() == ["other", "as", "scored", "2", "6", "1.00", "1.00", "1.00"]


def test_scores_after_ten_scans(tmp_path, capsys):
    """Made-up features of 170 scans. Four sites shift the predictions of each encoder in another way, which hides the order of the encoders."""
    rng = np.random.default_rng(0)
    sizes = {"A_1": 40, "A_2": 40, "B": 35, "C": 35, "D": 20}
    table = pd.DataFrame({"site": np.repeat(list(sizes), list(sizes.values())), "age": rng.uniform(6, 20, 170), "path": "", "status": "ok", "duplicate": 0})
    table.insert(0, "scan_id", [f"scan{i:03d}" for i in range(170)])
    table.to_csv(tmp_path / "table.csv", index=False)
    (tmp_path / "features").mkdir()
    for encoder, noise in {"good": 1.0, "fair": 2.0, "poor": 3.0}.items():
        shift = table["site"].map(dict(zip(sizes, rng.normal(0, 4, 5))))
        x = (table["age"] + shift + rng.normal(0, noise, 170)).to_numpy()[:, None] * [1, -1, 1, -1]
        np.savez(tmp_path / "features" / f"{encoder}.npz", scan_id=table["scan_id"].to_numpy(str), features=x)
    run = ["score", "--table", str(tmp_path / "table.csv"), "--features", str(tmp_path / "features"), "--workers", "1", "--out"]
    main([*run, str(tmp_path / "scores.csv")])
    assert "after_ten:" not in capsys.readouterr().out  # the errors at single sites are in the file only
    scores = pd.read_csv(tmp_path / "scores.csv").set_index("encoder")
    assert scores.filter(like="after_ten:").columns.tolist() == ["after_ten:A_1", "after_ten:A_2", "after_ten:B", "after_ten:C"]
    assert np.allclose(scores["after_ten"], scores.filter(like="after_ten:").mean(axis=1), atol=1e-4)
    assert (scores["after_ten"] < scores["error"]).all() and scores["after_ten"].sort_values().index.tolist() == ["good", "fair", "poor"]
    main([*run, str(tmp_path / "by_institution.csv"), "--by-institution"])
    other = pd.read_csv(tmp_path / "by_institution.csv").set_index("encoder").loc[scores.index]
    changed = [c for c in scores.filter(like="site:") if not np.allclose(scores[c], other[c], atol=1e-6)]
    assert changed == ["site:A_1", "site:A_2"]
    main(["agree", str(tmp_path / "scores.csv"), str(tmp_path / "by_institution.csv")])
    rows = [line.split()[-5:-2] for line in capsys.readouterr().out.splitlines()[-4:]]
    assert [r[:2] for r in rows] == [["3", "5"], ["3", "4"], ["3", "4"], ["3", "4"]] and rows[3][2] == "1.00"
    main([*run, str(tmp_path / "beside.csv"), "--encoder", "poor", "--beside", str(tmp_path / "scores.csv")])
    assert "5 sites in common" in capsys.readouterr().out
    beside = pd.read_csv(tmp_path / "beside.csv").set_index("encoder").loc[scores.index]
    assert (beside["rank"] == scores["rank"]).all() and np.allclose(beside["after_ten"], scores["after_ten"], atol=1e-4)


def test_groups_of_people(tmp_path, capsys):
    """One encoder knows the ages of males, another those of females, so the two groups rank them the other way round. Sex is not known for everyone."""
    rng, n = np.random.default_rng(0), 240
    table = pd.DataFrame({"scan_id": [f"scan{i:03d}" for i in range(n)], "site": np.repeat(list("ABCD"), 60), "age": rng.uniform(6, 20, n), "path": "",
                          "male": np.tile([0, 1, np.nan], 80), "status": "ok", "duplicate": 0})
    table.to_csv(tmp_path / "table.csv", index=False)
    (tmp_path / "features").mkdir()
    for encoder, noise in {"males": (4.0, 0.5), "both": (2.0, 2.0), "females": (0.5, 4.0)}.items():
        x = table["age"] + rng.normal(0, 1, n) * table["male"].map(dict(enumerate(noise))).fillna(2.0)
        np.savez(tmp_path / "features" / f"{encoder}.npz", scan_id=table["scan_id"].to_numpy(str), features=x.to_numpy()[:, None])
    run = ["score", "--table", str(tmp_path / "table.csv"), "--features", str(tmp_path / "features"), "--workers", "1"]
    main([*run, "--groups", "10", "14", "--out", str(tmp_path / "groups.csv")])
    scores, printed = pd.read_csv(tmp_path / "groups.csv").set_index("encoder"), capsys.readouterr().out
    assert scores.filter(like="group:").columns.tolist() == [f"group:{g}" for g in ("female", "male", "under 10", "10 to 14", "14 and over")]
    assert scores["group:male"].sort_values().index.tolist() == ["males", "both", "females"] == scores["group:female"].sort_values().index.tolist()[::-1]
    assert "rank agreement between the groups" in printed and "-1.0" in printed
    main([*run, "--groups", "--out", str(tmp_path / "sex.csv")])  # without ages: females and males only
    assert pd.read_csv(tmp_path / "sex.csv").filter(like="group:").columns.tolist() == ["group:female", "group:male"]
    main([*run, "--encoder", "both", "--groups", "10", "--beside", str(tmp_path / "groups.csv"), "--out", str(tmp_path / "beside.csv")])
    kept = pd.read_csv(tmp_path / "beside.csv").set_index("encoder").loc[scores.index]
    assert kept.filter(like="group:").columns.tolist() == ["group:female", "group:male", "group:under 10"] and np.allclose(kept["group:male"], scores["group:male"], atol=1e-4)


def test_group_errors_are_means_over_sites():
    """A small site counts as much as a large one, and a site without the group does not count."""
    table = pd.DataFrame({"site": ["A", "A", "A", "B", "C"], "age": [9.0, 10.0, 9.0, 9.5, 14.0], "male": [0, 0, 1, 0, 1]})
    out = score.group_errors(np.array([[1.0], [-3.0], [8.0], [4.0], [-6.0]]), ["x"], table, [14, 10]).iloc[0]
    assert out.to_dict() == {"encoder": "x", "group:female": 3.0, "group:male": 7.0, "group:under 10": 4.25, "group:10 to 14": 3.0, "group:14 and over": 6.0}


def test_own_encoder_beside_others():
    """The errors are means over the sites that both tables have, as scored and after ten scans."""
    own = pd.DataFrame({"encoder": ["mine"], "scans": [90], "site:A": [1.0], "site:B": [2.0], "site:C": [9.0], "after_ten:A": [0.5], "after_ten:B": [1.5]})
    others = pd.DataFrame({"encoder": ["x", "mine", "y"], "scans": 80, "site:B": [1.0, 5.0, 3.0], "site:A": [1.5, 5.0, 3.0], "after_ten:A": [1.0, 5.0, 2.0]})
    both = score.beside(own, others)
    assert both["encoder"].tolist() == ["x", "mine", "y"] and both["rank"].tolist() == [1, 2, 3]
    assert both["error"].tolist() == [1.25, 1.5, 3.0] and both["after_ten"].tolist() == [1.0, 0.5, 2.0] and both["scans"].tolist() == [80, 90, 80]
    assert score.agree(both, both)["compared"].str.contains("after ten scans").sum() == 2
    with pytest.raises(ValueError, match="no site in common"):
        score.beside(own, others.filter(regex="encoder|scans|after_ten"))


def test_moved_probe_and_missing_files(cohort):
    run = ["score", "--table", str(cohort / "table.csv"), "--features", str(cohort / "features"), "--out", str(cohort / "moved.csv")]
    main([*run, "--fit-table", str(cohort / "table.csv"), "--fit-features", str(cohort / "features"), "--max-age", "15", "--min-site", "2"])
    assert (pd.read_csv(cohort / "moved.csv")["scans"] == (pd.read_csv(cohort / "table.csv")["age"] <= 15).sum()).all()
    with pytest.raises(SystemExit, match="no features of brainiac"):
        main([*run, "--encoder", "brainiac"])
