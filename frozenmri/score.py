"""Score feature files at held-out sites."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from . import probes, stats

LABELS = {"age": "age", "sex": "male", "diagnosis": "case", "site": "site"}
FEW_SITES = 6  # below this number, intervals describe the scans at the given sites; from it on, the draw of the sites


def select(table: pd.DataFrame, target: str = "age", max_age: float | None = None, min_site: int = 1,
           drop_duplicates: bool = False) -> pd.DataFrame:
    """The scans to score: usable, with the label, within the age limit, and at sites with enough of them."""
    keep = (table["status"] == "ok") & table["age"].notna() & table[LABELS[target]].notna()
    if max_age is not None:
        keep &= table["age"] <= max_age
    if drop_duplicates:
        keep &= table["duplicate"] == 0
    table = table[keep]
    table = table[table.groupby("site")["scan_id"].transform("size") >= min_site]
    return table.sort_values("scan_id").reset_index(drop=True)


def features(path: Path, scan_ids: pd.Series) -> np.ndarray:
    """Features in the order of `scan_ids`, in double precision."""
    with np.load(path) as saved:
        row = {scan: i for i, scan in enumerate(saved["scan_id"].tolist())}
        missing = [s for s in scan_ids if s not in row]
        if missing:
            raise ValueError(f"{path.name} has no features for {len(missing)} of {len(scan_ids)} scans")
        x = saved["features"][[row[s] for s in scan_ids]].astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"{path.name} holds values that are not finite")
    return x


def score(files: list[Path], table: pd.DataFrame, target: str = "age", probe: str = "ridge",
          fit_table: pd.DataFrame | None = None, fit_folder: Path | None = None, by_institution: bool = False, workers: int = 1,
          groups: list[float] | None = None) -> pd.DataFrame:
    """One row per feature file, best first.

    Age: mean absolute error in years, averaged over the held-out sites, with intervals, and the same error after a correction with
    ten scans of the site. Sex and diagnosis: area under the curve (AUC), averaged over the sites that have both classes. Site: AUC
    of naming the site. With `fit_table`, the age probe is fitted on that cohort and applied here without refitting. With
    `by_institution`, no probe is fitted on another collection of the institution where it is tested: sites whose names differ only in
    a final _1 or _2 count as one institution. With `groups`, the ages that separate age groups, the error for age is also given for
    females, males and each age group (see `group_errors`).
    """
    tasks = [(file, table, target, probe, fit_table, fit_folder and fit_folder / file.name, by_institution) for file in files]
    with ProcessPoolExecutor(workers, get_context("spawn"), initializer=_use_one_thread) as pool:
        results = list(pool.map(_evaluate, tasks))
    names = [f.stem for f in files]
    if target == "age":
        residuals = np.stack(results, axis=1)
        out = _error_table(residuals, names, table["site"].to_numpy())
        return out if groups is None else out.merge(group_errors(residuals, names, table, groups), on="encoder")
    if target == "site":
        out = pd.DataFrame({"encoder": names, "scans": len(table), "auc": results})
    else:
        sites = [s for s, v in results[0].items() if v is not None]
        out = pd.DataFrame({"encoder": names, "scans": len(table), "auc": [np.mean([r[s] for s in sites]) for r in results],
                            **{f"site:{s}": [r[s] for r in results] for s in sites}})
    out.insert(1, "rank", rankdata(-out["auc"]))
    return out.sort_values("auc", ascending=False, ignore_index=True)


def _use_one_thread() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"  # for libraries that are loaded later
    threadpool_limits(1)


def _evaluate(task):
    """Predicted minus true age of the scans (age), AUC by site (sex, diagnosis) or one AUC (site)."""
    file, table, target, probe, fit_table, fit_file, by_institution = task
    x, sites = features(file, table["scan_id"]), table["site"].to_numpy()
    institutions = table["site"].str.replace(r"_\d+$", "", regex=True).to_numpy() if by_institution else None
    if target == "site":
        return probes.site_decodability(x, sites)
    if target == "age":
        age = table["age"].to_numpy(dtype=float)
        if fit_table is None:
            predicted = probes.leave_one_site_out(probes.AGE_PROBES[probe], x, age, sites, institutions)
        else:
            known = features(fit_file, fit_table["scan_id"])
            predicted = probes.moved(known, fit_table["age"].to_numpy(dtype=float), fit_table["site"].to_numpy(), x)
        return predicted - age
    y = table[LABELS[target]].to_numpy(dtype=int)
    p = probes.leave_one_site_out(probes.logistic, x, y, sites, institutions)
    return {s: float(roc_auc_score(y[sites == s], p[sites == s])) if len(set(y[sites == s])) == 2 else None for s in np.unique(sites)}


def _error_table(residuals: np.ndarray, names: list[str], sites: np.ndarray) -> pd.DataFrame:
    errors, order = np.abs(residuals), np.unique(sites)
    means, (large, corrected) = stats.site_means(errors, sites), stats.after_ten_scans(residuals, sites)
    draws = stats.resample_scans(errors, sites) if len(order) < FEW_SITES else stats.resample_sites(means)
    error = means.mean(axis=0)
    out = pd.DataFrame({"encoder": names, "rank": rankdata(error), "scans": len(errors), "error": error})
    out["error_low"], out["error_high"] = stats.interval(draws)
    if len(large):
        out["after_ten"] = corrected.mean(axis=0)
    out["rank_low"], out["rank_high"] = stats.interval(rankdata(draws, axis=1))
    out["worst_site"] = means.max(axis=0)
    first = error.argmin()
    others = [i for i in range(len(names)) if i != first]
    out["behind_first"] = error - error[first]
    out["behind_low"], out["behind_high"] = stats.interval(draws - draws[:, [first]])
    if len(order) < FEW_SITES and others:
        test = np.array([stats.paired_difference(errors[:, i], errors[:, first], sites) for i in others])
        out.loc[others, ["behind_low", "behind_high"]] = test[:, 1:3]
        out.loc[others, "behind_q"] = stats.benjamini_hochberg(test[:, 3])
    for kind, where, rows in (("site", order, means), ("after_ten", large, corrected)):
        for site, row in zip(where, rows):
            out[f"{kind}:{site}"] = row
    return out.sort_values("error", ignore_index=True)


def group_errors(residuals: np.ndarray, names: list[str], table: pd.DataFrame, limits: list[float] | tuple = ()) -> pd.DataFrame:
    """Error for females, males and age groups, from the same predictions as the score, in columns named `group:...`.

    The error of a group is its mean absolute error at each site, averaged over the sites where it has scans. People whose sex is not
    known are in neither of the first two groups. `limits` are the ages that separate the age groups, and each belongs to the older
    group: 10 and 14 give under 10, 10 to 14, and 14 and over.
    """
    age, sites = table["age"].to_numpy(dtype=float), table["site"].to_numpy()
    members = {"female": table["male"] == 0, "male": table["male"] == 1}
    limits = sorted(limits)
    for low, high in zip([None, *limits], [*limits, None]) if limits else ():
        name = f"under {high:g}" if low is None else f"{low:g} and over" if high is None else f"{low:g} to {high:g}"
        members[name] = pd.Series((age >= (-np.inf if low is None else low)) & (age < (np.inf if high is None else high)))
    out = pd.DataFrame({"encoder": names})
    for name, inside in members.items():
        if (inside := inside.to_numpy(dtype=bool)).any():
            out[f"group:{name}"] = stats.site_means(np.abs(residuals[inside]), sites[inside]).mean(axis=0)
    return out


def beside(own: pd.DataFrame, others: pd.DataFrame) -> pd.DataFrame:
    """Your encoders and those of another score table in one ranking, over the sites that both tables have.

    The errors after ten scans stay if both tables have them, and so do those of groups if both tables also have the same sites. Intervals
    do not: they would need the scans of both. An encoder that is in both tables is taken from yours.
    """
    table = pd.concat([own, others[~others["encoder"].isin(own["encoder"])]], ignore_index=True)
    shared = {kind: [f"{kind}:{s}" for s in _sites(own, kind) if s in _sites(others, kind)] for kind in ("site", "after_ten")}
    if not shared["site"]:
        raise ValueError("the two score tables have no site in common")
    error = table[shared["site"]].mean(axis=1)
    out = pd.DataFrame({"encoder": table["encoder"], "rank": rankdata(error), "scans": table["scans"], "error": error})
    if shared["after_ten"]:
        out["after_ten"] = table[shared["after_ten"]].mean(axis=1)
    same = set(_sites(own)) == set(_sites(others))
    groups = [f"group:{g}" for g in _sites(own, "group") if same and g in _sites(others, "group")]
    return out.join(table[shared["site"] + shared["after_ten"] + groups]).sort_values("error", ignore_index=True)


def agree(first: pd.DataFrame, second: pd.DataFrame, leave_out: list[str] | tuple = (), same_sites: bool = False) -> pd.DataFrame:
    """Rank agreement of two score tables, with a 95% interval over the sites of the second (or of both, if they are the same).

    The first row compares the scores at all sites. If the second table has errors after a correction with ten scans, further rows use
    only the sites with such errors: once more as scored, then with the corrected errors of the second table, then with those of both.
    Four or fewer sites are too few to resample. The interval is then left out.
    """
    shared = [e for e in first["encoder"] if e in set(second["encoder"]) and e not in leave_out]
    a, b = (t.set_index("encoder").loc[shared] for t in (first, second))
    pairs = [("as scored", _means(a), _means(b))]
    if large := _sites(b, "after_ten"):
        corrected = _sites(a, "after_ten")
        fixed, scored = _means(a, large if same_sites else corrected or _sites(a)), _means(b, large)
        if fixed.shape != pairs[0][1].shape or scored.shape != pairs[0][2].shape:
            pairs.append(("as scored, sites with 25 scans", fixed, scored))
        if not same_sites:
            pairs.append(("second after ten scans", fixed, _means(b, large, "after_ten")))
        if corrected:
            pairs.append(("both after ten scans", _means(a, corrected, "after_ten"), _means(b, large, "after_ten")))
    rows = []
    for name, x, y in pairs:
        rho, low, high = stats.agreement(x if same_sites else x.mean(axis=0), y)
        rows.append({"compared": name, "encoders": len(shared), "sites": len(y), "rho": rho, "low": low, "high": high})
        if len(y) <= 4:
            rows[-1].update(low=np.nan, high=np.nan)
    return pd.DataFrame(rows)


def _sites(table: pd.DataFrame, kind: str = "site") -> list[str]:
    return [c.partition(":")[2] for c in table if c.startswith(f"{kind}:")]


def _means(table: pd.DataFrame, sites: list[str] | None = None, kind: str = "site") -> np.ndarray:
    """Sites by encoders, lower is better."""
    values = table[[f"{kind}:{s}" for s in sites or _sites(table, kind)]].to_numpy().T
    return 1 - values if "auc" in table else values
