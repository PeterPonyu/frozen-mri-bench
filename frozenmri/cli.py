"""Command line: list the encoders, make a trial cohort, build a cohort table, extract features, score them, compare two rankings."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import registry


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="frozenmri", description="Benchmark of frozen 3D brain-MRI encoders at held-out sites.")
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("encoders", help="list the registry")
    p.set_defaults(run=list_encoders)

    p = commands.add_parser("demo", help="write 24 made-up heads at four sites, to try the other commands")
    p.add_argument("folder", type=Path)
    p.set_defaults(run=make_demo)

    p = commands.add_parser("splits", help="build the table of a cohort from downloaded files")
    p.add_argument("cohort", choices=("hbn", "abide1", "adhd200", "own"))
    p.add_argument("source", type=Path, help="download folder of the cohort; for `own`, a CSV with scan_id, site, path and age")
    p.add_argument("--out", type=Path, required=True, help="CSV to write; it names people, so keep it private")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(run=make_splits)

    p = commands.add_parser("extract", help="run encoders over the scans of a table")
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--encoder", nargs="+", required=True, help="names from the registry, `all`, or file.py:Class for your own")
    p.add_argument("--weights", help="weight file, or a folder with one file per encoder, named after it")
    p.add_argument("--out", type=Path, required=True, help="folder for the feature files")
    p.add_argument("--stored-voxels", action="store_true", help="skip the resampling to 1.0 mm")
    p.add_argument("--intensity", metavar="STEP", help="intensity step before the encoder's own, for example field+quantile")
    p.add_argument("--pick-kernels", action="store_true", help="let the GPU library take the fastest convolution kernels, as in the study; "
                   "quicker, but features can differ slightly from run to run")
    p.add_argument("--device", help="cuda or cpu; default: cuda if there is one")
    p.add_argument("--workers", type=int, default=4, help="processes that read scans")
    p.set_defaults(run=run_extract)

    p = commands.add_parser("score", help="rank feature files by their error at held-out sites")
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True, help="folder with the feature files of this cohort")
    p.add_argument("--encoder", nargs="+", help="score only these; default: every file in the folder")
    p.add_argument("--target", choices=("age", "sex", "diagnosis", "site"), default="age")
    p.add_argument("--probe", choices=("ridge", "neighbours", "perceptron"), default="ridge", help="probe for age")
    p.add_argument("--max-age", type=float, help="use participants up to this age")
    p.add_argument("--min-site", type=int, default=1, help="use sites with at least this many scans")
    p.add_argument("--drop-duplicates", action="store_true", help="leave out every scan with an identical twin")
    p.add_argument("--by-institution", action="store_true", help="fit no probe on another collection of the institution where it is tested, "
                   "as for UM_1 and UM_2 of ABIDE-I: names that differ only in a final number belong together")
    p.add_argument("--groups", type=float, nargs="*", metavar="AGE", help="give the error for age also for females, for males, and for the age "
                   "groups that these ages separate, for example --groups 10 14")
    p.add_argument("--fit-table", type=Path, help="fit the age probe on this cohort and move it here unchanged")
    p.add_argument("--fit-features", type=Path, help="feature folder of the cohort in --fit-table")
    p.add_argument("--beside", type=Path, help="another score table for age, for example one of published/: rank your encoders among its own")
    p.add_argument("--out", type=Path, required=True, help="CSV to write")
    p.add_argument("--workers", type=int, default=4, help="encoders scored at the same time")
    p.set_defaults(run=run_score)

    p = commands.add_parser("agree", help="rank agreement of a score table with others")
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path, nargs="+", help="one or more tables; their sites are resampled for the interval")
    p.add_argument("--leave-out", nargs="+", default=[], help="encoders to leave out, for example brainiac")
    p.add_argument("--same-sites", action="store_true", help="the tables describe the same scans, for example two input routes")
    p.set_defaults(run=run_agree)

    args = parser.parse_args(argv)
    args.run(args)


def list_encoders(args) -> None:
    print(registry.table()[["label", "dim", "cohorts_seen", "weights_terms"]].to_string())


def make_demo(args) -> None:
    from . import synthetic

    print(f"made-up heads, listed in {synthetic.cohort(args.folder)}")


def make_splits(args) -> None:
    from . import splits

    table = splits.build(args.cohort, args.source, args.workers)
    splits.write(table, args.out)
    used = table[table["status"] == "ok"]
    print(f"{len(table)} scans with age and site, {len(used)} usable at {used['site'].nunique()} sites")
    for reason, n in table["status"].value_counts().drop("ok", errors="ignore").items():
        print(f"  {n} refused: {reason}")
    if n := int((used["duplicate"] > 0).sum()):
        print(f"  {n} usable scans have an identical twin; `score --drop-duplicates` leaves them out")


def run_extract(args) -> None:
    from . import extract, splits

    names = list(registry.table().index) if args.encoder == ["all"] else args.encoder
    extract.extract(splits.read(args.table), names, args.out, args.weights, args.device, args.stored_voxels, args.intensity, args.workers,
                    args.pick_kernels)


def run_score(args) -> None:
    from . import score, splits

    if (args.fit_table is None) != (args.fit_features is None):
        raise SystemExit("--fit-table and --fit-features belong together")
    if args.fit_table and (args.target, args.probe) != ("age", "ridge"):
        raise SystemExit("only the ridge probe for age can be moved between cohorts")
    if args.target != "age" and (args.beside or args.groups is not None):
        raise SystemExit("--beside and --groups need the scores for age")
    files = [p for p in sorted(args.features.glob("*.npz")) if not args.encoder or p.stem in args.encoder]
    if lost := set(args.encoder or ()) - {p.stem for p in files}:
        raise SystemExit(f"no features of {', '.join(sorted(lost))} in {args.features}")
    if not files:
        raise SystemExit(f"no feature files in {args.features}")
    table = score.select(splits.read(args.table), args.target, args.max_age, args.min_site, args.drop_duplicates)
    fit = score.select(splits.read(args.fit_table), drop_duplicates=args.drop_duplicates) if args.fit_table else None
    result = score.score(files, table, args.target, args.probe, fit, args.fit_features, args.by_institution, args.workers, args.groups)
    print(f"{len(table)} scans, {table['site'].nunique()} sites")
    if args.beside:
        result = score.beside(result, pd.read_csv(args.beside))
        print(f"beside {args.beside}, {result.columns.str.startswith('site:').sum()} sites in common")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False, float_format="%.6g")
    print(result.loc[:, ~result.columns.str.contains(":")].round(3).to_string(index=False))
    if args.groups is not None:
        groups = result.set_index("encoder").filter(like="group:").rename(columns=lambda c: c.partition(":")[2])
        print("\nerror by group", groups.round(3).to_string(index_names=False), sep="\n")
        if len(groups) > 2:
            print("\nrank agreement between the groups", groups.corr(method="spearman").round(2).to_string(), sep="\n")


def run_agree(args) -> None:
    from . import score

    first, results = pd.read_csv(args.first), []
    for path in args.second:
        results.append(score.agree(first, pd.read_csv(path), args.leave_out, args.same_sites))
        results[-1].insert(0, "second table", path.stem)
    print(pd.concat(results).to_string(index=False, float_format="{:.2f}".format))


if __name__ == "__main__":
    main()
