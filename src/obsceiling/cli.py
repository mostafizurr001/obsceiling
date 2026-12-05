"""Command line: python -m obsceiling {validate,profile-who-and-when,run}"""

from __future__ import annotations

import argparse
import sys

from obsceiling import __version__
from obsceiling.runio import load_runs_jsonl, write_json


def _cmd_validate(args) -> int:
    from obsceiling.validate import main
    return main()


def _cmd_profile(args) -> int:
    from obsceiling.adapters import who_and_when
    from obsceiling.position_profile import error_position_profile
    trajs = who_and_when.load(args.data)
    rep = error_position_profile(trajs, n_boot=args.n_boot, seed=args.seed)
    write_json(rep, args.out)
    o = rep["overall"]["error_position_fraction"]
    print(f"Who&When: {rep['n_total']} runs ({rep['n_failing']} failing, "
          f"{rep['n_success']} successful)")
    print(f"error_position_fraction  mean {o['mean']:.3f} "
          f"[{o['mean_ci95'][0]:.3f}, {o['mean_ci95'][1]:.3f}]  "
          f"median {o['median']:.3f} [{o['median_ci95'][0]:.3f}, "
          f"{o['median_ci95'][1]:.3f}]")
    print("CAVEAT:", rep["caveat"])
    print("wrote", args.out)
    return 0


def _cmd_run(args) -> int:
    from obsceiling.pipeline import run_pipeline
    if args.who_and_when:
        from obsceiling.adapters import who_and_when
        trajs = who_and_when.load(args.who_and_when)
    else:
        trajs = load_runs_jsonl(args.runs)
    rep = run_pipeline(trajs, min_n=args.min_n, cut_frac=args.cut_frac,
                       n_perm=args.n_perm, n_boot=args.n_boot, seed=args.seed)
    write_json(rep, args.out)
    if rep["banner"]:
        print(rep["banner"])
    for k, s in rep["stages"].items():
        extra = f" -- {s['reason']}" if s["reason"] else ""
        print(f"  {k}: {s['status']}{extra}")
    for k, g in rep["gates"].items():
        print(f"  {k}: {g['status']} -- {g['detail']}")
    print("VERDICT:", rep["verdict"]["decision"], "--", rep["verdict"]["detail"])
    print("wrote", args.out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="obsceiling", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("validate", help="run the 17 pre-registered validation checks"
                   ).set_defaults(fn=_cmd_validate)

    q = sub.add_parser("profile-who-and-when",
                       help="exploratory error-position profile of Who&When")
    q.add_argument("--data", default="data/raw/who_and_when")
    q.add_argument("--out", default="results/who_and_when_profile.json")
    q.add_argument("--n-boot", type=int, default=2000)
    q.add_argument("--seed", type=int, default=0)
    q.set_defaults(fn=_cmd_profile)

    r = sub.add_parser("run", help="run E3->E1->E2->E4->E5 and the kill gates on "
                       "a paired-run JSONL (schema in obsceiling/runio.py)")
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--runs", help="paired-run JSONL")
    src.add_argument("--who-and-when", metavar="DIR",
                     help="run on the downloaded Who&When files (expected to be "
                          "INCONCLUSIVE: the data cannot support the stages)")
    r.add_argument("--out", default="results/pipeline_report.json")
    r.add_argument("--min-n", type=int, default=30)
    r.add_argument("--cut-frac", type=float, default=0.5)
    r.add_argument("--n-perm", type=int, default=1000)
    r.add_argument("--n-boot", type=int, default=2000)
    r.add_argument("--seed", type=int, default=7)
    r.set_defaults(fn=_cmd_run)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
