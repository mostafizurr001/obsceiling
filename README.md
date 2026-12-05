# obsceiling

Is the **observability ceiling** of online failure monitors a controllable
variable? Prefix monitors for LLM agents are bounded by how much failure evidence
a trajectory prefix contains. The claim under test (PREREGISTRATION.md) is that
requiring an agent to emit per-step commitment and dependency records raises that
ceiling — and that the gain is capped by how *faithful* those records are.

This repository is the pre-registered measurement stack plus a pipeline that
refuses to report anything the input data cannot support.

## Status — read this first

| Component | State |
|---|---|
| Ceiling estimator, onset statistics, faithfulness audit | validated on simulated data with planted ground truth (17/17 checks) |
| Pipeline E3 → E1 → E2 → E5 with kill gates G1–G3, G5 | implemented, unit-tested, mutation-tested |
| E4 (frozen-monitor transfer, H3 / G4) | **not implemented** → verdict can never be `PROCEED` yet |
| Real-data result for H1–H4 | **none exists** |

Everything the simulator produces validates the *code*. It is not evidence about
LLM agents, and every pipeline report built from it carries a `SIMULATED` banner.

The public data that could be obtained (see DEVIATIONS.md D4) cannot test the
hypotheses: it has no successful runs, no evidence-onset annotation, no
dependency declarations, and no instrumented condition. On it the pipeline
returns `INCONCLUSIVE`, and says why. **Testing H1 requires collecting paired
baseline / instrumented runs.**

## Setup and running — quick start

Python 3.10–3.13 (numpy/scipy/scikit-learn have no wheels for newer versions yet).
`run.sh` finds a suitable interpreter, creates `.venv/`, and installs everything:

```bash
./run.sh all          # setup + fetch data if missing + tests + profile + pipeline + validate
```

Or step by step:

```bash
./run.sh setup        # create .venv and install the package with its dependencies
./run.sh fetch        # Who&When, pinned + checksummed (downloads into data/raw/; not redistributed in this repo)
./run.sh test         # fast suite (< 1 min)
./run.sh profile      # -> results/who_and_when_profile.json
./run.sh pipeline     # -> results/who_and_when_pipeline_report.json  (expected: INCONCLUSIVE)
./run.sh validate     # the 17 checks (~1 min)
./run.sh slow         # full validation as a pytest test
./run.sh mutation     # do the tests catch known bugs?
./run.sh runs my_runs.jsonl [--min-n 30 --seed 7 ...]   # your own paired runs
```

## Commands (manual equivalent)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                   # or: pip install -r requirements.txt
scripts/fetch_data.sh
python -m obsceiling profile-who-and-when
python -m obsceiling run --who-and-when data/raw/who_and_when \
    --out results/who_and_when_pipeline_report.json   # expected: INCONCLUSIVE
python -m obsceiling run --runs my_runs.jsonl
python -m obsceiling validate
python -m pytest                           # fast suite
python -m pytest -m slow                   # full validation as a test
python scripts/mutation_check.py
```

Without `pip install -e`, prefix the `python -m obsceiling` commands with
`PYTHONPATH=src` (pytest sets this up itself).

Outputs are deterministic (seeded, no timestamps) JSON in `results/`.

## What each stage needs

The pipeline checks these *before* computing and reports `not_runnable` with the
exact reason otherwise. A gate that could not be evaluated is `not_evaluated`,
never `passed`.

| Stage | Needs |
|---|---|
| E3 faithfulness (→ G1) | ≥ 30 instrumented runs with declared **and** actual dependency sets |
| E1 baseline pi / onset | ≥ 30 baseline failing runs with onset **annotated or hidden** (not unknown); successes to get a ceiling |
| E2 contrast (→ G2, G3) | ≥ 30 tasks in both conditions; ≥ 30 failing runs per condition |
| E4 frozen monitor (→ G4) | not implemented |
| E5 cost (→ G5) | token counts in both conditions |

**Unknown is not hidden.** A run whose evidence onset nobody annotated is
`unknown`; one an oracle examined and found evidence-free is `hidden`. Treating
the first as the second would report a 100% hidden rate for any unannotated
dataset. `records.py` makes the conversion raise instead.

## Collecting real paired runs

One JSON object per line; the same `traj_id` appears once per condition.

```json
{"traj_id":"task-017","condition":"instrumented","outcome":"fail","length":12,
 "t_error":4,"t_evid":6,"onset":"annotated","tokens":5310,
 "declared_deps":{"5":[3,4],"6":[4]},"actual_deps":{"5":[3],"6":[4]}}
```

Unknown fields are rejected so a typo cannot silently become "not annotated".
`t_evid` must come from oracle annotation and `actual_deps` from counterfactual
resampling — not from the agent's own declarations. Full schema: `src/obsceiling/runio.py`.

## Layout

```
run.sh               one entry point: setup, fetch, test, run, validate
PREREGISTRATION.md   hypotheses, metrics, kill gates (unedited; see DEVIATIONS.md)
DEVIATIONS.md        every departure from it, dated, with file fingerprints
src/obsceiling/
  ceiling.py onset.py simulate.py   validated core (unchanged)
  records.py         AnnotatedTrajectory; unknown/hidden/annotated; guards
  adapters/          public-dataset loaders (assert only what is annotated)
  position_profile.py  exploratory descriptive statistic (not pre-registered)
  pipeline.py        stages, gates, verdict
  runio.py cli.py    strict JSONL loader, deterministic JSON writer, CLI
  validate.py        the 17 checks
tests/               fast unit/regression tests; 4 real-data tests skip until
                     scripts/fetch_data.sh has run; one slow full-validation test
data/                checksum manifest (raw downloads are fetched, not committed)
results/             generated reports
```
