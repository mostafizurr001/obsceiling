# Deviations from PREREGISTRATION.md

The pre-registration requires every departure to be logged here with a date and a
reason. Nothing in `PREREGISTRATION.md` has been edited; the files below are
fingerprinted so that a later edit is detectable.

| File | sha256 (2026-10-23) |
|---|---|
| `PREREGISTRATION.md` | `c27cba820c8eefe111adaeca1f91c81bed40bec7a79232f6f9fde43621f5d0dd` |
| `src/obsceiling/ceiling.py` | `44bb726083b853087f0e605890fbcb39e412dccfe5181a0efbe0658d88cfa25f` |
| `src/obsceiling/onset.py` | `a0a76b715ec3ada3b380f2df5fb74bb29683091dd52f441aec860491c104bad2` |
| `src/obsceiling/simulate.py` | `eeb5282bd40931fbcf24b676d68f4f0b84bc3fdd0c43689feaaa7742e1021e5f` |

The three modules are the validated measurement core and are unchanged.

---

## D0 — Recovery of the original code (2026-10-23)

The code and pre-registration written on 2026-08-13 were not on disk. They were
rebuilt by replaying that session's 5 file creations and 6 patches in order. The
rebuilt suite reproduces the numbers reported at the time (planted vs implied pi
0.201 vs 0.194; raw Jaccard 0.362 and p = 0.61 for an unfaithful agent;
17/17 checks), so the recovery is treated as faithful. The original `README.md`
from that session was not recoverable and was rewritten.

## D1 — Packaging (2026-10-23)

`validate.py` was wrapped in `main()` and its imports changed to package imports.
No check, threshold or criterion changed. Re-run result: 17/17.

## D2 — Exploratory error-position profile (2026-10-23)

`position_profile.py` reports `t_error / length` for failing runs. It is **not a
pre-registered metric**. It was added because the only public datasets available
annotate the decisive-error step and nothing else, so it is the one quantity they
can support. It is not evidence about H1–H4 and says nothing about pi, the
ceiling, or evidence onset. Its output carries that caveat in its own text. Under
assumption A (evidence cannot precede its error) it lower-bounds the mean onset
fraction; A is unverified.

## D3 — Choices the pre-registration leaves open (2026-10-23)

These are implementation decisions, not statistical claims. Change them before
looking at real paired data, not after.

1. **Minimum sample.** `min_n = 30` per requirement. A stage with fewer is
   `not_runnable`. This is a floor against degenerate output, not a power
   calculation.
2. **Cut point for pi.** `cut_frac = 0.5` with the simulator's rounding rule
   (`max(1, round(frac * length))`), so real-data pi is computed exactly as the
   validated simulator computes it. Equivalence is unit-tested.
3. **G2.** Onset shift is the mean over tasks that fail in *both* conditions with
   visible onset in both, as `100 * (onset_baseline - onset_instrumented)`.
   Tasks where evidence is hidden in either condition are excluded from the shift
   and reported through the change in hidden rate, never imputed as 1.0.
4. **G3.** Read literally: fires if `delta_pi < 0.05` **and** the 95% CI contains 0.
   CI is a task-level cluster bootstrap (2000 draws, seeded).
5. **G5.** Read literally: fires if overhead `> 40%` **and** `delta_pi < 0.10`.
6. **G1 ordering.** If G1 fires, E2/E4/E5 are skipped but E1 still runs, because
   the pre-registered fallback paper is the baseline measurement.
7. **A gate that cannot be evaluated is `not_evaluated`, never `passed`.**
   The verdict is `INCONCLUSIVE` unless every gate was evaluated.
8. **PROCEED is currently unreachable.** E4 (frozen-monitor transfer, H3/G4) is
   not implemented, so G4 is always `not_evaluated`. This is deliberate: the
   package must not declare the mechanism viable without testing H3.
9. **Pairing.** One run per task per condition (`traj_id` unique within a
   condition). Duplicates make E2/E5 `not_runnable`.

## D4 — Public data availability (2026-10-23)

Searched for public trajectory data that could test the pre-registered
hypotheses. Result:

| Dataset | Access | Usable for |
|---|---|---|
| Who&When (`Kevin355/Who_and_When`, 184 runs) | open; pinned to revision `59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c`, checksummed | error-position profile only (D2) |
| AgentRx (`microsoft/AgentRx`) | **gated** (HTTP 401 without a login + accepted terms); not fetched | — |
| CLI coding-agent trajectories (arXiv 2607.09510; reports 1,794 annotated runs with `t_err`, `t_lock`, `t_obs`) | repository named in the paper (`github.com/xz-Sean/cli trajectory analysis`) **did not resolve** under `cli_trajectory_analysis`, `cli-trajectory-analysis`, `CLI_trajectory_analysis`; Hugging Face paper page lists no linked resources | would be the closest match to evidence onset, if obtainable |

None of the obtainable data contains successful runs, evidence-onset annotation,
dependency declarations, an instrumented condition, or token counts. **H1–H4
therefore cannot be tested on public data that was obtainable.** The H1 test
requires collecting paired baseline/instrumented runs (schema: `runio.py`).

## D5 — Bug fixes and tooling (2026-12-01)

No pre-registered metric, threshold, gate or criterion changed. The fingerprinted
files above are unchanged (re-verified). Result files are byte-identical after re-run.

1. `scripts/fetch_data.sh` could not download anything: `REPO`/`REV` were not
   exported to the `xargs` child shells, so every URL was malformed. Fixed;
   added curl retries (Hugging Face returns HTTP 429 on bursts), a `shasum -a 256`
   fallback where `sha256sum` is missing, and the executable bit.
2. `runio.parse_run`: wrong-typed `t_error`/`t_evid`/`tokens` crashed with an
   unlocated `TypeError` (strings) or were silently accepted (floats, booleans);
   `traj_id`, `meta`, `source` and dependency entries were not type-checked.
   All now raise a located `ValueError`.
3. `pipeline.stage_e3`: instrumented runs with no step >= 2 made the audit empty
   and the pipeline crashed with `KeyError`. Now `not_runnable`.
4. `scripts/mutation_check.py` copied `.venv/` into every mutant; excluded.
5. Added `run.sh`, `requirements.txt`, `.gitignore`; README setup updated.
