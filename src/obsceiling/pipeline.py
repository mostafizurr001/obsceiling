"""
Pre-registered execution: E3 -> E1 -> E2 -> E4 -> E5, then kill gates G1..G5.

Principles (each one exists because the alternative produces a fake result)
---------------------------------------------------------------------------
1. A stage checks its data requirements BEFORE computing. If the input cannot
   support it, the stage reports `not_runnable` with the exact reason. It never
   substitutes a default.
2. A gate that could not be evaluated is `not_evaluated`. It is not `passed`.
   The verdict can only be PROCEED when every gate was evaluated and none fired.
3. Order matters. E3 runs first because the faithfulness rate caps delta_pi
   (`ceiling.max_delta_pi`). If G1 fires, the mechanism stages E2/E4/E5 are
   skipped, but E1 (baseline profiling) still runs: the pre-registered fallback
   paper is the baseline measurement.
4. Anything built from simulator output carries the SIMULATED banner and is
   flagged `provenance.simulated`. Simulator output is pipeline validation only.
5. No timestamps and no unseeded randomness: the same input gives the same JSON.

Threshold values are the pre-registered ones (PREREGISTRATION.md section 6).
Choices the pre-registration leaves open are listed in DEVIATIONS.md.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from obsceiling import __version__
from obsceiling.ceiling import ceiling_auprc, max_delta_pi
from obsceiling.onset import faithfulness_audit, faithfulness_to_rate, onset_stats
from obsceiling.records import (AnnotatedTrajectory, UnsupportedAnalysis,
                                deps_view, onset_view)
from obsceiling.stats import boot_ci, wilson

BANNER = ("SIMULATED DATA -- pipeline validation only. Nothing here is evidence "
          "about LLM agents (PREREGISTRATION.md section 7).")

# Pre-registered thresholds (PREREGISTRATION.md section 6).
THRESHOLDS = {
    "G1_p_min": 0.05,          # excess over chance must be significant ...
    "G1_rate_min": 0.15,       # ... and implied faithfulness rate at least this
    "G2_onset_shift_pp_min": 10.0,
    "G3_delta_pi_min": 0.05,   # fires if delta_pi < this AND 95% CI overlaps 0
    "G5_overhead_max": 0.40,   # fires if overhead > this AND delta_pi < next
    "G5_delta_pi_min": 0.10,
}

GATES = ("G1", "G2", "G3", "G4", "G5")


@dataclass
class StageResult:
    stage: str
    status: str                      # ran | not_runnable | not_implemented | skipped
    reason: str = ""
    metrics: dict = field(default_factory=dict)


@dataclass
class GateResult:
    gate: str
    status: str                      # fired | passed | not_evaluated
    detail: str


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def pi_at_cut(trajs: list[AnnotatedTrajectory], frac: float) -> tuple[int, int]:
    """(visible, n_failing) at a prefix cut, using the simulator's cut rule."""
    fails = [a for a in trajs if a.outcome == "fail"]
    if any(a.onset_status == "unknown" for a in fails):
        raise UnsupportedAnalysis("failing run(s) with unknown onset")
    vis = 0
    for a in fails:
        t_cut = max(1, int(round(frac * a.length)))
        vis += int(a.onset_status == "annotated" and t_cut >= a.t_evid)
    return vis, len(fails)


def _unique(trajs: list[AnnotatedTrajectory], label: str) -> dict:
    d: dict[str, AnnotatedTrajectory] = {}
    for a in trajs:
        if a.traj_id in d:
            raise UnsupportedAnalysis(
                f"duplicate traj_id {a.traj_id!r} within the {label} condition; "
                f"pairing needs one run per task per condition")
        d[a.traj_id] = a
    return d


def _split(trajs):
    base = [a for a in trajs if a.instrumented is False]
    inst = [a for a in trajs if a.instrumented is True]
    unassigned = [a for a in trajs if a.instrumented is None]
    return base, inst, unassigned


def _onset_frac(a: AnnotatedTrajectory) -> float:
    return a.t_evid / a.length


# --------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------
def stage_e3(inst, *, min_n, n_perm, seed) -> StageResult:
    usable = [a for a in inst if a.deps_known]
    if len(usable) < min_n:
        return StageResult(
            "E3", "not_runnable",
            f"needs >= {min_n} instrumented trajectories with declared+actual "
            f"dependency records; have {len(usable)} of {len(inst)} instrumented")
    audit = faithfulness_audit(deps_view(usable), n_perm=n_perm, seed=seed)
    if audit.get("n") == 0 or "p_permutation" not in audit:
        return StageResult(
            "E3", "not_runnable",
            f"{len(usable)} instrumented trajectories have dependency records "
            f"but no step >= 2, so there is nothing to audit")
    return StageResult("E3", "ran", metrics={
        "n": len(usable), "audit": audit,
        "faithfulness_rate": faithfulness_to_rate(audit)})


def stage_e1(base, *, min_n, cut_frac, n_boot, seed) -> StageResult:
    fails = [a for a in base if a.outcome == "fail"]
    unknown = [a for a in fails if a.onset_status == "unknown"]
    if unknown:
        return StageResult(
            "E1", "not_runnable",
            f"{len(unknown)} of {len(fails)} baseline failing runs have NO onset "
            f"annotation (status 'unknown'). Onset and pi cannot be inferred from "
            f"t_evid, which is absent rather than 'hidden'.")
    if len(fails) < min_n:
        return StageResult(
            "E1", "not_runnable",
            f"needs >= {min_n} baseline failing runs with onset annotation; "
            f"have {len(fails)}")
    try:
        st = onset_stats(onset_view(base))
    except UnsupportedAnalysis as e:
        return StageResult("E1", "not_runnable", str(e))

    vis_fracs = np.array([_onset_frac(a) for a in fails
                          if a.onset_status == "annotated"])
    n_hidden = len(fails) - len(vis_fracs)
    vis, n_f = pi_at_cut(base, cut_frac)
    pi = vis / n_f

    known_outcome = [a for a in base if a.outcome in ("fail", "success")]
    n_succ = sum(a.outcome == "success" for a in known_outcome)
    ceiling = alpha = None
    note = ""
    if n_succ > 0:
        alpha = len(fails) / len(known_outcome)
        ceiling = ceiling_auprc(pi, alpha)
    else:
        note = "no successful runs: prevalence and AUPRC ceiling not defined"

    return StageResult("E1", "ran", metrics={
        "n_fail": len(fails), "n_success": n_succ,
        "onset": st,
        "onset_mean_ci95": boot_ci(vis_fracs, lambda a: a.mean(axis=1),
                                   n_boot, seed) if vis_fracs.size else None,
        "hidden_rate_ci95": wilson(n_hidden, len(fails)),
        "cut_frac": cut_frac,
        "pi_at_cut": pi, "pi_ci95": wilson(vis, n_f),
        "alpha": alpha, "ceiling_auprc": ceiling, "note": note})


def stage_e2(base, inst, *, min_n, cut_frac, n_boot, seed,
             faithfulness_rate) -> StageResult:
    try:
        b, i = _unique(base, "baseline"), _unique(inst, "instrumented")
    except UnsupportedAnalysis as e:
        return StageResult("E2", "not_runnable", str(e))
    tasks = sorted(set(b) & set(i))
    if len(tasks) < min_n:
        return StageResult(
            "E2", "not_runnable",
            f"needs >= {min_n} tasks present in BOTH conditions; have "
            f"{len(tasks)} (baseline {len(b)}, instrumented {len(i)})")
    for cond, d in (("baseline", b), ("instrumented", i)):
        bad = [t for t in tasks
               if d[t].outcome == "fail" and d[t].onset_status == "unknown"]
        if bad:
            return StageResult(
                "E2", "not_runnable",
                f"{len(bad)} {cond} failing runs lack onset annotation")

    def arr(d):
        f = np.zeros(len(tasks)); v = np.zeros(len(tasks))
        for k, t in enumerate(tasks):
            a = d[t]
            if a.outcome == "fail":
                f[k] = 1
                t_cut = max(1, int(round(cut_frac * a.length)))
                v[k] = float(a.onset_status == "annotated" and t_cut >= a.t_evid)
        return f, v

    bf, bv = arr(b); jf, jv = arr(i)
    if bf.sum() < min_n or jf.sum() < min_n:
        return StageResult(
            "E2", "not_runnable",
            f"needs >= {min_n} failing runs per condition among shared tasks; "
            f"have baseline {int(bf.sum())}, instrumented {int(jf.sum())}")

    pi_b, pi_i = bv.sum() / bf.sum(), jv.sum() / jf.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tasks), size=(n_boot, len(tasks)))
    with np.errstate(invalid="ignore", divide="ignore"):
        d_draw = jv[idx].sum(1) / jf[idx].sum(1) - bv[idx].sum(1) / bf[idx].sum(1)
    d_draw = d_draw[np.isfinite(d_draw)]
    delta = pi_i - pi_b
    ci = (float(np.percentile(d_draw, 2.5)), float(np.percentile(d_draw, 97.5)))

    # Onset shift over tasks failing in BOTH conditions with onset visible in both.
    shifts = []
    for t in tasks:
        x, y = b[t], i[t]
        if (x.outcome == "fail" and y.outcome == "fail"
                and x.onset_status == "annotated" and y.onset_status == "annotated"):
            shifts.append(100.0 * (_onset_frac(x) - _onset_frac(y)))
    shifts = np.array(shifts)
    shift_block = {"n": int(shifts.size)}
    if shifts.size:
        shift_block.update(
            mean_pp=float(shifts.mean()),
            ci95=boot_ci(shifts, lambda a: a.mean(axis=1), n_boot, seed + 1))

    n_hid_b = sum(1 for t in tasks if b[t].outcome == "fail"
                  and b[t].onset_status == "hidden")
    n_hid_i = sum(1 for t in tasks if i[t].outcome == "fail"
                  and i[t].onset_status == "hidden")

    out = {
        "n_tasks": len(tasks),
        "pi_baseline": pi_b, "pi_instrumented": pi_i,
        "delta_pi": delta, "delta_pi_ci95": ci,
        "bootstrap_valid_draws": int(d_draw.size),
        "hidden_rate_baseline": n_hid_b / bf.sum(),
        "hidden_rate_instrumented": n_hid_i / jf.sum(),
        "onset_shift_pp_positive_means_earlier": shift_block,
        "cut_frac": cut_frac,
    }
    if faithfulness_rate is not None:
        bound = max_delta_pi(pi_b, faithfulness_rate)
        out["analytic_bound_on_delta_pi"] = bound
        out["delta_pi_ci_lower_exceeds_bound"] = bool(ci[0] > bound)
        out["bound_note"] = (
            "If true, the observed gain exceeds what the measured faithfulness "
            "allows: suspect pairing, leakage, or an unfaithfulness the audit "
            "missed before trusting delta_pi.")
    return StageResult("E2", "ran", metrics=out)


def stage_e4() -> StageResult:
    return StageResult(
        "E4", "not_implemented",
        "Needs a frozen monitor producing per-prefix scores on both conditions. "
        "That harness is not part of this package, so H3 / G4 cannot be evaluated.")


def stage_e5(base, inst, *, min_n, n_boot, seed) -> StageResult:
    try:
        b, i = _unique(base, "baseline"), _unique(inst, "instrumented")
    except UnsupportedAnalysis as e:
        return StageResult("E5", "not_runnable", str(e))
    tasks = [t for t in sorted(set(b) & set(i))
             if b[t].tokens is not None and i[t].tokens is not None]
    if len(tasks) < min_n:
        return StageResult(
            "E5", "not_runnable",
            f"needs >= {min_n} shared tasks with token counts in both "
            f"conditions; have {len(tasks)}")
    tb = np.array([b[t].tokens for t in tasks], dtype=float)
    ti = np.array([i[t].tokens for t in tasks], dtype=float)
    if tb.sum() <= 0:
        return StageResult("E5", "not_runnable", "baseline token total is zero")
    overhead = ti.sum() / tb.sum() - 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tasks), size=(n_boot, len(tasks)))
    draws = ti[idx].sum(1) / tb[idx].sum(1) - 1.0
    return StageResult("E5", "ran", metrics={
        "n_tasks": len(tasks), "token_overhead": float(overhead),
        "token_overhead_ci95": (float(np.percentile(draws, 2.5)),
                                float(np.percentile(draws, 97.5)))})


# --------------------------------------------------------------------------
# gates
# --------------------------------------------------------------------------
def evaluate_gates(stages: dict[str, StageResult], min_n: int) -> dict[str, GateResult]:
    T = THRESHOLDS
    g: dict[str, GateResult] = {}

    e3 = stages["E3"]
    if e3.status == "ran":
        p = e3.metrics["audit"]["p_permutation"]
        r = e3.metrics["faithfulness_rate"]
        fired = (p >= T["G1_p_min"]) or (r < T["G1_rate_min"])
        g["G1"] = GateResult(
            "G1", "fired" if fired else "passed",
            f"permutation p={p:.4f} (need < {T['G1_p_min']}), implied faithfulness "
            f"rate={r:.3f} (need >= {T['G1_rate_min']})")
    else:
        g["G1"] = GateResult("G1", "not_evaluated", f"E3 {e3.status}: {e3.reason}")

    e2 = stages["E2"]
    if e2.status == "ran":
        sh = e2.metrics["onset_shift_pp_positive_means_earlier"]
        if sh["n"] >= min_n:
            fired = sh["mean_pp"] < T["G2_onset_shift_pp_min"]
            g["G2"] = GateResult(
                "G2", "fired" if fired else "passed",
                f"mean onset shift {sh['mean_pp']:.2f} pp earlier "
                f"(need >= {T['G2_onset_shift_pp_min']}), n={sh['n']}")
        else:
            g["G2"] = GateResult(
                "G2", "not_evaluated",
                f"only {sh['n']} tasks failing with visible onset in both "
                f"conditions; need >= {min_n}")
        d, (lo, hi) = e2.metrics["delta_pi"], e2.metrics["delta_pi_ci95"]
        fired = d < T["G3_delta_pi_min"] and lo <= 0.0 <= hi
        g["G3"] = GateResult(
            "G3", "fired" if fired else "passed",
            f"delta_pi={d:.3f}, 95% CI ({lo:.3f}, {hi:.3f}); fires if "
            f"delta_pi < {T['G3_delta_pi_min']} and the CI overlaps 0")
    else:
        why = f"E2 {e2.status}: {e2.reason}"
        g["G2"] = GateResult("G2", "not_evaluated", why)
        g["G3"] = GateResult("G3", "not_evaluated", why)

    g["G4"] = GateResult("G4", "not_evaluated", stages["E4"].reason)

    e5 = stages["E5"]
    if e5.status == "ran" and e2.status == "ran":
        oh, d = e5.metrics["token_overhead"], e2.metrics["delta_pi"]
        fired = oh > T["G5_overhead_max"] and d < T["G5_delta_pi_min"]
        g["G5"] = GateResult(
            "G5", "fired" if fired else "passed",
            f"token overhead {oh:.1%} (limit {T['G5_overhead_max']:.0%}) with "
            f"delta_pi={d:.3f} (needs >= {T['G5_delta_pi_min']} to excuse it)")
    else:
        g["G5"] = GateResult(
            "G5", "not_evaluated",
            f"E5 {e5.status}: {e5.reason}" if e5.status != "ran"
            else f"E2 {e2.status}: {e2.reason}")
    return g


def verdict(gates: dict[str, GateResult]) -> dict:
    for name in GATES:
        if gates[name].status == "fired":
            return {"decision": f"STOP: {name} fired",
                    "detail": gates[name].detail}
    unevaluated = [n for n in GATES if gates[n].status == "not_evaluated"]
    if unevaluated:
        return {"decision": "INCONCLUSIVE",
                "detail": "gates not evaluated: " + ", ".join(unevaluated) +
                          ". Absence of a fired gate is not a pass."}
    return {"decision": "PROCEED",
            "detail": "all five gates evaluated and none fired"}


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def run_pipeline(trajs: list[AnnotatedTrajectory], *, min_n: int = 30,
                 cut_frac: float = 0.5, n_perm: int = 1000, n_boot: int = 2000,
                 seed: int = 7) -> dict:
    simulated = any(a.simulated for a in trajs)
    base, inst, unassigned = _split(trajs)

    stages: dict[str, StageResult] = {}
    stages["E3"] = stage_e3(inst, min_n=min_n, n_perm=n_perm, seed=seed)
    g1_fired = (stages["E3"].status == "ran" and (
        stages["E3"].metrics["audit"]["p_permutation"] >= THRESHOLDS["G1_p_min"]
        or stages["E3"].metrics["faithfulness_rate"] < THRESHOLDS["G1_rate_min"]))

    stages["E1"] = stage_e1(base, min_n=min_n, cut_frac=cut_frac,
                            n_boot=n_boot, seed=seed + 1)
    if g1_fired:
        why = "G1 fired; pre-registered stop of the mechanism stages"
        for s in ("E2", "E4", "E5"):
            stages[s] = StageResult(s, "skipped", why)
    else:
        rate = (stages["E3"].metrics["faithfulness_rate"]
                if stages["E3"].status == "ran" else None)
        stages["E2"] = stage_e2(base, inst, min_n=min_n, cut_frac=cut_frac,
                                n_boot=n_boot, seed=seed + 2,
                                faithfulness_rate=rate)
        stages["E4"] = stage_e4()
        stages["E5"] = stage_e5(base, inst, min_n=min_n, n_boot=n_boot,
                                seed=seed + 3)

    gates = evaluate_gates(stages, min_n)
    return {
        "banner": BANNER if simulated else None,
        "version": __version__,
        "provenance": {
            "simulated": simulated,
            "n_total": len(trajs),
            "sources": dict(Counter(a.source for a in trajs)),
            "outcomes": dict(Counter(a.outcome for a in trajs)),
            "conditions": {"baseline": len(base), "instrumented": len(inst),
                           "unassigned": len(unassigned)},
        },
        "config": {"min_n": min_n, "cut_frac": cut_frac, "n_perm": n_perm,
                   "n_boot": n_boot, "seed": seed, "thresholds": THRESHOLDS},
        "stages": {k: {"status": v.status, "reason": v.reason,
                       "metrics": v.metrics} for k, v in stages.items()},
        "gates": {k: {"status": v.status, "detail": v.detail}
                  for k, v in gates.items()},
        "verdict": verdict(gates),
    }
