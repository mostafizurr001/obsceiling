"""Pipeline behaviour. Simulated corpora are used ONLY to exercise the logic; every
report built from them must carry the SIMULATED banner."""

import dataclasses
import json

import pytest

from obsceiling import pipeline as P
from obsceiling.records import AnnotatedTrajectory, from_simulated
from obsceiling.runio import write_json
from obsceiling.simulate import cut_at, simulate_corpus

FAST = dict(min_n=30, n_perm=60, n_boot=300, seed=7)


def paired(n=300, faithfulness=0.9, instrument_delay=1, seed=5, tokens=None):
    base = simulate_corpus(n=n, faithfulness=faithfulness, instrumented=False,
                           instrument_delay=instrument_delay, seed=seed)
    inst = simulate_corpus(n=n, faithfulness=faithfulness, instrumented=True,
                           instrument_delay=instrument_delay, seed=seed)
    b = from_simulated(base, tokens=None if tokens is None else tokens[0])
    i = from_simulated(inst, tokens=None if tokens is None else tokens[1])
    return b + i


def test_public_style_input_is_inconclusive_and_computes_nothing():
    """Failures-only, error-step-annotated data (the Who&When shape)."""
    trajs = [AnnotatedTrajectory(source="pub", traj_id=str(k), length=10,
                                 outcome="fail", t_error=3, instrumented=False)
             for k in range(184)]
    r = P.run_pipeline(trajs, **FAST)
    assert r["verdict"]["decision"] == "INCONCLUSIVE"
    assert r["stages"]["E1"]["status"] == "not_runnable"
    assert "NO onset" in r["stages"]["E1"]["reason"]
    assert r["stages"]["E1"]["metrics"] == {}          # no hidden_rate=1.0 fiction
    for s in ("E2", "E3", "E5"):
        assert r["stages"][s]["status"] == "not_runnable"
    assert r["stages"]["E4"]["status"] == "not_implemented"
    assert all(g["status"] == "not_evaluated" for g in r["gates"].values())
    assert r["banner"] is None and r["provenance"]["simulated"] is False


def test_simulated_runs_are_bannered():
    r = P.run_pipeline(paired(n=120), **FAST)
    assert r["banner"] == P.BANNER and r["provenance"]["simulated"] is True


def test_faithful_agent_passes_every_evaluable_gate_but_verdict_stays_inconclusive():
    r = P.run_pipeline(paired(tokens=(1000, 1200)), **FAST)
    g = {k: v["status"] for k, v in r["gates"].items()}
    assert g == {"G1": "passed", "G2": "passed", "G3": "passed",
                 "G4": "not_evaluated", "G5": "passed"}
    # H3 / E4 is not implemented, so PROCEED is unreachable by design.
    assert r["verdict"]["decision"] == "INCONCLUSIVE"
    assert "G4" in r["verdict"]["detail"]
    e2 = r["stages"]["E2"]["metrics"]
    assert e2["delta_pi"] > 0.05 and e2["delta_pi_ci95"][0] > 0
    assert r["stages"]["E5"]["metrics"]["token_overhead"] == pytest.approx(0.2)


def test_g1_stops_mechanism_stages_but_baseline_profiling_still_runs():
    r = P.run_pipeline(paired(faithfulness=0.0), **FAST)
    assert r["gates"]["G1"]["status"] == "fired"
    assert r["verdict"]["decision"] == "STOP: G1 fired"
    for s in ("E2", "E4", "E5"):
        assert r["stages"][s]["status"] == "skipped"
    # pre-registered fallback: the baseline measurement stands alone
    assert r["stages"]["E1"]["status"] == "ran"


def test_g2_and_g3_fire_when_instrumentation_moves_nothing():
    # high faithfulness (G1 passes) but the declared record never surfaces
    # evidence earlier than it already would be (delay 50 >> trajectory length)
    r = P.run_pipeline(paired(faithfulness=0.9, instrument_delay=50), **FAST)
    assert r["gates"]["G1"]["status"] == "passed"
    assert r["gates"]["G2"]["status"] == "fired"
    assert r["gates"]["G3"]["status"] == "fired"
    assert r["verdict"]["decision"].startswith("STOP: G2")   # first in order


def test_g5_fires_on_expensive_instrumentation_with_small_gain():
    r = P.run_pipeline(paired(faithfulness=0.9, instrument_delay=50,
                              tokens=(1000, 2000)), **FAST)
    assert r["gates"]["G5"]["status"] == "fired"
    assert r["stages"]["E5"]["metrics"]["token_overhead"] == pytest.approx(1.0)


def test_pi_at_cut_matches_the_validated_simulator_rule():
    trajs = simulate_corpus(n=2000, seed=9)
    _, _, pi_sim = cut_at(trajs, frac=0.5)
    vis, n = P.pi_at_cut(from_simulated(trajs), 0.5)
    assert vis / n == pytest.approx(pi_sim)


def test_e1_ceiling_requires_successes():
    only_fail = [t for t in paired(n=200) if t.outcome == "fail" and not t.instrumented]
    r = P.stage_e1(only_fail, min_n=30, cut_frac=0.5, n_boot=100, seed=1)
    assert r.status == "ran" and r.metrics["ceiling_auprc"] is None
    assert "no successful runs" in r.metrics["note"]
    mixed = [t for t in paired(n=300) if not t.instrumented]
    r2 = P.stage_e1(mixed, min_n=30, cut_frac=0.5, n_boot=100, seed=1)
    assert 0.0 < r2.metrics["ceiling_auprc"] <= 1.0
    assert r2.metrics["alpha"] == pytest.approx(
        r2.metrics["n_fail"] / len(mixed))


def test_duplicate_task_ids_block_pairing():
    t = paired(n=100)
    t.append(dataclasses.replace(t[0]))               # same traj_id, same condition
    r = P.run_pipeline(t, **FAST)
    assert r["stages"]["E2"]["status"] == "not_runnable"
    assert "duplicate" in r["stages"]["E2"]["reason"]


def test_unassigned_condition_is_counted_not_silently_used():
    t = paired(n=120)
    t.append(dataclasses.replace(t[0], traj_id="x", instrumented=None))
    r = P.run_pipeline(t, **FAST)
    assert r["provenance"]["conditions"]["unassigned"] == 1


def test_report_is_deterministic(tmp_path):
    t = paired(n=150)
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    write_json(P.run_pipeline(t, **FAST), a)
    write_json(P.run_pipeline(t, **FAST), b)
    assert a.read_bytes() == b.read_bytes()
    json.loads(a.read_text())                          # valid JSON, NaN-free


def test_below_min_n_is_not_runnable_not_silently_small():
    r = P.run_pipeline(paired(n=40), **{**FAST, "min_n": 500})
    assert r["stages"]["E3"]["status"] == "not_runnable"
    assert r["stages"]["E1"]["status"] == "not_runnable"
    assert r["verdict"]["decision"] == "INCONCLUSIVE"


def test_e3_with_no_auditable_steps_is_not_runnable_not_a_crash():
    """Length-1 instrumented runs have no step with prior steps, so the audit is
    empty ({'n': 0}). That must be not_runnable, not a KeyError."""
    t = [AnnotatedTrajectory(source="s", traj_id=str(k), length=1,
                             outcome="success", declared_deps={}, actual_deps={},
                             instrumented=True) for k in range(40)]
    r = P.run_pipeline(t, **FAST)
    assert r["stages"]["E3"]["status"] == "not_runnable"
    assert r["gates"]["G1"]["status"] == "not_evaluated"
    assert r["verdict"]["decision"] == "INCONCLUSIVE"
