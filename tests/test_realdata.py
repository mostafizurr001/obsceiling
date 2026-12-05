"""Assertions against the REAL downloaded Who&When files. Skipped if absent.

Fetch with scripts/fetch_data.sh. Counts below are facts about the dataset that
were checked when it was first downloaded (2026-10-23), not tuning targets.
"""

from pathlib import Path

import pytest

from obsceiling import pipeline as P
from obsceiling.adapters import who_and_when as ww
from obsceiling.position_profile import error_position_profile

ROOT = Path(__file__).resolve().parents[1] / "data" / "raw" / "who_and_when"
pytestmark = pytest.mark.realdata
needs_data = pytest.mark.skipif(not ROOT.is_dir(), reason="run scripts/fetch_data.sh")


@pytest.fixture(scope="module")
def trajs():
    return ww.load(ROOT)


@needs_data
def test_counts_and_basic_invariants(trajs):
    assert len(trajs) == 184
    assert sum(a.meta["subset"] == "Algorithm-Generated" for a in trajs) == 126
    assert sum(a.meta["subset"] == "Hand-Crafted" for a in trajs) == 58
    assert all(a.outcome == "fail" for a in trajs)
    assert all(1 <= a.t_error <= a.length for a in trajs)
    assert all(a.onset_status == "unknown" and not a.deps_known for a in trajs)
    ids = [a.traj_id for a in trajs]
    assert len(set(ids)) == len(ids)


@needs_data
def test_hand_crafted_prompt_is_never_counted_as_a_step(trajs):
    hc = [a for a in trajs if a.meta["subset"] == "Hand-Crafted"]
    assert all(a.meta["dropped_prompt"] for a in hc)
    assert all(a.length == a.meta["history_items"] - 1 for a in hc)


@needs_data
def test_profile_on_real_data_has_no_unsupported_claims(trajs):
    p = error_position_profile(trajs, n_boot=300, seed=0)
    assert p["n_total"] == 184 and p["n_success"] == 0
    assert p["n_onset_annotated"] == 0 and p["n_with_dependency_records"] == 0
    f = p["overall"]["error_position_fraction"]
    assert 0 < f["min"] <= f["median"] <= f["max"] <= 1


@needs_data
def test_pipeline_on_real_data_refuses_every_mechanism_claim(trajs):
    r = P.run_pipeline(trajs, n_perm=20, n_boot=100)
    assert r["verdict"]["decision"] == "INCONCLUSIVE"
    assert r["stages"]["E1"]["status"] == "not_runnable"
    assert all(g["status"] == "not_evaluated" for g in r["gates"].values())
