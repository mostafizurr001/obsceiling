import pytest

from obsceiling.position_profile import CAVEAT, error_position_profile
from obsceiling.records import AnnotatedTrajectory, from_simulated
from obsceiling.simulate import simulate_corpus


def rec(i, length, t_error, subset="s", agent="a"):
    return AnnotatedTrajectory(source="x", traj_id=str(i), length=length,
                               outcome="fail", t_error=t_error,
                               meta={"subset": subset, "mistake_agent": agent})


def test_profile_values_are_computed_not_assumed():
    # error at 1/4, 2/4, 3/4, 4/4 of a length-4 run -> fractions .25 .5 .75 1.0
    trajs = [rec(i, 4, i + 1) for i in range(4)]
    p = error_position_profile(trajs, n_boot=200, seed=0)
    f = p["overall"]["error_position_fraction"]
    assert f["n"] == 4
    assert f["mean"] == pytest.approx(0.625)
    assert f["median"] == pytest.approx(0.625)
    assert f["min"] == 0.25 and f["max"] == 1.0
    assert p["overall"]["share_error_at_first_step"] == 0.25
    assert p["overall"]["share_error_at_last_step"] == 0.25
    assert p["overall"]["share_error_in_first_half"] == 0.5
    lo, hi = f["mean_ci95"]
    assert 0.25 <= lo <= f["mean"] <= hi <= 1.0


def test_profile_splits_by_subset_and_reports_what_is_missing():
    trajs = [rec(0, 10, 2, "A"), rec(1, 10, 4, "A"), rec(2, 20, 20, "B")]
    p = error_position_profile(trajs, n_boot=100)
    assert set(p["by_subset"]) == {"A", "B"}
    assert p["by_subset"]["A"]["n"] == 2 and p["by_subset"]["B"]["n"] == 1
    assert p["n_success"] == 0 and p["n_onset_annotated"] == 0
    assert p["n_with_dependency_records"] == 0


def test_profile_is_deterministic_and_carries_its_caveat():
    trajs = [rec(i, 8, (i % 8) + 1) for i in range(40)]
    a = error_position_profile(trajs, n_boot=300, seed=3)
    b = error_position_profile(trajs, n_boot=300, seed=3)
    assert a == b
    assert a["caveat"] == CAVEAT
    assert "NOT evidence onset" in CAVEAT and "not a pre-registered" in CAVEAT


def test_profile_refuses_simulated_data():
    with pytest.raises(ValueError, match="simulated"):
        error_position_profile(from_simulated(simulate_corpus(n=20, seed=1)))
