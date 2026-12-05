import pytest

from obsceiling.records import (AnnotatedTrajectory, UnsupportedAnalysis,
                                from_simulated, onset_view, to_legacy)
from obsceiling.simulate import simulate_corpus


def mk(**kw):
    base = dict(source="t", traj_id="a", length=10, outcome="fail")
    base.update(kw)
    return AnnotatedTrajectory(**base)


def test_unknown_onset_is_not_converted_to_hidden():
    """THE trap: legacy Trajectory encodes 'no evidence' as t_evid=None. A dataset
    that never annotated onset would read as 100% hidden. Conversion must refuse."""
    unannotated = mk(t_error=3)          # onset_status defaults to 'unknown'
    with pytest.raises(UnsupportedAnalysis):
        onset_view([unannotated])
    with pytest.raises(UnsupportedAnalysis):
        to_legacy([mk(declared_deps={}, actual_deps={})])


def test_hidden_and_annotated_are_distinct_states():
    hidden = mk(onset_status="hidden")
    seen = mk(onset_status="annotated", t_evid=6)
    legacy = onset_view([hidden, seen])
    assert legacy[0].hidden and not legacy[1].hidden


@pytest.mark.parametrize("kw", [
    dict(length=0),
    dict(outcome="maybe"),
    dict(t_error=11),                                   # beyond length
    dict(t_evid=3),                                     # evid set, status unknown
    dict(onset_status="annotated"),                     # annotated needs t_evid
    dict(onset_status="hidden", t_evid=4),              # hidden must have no t_evid
    dict(outcome="success", onset_status="annotated", t_evid=2),
    dict(outcome="success", onset_status="hidden"),
    dict(declared_deps={}),                             # deps must come as a pair
    dict(tokens=-1),
])
def test_invalid_records_are_rejected(kw):
    with pytest.raises(ValueError):
        mk(**kw)


def test_simulated_trajectories_are_stamped():
    wrapped = from_simulated(simulate_corpus(n=50, seed=1))
    assert wrapped and all(a.simulated for a in wrapped)
    assert all(a.source == "SIMULATED" for a in wrapped)
    # hidden vs annotated survives the round trip
    legacy = to_legacy(wrapped)
    assert [t.hidden for t in legacy] == [
        a.outcome == "fail" and a.onset_status == "hidden" for a in wrapped]
