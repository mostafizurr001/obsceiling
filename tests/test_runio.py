import json

import pytest

from obsceiling.runio import load_runs_jsonl, parse_run, write_json


def line(**kw):
    d = dict(traj_id="t1", condition="baseline", outcome="fail", length=8)
    d.update(kw)
    return d


def test_minimal_run_parses_and_defaults_to_unknown_onset():
    a = parse_run(line(), "w", "src")
    assert a.instrumented is False and a.onset_status == "unknown"
    assert a.t_evid is None and not a.deps_known and a.source == "src"


def test_full_run_with_dependencies():
    a = parse_run(line(condition="instrumented", t_error=2, t_evid=4,
                       onset="annotated", tokens=900,
                       declared_deps={"3": [1, 2], "4": [3]},
                       actual_deps={"3": [2], "4": [3]}), "w", "s")
    assert a.instrumented is True and a.t_evid == 4 and a.tokens == 900
    assert a.declared_deps == {3: {1, 2}, 4: {3}}


@pytest.mark.parametrize("kw,msg", [
    (dict(t_evidd=3), "unknown field"),                         # typo must not pass
    (dict(condition="treated"), "condition"),
    (dict(length="8"), "length"),
    (dict(onset="annotated"), "t_evid"),
    (dict(declared_deps={"3": [1]}), "together"),               # only one of pair
    (dict(declared_deps={"3": [3]}, actual_deps={"3": [1]}), "strictly earlier"),
    (dict(declared_deps={"9": [1]}, actual_deps={"9": [1]}), "outside"),
    (dict(declared_deps={"3": ["a"]}, actual_deps={"3": [1]}), "list of ints"),
])
def test_bad_runs_are_rejected(kw, msg):
    with pytest.raises(ValueError, match=msg):
        parse_run(line(**kw), "w", "s")


def test_missing_required_field():
    d = line(); del d["outcome"]
    with pytest.raises(ValueError, match="missing"):
        parse_run(d, "w", "s")


def test_jsonl_rejects_duplicates_bad_json_and_empty(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(line()) + "\n" + json.dumps(line()) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_runs_jsonl(p)
    p.write_text("{not json}\n")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_runs_jsonl(p)
    p.write_text("\n\n")
    with pytest.raises(ValueError, match="no runs"):
        load_runs_jsonl(p)
    # same task in two conditions is the paired design, not a duplicate
    p.write_text(json.dumps(line()) + "\n" +
                 json.dumps(line(condition="instrumented")) + "\n")
    assert len(load_runs_jsonl(p)) == 2


def test_error_messages_carry_file_and_line(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(line()) + "\n" + json.dumps(line(traj_id="t2", length=0)) + "\n")
    with pytest.raises(ValueError, match=r"r\.jsonl:2"):
        load_runs_jsonl(p)


def test_write_json_is_deterministic_and_nan_safe(tmp_path):
    import numpy as np
    obj = {"b": float("nan"), "a": np.float64(0.5), "c": (1, 2), "d": {3, 1}}
    p1, p2 = tmp_path / "1.json", tmp_path / "2.json"
    write_json(obj, p1); write_json(obj, p2)
    assert p1.read_bytes() == p2.read_bytes()
    assert json.loads(p1.read_text()) == {"a": 0.5, "b": None, "c": [1, 2], "d": [1, 3]}


@pytest.mark.parametrize("kw,msg", [
    (dict(t_evid="6", onset="annotated"), "t_evid must be an int"),
    (dict(t_error=2.5), "t_error must be an int"),
    (dict(t_error=True), "t_error must be an int"),
    (dict(tokens="900"), "tokens must be an int"),
    (dict(length=True), "length"),
    (dict(traj_id=None), "traj_id"),
    (dict(traj_id=""), "traj_id"),
    (dict(meta=[1]), "meta must be an object"),
    (dict(source=3), "source must be a string"),
    (dict(declared_deps={"3": [True]}, actual_deps={"3": [1]}), "list of ints"),
])
def test_wrong_types_are_rejected_with_location(kw, msg):
    """Wrong-typed fields must raise a located ValueError, not a bare TypeError
    and not be silently accepted."""
    with pytest.raises(ValueError, match=msg):
        parse_run(line(**kw), "w:1", "s")
