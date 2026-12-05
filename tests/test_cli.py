import json

from obsceiling.cli import main
from obsceiling.simulate import simulate_corpus


def write_runs(path, n=80, faithfulness=0.9, seed=3):
    """JSONL in the real-run schema, generated from the simulator (SYNTHETIC)."""
    rows = []
    for cond, inst in (("baseline", False), ("instrumented", True)):
        for k, t in enumerate(simulate_corpus(n=n, faithfulness=faithfulness,
                                              instrumented=inst, seed=seed)):
            rows.append(dict(
                traj_id=f"task-{k}", condition=cond,
                outcome="fail" if t.fails else "success", length=t.length,
                t_error=t.t_error, t_evid=t.t_evid,
                onset=("annotated" if t.t_evid else "hidden") if t.fails else "unknown",
                declared_deps={str(s): sorted(v) for s, v in t.declared_deps.items()},
                actual_deps={str(s): sorted(v) for s, v in t.actual_deps.items()},
                tokens=1000 if not inst else 1100))
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_run_command_end_to_end(tmp_path, capsys):
    runs, out = tmp_path / "runs.jsonl", tmp_path / "rep.json"
    write_runs(runs)
    rc = main(["run", "--runs", str(runs), "--out", str(out), "--min-n", "10",
               "--n-perm", "50", "--n-boot", "200"])
    assert rc == 0
    rep = json.loads(out.read_text())
    assert rep["provenance"]["conditions"] == {"baseline": 80, "instrumented": 80,
                                               "unassigned": 0}
    assert rep["stages"]["E3"]["status"] == "ran"
    assert rep["stages"]["E4"]["status"] == "not_implemented"
    assert "VERDICT:" in capsys.readouterr().out


def test_run_command_on_who_and_when_shaped_data_is_inconclusive(tmp_path, capsys):
    """Synthetic files shaped like the real dataset; real-file version lives in
    test_realdata.py."""
    for sub, hist0 in (("Algorithm-Generated", "assistant"), ("Hand-Crafted", "human")):
        d = tmp_path / "ww" / sub
        d.mkdir(parents=True)
        for i in range(1, 41):
            flag = "is_correct" if sub == "Algorithm-Generated" else "is_corrected"
            hist = [{"content": "c", "role": hist0}] + [
                {"content": "c", "role": "assistant", "name": "A"}] * 7
            (d / f"{i}.json").write_text(json.dumps(
                {flag: False, "history": hist, "mistake_step": "3",
                 "mistake_agent": "A"}))
    out = tmp_path / "rep.json"
    rc = main(["run", "--who-and-when", str(tmp_path / "ww"), "--out", str(out)])
    assert rc == 0
    rep = json.loads(out.read_text())
    assert rep["verdict"]["decision"] == "INCONCLUSIVE"
    assert rep["provenance"]["outcomes"] == {"fail": 80}
    assert rep["stages"]["E1"]["status"] == "not_runnable"
    assert "INCONCLUSIVE" in capsys.readouterr().out


def test_run_requires_exactly_one_input_source(tmp_path):
    import pytest
    with pytest.raises(SystemExit):
        main(["run", "--out", str(tmp_path / "o.json")])
    with pytest.raises(SystemExit):
        main(["run", "--runs", "a", "--who-and-when", "b"])


def test_run_command_rejects_a_bad_file_with_a_located_error(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(dict(traj_id="a", condition="baseline",
                                   outcome="fail", length=5, t_evidd=2)) + "\n")
    try:
        main(["run", "--runs", str(bad), "--out", str(tmp_path / "o.json")])
    except ValueError as e:
        assert "bad.jsonl:1" in str(e) and "unknown field" in str(e)
    else:
        raise AssertionError("expected ValueError")
