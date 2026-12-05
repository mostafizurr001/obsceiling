"""Adapter tests.

The fixtures below are SYNTHETIC records shaped like the real files; they exist to
pin the indexing/field-name rules that were verified against the downloaded data
(see adapters/who_and_when.py). Real-data assertions live in test_realdata.py.
"""

import json

import pytest

from obsceiling.adapters import who_and_when as ww


def algo(n=6, step="0", **kw):
    d = {"is_correct": False, "question": "q", "question_ID": "id", "level": "2",
         "ground_truth": "8",
         "history": [{"content": "c", "role": "assistant", "name": f"A{i}"}
                     for i in range(n)],
         "mistake_agent": "A0", "mistake_step": step, "mistake_reason": "r",
         "system_prompt": {}}
    d.update(kw)
    return d


def hand(n=29, step="12", **kw):
    hist = [{"content": "task", "role": "human"}] + [
        {"content": "c", "role": "assistant", "name": "WebSurfer"}
        for _ in range(n - 1)]
    d = {"history": hist, "question": "q", "groundtruth": "g",
         "is_corrected": False, "question_ID": "id",
         "mistake_agent": "WebSurfer", "mistake_step": step,
         "mistake_reason": "r"}
    d.update(kw)
    return d


def test_algorithm_generated_indexing_is_zero_based_no_prompt_dropped():
    a = ww.parse_record(algo(n=6, step="0"), "Algorithm-Generated", "1")
    assert (a.length, a.t_error) == (6, 1)            # index 0 -> step 1
    a = ww.parse_record(algo(n=6, step="5"), "Algorithm-Generated", "2")
    assert (a.length, a.t_error) == (6, 6)            # last item -> last step


def test_hand_crafted_drops_the_leading_human_prompt():
    a = ww.parse_record(hand(n=29, step="12"), "Hand-Crafted", "3")
    assert a.length == 28                             # 29 items minus the prompt
    assert a.t_error == 12                            # history[12] -> agent step 12
    assert a.meta["dropped_prompt"] is True
    last = ww.parse_record(hand(n=29, step="28"), "Hand-Crafted", "4")
    assert last.t_error == last.length == 28


def test_mistake_on_the_prompt_is_rejected():
    with pytest.raises(ValueError, match="task prompt"):
        ww.parse_record(hand(step="0"), "Hand-Crafted", "5")


@pytest.mark.parametrize("bad", ["6", "-1", "x", ""])
def test_out_of_range_or_garbage_mistake_step_rejected(bad):
    with pytest.raises(ValueError):
        ww.parse_record(algo(n=6, step=bad), "Algorithm-Generated", "6")


def test_nothing_unannotated_is_defaulted():
    a = ww.parse_record(algo(), "Algorithm-Generated", "7")
    assert a.outcome == "fail"
    assert a.onset_status == "unknown" and a.t_evid is None
    assert a.declared_deps is None and a.actual_deps is None
    assert a.tokens is None and a.simulated is False and a.instrumented is False


def test_outcome_flag_rules():
    with pytest.raises(ValueError, match="correct"):
        ww.parse_record(algo(is_correct=True), "Algorithm-Generated", "8")
    both = algo(); both["is_corrected"] = False
    with pytest.raises(ValueError, match="exactly one"):
        ww.parse_record(both, "Algorithm-Generated", "9")
    # string-typed flags occur in the wild
    assert ww.parse_record(algo(is_correct="False"), "Algorithm-Generated",
                           "10").outcome == "fail"


def test_load_reads_both_subsets_in_numeric_order(tmp_path):
    for sub, mk, ids in (("Algorithm-Generated", algo, (2, 10, 1)),
                         ("Hand-Crafted", hand, (3, 1))):
        d = tmp_path / sub
        d.mkdir()
        for i in ids:
            (d / f"{i}.json").write_text(json.dumps(mk()))
    out = ww.load(tmp_path)
    assert [a.traj_id for a in out] == [
        "Algorithm-Generated/1", "Algorithm-Generated/2",
        "Algorithm-Generated/10", "Hand-Crafted/1", "Hand-Crafted/3"]


def test_load_fails_loudly_on_missing_data(tmp_path):
    with pytest.raises(FileNotFoundError):
        ww.load(tmp_path)
