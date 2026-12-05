"""
Adapter for Who&When (Zhang et al., ICML 2025; Hugging Face Kevin355/Who_and_When).

What the dataset annotates
--------------------------
184 FAILED multi-agent runs (126 Algorithm-Generated, 58 Hand-Crafted) on GAIA /
AssistantBench queries, each with the failure-responsible agent, the "decisive
error" step, and a free-text reason.

What it does NOT annotate (so this adapter leaves it `unknown`)
---------------------------------------------------------------
* successful runs            -> no negatives, so no prevalence, ceiling or AUPRC
* first step at which failure evidence is prefix-visible (t_evid)
* declared / actual dependency sets, token counts, any instrumented condition

Verified conventions (checked against the downloaded files, not assumed)
------------------------------------------------------------------------
* `mistake_step` is a STRING holding a 0-based index into `history`.
  Algorithm-Generated: history[mistake_step] is the named mistake_agent in
  123/126 files, history[mistake_step - 1] in only 22/126. Hand-Crafted: 0/58
  match at the 1-based offset. No value equals len(history).
* Hand-Crafted `history[0]` is the human task prompt (role 'human'), never an
  agent step (mistake_step is never 0 there). Algorithm-Generated `history[0]`
  is already an agent turn (mistake_step == 0 occurs 20 times).
* Field names differ between subsets: is_correct / is_corrected and
  ground_truth / groundtruth. Only the outcome flag is read.

Step numbering emitted: 1-based over agent steps, i.e. a leading human/user
prompt is dropped and the remaining turns are numbered 1..length.
"""

from __future__ import annotations

import json
from pathlib import Path

from obsceiling.records import AnnotatedTrajectory

SOURCE = "who_and_when"
SUBSETS = ("Algorithm-Generated", "Hand-Crafted")
_PROMPT_ROLES = {"human", "user"}
_OUTCOME_KEYS = ("is_correct", "is_corrected")


def _outcome_flag(d: dict, where: str) -> bool:
    present = [k for k in _OUTCOME_KEYS if k in d]
    if len(present) != 1:
        raise ValueError(f"{where}: expected exactly one of {_OUTCOME_KEYS}, "
                         f"found {present}")
    v = d[present[0]]
    if isinstance(v, str):
        if v.strip().lower() not in ("true", "false"):
            raise ValueError(f"{where}: unparseable {present[0]}={v!r}")
        v = v.strip().lower() == "true"
    return bool(v)


def parse_record(d: dict, subset: str, stem: str) -> AnnotatedTrajectory:
    where = f"{subset}/{stem}"
    if "history" not in d or not isinstance(d["history"], list) or not d["history"]:
        raise ValueError(f"{where}: missing or empty history")
    if "mistake_step" not in d:
        raise ValueError(f"{where}: missing mistake_step")

    correct = _outcome_flag(d, where)
    if correct:
        # The dataset is defined as failures-only. A True flag alongside a
        # mistake annotation is a data anomaly; refuse instead of guessing.
        raise ValueError(f"{where}: outcome flag says correct but a decisive "
                         f"error is annotated")

    history = d["history"]
    n = len(history)
    try:
        m = int(str(d["mistake_step"]).strip())
    except ValueError as e:
        raise ValueError(f"{where}: mistake_step {d['mistake_step']!r} is not an "
                         f"integer") from e
    if not 0 <= m < n:
        raise ValueError(f"{where}: mistake_step {m} outside 0..{n - 1}")

    first_role = str(history[0].get("role", "")).lower()
    drop = 1 if first_role in _PROMPT_ROLES else 0
    if m < drop:
        raise ValueError(f"{where}: mistake_step {m} points at the task prompt")
    length = n - drop
    if length < 1:
        raise ValueError(f"{where}: no agent steps after dropping the prompt")
    t_error = (m - drop) + 1

    return AnnotatedTrajectory(
        source=SOURCE,
        traj_id=f"{subset}/{stem}",
        length=length,
        outcome="fail",
        t_error=t_error,
        t_evid=None,
        onset_status="unknown",       # NOT annotated by this dataset
        declared_deps=None,           # NOT annotated
        actual_deps=None,             # NOT annotated
        instrumented=False,
        tokens=None,
        simulated=False,
        meta={
            "subset": subset,
            "mistake_agent": d.get("mistake_agent"),
            "question_id": d.get("question_ID"),
            "level": d.get("level"),
            "history_items": n,
            "dropped_prompt": bool(drop),
        },
    )


def load(root: str | Path) -> list[AnnotatedTrajectory]:
    """Load every record under `root/{Algorithm-Generated,Hand-Crafted}/*.json`."""
    root = Path(root)
    out: list[AnnotatedTrajectory] = []
    for subset in SUBSETS:
        d = root / subset
        if not d.is_dir():
            raise FileNotFoundError(f"missing subset directory: {d}")
        files = sorted(d.glob("*.json"), key=lambda p: int(p.stem))
        if not files:
            raise FileNotFoundError(f"no .json files in {d}")
        for f in files:
            with f.open() as fh:
                out.append(parse_record(json.load(fh), subset, f.stem))
    return out
