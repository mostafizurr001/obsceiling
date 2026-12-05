"""
Strict I/O: the JSONL schema for real paired runs, and deterministic JSON output.

Run schema (one JSON object per line)
-------------------------------------
required  traj_id   str   task identifier, shared by the baseline and instrumented
                          run of the same task
          condition "baseline" | "instrumented"
          outcome   "fail" | "success" | "unknown"
          length    int   number of agent steps (>= 1)
optional  t_error   int   1-based step of the (injected / decisive) error
          t_evid    int   1-based first step with prefix-visible failure evidence
          onset     "annotated" | "hidden" | "unknown"      (default "unknown")
                    annotated -> t_evid required; hidden -> t_evid must be null
          declared_deps / actual_deps
                    {"<step>": [prior steps]} supplied TOGETHER, or both null
          tokens    int   total tokens for the run
          meta      object
          source    str   dataset / experiment label

Unknown keys are rejected so that a misspelt field cannot silently become
"not annotated". (traj_id, condition) must be unique.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from obsceiling.records import AnnotatedTrajectory

_REQUIRED = ("traj_id", "condition", "outcome", "length")
_OPTIONAL = ("t_error", "t_evid", "onset", "declared_deps", "actual_deps",
             "tokens", "meta", "source")


def _is_int(x) -> bool:
    """A JSON integer. bool is a subclass of int in Python; reject it."""
    return isinstance(x, int) and not isinstance(x, bool)


def _parse_deps(raw, length: int, where: str, field_name: str):
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: {field_name} must be an object or null")
    out = {}
    for k, v in raw.items():
        try:
            step = int(k)
        except ValueError as e:
            raise ValueError(f"{where}: {field_name} key {k!r} not an int") from e
        if not 1 <= step <= length:
            raise ValueError(f"{where}: {field_name} step {step} outside 1..{length}")
        if not isinstance(v, list) or not all(_is_int(x) for x in v):
            raise ValueError(f"{where}: {field_name}[{k}] must be a list of ints")
        bad = [x for x in v if not 1 <= x < step]
        if bad:
            raise ValueError(
                f"{where}: {field_name}[{k}] cites steps {bad}, which are not "
                f"strictly earlier than step {step}")
        out[step] = set(v)
    return out


def parse_run(d: dict, where: str, default_source: str) -> AnnotatedTrajectory:
    if not isinstance(d, dict):
        raise ValueError(f"{where}: line is not a JSON object")
    missing = [k for k in _REQUIRED if k not in d]
    if missing:
        raise ValueError(f"{where}: missing required field(s) {missing}")
    extra = sorted(set(d) - set(_REQUIRED) - set(_OPTIONAL))
    if extra:
        raise ValueError(f"{where}: unknown field(s) {extra}")
    cond = d["condition"]
    if cond not in ("baseline", "instrumented"):
        raise ValueError(f"{where}: condition must be baseline|instrumented, "
                         f"got {cond!r}")
    if not _is_int(d["length"]):
        raise ValueError(f"{where}: length must be an int")
    if not isinstance(d["traj_id"], (str, int)) or isinstance(d["traj_id"], bool) \
            or str(d["traj_id"]) == "":
        raise ValueError(f"{where}: traj_id must be a non-empty string or int")
    for k in ("t_error", "t_evid", "tokens"):
        if d.get(k) is not None and not _is_int(d[k]):
            raise ValueError(f"{where}: {k} must be an int or null, got {d[k]!r}")
    if d.get("meta") is not None and not isinstance(d["meta"], dict):
        raise ValueError(f"{where}: meta must be an object or null")
    if "source" in d and not isinstance(d["source"], str):
        raise ValueError(f"{where}: source must be a string")
    length = d["length"]
    declared = _parse_deps(d.get("declared_deps"), length, where, "declared_deps")
    actual = _parse_deps(d.get("actual_deps"), length, where, "actual_deps")
    try:
        return AnnotatedTrajectory(
            source=d.get("source", default_source),
            traj_id=str(d["traj_id"]),
            length=length,
            outcome=d["outcome"],
            t_error=d.get("t_error"),
            t_evid=d.get("t_evid"),
            onset_status=d.get("onset", "unknown"),
            declared_deps=declared,
            actual_deps=actual,
            instrumented=(cond == "instrumented"),
            tokens=d.get("tokens"),
            simulated=False,
            meta=d.get("meta") or {},
        )
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from e


def load_runs_jsonl(path: str | Path) -> list[AnnotatedTrajectory]:
    path = Path(path)
    out: list[AnnotatedTrajectory] = []
    seen: set[tuple[str, bool]] = set()
    with path.open() as fh:
        for n, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            where = f"{path.name}:{n}"
            try:
                d = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{where}: invalid JSON ({e})") from e
            a = parse_run(d, where, default_source=path.stem)
            key = (a.traj_id, bool(a.instrumented))
            if key in seen:
                raise ValueError(f"{where}: duplicate (traj_id, condition) {key}")
            seen.add(key)
            out.append(a)
    if not out:
        raise ValueError(f"{path}: no runs")
    return out


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in (sorted(o) if isinstance(o, set) else o)]
    if isinstance(o, np.generic):
        return _jsonable(o.item())
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    return o


def write_json(obj, path: str | Path) -> None:
    """Deterministic output: sorted keys, no timestamps, NaN/inf -> null."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as fh:
        json.dump(_jsonable(obj), fh, indent=2, sort_keys=True)
        fh.write("\n")
