"""
Record type for REAL trajectories, and the guards that stop missing annotation
from being mistaken for a measurement.

Why this exists
---------------
`simulate.Trajectory` encodes "evidence never surfaced" as `t_evid = None` and
exposes it as `hidden`. That is correct for the simulator, where onset is planted
and therefore always known. For real data it is a trap: a public dataset that was
never annotated for evidence onset would also have `t_evid = None`, and every
failing trajectory would be reported as hidden -- a 100% hidden rate that is
really "we did not look". This module separates the three states explicitly:

    annotated  an oracle gave the first prefix-visible evidence step (t_evid set)
    hidden     an oracle looked and found no evidence within the trajectory
    unknown    nobody annotated onset; NOTHING may be inferred from t_evid

Conversion to the legacy `Trajectory` (used by the validated estimators) refuses
to run on `unknown`. Conventions: steps are 1-indexed; `length` counts agent
steps only (a leading task prompt is not a step).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from obsceiling.simulate import Trajectory

Outcome = Literal["fail", "success", "unknown"]
OnsetStatus = Literal["annotated", "hidden", "unknown"]

OUTCOMES = ("fail", "success", "unknown")
ONSET_STATUSES = ("annotated", "hidden", "unknown")


class UnsupportedAnalysis(Exception):
    """Raised when asked for a quantity the supplied annotation cannot support."""


@dataclass(frozen=True)
class AnnotatedTrajectory:
    source: str
    traj_id: str
    length: int
    outcome: Outcome
    t_error: int | None = None
    t_evid: int | None = None
    onset_status: OnsetStatus = "unknown"
    # None means "not recorded". An empty dict means "recorded: no dependencies".
    declared_deps: dict | None = None
    actual_deps: dict | None = None
    instrumented: bool | None = None
    tokens: int | None = None
    simulated: bool = False
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.length < 1:
            raise ValueError(f"{self.traj_id}: length must be >= 1, got {self.length}")
        if self.outcome not in OUTCOMES:
            raise ValueError(f"{self.traj_id}: bad outcome {self.outcome!r}")
        if self.onset_status not in ONSET_STATUSES:
            raise ValueError(f"{self.traj_id}: bad onset_status {self.onset_status!r}")
        for name, v in (("t_error", self.t_error), ("t_evid", self.t_evid)):
            if v is not None and not 1 <= v <= self.length:
                raise ValueError(
                    f"{self.traj_id}: {name}={v} outside 1..{self.length}")
        if self.onset_status == "annotated":
            if self.t_evid is None:
                raise ValueError(f"{self.traj_id}: onset 'annotated' needs t_evid")
            if self.outcome != "fail":
                raise ValueError(f"{self.traj_id}: only failing runs have onset")
        else:
            if self.t_evid is not None:
                raise ValueError(
                    f"{self.traj_id}: t_evid set but onset_status is "
                    f"{self.onset_status!r}")
        if self.onset_status == "hidden" and self.outcome != "fail":
            raise ValueError(f"{self.traj_id}: only failing runs can be hidden")
        if (self.declared_deps is None) != (self.actual_deps is None):
            raise ValueError(
                f"{self.traj_id}: declared_deps and actual_deps must be "
                f"supplied together")
        if self.tokens is not None and self.tokens < 0:
            raise ValueError(f"{self.traj_id}: negative token count")

    @property
    def deps_known(self) -> bool:
        return self.declared_deps is not None


def to_legacy(trajs: list[AnnotatedTrajectory]) -> list[Trajectory]:
    """
    Convert to `simulate.Trajectory` for the validated estimators.

    Refuses if any failing run has unknown onset (see module docstring) or if
    dependency records are missing, because the legacy type cannot represent
    "unknown" and would silently turn it into a result.
    """
    out: list[Trajectory] = []
    for a in trajs:
        fails = a.outcome == "fail"
        if fails and a.onset_status == "unknown":
            raise UnsupportedAnalysis(
                f"{a.source}/{a.traj_id}: failing run has unknown evidence onset; "
                f"converting would report it as hidden")
        if a.outcome == "unknown":
            raise UnsupportedAnalysis(
                f"{a.source}/{a.traj_id}: outcome unknown")
        if not a.deps_known:
            raise UnsupportedAnalysis(
                f"{a.source}/{a.traj_id}: no dependency records")
        out.append(Trajectory(
            length=a.length,
            fails=fails,
            t_error=a.t_error,
            t_evid=a.t_evid,
            declared_deps=a.declared_deps,
            actual_deps=a.actual_deps,
            instrumented=bool(a.instrumented),
            meta=dict(a.meta),
        ))
    return out


def onset_view(trajs: list[AnnotatedTrajectory]) -> list[Trajectory]:
    """
    Like `to_legacy` but for onset statistics only: dependency records are not
    required (empty dicts stand in and are never read by `onset_stats`).
    """
    out: list[Trajectory] = []
    for a in trajs:
        fails = a.outcome == "fail"
        if a.outcome == "unknown":
            raise UnsupportedAnalysis(f"{a.source}/{a.traj_id}: outcome unknown")
        if fails and a.onset_status == "unknown":
            raise UnsupportedAnalysis(
                f"{a.source}/{a.traj_id}: failing run has unknown evidence onset")
        out.append(Trajectory(
            length=a.length, fails=fails, t_error=a.t_error, t_evid=a.t_evid,
            declared_deps={}, actual_deps={}, instrumented=bool(a.instrumented),
            meta=dict(a.meta)))
    return out


def deps_view(trajs: list[AnnotatedTrajectory]) -> list[Trajectory]:
    """
    View for the faithfulness audit (E3) only. The audit reads declared/actual
    dependency sets and nothing else, so onset annotation is not required here.
    """
    out: list[Trajectory] = []
    for a in trajs:
        if not a.deps_known:
            raise UnsupportedAnalysis(
                f"{a.source}/{a.traj_id}: no dependency records")
        out.append(Trajectory(
            length=a.length, fails=a.outcome == "fail", t_error=a.t_error,
            t_evid=a.t_evid, declared_deps=a.declared_deps,
            actual_deps=a.actual_deps, instrumented=bool(a.instrumented),
            meta=dict(a.meta)))
    return out


def from_simulated(trajs: list[Trajectory], source: str = "SIMULATED",
                   tokens: int | None = None) -> list[AnnotatedTrajectory]:
    """Wrap simulator output, stamping it `simulated=True` so it can never be
    mistaken for evidence about LLM agents (pre-registration section 7)."""
    out = []
    for i, t in enumerate(trajs):
        if t.fails:
            status = "annotated" if t.t_evid is not None else "hidden"
        else:
            status = "unknown"
        out.append(AnnotatedTrajectory(
            source=source, traj_id=f"sim-{i}", length=t.length,
            outcome="fail" if t.fails else "success",
            t_error=t.t_error, t_evid=t.t_evid, onset_status=status,
            declared_deps=t.declared_deps, actual_deps=t.actual_deps,
            instrumented=t.instrumented, tokens=tokens, simulated=True,
            meta=dict(t.meta)))
    return out
