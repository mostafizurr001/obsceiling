"""
Descriptive profile of WHERE the decisive error sits in failing trajectories.

This is the one analysis a failures-only, error-step-annotated public dataset can
support, and it is EXPLORATORY: it is not one of the pre-registered metrics (see
DEVIATIONS.md, D2). It is not evidence about H1-H4 and it does not estimate pi,
the ceiling, or evidence onset.

Quantity
--------
    error_position_fraction = t_error / length         in (0, 1]

with 1-based steps over agent steps (task prompt excluded).

Identifying assumption A (NOT verified by any data here)
--------------------------------------------------------
Failure evidence cannot be prefix-visible before the error that causes it
exists, so t_evid >= t_error and therefore
    onset_fraction >= error_position_fraction
for every failing run whose evidence is visible. If A holds, the mean error
position is a LOWER bound on the mean evidence-onset fraction. A can fail:
"decisive error" labels are retrospective judgements, and a symptom may be
visible earlier than the step later judged to be the decisive cause. The report
carries this caveat in its own text so it travels with the numbers.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from obsceiling.records import AnnotatedTrajectory
from obsceiling.stats import summarize

CAVEAT = (
    "Exploratory descriptive statistic, not a pre-registered metric. "
    "error_position_fraction = t_error/length is NOT evidence onset and says "
    "nothing about pi, the observability ceiling, or H1-H4. Under assumption A "
    "(evidence cannot precede the error) it lower-bounds the evidence-onset "
    "fraction; A is not verified by this dataset."
)


def _block(trajs: list[AnnotatedTrajectory], n_boot: int, seed: int) -> dict:
    t = [a for a in trajs if a.outcome == "fail" and a.t_error is not None]
    if not t:
        return {"n": 0}
    frac = np.array([a.t_error / a.length for a in t])
    length = np.array([a.length for a in t], dtype=float)
    first = int(sum(a.t_error == 1 for a in t))
    last = int(sum(a.t_error == a.length for a in t))
    agents = Counter(a.meta.get("mistake_agent") for a in t)
    return {
        "n": len(t),
        "error_position_fraction": summarize(frac, n_boot, seed),
        "length": summarize(length, n_boot, seed + 10),
        "share_error_at_first_step": first / len(t),
        "share_error_at_last_step": last / len(t),
        "share_error_in_first_half": float(np.mean(frac <= 0.5)),
        "n_error_at_first_step": first,
        "n_error_at_last_step": last,
        "top_mistake_agents": agents.most_common(5),
    }


def error_position_profile(trajs: list[AnnotatedTrajectory],
                           n_boot: int = 2000, seed: int = 0) -> dict:
    """Profile overall and per `meta['subset']`."""
    if any(a.simulated for a in trajs):
        raise ValueError("refusing to profile simulated trajectories as data")
    subsets = sorted({a.meta.get("subset") for a in trajs if a.meta.get("subset")})
    return {
        "analysis": "error_position_profile (exploratory)",
        "caveat": CAVEAT,
        "sources": sorted({a.source for a in trajs}),
        "n_total": len(trajs),
        "n_failing": sum(a.outcome == "fail" for a in trajs),
        "n_success": sum(a.outcome == "success" for a in trajs),
        "n_onset_annotated": sum(a.onset_status != "unknown" for a in trajs),
        "n_with_dependency_records": sum(a.deps_known for a in trajs),
        "overall": _block(trajs, n_boot, seed),
        "by_subset": {
            s: _block([a for a in trajs if a.meta.get("subset") == s],
                      n_boot, seed + 100 + i)
            for i, s in enumerate(subsets)
        },
        "bootstrap": {"n_boot": n_boot, "seed": seed, "interval": "percentile 95%"},
    }
