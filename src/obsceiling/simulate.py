"""
Synthetic trajectory generator with planted ground truth.

PURPOSE AND LIMITS
------------------
This simulator exists to test the ANALYSIS PIPELINE, not to answer the research
question. Every quantity the estimators are supposed to recover is planted here
by construction, so agreement between planted and recovered values validates the
estimators and nothing else. No number produced from this module is evidence
about the behaviour of real LLM agents. Real trajectories require model access
and replace `simulate_corpus` entirely; the downstream analysis code does not
change.

Generative model
----------------
For each trajectory:
  T ~ Uniform{min_len .. max_len}                      trajectory length
  fails ~ Bernoulli(alpha)                             eventual failure

  If it fails:
    t_error ~ Uniform{1 .. T-2}                        latent error injected
    delay   ~ 1 + Geometric(p_leak)                    steps until evidence surfaces
    t_evid  = t_error + delay                          first step evidence is visible
    If t_evid > T, the failure is never visible in any prefix: a HIDDEN positive.

  Instrumentation condition:
    With probability `faithfulness`, the declared commitment/dependency record
    surfaces the contradiction at t_error + instrument_delay instead, which is
    earlier. With probability 1 - faithfulness the declaration is unfaithful and
    the trajectory is unchanged. This is what makes delta_pi <= faithfulness *
    (1 - pi_baseline) hold by construction; validate.py checks the estimator
    reproduces it.

Observed scores are drawn so that a prefix at step t has an elevated score iff
t >= t_evid; otherwise its score is drawn from the negative distribution. This
is the "hidden positives look exactly like negatives" assumption made explicit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Trajectory:
    length: int
    fails: bool
    t_error: int | None          # planted latent error step (1-indexed), None if success
    t_evid: int | None           # first step at which evidence is visible, None if never
    declared_deps: dict          # step -> set of prior steps the agent CLAIMS it relied on
    actual_deps: dict            # step -> set of prior steps it ACTUALLY relied on
    instrumented: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def hidden(self) -> bool:
        """A failing trajectory whose evidence never becomes visible within its length."""
        return self.fails and self.t_evid is None


def _sample_deps(rng, t, n_deps, faithfulness):
    """
    Actual reliance set for step t, and the agent's declared version of it.

    Declared sets agree with actual sets on a `faithfulness` fraction of members
    and are otherwise filled by drawing uniformly from ALL prior steps.

    Drawing the unfaithful replacements from prior steps *excluding* the actual
    ones would make declared and actual sets disjoint by construction, so an
    unfaithful agent would score Jaccard exactly 0 and the permutation null
    would be unnecessary. Real declarations can coincide with real reliance by
    chance, and that chance overlap is exactly what the null is there to
    subtract, so the simulator must be able to produce it.
    """
    if t <= 1:
        return set(), set()
    k = min(n_deps, t - 1)
    actual = set(rng.choice(np.arange(1, t), size=k, replace=False).tolist())
    declared = set()
    for d in actual:
        if rng.random() < faithfulness:
            declared.add(d)
        else:
            declared.add(int(rng.integers(1, t)))
    return actual, declared


def simulate_corpus(
    n: int = 2000,
    alpha: float = 0.35,
    min_len: int = 7,
    max_len: int = 15,
    p_leak: float = 0.28,
    faithfulness: float = 0.6,
    instrument_delay: int = 1,
    n_deps: int = 2,
    instrumented: bool = False,
    seed: int = 0,
) -> list[Trajectory]:
    rng = np.random.default_rng(seed)
    out: list[Trajectory] = []

    for _ in range(n):
        T = int(rng.integers(min_len, max_len + 1))
        fails = bool(rng.random() < alpha)

        t_error = None
        t_evid = None
        instrument_fired = False

        if fails:
            t_error = int(rng.integers(1, max(2, T - 1)))
            delay = 1 + int(rng.geometric(p_leak))
            t_evid_raw = t_error + delay

            # The coin is drawn UNCONDITIONALLY so that the baseline and
            # instrumented corpora generated from the same seed are the same
            # tasks, differing only in the instrumentation condition. Guarding
            # the draw behind `instrumented` desynchronizes the RNG streams and
            # silently unpairs the comparison.
            coin = rng.random()
            if instrumented and coin < faithfulness:
                # A faithful declaration surfaces the contradiction earlier.
                t_evid_raw = min(t_evid_raw, t_error + instrument_delay)
                instrument_fired = True

            t_evid = t_evid_raw if t_evid_raw <= T else None

        actual, declared = {}, {}
        for t in range(1, T + 1):
            a, d = _sample_deps(rng, t, n_deps, faithfulness)
            actual[t], declared[t] = a, d

        out.append(
            Trajectory(
                length=T,
                fails=fails,
                t_error=t_error,
                t_evid=t_evid,
                declared_deps=declared,
                actual_deps=actual,
                instrumented=instrumented,
                meta={"instrument_fired": instrument_fired},
            )
        )
    return out


def cut_at(trajs: list[Trajectory], frac: float, rng_seed: int = 1,
           sep: float = 2.2) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Take a prefix cut at `frac` of each trajectory and emit (labels, scores, pi).

    A prefix is labelled positive if the trajectory eventually fails. Its score
    is drawn from an elevated distribution iff evidence has surfaced by the cut
    (t_cut >= t_evid); otherwise from the same distribution as negatives, which
    is precisely the hidden-positive assumption.

    `pi` returned is the PLANTED observability at this cut: the fraction of
    positives whose evidence is visible.
    """
    rng = np.random.default_rng(rng_seed)
    labels, scores, observable = [], [], []

    for tr in trajs:
        t_cut = max(1, int(round(frac * tr.length)))
        y = int(tr.fails)
        vis = tr.fails and tr.t_evid is not None and t_cut >= tr.t_evid
        s = rng.normal(sep if vis else 0.0, 1.0)
        labels.append(y)
        scores.append(s)
        if y:
            observable.append(vis)

    pi = float(np.mean(observable)) if observable else 0.0
    return np.asarray(labels), np.asarray(scores), pi
