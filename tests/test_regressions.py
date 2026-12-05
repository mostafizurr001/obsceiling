"""The three bugs found during validation (PREREGISTRATION.md section 8), kept as
fast regression tests. Each one would have produced a fake result."""

import numpy as np

from obsceiling.ceiling import (ceiling_auprc, ceiling_auprc_numeric,
                                implied_pi_lower_bound)
from obsceiling.onset import faithfulness_audit
from obsceiling.simulate import simulate_corpus


def test_bug1_conditions_are_paired():
    """An RNG draw consumed in one arm only unpaired the conditions (27/200 had
    matching length). Same seed must give the same tasks in both conditions."""
    base = simulate_corpus(n=200, faithfulness=0.0, instrumented=False, seed=51)
    inst = simulate_corpus(n=200, faithfulness=0.0, instrumented=True, seed=51)
    assert [t.length for t in base] == [t.length for t in inst]
    assert [t.fails for t in base] == [t.fails for t in inst]
    assert [t.t_error for t in base] == [t.t_error for t in inst]
    # and at zero faithfulness instrumentation must change nothing at all
    assert [t.t_evid for t in base] == [t.t_evid for t in inst]


def test_bug2_unfaithful_agent_is_not_scored_faithful():
    """A cross-step permutation null scored a planted-faithfulness-0 agent as
    significantly faithful (excess +0.153, p=0.002). The support-preserving null
    must not."""
    trajs = simulate_corpus(n=250, faithfulness=0.0, seed=41)
    a = faithfulness_audit(trajs, n_perm=200, seed=42)
    assert a["p_permutation"] > 0.05
    assert abs(a["excess_over_chance"]) < 0.05
    # chance overlap is large, which is why a null is mandatory
    assert a["observed_jaccard"] > 0.10
    # the rejected cross-step null sits below the correct one (optimistic bound)
    assert a["null_jaccard_crossstep"] < a["null_jaccard"]


def test_bug2_faithful_agent_is_detected():
    trajs = simulate_corpus(n=250, faithfulness=0.9, seed=41)
    a = faithfulness_audit(trajs, n_perm=200, seed=42)
    assert a["p_permutation"] < 0.01
    assert a["excess_over_chance"] > 0.3


def test_bug3_quadrature_agrees_with_closed_form_at_the_kink():
    """Integrating across the kink at r=pi left ~1e-3 error, enough to mask an
    algebra error. Closed form and split-interval numeric must agree tightly."""
    worst = 0.0
    for alpha in (0.05, 0.2, 0.35, 0.6, 0.85):
        for pi in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.999):
            worst = max(worst, abs(ceiling_auprc(pi, alpha)
                                   - ceiling_auprc_numeric(pi, alpha)))
    assert worst < 1e-9


def test_ceiling_limits_and_inversion_roundtrip():
    assert abs(ceiling_auprc(1.0, 0.3) - 1.0) < 1e-12
    assert abs(ceiling_auprc(0.0, 0.3) - 0.3) < 1e-12
    for pi in (0.1, 0.4, 0.8):
        a = 0.35
        assert abs(implied_pi_lower_bound(ceiling_auprc(pi, a), a) - pi) < 1e-6
    # inversion of a no-better-than-random score gives zero observability
    assert implied_pi_lower_bound(0.2, 0.35) == 0.0
