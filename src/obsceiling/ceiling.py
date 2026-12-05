"""
Observability ceiling for prefix-based failure monitors.

Setup
-----
At a given prefix cut, each trajectory prefix carries a binary label
y = 1 if the trajectory eventually fails (within the horizon of interest).

Following the partial-observability decomposition used for prefix monitors,
positives split into two components:

  - OBSERVABLE positives (fraction pi of all positives): the prefix contains
    evidence of the impending failure, so an ideal scorer can rank them above
    negatives.
  - HIDDEN positives (fraction 1 - pi): at this cut their observed
    representation is distributed identically to negatives. No scorer, with
    unlimited data, can rank them above negatives.

Let alpha = P(y = 1) be prevalence. The best achievable PR curve is:

  - perfect precision while recall r <= pi (observable positives retrieved first)
  - for r > pi we draw from an unrankable block whose positive rate is
        rho = (1 - pi) * alpha / ((1 - pi) * alpha + (1 - alpha))

giving precision(r) = r / (pi + (r - pi) / rho).

Integrating over r in [0, 1]:

  AUPRC_ceiling = pi + (1/B) * [ (1 - pi) + pi * (B - 1) / B
                                 * ln( (pi + B * (1 - pi)) / pi ) ]

with B = 1 / rho. Limits: pi = 1 -> 1.0; pi = 0 -> alpha (random ranking).

This module gives the closed form, an independent numeric integration for
cross-checking, and an inversion that maps an observed AUPRC to an implied pi.

IMPORTANT INTERPRETATION NOTE
-----------------------------
Because the ceiling is monotone increasing in pi and any real monitor is at or
below the ceiling, inverting an OBSERVED AUPRC yields a LOWER BOUND on the true
pi, not an estimate of it. A weak monitor and a low-observability benchmark
produce the same low number. Only a difference in implied pi measured with the
SAME monitor family across conditions supports a claim about observability.
"""

from __future__ import annotations

import numpy as np
from scipy import integrate, optimize


def _rho(pi: float, alpha: float) -> float:
    """Positive rate inside the unrankable block."""
    hidden = (1.0 - pi) * alpha
    denom = hidden + (1.0 - alpha)
    if denom <= 0.0:
        return 0.0
    return hidden / denom


def ceiling_auprc(pi: float, alpha: float) -> float:
    """Closed-form maximum achievable AUPRC given observability pi, prevalence alpha."""
    if not 0.0 <= pi <= 1.0:
        raise ValueError(f"pi must be in [0, 1], got {pi}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    if pi >= 1.0 - 1e-12:
        return 1.0

    rho = _rho(pi, alpha)
    if rho <= 0.0:
        # No hidden positives can ever be retrieved; degenerate.
        return pi

    B = 1.0 / rho

    if pi <= 1e-12:
        # Limit pi -> 0 reduces to random ranking: precision == prevalence.
        return alpha

    tail = (1.0 / B) * (
        (1.0 - pi) + pi * (B - 1.0) / B * np.log((pi + B * (1.0 - pi)) / pi)
    )
    return float(pi + tail)


def ceiling_auprc_numeric(pi: float, alpha: float) -> float:
    """Independent numeric integration of the same curve, for validation."""
    if pi >= 1.0 - 1e-12:
        return 1.0
    rho = _rho(pi, alpha)
    if rho <= 0.0:
        return pi

    def precision(r: float) -> float:
        if r <= pi:
            return 1.0
        return r / (pi + (r - pi) / rho)

    # precision(r) has a kink at r = pi; integrating across it in one call
    # leaves quadrature error around 1e-3, which is large enough to mask a real
    # algebra error in the closed form. Split the interval at the kink.
    lo, _ = integrate.quad(precision, 0.0, pi, limit=400)
    hi, _ = integrate.quad(precision, pi, 1.0, limit=400)
    return float(lo + hi)


def implied_pi_lower_bound(observed_auprc: float, alpha: float) -> float:
    """
    Invert the ceiling: the smallest pi consistent with an observed AUPRC.

    Returns a LOWER BOUND on true observability. See module docstring.
    """
    if observed_auprc <= alpha:
        return 0.0
    if observed_auprc >= 1.0:
        return 1.0

    def f(pi: float) -> float:
        return ceiling_auprc(pi, alpha) - observed_auprc

    lo, hi = 0.0, 1.0 - 1e-9
    if f(lo) > 0 or f(hi) < 0:
        return float(np.clip(observed_auprc, 0.0, 1.0))
    return float(optimize.brentq(f, lo, hi, xtol=1e-10))


def headroom(observed_auprc: float, pi: float, alpha: float) -> float:
    """
    Fraction of the ceiling's available range that the monitor has captured.

    0.0 = no better than random ranking, 1.0 = at the information ceiling.
    Separates 'monitor is weak' from 'evidence is absent'.
    """
    lo = alpha
    hi = ceiling_auprc(pi, alpha)
    if hi - lo <= 1e-12:
        return float("nan")
    return float((observed_auprc - lo) / (hi - lo))


def max_delta_pi(pi_baseline: float, faithfulness: float) -> float:
    """
    Analytic upper bound on achievable observability gain from instrumentation.

    Instrumentation can only surface evidence for hidden positives, which are a
    (1 - pi_baseline) fraction of positives, and only succeeds on the fraction
    `faithfulness` of those where the declared state actually reflects what the
    agent relied on. Hence:

        delta_pi <= faithfulness * (1 - pi_baseline)

    This makes the faithfulness audit (E3) the binding constraint on the whole
    instrumentation hypothesis, not merely a control experiment: measuring
    faithfulness alone caps the best possible outcome of E2 before E2 is run.
    """
    if not 0.0 <= faithfulness <= 1.0:
        raise ValueError("faithfulness must be in [0, 1]")
    return float(faithfulness * (1.0 - pi_baseline))
