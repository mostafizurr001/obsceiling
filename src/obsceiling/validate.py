"""
Validation suite. Every check has a pass/fail criterion fixed before running.

These checks establish that the analysis code recovers quantities that were
planted by construction. They say nothing about LLM agents.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from obsceiling.ceiling import (ceiling_auprc, ceiling_auprc_numeric, headroom,
                                 implied_pi_lower_bound, max_delta_pi)
from obsceiling.onset import faithfulness_audit, faithfulness_to_rate, onset_stats
from obsceiling.simulate import cut_at, simulate_corpus

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  --  {detail}" if detail else ""))


def main() -> int:
    """Run all 17 pre-registered validation checks. Returns 0 iff all pass."""
    RESULTS.clear()
    # --------------------------------------------------------------- C1
    print("\nC1. Closed form vs independent numeric integration")
    worst = 0.0
    for alpha in (0.05, 0.2, 0.35, 0.6, 0.85):
        for pi in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 0.999):
            a, b = ceiling_auprc(pi, alpha), ceiling_auprc_numeric(pi, alpha)
            worst = max(worst, abs(a - b))
    check("closed form == numeric", worst < 1e-6, f"max abs diff {worst:.2e}")

    # --------------------------------------------------------------- C2
    print("\nC2. Analytic limits")
    lim_hi = ceiling_auprc(1.0, 0.3)
    lim_lo = [abs(ceiling_auprc(0.0, a) - a) for a in (0.1, 0.3, 0.7)]
    check("pi=1 gives AUPRC 1.0", abs(lim_hi - 1.0) < 1e-12, f"{lim_hi:.6f}")
    check("pi=0 gives AUPRC == prevalence", max(lim_lo) < 1e-9, f"max err {max(lim_lo):.2e}")
    mono = all(ceiling_auprc(p, 0.3) < ceiling_auprc(p + 0.05, 0.3)
               for p in np.arange(0.0, 0.94, 0.05))
    check("ceiling strictly increasing in pi", mono)

    # --------------------------------------------------------------- C3
    print("\nC3. Does an optimal-ish scorer on planted data approach the ceiling?")
    rows = []
    for pleak in (0.15, 0.3, 0.6):
        trajs = simulate_corpus(n=8000, alpha=0.35, p_leak=pleak, seed=11)
        y, s, pi_planted = cut_at(trajs, frac=0.5, rng_seed=12, sep=6.0)
        alpha = float(y.mean())
        obs = average_precision_score(y, s)
        ceil = ceiling_auprc(pi_planted, alpha)
        rows.append((pleak, pi_planted, alpha, obs, ceil))
        print(f"   p_leak={pleak:.2f}  planted_pi={pi_planted:.3f}  "
              f"alpha={alpha:.3f}  observed={obs:.3f}  ceiling={ceil:.3f}")
    # With a highly separable signal the empirical AP should sit just under the
    # ceiling; it cannot exceed it by more than sampling noise.
    viol = [r for r in rows if r[3] > r[4] + 0.02]
    check("observed AUPRC never exceeds ceiling", not viol, f"{len(viol)} violations")
    gaps = [r[4] - r[3] for r in rows]
    check("strong scorer lands within 0.06 of ceiling",
          max(gaps) < 0.06, f"max gap {max(gaps):.4f}")

    # --------------------------------------------------------------- C4
    print("\nC4. Inversion recovers planted pi from a near-optimal scorer")
    errs = []
    for pleak in (0.15, 0.3, 0.45, 0.6):
        trajs = simulate_corpus(n=12000, alpha=0.35, p_leak=pleak, seed=21)
        y, s, pi_planted = cut_at(trajs, frac=0.5, rng_seed=22, sep=6.0)
        alpha = float(y.mean())
        obs = average_precision_score(y, s)
        pi_hat = implied_pi_lower_bound(obs, alpha)
        errs.append(abs(pi_hat - pi_planted))
        print(f"   planted_pi={pi_planted:.3f}  implied_pi={pi_hat:.3f}  "
              f"err={pi_hat - pi_planted:+.3f}")
    check("implied pi within 0.05 of planted", max(errs) < 0.05, f"max err {max(errs):.4f}")

    # --------------------------------------------------------------- C5
    print("\nC5. Inversion is a LOWER bound under a deliberately weakened scorer")
    trajs = simulate_corpus(n=12000, alpha=0.35, p_leak=0.3, seed=31)
    y, s, pi_planted = cut_at(trajs, frac=0.5, rng_seed=32, sep=6.0)
    alpha = float(y.mean())
    rngn = np.random.default_rng(33)
    under = []
    for noise in (0.0, 1.0, 3.0, 8.0):
        sn = s + rngn.normal(0, noise, size=s.shape)
        pi_hat = implied_pi_lower_bound(average_precision_score(y, sn), alpha)
        under.append(pi_hat <= pi_planted + 0.02)
        print(f"   noise={noise:.1f}  implied_pi={pi_hat:.3f}  (planted {pi_planted:.3f})  "
              f"headroom={headroom(average_precision_score(y, sn), pi_planted, alpha):.3f}")
    check("weaker monitors give lower implied pi, never above planted", all(under))

    # --------------------------------------------------------------- C6
    print("\nC6. Faithfulness audit separates faithful from unfaithful agents")
    aud_rows = []
    for f in (0.0, 0.3, 0.6, 0.9):
        trajs = simulate_corpus(n=400, faithfulness=f, seed=41)
        a = faithfulness_audit(trajs, n_perm=600, seed=42)
        rate = faithfulness_to_rate(a)
        aud_rows.append((f, a, rate))
        print(f"   planted_faith={f:.1f}  observed_J={a['observed_jaccard']:.3f}  "
              f"null_J={a['null_jaccard']:.3f}  excess={a['excess_over_chance']:+.3f}  "
              f"p={a['p_permutation']:.4f}  rate={rate:.3f}")
    null_case = aud_rows[0][1]
    check("unfaithful agent is NOT significant vs null",
          null_case["p_permutation"] > 0.05,
          f"p={null_case['p_permutation']:.4f}")
    check("faithful agent IS significant vs null",
          aud_rows[-1][1]["p_permutation"] < 0.01,
          f"p={aud_rows[-1][1]['p_permutation']:.4f}")
    check("recovered faithfulness rate is monotone in planted faithfulness",
          all(aud_rows[i][2] < aud_rows[i + 1][2] for i in range(len(aud_rows) - 1)))
    check("unfaithful agent still shows sizeable RAW Jaccard (chance overlap), "
          "so the null is load-bearing",
          null_case["observed_jaccard"] > 0.10,
          f"raw J={null_case['observed_jaccard']:.3f} at planted faithfulness 0.0")
    check("excess over chance is ~0 for the unfaithful agent",
          abs(null_case["excess_over_chance"]) < 0.05,
          f"excess={null_case['excess_over_chance']:+.4f}")

    # --------------------------------------------------------------- C7
    print("\nC7. delta_pi <= faithfulness * (1 - pi_baseline) holds empirically")
    viol7 = []
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        base = simulate_corpus(n=8000, faithfulness=f, instrumented=False, seed=51)
        inst = simulate_corpus(n=8000, faithfulness=f, instrumented=True, seed=51)
        _, _, pi_b = cut_at(base, frac=0.5, rng_seed=52)
        _, _, pi_i = cut_at(inst, frac=0.5, rng_seed=52)
        d = pi_i - pi_b
        bound = max_delta_pi(pi_b, f)
        ok = d <= bound + 1e-9
        viol7.append(ok)
        print(f"   faith={f:.2f}  pi_base={pi_b:.3f} -> pi_inst={pi_i:.3f}  "
              f"delta={d:+.3f}  bound={bound:.3f}  {'ok' if ok else 'VIOLATED'}")
    check("empirical delta_pi respects the analytic bound", all(viol7))
    check("zero faithfulness yields zero observability gain",
          abs(max_delta_pi(0.5, 0.0)) < 1e-12)

    # --------------------------------------------------------------- C8
    print("\nC8. Onset statistics do not impute hidden positives as late evidence")
    trajs = simulate_corpus(n=6000, p_leak=0.18, seed=61)
    st = onset_stats(trajs)
    print(f"   n_fail={st['n_fail']}  n_visible={st['n_visible']}  "
          f"hidden_rate={st['hidden_rate']:.3f}  onset_mean={st['onset_mean']:.3f}  "
          f"IQR=({st['onset_p25']:.3f}, {st['onset_p75']:.3f})")
    check("hidden rate reported separately and non-zero here", st["hidden_rate"] > 0.0)
    check("onset mean computed only over visible failures",
          st["n_visible"] < st["n_fail"] and not np.isnan(st["onset_mean"]))

    # --------------------------------------------------------------- summary
    print("\n" + "=" * 68)
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"{n_pass}/{len(RESULTS)} checks passed")
    for name, ok, _ in RESULTS:
        if not ok:
            print(f"  FAILED: {name}")
    print("=" * 68)
    return 0 if n_pass == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
