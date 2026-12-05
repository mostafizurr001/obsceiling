# Pre-registration — Raising the Observability Ceiling for Prefix Failure Monitors

Written before any real agent trajectory has been collected. Analysis code is
implemented and validated (17/17 checks, `validate.py`). Deviations from this
document must be logged in `DEVIATIONS.md` with a date and a reason.

---

## 1. Background claim being attacked

Online prefix monitors are bounded by an information ceiling: if a failing
prefix contains no evidence of the impending failure, no scorer can rank it
above negatives, however well trained. The ceiling is a function of `pi`, the
fraction of positive prefixes that are observable in the trace representation.

Existing work derives this ceiling and uses it only as an evaluation diagnostic,
treating `pi` as a fixed property of the benchmark. Independently, published
measurement puts first appearance of high-relevance failure evidence at roughly
59–84% of the way through a trajectory in general-domain benchmarks.

**Claim under test: `pi` is a controllable variable, not an environment
constant. Changing what the agent emits should move it.**

## 2. Hypotheses

- **H1 (observability shift).** Requiring the agent to emit per-step commitment
  and dependency records shifts the evidence-onset distribution earlier and
  raises `pi` relative to an unmodified agent on the same tasks.
- **H2 (faithfulness bound).** Any observability gain is bounded above by the
  faithfulness of those declarations:
  `delta_pi <= faithfulness * (1 - pi_baseline)`.
  This is proved by construction in `ceiling.max_delta_pi` and verified
  numerically (check C7). It makes the faithfulness audit the binding
  constraint, so **H2 is measured first and can terminate the study before H1
  is run.**
- **H3 (transfer).** A frozen, off-the-shelf monitor scores higher on
  instrumented traces without retraining.
- **H4 (cost).** The token and latency overhead of instrumentation is small
  relative to the observability gained.

## 3. Design

Paired within-task. Baseline and instrumented conditions run the same tasks,
same model, same seeds, same injected errors, differing only in the emission
protocol. Pairing is enforced in code and is checked — an earlier version of
the simulator silently unpaired the conditions by consuming an RNG draw in one
arm only (see `DEVIATIONS` note in §8); the fix and its check are in `simulate.py`
and check C7.

**Order of execution is fixed: E3 → E1 → E2 → E4 → E5.** The faithfulness audit
runs first because it caps the maximum achievable result.

## 4. Metrics

Primary:
- **Evidence-onset fraction** `t_evid / T` over failing trajectories.
  Trajectories whose evidence never surfaces are reported as a separate
  **hidden rate** and are never imputed as onset 1.0.
- **`pi`**, estimated two ways: directly from oracle-annotated onset, and as a
  lower bound by inverting the observed AUPRC (`implied_pi_lower_bound`).

Secondary: ceiling AUPRC, `headroom` (fraction of available range captured,
which separates "weak monitor" from "absent evidence"), monitor AUPRC, token
overhead.

**Not a primary metric: monitor AUROC/AUPRC.** Reporting a monitor improvement
as the headline result turns this into another monitor paper competing under the
same ceiling. The claim is about the ceiling.

## 5. Faithfulness audit (E3) and its null

Declared dependency sets vs actual reliance sets, measured by Jaccard against a
**support- and size-preserving null**: for each step `t`, resample a declared
set of the same cardinality uniformly from `{1..t-1}`.

A cross-step permutation null was implemented first and **rejected**: because
the support `{1..t-1}` grows with `t`, permuting across steps compares sets from
different supports, understates chance overlap, and scored a
planted-faithfulness-0.0 agent as significantly faithful (excess +0.153,
p = 0.002). Under the corrected null the same agent returns excess −0.001,
p = 0.61. The cross-step figure is retained and reported as an optimistic bound.

Raw Jaccard is never reported alone. At zero planted faithfulness the raw figure
is 0.362 purely from chance overlap.

## 6. Kill gates

Evaluated in order. Any gate that fires stops the mechanism paper.

| Gate | Criterion | If it fires |
|---|---|---|
| **G1** | Faithfulness excess over chance not significant (p >= 0.05) or implied rate < 0.15 | Stop. Declarations carry no information about actual reliance; `delta_pi` is bounded near zero. Write the negative result — it bounds the whole instrumentation direction. |
| **G2** | Evidence onset shifts earlier by < 10 percentage points of trajectory length | Stop. Instrumentation does not move observability enough to matter. |
| **G3** | `delta_pi` < 0.05 with a 95% CI overlapping zero | Stop. |
| **G4** | Gains vanish when a frozen monitor is used (H3 fails) | Downgrade to a measurement paper; no deployment claim. |
| **G5** | Token overhead > 40% for < 0.10 `delta_pi` | Report as impractical regardless of significance. |

Fallback if G1 or G2 fires: the domain-profiling result stands alone. No
published online-monitoring work reports evidence-onset or `pi` for a clinical
agent environment — every such paper to date uses coding, math, web, terminal,
dialog, or support domains.

## 7. What the simulator is and is not

`simulate.py` plants every quantity the estimators recover. It validates the
analysis pipeline and nothing else. **No number from the simulator is evidence
about LLM agents, and no simulator output may appear in a results section
without that label.** Real trajectories replace `simulate_corpus` entirely; no
downstream analysis code changes.

## 8. Bugs found during validation, kept as regression tests

1. **Unpaired conditions.** `instrumented and rng.random() < f` consumed a draw
   in one arm only, desynchronizing the streams. At the same seed only 27/200
   trajectories matched in length. Fixed by drawing unconditionally; check C7
   now returns exactly `delta = 0.000` at zero faithfulness.
2. **Understated chance agreement.** Cross-step permutation null, see §5.
3. **Quadrature artifact.** Integrating the ceiling across the kink at `r = pi`
   in one call left ~1e-3 error, large enough to mask an algebra error in the
   closed form. Split at the kink; closed form and numeric now agree to 8e-15.
