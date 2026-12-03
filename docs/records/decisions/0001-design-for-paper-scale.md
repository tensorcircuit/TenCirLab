# 0001. Design for the Paper's Scale

Date: 2026-12-02. Status: superseded by [0004](0004-paper-scale-reference-budget.md).

## Context

The owner raised the bar for reproductions. The first reproduction, the fermionic PEPS–tVMC corner quench, runs a 6×6 benchmark with exact single-layer contraction and a dense stochastic-reconfiguration solve. Both are correct and useful at that size, but neither would produce the paper's 12×12 Figure 2: by an analytical bound the exact contraction alone would cost about 80 GPU-days per time step, while the paper reports 399 s. The earlier rule, "judge a method at the scale of the original paper", named the concern without saying what passes.

## Decision

The paper's sizes and parameters for the target figure are the design target of every reproduction. With reasonable compute, about one GPU for two days including repetitions and extrapolation, the implementation must be able to produce the figure there, at an efficiency comparable to the paper's or better. Papers that report far larger compute set no wall-time target, only comparable efficiency. Runs may be smaller; designs may not. Where the cost estimate does not fit, the gap is the work: develop the algorithm the paper relies on, then run in whatever way fits a GPU and connects to the paper's scale (smaller sizes with extrapolation, fewer repetitions).

Each reproduction states the estimate in a new required `meta.yaml` key, `paper_scale`, checked by `scripts/check_meta.py`. `reproduced` requires a design that reaches the paper's scale; otherwise the status is at most `partial` and the missing algorithm has a `component` issue. Simple exact paths stay as references for small sizes and tests.

The rule is stated in `reproductions/README.md` (Paper Scale), summarized in `AGENTS.md`, applied step by step in the `reproduce-paper` skill, and checked by the `review-pr` skill and `docs/autonomy.md`.

## Alternatives

- Require a run at the paper's scale. Rejected: it spends GPU time and wall-clock time on what small runs and extrapolation can establish.
- Keep the rule as a reviewer heuristic. Rejected: without a stated budget and a recorded estimate, a design that cannot scale passes review, as the first reproduction showed.

## Consequences

The PEPS–tVMC reproduction records its estimate and stays `partial` until boundary-MPS amplitudes (#11) and streamed SR moments (#9) exist. New reproductions carry a cost column in their inventory and take longer to design, and should leave more performance-oriented components behind.
