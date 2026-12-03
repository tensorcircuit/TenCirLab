---
pr: 24
date: 2026-12-03
kind: docs
reproductions: [2025_charge_conserving_deep_thermalization]
components: []
---

# Use a reference budget for paper-scale performance

## Plan

Align paper selection, implementation, review, and merge guidance with the revised [paper-scale criteria](../../decisions/0004-paper-scale-reference-budget.md). Reassess Figures 10 and 11 of the charge-conserving deep thermalization reproduction under those criteria. [Issue #15](https://github.com/tensorcircuit/TenCirLab/issues/15) · [PR #17](https://github.com/tensorcircuit/TenCirLab/pull/17)

## Decisions

- Figure 10 has a profile for all nine sizes, 128 circuits per size and 600 periods. It evolves one state at a time and streams the Born-weighted moment in blocks of bath outcomes. Figure 11 already runs the full size and angle grid using the paper's sector-Haar draws. The deterministic Scrooge reference replaces the paper's reference sampling.
- The default verifies the Figure 10 transient and plateaus through 14 spins and runs the full Figure 11 grid. Set the status to `reproduced` at the declared scale. The paper profile for Figure 10 has a measurement-based cost estimate.
- Track synchronized gate and readout throughput and peak device memory at 20, 22 and 24 spins in [#23](https://github.com/tensorcircuit/TenCirLab/issues/23). The extrapolation is about 574 four-core CPU hours for Figure 10 before initialization. Gates and readouts both dominate, and a 48-hour run would need about 12 times the measured throughput.

## Review

| Finding | Disposition | Note |
| --- | --- | --- |
| 1. The Figure 10 memory estimate omits the basis for the state carried across readout. | Fixed | Use the CPU compiler's buffer report for the full map of 128 circuits over 600 periods. It includes the carried state and gives 1.25 GiB at 24 spins before GPU-specific overhead. |

## Outcome

Figures 10 and 11 are reproduced at the declared default scale. GPU measurements for the Figure 10 paper profile are tracked separately in #23. Both test-scale runs and independent verifiers passed, along with Black, Pylint, all 11 component tests and the metadata check.
