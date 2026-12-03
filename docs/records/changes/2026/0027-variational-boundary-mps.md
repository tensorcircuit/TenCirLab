---
pr: 27
date: 2026-12-03
kind: component
reproductions: [2026_peps_tvmc_chern_edge]
components: [tencirlab.peps, tencirlab.vmc]
---

# Variational boundary MPS for fermionic PEPS

## Plan

Apply each PEPS row to a boundary MPS and truncate it with a right Gram matrix. Refine the fixed-χ fit by alternating right-to-left and left-to-right sweeps. Reuse two-sided environments for hopping ratios and fixed-environment scores. Connect the estimators to the existing SR integrators and expose the contraction through the corner-quench script's `--chi` option.

## Decisions

Close the final column directly at its single open index. This avoids diagonalizing a numerically tiny rank-one outer product. Use one sweep pair by default and retain the initial one-pass truncation for comparison. Keep exact contraction for the published 6×6 figure.

## Review

| Finding | Disposition | Note |
| --- | --- | --- |
| The global sampler and band estimators use different finite-χ contractions. | Fixed | Documented the approximation and compared both local energies and centered SR force projections on four prepared configurations. The projected force discrepancy was 16.7% at χ=16 and 0.352% at χ=32. |
| Every Metropolis proposal recomputes the full boundary. | Deferred | [#25](https://github.com/tensorcircuit/TenCirLab/issues/25) tracks sequential updates, stationary distribution and timed sweep. |
| The fused Gram eigensolve increases the cost of row initialization. | Deferred | [#26](https://github.com/tensorcircuit/TenCirLab/issues/26) tracks a factorized fit and a matched residual, time and memory comparison. |

## Outcome

On a short 12×12 preparation, the largest band local-energy error over four configurations and 493 allowed hops fell from 3.80% to 3.68% at χ=16 after the variational fit, and to 0.0560% at χ=32. The 6×6 short-quench densities from exact and χ=16 contraction differed by at most 2.23×10⁻⁹. Measured 8×8 and 12×12 costs, sampling limitations and finite-difference force checks accompany the [reproduction](../../../../reproductions/2026_peps_tvmc_chern_edge/README.md). Its 297 counted lines cover a test-scale run of about 9 s and a published default run of 2 h 38 min.
