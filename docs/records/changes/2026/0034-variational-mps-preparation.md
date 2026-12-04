---
pr: 34
date: 2026-12-04
kind: reproduction
reproductions: [2026_variational_mps_preparation]
components: [tencirlab.brickwork_mps, tencirlab.unitary_lbfgs]
---

# Variational MPS preparation with truncated brickwork circuits

## Plan

[#33](https://github.com/tensorcircuit/TenCirLab/issues/33) targets Figure 2(a) of arXiv:2612.04521, including the inset. The figure shows the brickwork depth needed to reach global error ε for the bond-dimension-2 family of tunable ξ at N=100.

| Unit | Class | Cost at the paper's scale (N=100, χ=20, τ≤30) |
| --- | --- | --- |
| Truncated brickwork evolution, log-norm bookkeeping, MPS overlap, compression, product warm start | New, `tencirlab.brickwork_mps` | value and gradient 0.054 s × τ per L-BFGS step on 24 CPU cores in float64; peak RSS below 0.6 GiB per process |
| Riemannian L-BFGS on arrays of unitaries | New, `tencirlab.unitary_lbfgs` | one value and gradient per accepted step; O(memory × gates) vector work |
| Gradient through truncated SVDs | Reuse, `tc.backend.svd` (AD-aware, full compact SVD in the VJP) | none extra |
| Tunable-ξ MPS, sequential depth protocol, figure | Paper-specific | |

## Decisions

The gradient goes through `tc.backend.svd`, whose JAX VJP already uses the full compact SVD, so the discarded singular values enter it. No new truncated-SVD rule was needed. The paper wrote such a rule by hand in Julia. Sites keep a padded shape `(χ, 2, χ)`, so a whole layer is one `scan` over bonds and every depth compiles once.

Tangent vectors of the unitary L-BFGS are stored in the Lie algebra, `U†dU`. Vector transport is then the identity, and the two-loop recursion works on plain arrays. The line search is Armijo backtracking from the full step, inside `lax.while_loop`, so one optimizer step is one compiled call.

The five ξ run in parallel processes, since one sweep is a sequential chain of small SVDs and does not fill the CPU. `vmap` over targets was measured at the same total time per target as separate runs.

The stopping rule matches the paper's form (relative decrease over a window of steps), with a window 10× shorter, a tolerance 10× larger, and a cap of 1000 steps per depth to fit the compute limit. A run stops once a new layer lowers ε by less than 10%. The first default run used 50% for this and stopped ξ=5 at τ=3. That was too early to show the slope, so the threshold was loosened and the run repeated.

The paper does not state the boundary of the tunable-ξ family. Both ends use the vector (1, 1), and `verify.py` checks ξ from the transfer matrix and from a bulk ⟨ZZ⟩ correlator.

## Review

TBD

## Outcome

TBD
