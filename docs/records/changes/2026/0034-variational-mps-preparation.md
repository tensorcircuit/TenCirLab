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
| Truncated brickwork evolution, log-norm bookkeeping, MPS overlap, compression, product warm start | New, `tencirlab.brickwork_mps` | one L-BFGS step 0.051 s × τ for one worker alone, 0.058 s × τ with eight concurrent workers, float64 on one 24-core CPU; peak RSS 1.8–1.9 GB per worker at τ=30 including the 2χ check |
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

| Finding | Disposition | Note |
| --- | --- | --- |
| The truncated error can underestimate the exact error | Fixed | Reproduced the reviewer's two-qubit example, 0.553 at χ=1 against 0.940 exact. The docstring, README and `meta.yaml` no longer claim a bound and call ε an estimate checked against 2χ. `verify.py` now checks agreement to 10⁻³ relative, not a one-sided inequality |
| The paper scale inherits reduced-run stopping rules | Fixed | `min_error` and `saturation` are scale settings. Test and default keep 10⁻¹⁰ and 0.9. The paper scale uses 10⁻¹⁴ and no saturation cutoff. Its iteration cap of 10⁵ per depth is stated as the remaining difference |
| The paper-scale estimate omits memory and assumes unmeasured process scaling | Fixed | Measured one worker at τ=10 and τ=30 (1.05 GB and 1.77 GB peak RSS with the 2χ check), and eight concurrent τ=30 workers (1.73–1.75 s per step, 1.84–1.92 GB each). `paper_scale` uses the concurrent rate, 3.1 days per ξ |
| The returned orthogonality center depends on depth parity | Fixed | The `apply_brickwork` docstring states both cases |

## Outcome

Figure 2(a) at N=100, χ=16 for ξ = 0.2, 0.5, 1, 2, 5 took 47 min on one CPU. Points were read from the paper's figure by pixel position. The shallow depths agree with them: for ξ=1 at τ=1–4, ε = 5.8e-1, 5.9e-2, 6.5e-3, 7.0e-4 (paper 5.6e-1, 5.9e-2, 6.2e-3, 5.2e-4). For ξ=2, every point from τ=2 to 8 is within 1.4× of the paper. At larger depth the default iteration budget, a tenth of the paper's, limits ε: ξ=1 saturates at 7.4e-6, where the paper reaches 1.2e-6. Every ε agrees to four digits with the same circuit applied at 2χ. Status is `partial`, since ξ≤5 only and the iteration budget is reduced. The paper-scale estimate is 3.1 days per ξ on CPU with eight ξ in parallel, about 1.5× the reference budget. After the review fixes the default run was repeated; it matches the reviewed outputs exactly, with identical depths, iteration counts and errors.
