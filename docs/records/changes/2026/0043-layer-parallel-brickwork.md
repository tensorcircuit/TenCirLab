---
pr: 43
date: 2026-12-05
kind: component
reproductions: [2026_variational_mps_preparation]
components: [tencirlab.brickwork_mps, tencirlab.unitary_lbfgs]
---

# Layer-parallel truncation for brickwork MPS evolution

## Plan

[#37](https://github.com/tensorcircuit/TenCirLab/issues/37) measured one H200 slower than one CPU for the variational MPS preparation: one value and gradient was a chain of about (N−1)τ dependent 40×40 SVDs. It proposed truncating each brickwork layer at once to shorten the chain to τ, adopted only if ε agrees and the paper-scale estimate falls within the reference budget.

| Unit | Class | Note |
| --- | --- | --- |
| Truncated brickwork evolution | Changed, `brickwork_mps.apply_brickwork` | Vidal form; one `vmap`ped SVD per layer replaces the moving-center sweep |
| Unitary L-BFGS line search | Changed, `unitary_lbfgs` | A NaN trial value is backtracked; a search with no accepted trial keeps the current point |
| Figure | Changed, `main.plot` | The collapse moves from an inset to its own panel |
| Truncated SVD and its gradient | Reuse, `tc.backend.svd` | |

## Decisions

The state is kept right-canonical together with the Schmidt values of every bond, as in Hastings' form of TEBD. A gate on sites (j, j+1) multiplies its pair tensor by the Schmidt values left of j, truncates the SVD to χ, keeps the right factor as the new right site, and obtains the new left site by contracting the unweighted pair tensor with the conjugate right factor, so no inverse Schmidt value appears. All pairs of a layer are one batched SVD. After earlier truncations the stored weights are only approximately the Schmidt values, so the kept subspace can differ slightly from the moving-center choice. The returned tensors and log-norm still represent the truncated state exactly. Interface and output gauge of `apply_brickwork` are otherwise unchanged in use: the only caller, `brickwork_log_fidelity`, only takes an overlap.

The check against the old method: every optimized circuit of a full default-scale run with the new truncation was re-evaluated with the moving-center sweep at χ and at 2χ. ε agreed to four digits at all 60 points (relative differences below 2e-5, except 1.6e-4 at ε≈4e-11 for ξ=0.2, τ=3). After the review a second comparison evaluated both methods at χ on the same gates, using the old component from `main`: for ξ = 1, 2, 5 up to τ = 8–10 at the default protocol the relative difference is at most 3×10⁻⁹. At N=10, χ=2, ξ=5, τ=3, with strong truncation, it is 3.6×10⁻³ (ε = 0.04122 and 0.04107, the reviewer's case). The reproduction's own 2χ check uses the layer truncation, so it tests the bond cutoff only; README and meta say so.

The first default-scale run with the new truncation produced NaN at ξ=1, τ=16. The cause is the default CPU SVD of JAX returning NaN on one well-conditioned 32×32 pair tensor at L-BFGS step 733 of that depth: SciPy and `SvdAlgorithm.QR` decompose the same matrix normally, and a relative perturbation of 1e-14 removes the failure. The Armijo test was written as `value > threshold`, which accepts a NaN trial; it is now `not (value <= threshold)`, so such a trial is backtracked. When all backtracks fail, the step keeps the current point with a zero step, so the curvature pair is skipped. Switching the SVD algorithm was not done, since `tc.backend.svd` chooses it and its gradient rule is what the component relies on. Resuming from the saved state with the fix ran the remaining 267 steps of that depth without NaN.

The GPU was measured again with the new truncation. It is faster than before but still slower than the CPU, since one layer is 50 SVDs of 40×40, so the paper-scale estimate stays on CPU.

## Review

| Finding | Disposition | Note |
| --- | --- | --- |
| 1. The 2χ check does not compare with the paper's moving-center truncation | Fixed | Evaluated the optimized default gates with the old sweep: at most 3×10⁻⁹ relative for ξ = 1, 2, 5 up to τ = 8–10; reproduced the reviewer's 3.6×10⁻³ at χ=2. README and meta state both numbers, that the 2χ check tests the cutoff only, and the layer truncation as a difference from the paper |
| 2. The backtrack limit can still commit a NaN trial | Fixed | The final trial is tested again; a failed search keeps the current point. The test checks a search with no valid trial |
| 3. The inset hides the deepest ξ=0.5 point | Fixed | The collapse is a separate panel; figure regenerated from the same data |

## Outcome

One L-BFGS step at N=100, χ=20 on one 24-core CPU: 0.20 s at τ=10 and 0.64 s at τ=30 (was 0.48 s and 1.53 s); with eight concurrent workers at τ=30, 0.80–0.84 s (was 1.73–1.75 s). One H200 in float64: 0.40 s and 1.28 s (was 1.25 s and 3.54 s in #37). The paper-scale estimate falls from 3.1 to about 1.5 days per ξ with the eight ξ in parallel, within the two-day reference. The default run takes 31 min instead of 47 min at the same 4.0 GB peak RSS. Its errors agree with the previous outputs at the shallow depths quoted against the paper and differ beyond τ≈4 at the level the reduced iteration budget allows, since the optimizer path changes with the truncation. The run no longer stops early for ξ=0.5 and ξ=1, which now reach τ=10 and τ=16. Status stays `partial`.
