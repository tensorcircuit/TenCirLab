---
pr: 39
date: 2026-12-05
kind: component
reproductions: [2026_peps_tvmc_chern_edge]
components: [tencirlab.peps, tencirlab.vmc]
---

# Band-local hopping ratios and H200 paper-scale timing

## Plan

[#35](https://github.com/tensorcircuit/TenCirLab/issues/35) measured one RK4 step of the 12×12 Figure 2 run at 1.55 times the paper's cost on an H200, with the hopping ratios the largest part. Each ratio contracted all 12 columns of its band.

| Unit | Class | Note |
| --- | --- | --- |
| In-band column environments | New, `peps._lefts`, `peps._rights` | Left and right environments of every band, built once per configuration |
| Vertical-exchange sign flip | New, `peps._flip_left` | A sign on the open up bond of the left environment instead of a second environment |
| Hopping ratios | Changed, `BoundaryMPS.ratios` | Two columns between the environments |
| Fixed-environment scores | Changed, `BoundaryMPS.scores` | Site environments from the same left and right environments |
| Shared estimators | New, `BoundaryMPS.estimators` | Scores and ratios from one set of environments |
| tVMC estimator hook | Changed, `vmc.tvmc_velocity` | `estimators` replaces `ratios` and `log_derivatives`; `vmc.connected` gives the matrix elements |
| Sequential sweep | Changed, `peps._exchange_band` | Uses `_flip_left` and the shared right environments |

## Decisions

A vertical exchange flips the swap sign on every up leg to its left. Each site tensor is parity even, so the product of those signs over the first `x` columns of the upper row is the parity of its particles there times the parity of the open up bond. The flipped left environment is therefore the unflipped one times a sign per bond index. Ratios, scores and the sweep all use this. The sweep no longer carries a second left environment.

Ratios alone dropped from 2.37 to 1.35 ms per sample at batch 256, but scores and local energy evaluated separately still cost 2.55 ms, because each built its own environments. Moving scores onto the same left and right environments and sharing them in `BoundaryMPS.estimators` brought the pair to 1.43 ms. `tvmc_velocity` takes the shared callable, and the separate `ratios` and `log_derivatives` options were removed; the reproduction is the only caller. `local_energy` keeps its `ratios` option.

Item 3 of the issue, sharding chains over several GPUs, was not done. It is optional in the issue, and one RK4 step on one card now matches the paper's cost.

## Review

| Finding | Disposition | Note |
| --- | --- | --- |
| The sequential-sampling section still describes a second left environment for vertical exchanges | Fixed | The paragraph now gives the sign from the upper row's prefix parity and the open up bond |

## Outcome

Ratios and scores agree with the previous implementation to 10⁻¹⁴ relative on 4×4, 4×5, 5×4, 3×2 and 2×6 lattices with fermionic and bosonic PEPS and truncated and exact χ, and the sweep returns identical states for the same key. At 12×12 and χ=16 the local energies of 64 configurations agree to 1.3 × 10⁻¹⁴. A χ=8 test-scale run reproduces main's densities to 7 × 10⁻¹⁵.

On one H200 at 12×12, D=4, χ=16 and 40,960 samples, one RK stage takes 102.4 s instead of 154.8 s, and the device peak drops from 30.9 to 26.1 GiB. One RK4 step is about 410 s against the paper's 399 s, and Figure 2 is about 5.7 single-GPU days against the paper's 5.5. With an estimator block of 512 and a sweep batch of 2,048 the stage takes 88.3 s at a 42.5 GiB peak, about 353 s per step and 4.9 days.
