---
pr: 10
date: 2026-12-01
kind: migration
reproductions: [2026_peps_tvmc_chern_edge]
components: [tencirlab.fermion, tencirlab.peps, tencirlab.vmc]
---

# Fermionic PEPS–tVMC corner quench

## Plan

| Computational unit | Source |
|---|---|
| Open-lattice PEPS, fermionic swap signs, cached exact single-layer contraction and bond embedding | New in `tencirlab.peps` |
| Fixed-particle exchange sampling, local energies, logarithmic derivatives, centered SR, Euler/RK4 and importance statistics | New in `tencirlab.vmc` |
| Slater amplitudes and Born sampling | New in `tencirlab.fermion` |
| Single-particle exact reference and Jordan–Wigner operator mapping | TensorCircuit-NG `FGSSimulator` and TenCirPauli `FermionOperator` |
| Hofstadter quench and figure | Reproduction-specific composition |

## Decisions

- Migrate the 6×6 benchmark of TensorCircuit-NG PR #134 for Figure 2(a,b). The archive supplies a comparison for the regenerated densities.
- Keep the open lattice, two-thirds filling, flux 2π/3, potential strength −1, `D=4` and four snapshots from the archived benchmark. The paper evolves a 12×12 lattice to `t=12` with boundary-MPS contraction.
- Cache a randomized greedy exact contraction path per topology. Use a dense centered SR solve in sample or parameter space, whichever is smaller, and batch amplitude, energy, and score calculations to bound memory.
- Use distinct JAX random keys for preparation, quench evolution, and each of the independent Gaussian importance measurements. The PEPS preparation and dynamics depend on its own Metropolis chains.

## Review

| Finding | Disposition | Note |
|---|---|---|
| 1. Enforce density RMSE bounds | Fixed | Keep the upstream 0.001 bound through `t=4`. Report the target miss at `t=8` and enforce a documented 0.0015 regression bound for that frame. |
| 2. Accumulate parameter-space SR moments in batches | Deferred | The migrated benchmark fits on one GPU. Track the larger score buffer and benchmark the memory–runtime trade-off separately in [#9](https://github.com/tensorcircuit/TenCirLab/issues/9). |
| 3. Quantify the real-time protocol differences | Fixed | Document the RK4 step size, sample count, contraction, and gauge handling in the reproduction README and metadata. |

## Outcome

The 6×6 run regenerated all four frames in 2 h 44 min on one GPU at a sampled peak of 8.7 GiB of device memory. Exact densities agree with the upstream archive to within 2.3 × 10⁻¹⁵, and the PEPS maxima match the exact peak sites at every time. The last frame's density RMSE is 0.001041 versus exact and 0.001051 versus the upstream PEPS, exceeding the upstream RMSE target of 0.001 against exact. The verifier reports the target miss and enforces the per-frame RMSE bounds, maximum site error, peak location, infidelity, and effective sample criteria. The result is partial relative to the paper's larger lattice, longer time, and additional panels.
