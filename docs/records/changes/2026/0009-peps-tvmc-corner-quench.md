---
pr: 9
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
- Keep the open lattice, two-thirds filling, flux (2pi/3), potential strength (-1), (D=4) and four snapshots from the archived benchmark. The paper evolves a 12×12 lattice to (t=12) with boundary-MPS contraction.
- Cache a randomized greedy exact contraction path per topology. Use a dense centered SR solve in sample or parameter space, whichever is smaller, and batch amplitude, energy, and score calculations to bound memory.
- Use distinct JAX random keys for preparation, quench evolution, and each of the independent Gaussian importance measurements. The PEPS preparation and dynamics depend on its own Metropolis chains.

## Review

Pending independent review.

## Outcome

The CPU test scale exercises preparation, bond growth, evolution and measurement. The default-scale figures and archive comparison are pending.
