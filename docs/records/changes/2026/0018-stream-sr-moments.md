---
pr: 18
date: 2026-12-02
kind: component
reproductions: [2026_peps_tvmc_chern_edge]
components: [tencirlab.vmc]
---

# Stream parameter-space SR moments

## Plan

Resolve [#9](https://github.com/tensorcircuit/TenCirLab/issues/9). The deferred finding 2 of [#10](0010-peps-tvmc-corner-quench.md) asked for this. `tvmc_velocity` kept the full samples × parameters score matrix before solving. At the paper's 40,960 samples and about 28k parameters that matrix alone is 17 GiB.

| Unit | Source |
|---|---|
| Streamed centered `S`, `F`, energy mean and variance | New `tencirlab.vmc.sr_moments` |
| Shifted Hermitian solve | New `tencirlab.vmc.shifted_solve`, also used by `sr_solve` |
| Choice between streamed `P x P` and minSR `N x N` | Changed `tencirlab.vmc.tvmc_velocity` |

## Decisions

- Each block is centered at its own mean and merged with the pairwise update of Chan, Golub and LeVeque. The between-block term enters as one extra weighted row, so the update is one matrix product per block, and no uncentered sums lose precision.
- The streamed path is used only when samples outnumber parameters. minSR needs the `N x N` Gram matrix of the scores, so it keeps the full matrix.
- The solve uses a Cholesky factorization, as the paper does, in place of a general LU solve.

Benchmark on identical 10,240 samples at 6×6, D=4, 5,184 parameters, on one GPU, complex128:

| Solve | Block | Time per solve | Peak device memory |
|---|---:|---:|---:|
| Dense (previous) | 64 | 16.0 s | 3.17 GiB |
| Streamed | 32 | 22.7 s | 1.40 GiB |
| Streamed | 64 | 16.3 s | 1.65 GiB |
| Streamed | 128 | 14.5 s | 2.59 GiB |
| Streamed | 256 | 11.4 s | 4.45 GiB |
| Streamed | 512 | 10.2 s | 6.26 GiB |

All streamed solutions differ from the dense one by 5.1 × 10⁻⁹ in relative norm. The reproduction keeps its block of 64. Memory then stays below the dense path, and the run time is unchanged.

## Review

| Finding | Disposition | Note |
|---|---|---|
| 1. Mixed score and energy dtypes fail at JIT compilation | Fixed | The accumulators take the energy, promoted, and real energy dtypes, and the merged rows keep their own dtypes. Checked with complex64 parameters and complex128 energies. |
| 2. Default `batch_size=None` vectorizes all samples, and remainders are lost | Fixed in part | The default is now one sample per block, as `lax.map` did. A block size must divide the number of chains, which the docstring states. Remainders are not on the main path. |

## Outcome

The default 6×6 run took 2 h 38 min, compared with 2 h 44 min before, at a sampled peak of 4.7 GiB device memory, compared with 8.7 GiB before. The four density frames match the previous outputs to within 8 × 10⁻⁸, and the verifier passes. The paper-scale estimate drops the 17 GiB score matrix. Boundary-MPS amplitudes (#11) remain the gap to the paper's scale.
