---
pr: 29
date: 2026-12-03
kind: component
reproductions: [2026_peps_tvmc_chern_edge]
components: [tencirlab.peps, tencirlab.vmc]
---

# Sequential exchange sampling for boundary-MPS PEPS

## Plan

Replace the global-exchange Metropolis sampler on the boundary-MPS path with sequential nearest-neighbour exchanges that reuse environments, as in Wu and Dai, Sec. II.E ([#25](https://github.com/tensorcircuit/TenCirLab/issues/25)).

| Unit | Class | Note |
| --- | --- | --- |
| Sequential exchange sweep | New, `BoundaryMPS.sweep` | Bands of two rows from bottom to top; top boundaries built once per sweep, bottom boundary absorbs each finished row; in-band left and right column environments reused |
| In-band Metropolis kernel | New, `peps._exchange_band` | One column for a vertical exchange, two for a horizontal one; a second left environment with flipped swap signs serves vertical exchanges |
| Sampler interface | Extended, `vmc.sample_sweeps`, `vmc.exchange_sweep`, `tvmc_velocity(sweep=...)` | One `Sampler` shape for global and sequential sweeps |
| Band contraction | Refactored, `peps._column`, `peps._unit`, `peps._slice` | Shared by `_band` and the sweep |

## Decisions

Each update uses the band weight at the fixed boundary MPS of its band. With exact boundaries this is `|ψ|²` and each update satisfies detailed balance. At finite χ the sweep is a fixed sequence of Metropolis kernels for different band weights, and its stationary distribution `π_χ` differs from `|ψ|²` and from the bottom-up `|ψ_χ|²`. The check therefore builds `π_χ` exactly by power iteration of the sweep kernel on enumerable 4×4 lattices and compares sampled histograms with it.

The sweep traverses bands rather than columns, which differs from the paper's order. `π_χ` depends on the order, and the documentation states that the measurements belong to this implementation.

The exact contraction keeps global exchanges, and its random stream is unchanged, so the published 6×6 outputs remain valid without a rerun. Test-scale outputs agree to 5 × 10⁻¹⁵.

## Review

| Finding | Disposition | Note |
| --- | --- | --- |
| Finite-χ checks are attributed to the wrong sampler | Fixed | The earlier 6×6 check is now labelled as using global exchanges. The force numbers are described as a fixed-configuration estimator comparison. The README and `meta.yaml` state that the sweep's effect on 12×12 evolution is unmeasured. |
| Upper-row proposals are contracted outside the final band | Fixed | `lax.cond` on the band index. Sampled states and acceptance are bit-identical. The GPU sweep at χ=16 and batch eight went from 0.184 s to 0.182 s per sample. |
| Sweep order differs from the paper | Fixed | Documented, together with the order dependence of `π_χ` |

## Outcome

On 4×4 lattices with D=2–3 and χ=2–4, the sampled histograms matched `π_χ` within the spread of independent draws. At exact χ, `π_χ` equals `|ψ|²`. At 12×12, D=4 and χ=16, one sweep takes 0.182 s per sample at batch eight and 0.075 s at batch 256, with a device peak of 0.11 GiB and 3.45 GiB. The previous approach needed about 13.5 s per sample for the 145 global proposals the sweep replaces. The projection with 40,960 samples falls from 27 to about 0.71 single-GPU days per RK4 step before the SR solve. The reproduction counts 298 lines and its test scale takes about 11 s with `--chi`.
