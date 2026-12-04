---
pr: NNNN
date: 2026-12-04
kind: component
reproductions: [2026_peps_tvmc_chern_edge]
components: [tencirlab.peps]
---

# Factorized variational boundary-MPS compression

## Plan

[#26](https://github.com/tensorcircuit/TenCirLab/issues/26) asked whether a variational fit on the separate boundary-MPS and row-MPO factors, at χ³D² + χ²D⁴ per site, should replace the fused product and its (χD)×(χD) Gram eigensolve, at χ³D³ per site.

| Unit | Class | Note |
| --- | --- | --- |
| Row compression | Changed, `peps._absorb` | Alternating least squares on the factors, starting from the previous boundary MPS |
| Fit pass | Replaced, `peps._fit_row` | Contracts one MPS site and one row site at a time; replaces `_fit_boundary` and `_close_boundary` |

## Decisions

The fit starts from the previous boundary MPS. A start from the boundary-MPS site contracted with the trivial horizontal component of the row was no better after one sweep pair. Without a sweep pair the fit is far less accurate, so one pair stays the default. The fused initializer was removed, since the factorized fit matched it in accuracy and was faster at both measured χ. A start from the fused truncation followed by the factorized fit returned non-finite overlaps in the benchmark harness. That run used the normalization that the review later fixed, so it says nothing about the combination itself, which was not pursued because it would keep the χ³D³ eigensolve.

## Review

| Finding | Disposition | Note |
| --- | --- | --- |
| A zero trial overlap poisons a nonzero boundary | Fixed | Zero overlaps stay zero; the reviewer's structured 4×4 state is now a component test, and its amplitude and hop ratio match the exact path |
| `sweeps=0` still fits the row | Fixed | The docstring and README describe the initial pass and define `sweeps` as further pairs; zero-pair results of the fused path are labelled historical |
| Paper-scale evidence describes the previous algorithm | Fixed | README and `paper_scale` use the paired 12×12 measurements, giving 0.62 GPU-days per RK4 step before SR; older batch-256, global-exchange and force results are labelled historical; the accuracy comparison is stated per χ; the citation now points to Sec. III.B, Eqs. (9)–(10) |

## Outcome

On four configurations of a short 12×12 D=4 preparation, with one sweep pair, the factorized fit had amplitude, hopping-ratio and local-energy errors of 1.36%, 0.964% and 1.26% at χ=16, against 1.42%, 0.990% and 1.55% for the fused fit, and 0.0249%, 0.0302% and 0.101% at χ=32, against 0.0267%, 0.0311% and 0.0993%. At a batch of eight on one consumer GPU, an amplitude took 85.9 ms against 93.1 ms at χ=16 and 194.7 ms against 247.8 ms at χ=32, and a sequential sweep 166.4 ms against 182.3 ms and 420.0 ms against 530.6 ms. The device peak fell to 0.42 and 0.38 times. Row compression was about 8% of an amplitude at χ=16, so the band contractions dominate the remaining cost. The exact-path test-scale outputs agree with the previous ones to 8 × 10⁻¹⁵. The reproduction still counts 298 lines.
