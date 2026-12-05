---
pr: 38
date: 2026-12-05
kind: docs
reproductions: [2026_measurement_unitary_ensembles]
components: []
---

# Measurement-unitary ensemble GPU estimates

## Plan

Update the Figure 2(a) and Figure 4 runtime projections using the single-H200 benchmarks in [#36](https://github.com/tensorcircuit/TenCirLab/issues/36), at the previously documented sample counts.

## Decisions

Use warm complex128 timings at r=0.16 for each grid and estimate missing timings in log time versus system size. Record the measured device memory and use the reported scrambling overhead for Figure 4 planning.

## Review

| Finding | Disposition | Note |
|---|---|---|
| 1. Figure 4 omits per-trajectory scrambling | Fixed | Separated the 30-minute monitored estimate from the roughly 45-minute planning estimate allowing for scrambling. |
| 2. Figure 2(a) needs the benchmark batch size | Fixed | Documented `--batch 64`. |

## Outcome

The projections cover both paper grids. The reproduction remains partial with the existing simulated data. All 24 component tests, the affected test-scale reproduction and independent verification passed locally.
