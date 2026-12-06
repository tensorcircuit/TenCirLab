---
pr: 57
date: 2026-12-06
kind: fix
reproductions: [2018_neural_quantum_tomography, 2023_mixed_dimensional_hole_pairing, 2025_charge_conserving_deep_thermalization, 2026_measurement_driven_shallow_iqp, 2026_measurement_unitary_ensembles, 2026_peps_tvmc_chern_edge, 2026_variational_mps_preparation]
components: [tencirlab.reproduction_io]
---

# Standardize reproduction output directories

All seven reproductions share the `--out DIR` argument and output directory resolution. Archive-based verifiers can check a rerun directory, and independent verifiers accept the same option for uniform invocation. The PEPS verifier retains `--output FILE` for checking a specific archive.

## Review

| Finding | Disposition | Note |
| --- | --- | --- |
| Alternate capitalization bypasses the published-directory guard | Fixed | Compare existing destination ancestors by filesystem identity after resolving paths. |
| Test runs can overwrite paper-scale outputs | Fixed | Paper-scale runs default to the ignored `paper_output/` directory. |

## Outcome

All 42 unit tests, all seven test-scale runs and verifiers, the metadata check, and the strict documentation build passed locally. Published outputs matched their original hashes after running each reproduction at test scale.
