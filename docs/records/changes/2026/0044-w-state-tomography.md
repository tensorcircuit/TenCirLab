---
pr: 44
date: 2026-12-05
kind: migration
reproductions: [2018_neural_quantum_tomography, 2023_mixed_dimensional_hole_pairing]
components: [tencirlab.mps_sampling, tencirlab.rbm, tencirlab.tomography]
---

# W-state tomography

## Plan

| Unit | Source | Cost at 20 qubits |
| --- | --- | --- |
| W-state preparation and readout | Analytic bond-two MPS and shared JAX batches of public TensorCircuit MPS sampling | 249,600 phase-training shots across 39 settings plus 26,400 positive and held-out Z shots per seed. A warmed 6,400-shot call took 3.78 ms. |
| RBM and contrastive divergence | New `tencirlab.rbm` binary model and CD-k SGD | 21 amplitude fits. 2,000 CD-1 updates at batch size 128 took 193 ms. |
| Rotated likelihood and phase fit | New `tencirlab.tomography` with the existing `vmc.shifted_solve` | Four terms per grouped outcome and a 440-parameter Fisher system. Eight warmed steps took 25.7 ms on 2,879 rows. |
| W-sector phase initialization, scoring and figures | Reproduction-specific protocol and reusable blocked RBM partition | Exact scoring takes 33.6 ms per fit after warm-up. The largest enumerated block is 8,192 by 20. |

## Decisions

Migrate the 20-qubit panels in TensorCircuit-NG PR #280 with credit to Junzi (Wow-01). Keep the source training schedules and direct W-sector phase initialization. Generate measurements and fits with independent JAX random streams. Use exact amplitude normalization for the archived overlaps and unconditioned single-excitation probabilities. The paper's 40- and 80-qubit positive-state curves use a sampling estimator and are outside this migration. [Issue #42](https://github.com/tensorcircuit/TenCirLab/issues/42)

## Review

| Finding | Disposition | Change |
| --- | --- | --- |
| 1. Distinguish the migrated phase optimizer from the paper's update. | Fixed | Document random minibatches and the Fisher norm of the mean gradient in Eq. A23, alongside the migrated full-batch update and its trust radius on the damped solve direction. |
| 2. Share the batched MPS readout with the ladder reproduction. | Fixed | Factor out a shared sampler for supplied uniform blocks and infer the local dimension from the MPS. Preserve the ladder's keys, block shapes and detector reductions. All test-scale ladder arrays, comparison metrics and the figure match the prior implementation exactly. |

## Outcome

Positive-state mean overlap at 50, 1,000 and 20,000 Z shots is 0.93250, 0.99327 and 0.99376, versus 0.89936, 0.99482 and 0.99461 in the upstream archive. Random-phase training reaches mean overlap 0.98530, versus 0.99110 in the source and 0.997 in the paper. The 8- and 20-qubit runs took 7 s and 115 s at 575 MiB and 836 MiB peak CPU RSS. The independent archive check passed for both scales. Measurements, fitted parameters, metrics and figures in the default rerun match the pre-review archive exactly.
