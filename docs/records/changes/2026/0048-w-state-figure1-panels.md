---
pr: 48
date: 2026-12-05
kind: fix
reproductions: [2018_neural_quantum_tomography]
components: []
---

# W-state Figure 1 with the paper's four panels

## Plan

| Unit | Source | Cost at 20 qubits |
| --- | --- | --- |
| Panel (a) histograms | Exact singleton probabilities already computed per fit, sampled with `jax.random.choice` | 20,000 draws per fit, negligible next to training |
| Panels (a–d) | Rewritten `figures.py`: 3D bars, log overlap curve, two polar phase dials | Plotting only |
| Random-phase summary | Moved to its own `random_phase.png` | Plotting only |

Fixes [#46](https://github.com/tensorcircuit/TenCirLab/issues/46).

## Decisions

The panels follow the printed letters of Figure 1: (a) histograms of the 20 superposed states at 50, 1,000 and 20,000 training shots, (b) overlap against the training-set size, (c) exact and (d) learned phases on polar dials. The paper's caption describes (a) and (b) the other way round. The printed letters and the main text agree, so the figure follows them, and the README and `description` say so.

The paper builds the histograms by Gibbs sampling the trained RBM. A first version did the same from uniform starts with 100 sweeps, and the review showed the burn-in bias was larger than the sampling noise at 50 shots. The histograms now draw 20,000 outcomes from the exact probabilities of the 20 singleton states plus one outcome outside the sector, which keeps the paper's finite-sample noise without the bias. Across the three seeds the largest gap between the mean sampled frequency and the mean exact probability is 0.0026.

The dials plot the wave-function phase relative to the first state, modulo 2π, which is half the phase RBM's log weight in the paper's Eq. (1). The labels say this instead of using the paper's φ_μ.

## Review

| Finding | Disposition | Note |
| --- | --- | --- |
| 1. Gibbs frequencies biased by initialization | Fixed | Sample the exact singleton probabilities plus an outside-sector outcome with a separate key; documented in README and `description`. |
| 2. Top panels reversed relative to the printed figure | Fixed | (a) histograms, (b) overlap; the caption discrepancy is noted in README and `description`. |
| 3. Phase dials lack state labels and use ambiguous notation | Fixed | Representative singleton labels on the rim; titles name the relative wave-function phase modulo 2π. |
| 4. Description and resource numbers describe the old run | Fixed | Histogram estimator described; cold runtime and peak RSS remeasured at both scales. |

## Outcome

`result.png` now has Figure 1's four panels in order, and the random-phase overlaps are in `random_phase.png`. The fits, overlaps and phases are unchanged from #44. Cold runs took 116 s and 823 MiB peak RSS at the default scale and 8 s and 634 MiB at the test scale. Both `verify.py` runs pass. Counted lines are 269 and plotting lines 160.
