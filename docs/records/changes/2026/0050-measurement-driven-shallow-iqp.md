---
pr: 50
date: 2026-12-05
kind: reproduction
reproductions: [2026_measurement_driven_shallow_iqp]
components: [tencirlab.iqp]
---

# Measurement-driven IQP sampling on a square grid

## Plan

Track the measuring protocol, the two-dimensional parity spectrum and the output collision distributions in [issue #49](https://github.com/tensorcircuit/TenCirLab/issues/49).

| Unit | Source | Cost at the paper's scale |
|---|---|---|
| Square-grid routes, measured ladders and Pauli frames | Algorithms 1–2, physical TCNG circuit checks | Four paths × 2,000 reroutes for an 841-site architecture. All 16 small-system measurement branches are checked in every round. |
| Pauli support propagation and spectrum | Public TCNG stabilizer tableaus via the new `tencirlab.iqp` component, then a symmetric eigensolve | An 841 × 841 covariance. One measured architecture and its diagnostics took 4.72 s on four CPU cores. |
| Diagonal phases, SWAP routing and exact X readout | New `tencirlab.iqp` phase compiler and Walsh transforms. Direct TCNG statevectors provide the independent reference. | 33,554,432 probabilities at 25 qubits. The three warmed circuits took 16.48 / 12.55 / 13.12 s per instance on the same four cores. Peak process RSS was 1.67 GiB. |

## Decisions

Use Algorithm 1's inclusive extra-copy condition and its strict extra-write condition on 2D neighbours. Eliminate the uniformly sampled auxiliary measurement analytically after applying its outcome-dependent Pauli frame. A direct physical TCNG circuit checks all branches. TCNG stabilizer tableaus handle the 841-site architecture and an exact Walsh readout handles up to 25 output qubits.

The measured and local families in Figure 3(b) have different published horizontal coordinates. Preserve those coordinates and compare the plotted absolute per-circuit deviation inside the visible window. Archive the raw collision probabilities as well as the signed Haar ratios, ensemble means, and whole-circuit bootstrap intervals. Use 32 native local layers for the primary depth-matched comparison and test the End Matter's nominal count of 16 separately.

## Review

| Finding | Disposition | Change |
|---|---|---|
| A path-dependent missing corner uses an extra physical auxiliary in even-sided circuits. | Fixed | Remove the lower-left corner before the first reroute and restrict symmetries to those preserving the board. Test both sublattices over eight seeds for sides 4, 6 and 7. Regenerate the two affected size groups and check all 320 circuits in an independent run. |
| The gallery label calls the Figure 3(b) values collision probabilities. | Fixed | Name the plotted observable as the absolute deviation of each circuit's Haar-normalized collision from one. |
| NumPy's default relative tolerance weakens the stated absolute check. | Fixed | Set `rtol=0` in the physical, routing and synthesis checks. The independent strict run recorded a maximum absolute error of $3.82\times10^{-14}$. |

## Outcome

The updated Figure 2(b) cumulative spectral histogram gaps are 0.00541 for measured circuits and 0.00759 for local CNOTs. The primary Figure 3(b) data cover all 17 coordinates with 1,000 independent circuit draws each. The five-site measured median is 0.1517 (paper 0.1443). At 25 sites the measured, local CNOT and controlled-phase/SWAP medians are 0.004113, 0.08674 and 5.84 (paper 0.00401, 0.08708 and 6.210). The selected panels are **reproduced** at these sizes and sample counts. The largest residual is the 12-site CNOT control (median 0.07481 versus 0.09036), followed in CDF distance by the 20-site controlled-phase/SWAP control (3.952 versus 3.529). The smallest nominal two-sample p-value is 0.0105, or 0.179 after Holm adjustment across 17 comparisons.

The original gray control reassigned logical partners at each SWAP and covered about 113 logical pairs on 25 sites. Four bond colors with a restored permutation give 40 logical grid bonds at the same native depth. The grid ensemble's exact fourth-moment mean Haar ratio is 9.85575. The raw simulated mean is 9.47. The earlier 32-layer routed median remains reproducible with the opt-in routed control.

The original path sampler preserved one diagonal pair on odd squares. Figure 2(a)'s path begins and ends on the same side. The revised sampler preserves that endpoint class and samples all square symmetries. The 3 × 3 board allows 4 directed paths with the earlier diagonal, 8 over both diagonals and 16 between same-side corners. Independent experiments with 10,000 circuits per choice gave visible medians 0.280, 0.185 and 0.149 and CDF distances 0.285, 0.127 and 0.029.

The default took 67 min 41 s across six CPU workers and 10.02 GiB sampled peak process-tree PSS. All 17,000 raw collisions, diagnostic tables and spectra are in one compressed archive. A separate compressed reference contains the digitized paper distributions. The two PNGs are generated from the new simulated samples.

### Review of the figure update

| Finding | Disposition | Change |
|---|---|---|
| Published-marker independence is unknown. | Fixed | Report quartiles and empirical CDF distances. Label the source median intervals and KS p-values as nominal under independent draws. |
| Protocol 2's zigzag and the illustrated endpoints support different choices on odd grids. | Fixed | Identify the illustrated endpoints, state the assumption for panel 3(b), and expose an independent endpoint-class sensitivity calculation. |
| Restored schedules at both depths cover the same bonds, and the standalone panel needs a series key. | Fixed | Explain the identical angle law at 16 and 32 restored layers. Identify all three markers and colors in the README and the gallery caption. |
