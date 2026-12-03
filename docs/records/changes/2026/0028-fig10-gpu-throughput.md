---
pr: 28
date: 2026-12-03
kind: component
reproductions: [2025_charge_conserving_deep_thermalization]
components: [tencirlab.projected_ensembles, tencirlab.random_circuits]
---

# Figure 10 gate and readout throughput on one GPU

## Plan

Resolve [#23](https://github.com/tensorcircuit/TenCirLab/issues/23). It asks for timings on one GPU at 20, 22 and 24 spins, an extrapolation to the paper's Figure 10 profile, and a check of Gram batching in the readout. The profile is nine sizes, 128 circuits per size and 600 periods. #17 left a four-core CPU estimate of about 574 h for that profile.

| Unit | Change | Cost at N=24 on one RTX 5090, complex128 |
|---|---|---|
| Brickwork sublayer (`random_circuits.brickwork_layer`) | One `tc.Circuit` gate per bond replaced by `einsum` with neighbouring gates fused in pairs into 16-by-16 blocks | 69.1 ms to 13.1 ms |
| Bath rotation (`projected_ensembles.rotated_bath_moment`) | One `tc.Circuit` gate per bath site replaced by `einsum` with four sites per 16-by-16 block | 251 ms to 15.0 ms |
| Gram accumulation (`projected_ensembles.projected_second_moment`) | Bath outcomes per block raised from 1,024 to 2^18 | 151 ms to 25.9 ms |
| Whole readout | Rotation, Gram and eigenvalues | 402 ms to 40.7 ms |

## Decisions

- Before the change, the readout was the larger cost: at N=24 it took 0.402 s, against 0.069 s per sublayer. The rotation took more of that time than the Gram product did. One `tc.Circuit` gate per site costs a full pass over the state, so it is memory-bound. Fusing sites into one 16-by-16 block cuts the number of passes by a factor of four. Fusing six or eight sites was slower, and so was fusing three gates in a sublayer.
- Batching the Gram products helps as the issue expected. Its memory stays bounded: a block holds 10 by 2^18 complex128 pairs, which is 40 MiB. Results agree with the unblocked Gram to 1.4 × 10⁻¹⁴.
- The fused kernels are plain `jax.numpy` contractions of the same gates. TensorCircuit does not offer a public multi-site product gate for a uniform rotation, so this does not reimplement anything upstream.
- Earlier timings were inflated by two jobs sharing one GPU and by clearing JAX's caches between measurements. The final numbers come from one job per device, medians of seven synchronized calls after warm-up.

## Review

| Finding | Disposition | Note |
|---|---|---|
| 1. Peak device memory given only at N=24 | Fixed | Added the N=20 and N=22 peaks from the same fresh-process scans and stated how they were collected |
| 2. Readout share stated as three quarters | Fixed | The kernel timings give about 60%, which `meta.yaml` now states |

## Outcome

Trace distances are unchanged. At the test scale they match `main` to 4 × 10⁻¹⁶. The default scale matches the stored `outputs/distances.npz` to 3.8 × 10⁻¹⁴, and `verify.py` passes. On four CPU cores of the GPU host the default run went from 92 s to 53 s at about 1.0 GiB peak RSS, and the test run takes 7 s on both versions. These replace the earlier runtimes in `meta.yaml`, which were measured on another machine.

The paper profile was timed with the reproduction's own `dynamics` scan on one RTX 5090. One circuit of 600 periods takes 2.0–2.5 s for N=8 to 16, 3.0 s at N=18, 4.4 s at N=20, 10.9 s at N=22 and 41.6 s at N=24. With 128 circuits per size that totals about 2.5 GPU-hours, of which N=24 is 1.5 h. Compilation adds 13 s and gate sampling well under a minute. Peak device memory, JAX's peak bytes in use in a fresh process over compilation and the mapped circuits, is 257 MiB at N=20, 320 MiB at N=22 and 832 MiB at N=24. Readouts take about 60% of each period at N=24. Before the kernel change the same per-kernel extrapolation gave 11.6 GPU-hours. The run fits in about 5% of the 48-hour reference budget, so no further performance work is needed for Figure 10.
