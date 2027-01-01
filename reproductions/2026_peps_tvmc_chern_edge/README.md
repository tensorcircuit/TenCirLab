# Fermionic PEPS–tVMC corner quench

Figure 2(a,b) of Wu and Nys compares exact and fermionic PEPS densities after releasing a corner potential on an open Hofstadter lattice. This migration of TensorCircuit-NG PR #134 uses the same reduced benchmark as that PR, with 24 fermions on a 6×6 lattice, `D=4`, and snapshots at `t=0, 2, 4, 8`. The paper uses 12×12 sites, boundary-MPS contraction, and evolves to `t=12`. The smaller lattice spans two magnetic unit cells and serves as an exact-density benchmark after the quench. [*PRX Quantum* **7**, 033035 (2026)](https://doi.org/10.1103/tggc-8fjx) · [arXiv:2512.06768](https://arxiv.org/abs/2512.06768) · [Migration source](https://github.com/tensorcircuit/tensorcircuit-ng/pull/134)

## Run

```bash
PYTHONPATH=. python reproductions/2026_peps_tvmc_chern_edge/main.py
PYTHONPATH=. python reproductions/2026_peps_tvmc_chern_edge/main.py --scale test --out /tmp/peps-test
PYTHONPATH=. python reproductions/2026_peps_tvmc_chern_edge/verify.py
```

The default writes `outputs/result.png` and `outputs/summary.npz` relative to the script. Use `--seed` to select the root key for initialization, bond enlargement, training chains, and independent measurement frames. Pass `--out DIR` to `verify.py` to check `DIR/summary.npz`, or `--output FILE` to check a specific file. Use `--upstream` to compare to the archived upstream summary.

To use variational boundary MPS, pass `--chi 16`. The same χ is used in preparation, evolution and measurement. The boundary starts with exact row products up to the chosen bond dimension. Subsequent rows use one pair of variational sweeps. The local energy and the fixed-environment log derivatives reuse the boundaries of the sampled configuration. Chains move by sequential sweeps of nearest-neighbour exchanges that reuse boundary environments, as in the paper. The exact path keeps global exchanges. With `--chi 16`, the default scale writes to `default_chi16/` and the test scale writes to `test_output/test_chi16/`. Use `--out` to choose another directory.

## Protocol

- Order sites by `i = yL_x + x`, with `y` increasing upward. Vertical hopping has Peierls phase `exp(−2πix/3)`. The initial attractive potential at the upper-left site has strength −1 and is removed at `t=0`.
- Start from a random `D=2` fermionic PEPS and perform 100 imaginary-time Euler steps. Embed it at `D=4`, add noise to activate new entries, and perform 100 coarse and 60 refinement steps. All preparation steps have size 0.05. Evolve the prepared `D=4` PEPS through 40 real-time RK4 steps of size 0.2, using 10,240 fixed-number chains and one exchange sweep per RK stage.
- Use exact single-layer contractions along cached paths, complex128 arithmetic, and centered stochastic reconfiguration with a positive diagonal shift. TenCirPauli supplies the Jordan–Wigner mapping. In the migrated RK4 run, the time step is 0.2, each stage uses 10,240 Metropolis samples, and the full parameter-space metric has a diagonal shift of 10⁻⁵. With more samples than parameters, the metric and force are accumulated over blocks of 64 samples without storing the score matrix. The 12×12 paper run uses RK4 with step 0.01 and 40,960 samples, boundary-MPS contraction at contraction bond dimension 16, and sequential sampling. Its parameter-space method projects out the gauge directions and uses a Cholesky solve with a 10⁻⁸ regulator. [Paper, Table I and gauge-fixing section](https://arxiv.org/abs/2512.06768)
- TensorCircuit-NG supplies the independent exact Gaussian evolution. Each plotted PEPS frame uses 4,194,304 independent proposals from the evolved Slater determinant, reweighted by exactly contracted PEPS amplitudes. The Gaussian reference enters the density and overlap measurements after training. The saved estimates include 32-block jackknife errors and effective sample sizes.
- Both plot rows use the same fixed density-excess scale from 0 to 0.04. The arrays retain the signed excess through the raw densities and the separate unpinned ground-state background.

## Results

The regenerated 6×6 run took 2 h 38 min on one GPU and used 4.7 GiB of sampled peak device memory. Exact densities agree with the upstream archive to within 2.3 × 10⁻¹⁵, and the density-excess peak sites agree between PEPS and exact results at all four times.

| Time | Density RMSE vs. exact | Upstream RMSE vs. exact | PEPS density RMSE vs. upstream PEPS |
| ---: | ---: | ---: | ---: |
| 0 | 0.000184 | 0.000234 | 0.000325 |
| 2 | 0.000250 | 0.000260 | 0.000285 |
| 4 | 0.000361 | 0.000376 | 0.000359 |
| 8 | 0.001041 | 0.000853 | 0.001051 |

The final frame exceeds the upstream RMSE target of 0.001 by 4.1 × 10⁻⁵. Its maximum site error is 0.002628 and its RMS jackknife standard error across sites is 0.000230. The two independently trained trajectories use different random streams. The verifier requires RMSE below 0.001 for the first three frames. For the last frame it reports the upstream target miss separately and requires RMSE below 0.0015, allowing a margin of roughly two RMS site measurement errors above the upstream target. It also checks exact evolution, particle number, peak locations, maximum site error, overlap and effective sample size.

![6×6 corner-quench density comparison](outputs/result.png)

## Boundary-MPS accuracy and cost

At each edge, the first $r$ rows are fused exactly while $D^r \leq \chi$. This keeps arbitrary QR completions of zero-padded columns out of the next fit. Beyond this depth we compress each row by alternating least squares on the boundary MPS and the row MPO separately, following the variational compression of [Wu and Dai, Sec. III.B, Eqs. (9)–(10)](https://arxiv.org/abs/2506.20106): the fit contracts one MPS site with one row site at a time, keeping the cost at χ³D² + χ²D⁴ per site. The previous boundary MPS is the trial for the right overlaps, and one left-to-right pass against them gives the initial row. `sweeps` counts the further pairs of right-to-left and left-to-right passes, and one pair is the component default. QR moves the center and updates the overlap with the target. An overlap that vanishes on a suffix stays zero instead of being normalized. The fit minimizes the boundary-vector residual. Errors in individual amplitudes, ratios and local energies must be checked on the state being sampled. [Wu and Dai, Sec. II.B](https://arxiv.org/abs/2506.20106)

For a random parity-even 12×12 PEPS with D=4, four uniformly sampled configurations with 96 particles had complex-amplitude relative errors of 0.997–1.018 at χ=16 before the fit and 0.988–1.015 after one pair of passes. The references came from independent dense row contractions that kept all open legs. These random configurations do not sample a prepared ground state.

A second 12×12 test used the pinned Hofstadter Hamiltonian at 96 particles and 32 persistent chains. Starting from random D=2 tensors, it took 14 imaginary-time Euler steps at χ=6, then embedded the state into D=4, added noise of strength 0.05, and took eight steps at χ=8. Both stages used step size 0.05, a shift of 0.001 and 12 global exchange proposals per chain per step. Four final chain configurations had 117, 123, 132 and 121 allowed hops. Dense row contraction gave the base amplitude and every connected amplitude for each. The table reports the largest relative errors among those four checks. The ratio error uses the two-norm of the complex hopping-ratio vector. These measurements cover a short preparation only. They do not establish the accuracy of the published ground state or of the full quench.

These rows are historical: they measured the earlier fused density-matrix initializer, where zero sweep pairs meant the truncation alone. The factorized fit is now the component default.

| χ | Sweep pairs | Amplitude | Hopping ratios | Local energy |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0 | 6.91% | 4.38% | 3.80% |
| 16 | 1 | 6.82% | 4.21% | 3.68% |
| 24 | 1 | 0.551% | 0.605% | 0.481% |
| 32 | 1 | 0.146% | 0.122% | 0.0560% |

Increasing χ produced the larger precision gain on this state. A separate run started from a product of two-fermion horizontal trimer ground states with weak random noise and used the same short preparation. At χ=16 the relative error in the full hopping-ratio vector of its first checked configuration was below 10⁻¹³ with either fit.

At finite χ the bottom-up amplitude and the band estimators differ. Each hopping estimator divides by the base amplitude of its own two-row band, and each score holds the surrounding MPS fixed. We compared them on the same four fixed configurations, before the sequential sampler and the factorized fit existed. Recomputing the bottom-up amplitude for all 493 legal hops gave local energies differing from the band estimates by up to 8.42% at χ=16 and 0.200% at χ=32, relative to the recomputed estimates. To test the centered SR force, we perturbed the parameters along 12 unit complex Gaussian directions and their 12 imaginary rotations. We compared the band force projections with the four-sample covariance of the recomputed energies and central differences of the sampling amplitude divided by its base value. The relative two-norm difference over the 24 projections was 16.7% at χ=16 and 0.352% at χ=32. Halving the finite-difference step from 0.0002 to 0.0001 changed the reference projection vector by at most 0.0027%. This checks directional consistency of the estimators on fixed configurations against the bottom-up amplitude. It does not measure how the configuration distribution of a sampler changes the force. Full-force convergence and long-time evolution remain open.

An earlier 6×6 integration check used global exchanges for both contractions. In it, 32 chains took two D=2 and one D=4 imaginary-time steps, followed by one RK4 step of size 0.2. At the same seed, the largest site-density differences between exact contraction and χ=16 were 2.23×10⁻⁹ before the quench and 2.07×10⁻⁹ after the step. Both runs had density RMSE above 0.24 against the Gaussian reference after this short preparation.

The fused and factorized fits were compared on one new short preparation and four of its chain configurations ([#26](https://github.com/tensorcircuit/TenCirLab/issues/26)). The preparation repeated the protocol above with another seed. Both fits used one sweep pair. Dense row contraction gave the references. The table reports the largest relative error over the four configurations and the largest mean relative residual of the absorbed rows. Times are per sample, with complex128, D=4, a batch of eight, a warm kernel and three synchronized repetitions on one consumer GPU; the device peak is the largest over the measured kernels.

| χ | Initializer | Amplitude | Hopping ratios | Local energy | Row residual | Amplitude (ms) | Scores and hopping ratios (ms) | Sweep (ms) | Device peak (GiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | Fused density matrix | 1.42% | 0.990% | 1.55% | 0.335% | 93.1 | 174.6 | 182.3 | 0.150 |
| 16 | Factorized, previous boundary | 1.36% | 0.964% | 1.26% | 0.354% | 85.9 | 158.5 | 166.4 | 0.063 |
| 32 | Fused density matrix | 0.0267% | 0.0311% | 0.0993% | 0.0112% | 247.8 | 530.4 | 530.6 | 0.366 |
| 32 | Factorized, previous boundary | 0.0249% | 0.0302% | 0.101% | 0.0125% | 194.7 | 424.2 | 420.0 | 0.140 |

The factorized fit is 8% faster per amplitude and 9% per sweep at χ=16, and 21% faster for both at χ=32. Its device peak is 0.42 and 0.38 times the fused one. At χ=16 its amplitude, hopping-ratio and local-energy errors are 5%, 3% and 19% smaller. At χ=32 the amplitude and ratio errors are 7% and 3% smaller and the local-energy error is 2% larger. The row residual is 6% larger at χ=16 and 12% larger at χ=32. A single absorbed row takes 7.2 ms with the fused fit and 6.4 ms with the factorized one at χ=16, and 22.7 and 17.1 ms at χ=32. At χ=16 row compression is therefore about 8% of an amplitude evaluation. Contracting the band and environments takes the rest. Without any sweep pair, a fit from the previous boundary had errors of 21–39% at χ=16 and 7–14% at χ=32. A second sweep pair did not reduce the χ=16 errors.

The following FP64 measurements use D=4, a batch of eight samples, a warm compiled kernel and three synchronized repetitions on a consumer GPU, with the fused initializer. The factorized fit has not been timed at the 8×8 and 24 sizes of this table. Times are per sample. The estimator column evaluates the fixed-environment scores and hopping ratios together, allowing reuse of the top and bottom boundaries. The largest hopping batches contained 88 and 192 masks. Peak memory is the device allocator high-water mark for the measured kernels.

| Lattice | χ | Sweep pairs | Amplitude (ms) | Scores and hopping ratios (ms) | Device peak (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8×8 | 16 | 0 | 22.0 | 41.0 | 0.735 |
| 8×8 | 16 | 1 | 36.1 | 69.9 | 0.735 |
| 12×12 | 16 | 0 | 55.2 | 105.7 | 1.62 |
| 12×12 | 16 | 1 | 97.7 | 189.9 | 1.62 |
| 12×12 | 24 | 1 | 179.6 | 399.2 | 3.41 |
| 12×12 | 32 | 1 | 259.5 | 602.9 | 5.97 |

At 12×12 and χ=16, eight global proposals plus the starting amplitude took 0.871 s per sample with one sweep pair. Extrapolated to 145 amplitude evaluations, adding the estimators gives about 14.2 s per sample and RK stage, or 27 single-GPU days per RK4 step at 40,960 samples.

## Sequential exchange sampling

With `--chi`, the chains move by sequential sweeps of nearest-neighbour exchanges, following Wu and Dai, Sec. II.E. The order differs from the paper, which traverses each column from bottom to top before moving to the next column. Here a sweep updates the two-row bands from bottom to top, and each band from left to right. The boundary MPS above every band are built once from the configuration at the start of the sweep. The boundary below absorbs each row after its last update. Inside a band, left and right column environments are kept, so a vertical exchange contracts one column and a horizontal exchange contracts two. Band `b` proposes the vertical exchanges between rows `b` and `b+1` and the horizontal exchanges of row `b`. The top band also proposes those of the top row. Every nearest-neighbour bond is proposed once per sweep, and only bonds that move a particle count toward acceptance. A vertical exchange changes the parity of both rows to its left, which flips their swap signs. Because every site tensor is parity even, the flipped left environment is the unflipped one times a sign: the parity of the upper row's particles to the left of the exchange times the parity of the environment's open up bond. A single left environment therefore serves both kinds of exchange. [Wu and Dai, Sec. II.E](https://arxiv.org/abs/2506.20106)

Each update is a Metropolis step with the band weight `|⟨s|ψ⟩_b|²`, which contracts the band at the fixed boundary MPS of that band. With exact boundaries, this weight equals `|ψ(s)|²` and each update satisfies detailed balance. At finite χ, the environments depend on the rows outside the band, so the band weight changes with them. The sweep is then a fixed sequence of local Metropolis kernels for different band weights. Its stationary distribution `π_χ` differs from `|ψ|²` and from the bottom-up `|ψ_χ|²`, and it depends on the update order, so the measurements below belong to this implementation's order. In these tests its error fell with χ.

On 4×4 lattices with 8 fermions and random parity-even tensors, power iteration of the exact sweep kernel gave `π_χ`. The table compares it and the bottom-up distribution with the exact `|ψ|²` in total variation (TV). Each sampler test drew 8,192 chains from `π_χ` and ran eight sweeps. The histogram of all sweeps was compared with `π_χ` and with independent draws of the same size.

| D | χ | TV of `π_χ` to exact | TV of bottom-up to exact | Max density error of `π_χ` | Sampled TV to `π_χ` | Independent draws TV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4 | 0 | 0 | 0 | 0.0931 | 0.0919 |
| 2 | 2 | 0.0769 | 0.0608 | 0.0085 | 0.0955 | 0.0928 |
| 3 | 3 | 0.127 | 0.111 | 0.0139 | 0.142 | 0.142 |
| 3 | 2 | 0.300 | 0.277 | 0.0315 | 0.138 | 0.137 |

At χ=4 the boundaries are exact, and `π_χ` equals `|ψ|²` to machine precision. In every case the sampled histograms match `π_χ` to within the spread of independent draws, which confirms stationarity of the implemented sweep. The largest site-density difference between sampled and `π_χ` densities was 0.0063, with a one-sigma error of 0.0055 per sweep. At truncated χ, the density bias of the sweep was of the same order as that of bottom-up sampling. A 3×3 lattice with D=2 and exact boundaries, started from one configuration, reached the exact densities within three standard errors after ten sweeps. The component test uses this lattice.

These checks use random states and small lattices. They do not measure the bias for a prepared Hofstadter state at 12×12, where χ=16 had 3.7% local-energy errors after a short preparation. The effect of the sequential sweep on finite-χ Hofstadter evolution has not been measured at the target scale.

The following complex128 sweep timings are historical: they used the fused initializer, with D=4, χ=16 and 96 particles at 12×12. They were measured on a consumer GPU with a warm compiled kernel, two burn-in sweeps and three synchronized repetitions. A sweep covers all 264 bonds, and accepted and rejected updates both appear in the timing. The acceptance rate was 0.52–0.58 for proposals that move a particle, on a random state.

| χ | Batch | Sweep per sample (s) | Device peak (GiB) |
| ---: | ---: | ---: | ---: |
| 16 | 8 | 0.182 | 0.11 |
| 16 | 64 | 0.083 | 0.87 |
| 16 | 256 | 0.075 | 3.45 |
| 24 | 8 | 0.367 | 0.23 |
| 32 | 8 | 0.529 | 0.39 |

With the factorized fit, a batch of eight at χ=16 on the consumer GPU took 0.166 s for the sweep and 0.159 s for the estimators per sample. The historical H200 results below used a different estimator implementation.

## Paper-scale cost

### Streamed hopping ratios

At 12×12, D=4, χ=16 and 96 fermions, the streamed estimator contracts one hop at a time within each band. A vectorized batch can run up to the largest hop count in each band across its configurations. The following is a **CPU** comparison of scores and local energy only, with identical complex128 inputs and four pinned cores. Each process compiled once, ran one warm-up, then synchronized each of three timed batches.

| Estimator, batch 16 | Median per batch | Peak process RSS | XLA temporary storage |
| --- | ---: | ---: | ---: |
| Vectorized hops (`87ecb62`) | 47.43 s | 4.53 GiB | 3.89 GiB |
| Streamed bands | 45.79 s | 0.95 GiB | 0.38 GiB |

To repeat, draw `PEPS(12, 12, 4).random_parameters` with JAX key 17. Use key 18 for a uniform array of shape `(16, 144)`, apply `argsort(axis=1) < 96` and cast to int32. JIT a vmap over configurations using `vmc.connected` with the Hofstadter hopping operator and 192 slots, followed by `BoundaryMPS.estimators` and the local-energy dot product. Relative two-norm differences were $1.5\times10^{-11}$ for scores and $8.9\times10^{-12}$ for local energies.

At this batch rate alone, 1,200 steps × 4 stages × 2,560 batches per stage would cost about **156,300 four-core wall hours** for the estimators. This assumes constant throughput and excludes sampling, SR reduction, the solve, preparation and compilation. CPU RSS and compiler storage do not measure GPU memory. A matched GPU batch comparison and a current full-stage GPU estimate remain open.

### Historical GPU measurements

The following complex128 measurements used one H200 (141 GB) at the Figure 2 scale: 12×12, D=4, 28,224 parameters, χ=16, 96 fermions and up to 192 hops per configuration. The state is a random PEPS. Kernels are warm and compiled, timings are synchronized, and each value is the median of two or three repetitions. One velocity call is one RK stage: one sequential sweep, the streamed SR moments at an estimator block of 256 samples, and the dense Cholesky solve. The sweep uses batches of 1,024 chains.

| Unit | Before column reuse | With column reuse, before streaming |
| --- | ---: | ---: |
| Velocity, 40,960 samples | 154.8 s, 30.9 GiB | 102.4 s, 26.1 GiB |
| Velocity, 40,960 samples, block 512, sweep batch 2,048 | | 88.3 s, 42.5 GiB |
| Velocity, 8,192 samples | 30.5 s, 27.6 GiB | 20.1 s, 19.4 GiB |
| Local energy per sample, block 256 | 2.37 ms | 1.35 ms |
| Scores and local energy per sample, block 256 | 2.64 ms | 1.43 ms |
| Dense 28,224² Cholesky solve | 0.60 s, 17.9 GiB | unchanged |

Before column reuse, each hopping ratio contracted all 12 columns of its band and the scores differentiated whole band contractions. In the second version the left and right in-band column environments of every band were built once per configuration. A ratio contracts two columns between them. A vertical exchange flips the swap signs of all sites to its left. For parity-even tensors this is one sign per value of the open up bond of the left environment, so the same left environment serves it. The score of a site is the band's derivative at that site, which the same environments give, and `BoundaryMPS.estimators` shares them between ratios and scores. Before the exact boundary initialization, ratios and scores agreed with the previous implementation to 10⁻¹⁴ in relative terms, and a χ=8 test-scale run reproduced the previous densities to 7 × 10⁻¹⁵. The sweep reuses the same sign identity and drops its second, sign-flipped left environment.

For that historical implementation, velocity time scaled approximately linearly with sample count. One RK4 step took four velocity calls, about 410 s, against the paper's 399 s per step on a 141 GB GPU, or 1.03 times the paper's cost. The 1,200 steps of Figure 2 then projected to about 5.7 single-GPU days, against the paper's 5.5. With an estimator block of 512 and a sweep batch of 2,048, a step projected to about 353 s, 0.89 times the paper's cost, and the run about 4.9 single-GPU days, with a 42.5 GiB device peak. The paper itself needs more than the two-day reference budget, so cost per step is the measure here. Of the 2.5 ms per sample and stage, about 1.4 ms are the estimators and most of the rest is the sweep. The environments, at about 1 ms per sample, are now the largest single part of the estimators. At χ=32 and batch 256, before this change, the sweep took 8.5 ms and the estimators 12.9 ms per sample, with a 94.7 GiB peak. Before this change, one RK4 step took about 620 s on the H200, 1.55 times the paper's cost. The earlier consumer-GPU projection of 0.62 GPU-days per step is about 130 times the historical H200 measurement.
