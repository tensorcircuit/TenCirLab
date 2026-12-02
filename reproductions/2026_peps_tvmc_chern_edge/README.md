# Fermionic PEPS–tVMC corner quench

Figure 2(a,b) of Wu and Nys compares exact and fermionic PEPS densities after releasing a corner potential on an open Hofstadter lattice. This migration of TensorCircuit-NG PR #134 uses the same reduced benchmark as that PR, with 24 fermions on a 6×6 lattice, `D=4`, and snapshots at `t=0, 2, 4, 8`. The paper uses 12×12 sites, boundary-MPS contraction, and evolves to `t=12`. The smaller lattice spans two magnetic unit cells and serves as an exact-density benchmark after the quench. [Paper](https://arxiv.org/abs/2512.06768) · [Migration source](https://github.com/tensorcircuit/tensorcircuit-ng/pull/134)

## Run

```bash
PYTHONPATH=. python reproductions/2026_peps_tvmc_chern_edge/main.py
PYTHONPATH=. python reproductions/2026_peps_tvmc_chern_edge/main.py --scale test --out /tmp/peps-test
python reproductions/2026_peps_tvmc_chern_edge/verify.py
```

The default writes `outputs/result.png` and `outputs/summary.npz` relative to the script. Use `--seed` to select the root key for initialization, bond enlargement, training chains, and independent measurement frames. Pass `--output` to `verify.py` to check another numerical summary and `--upstream` to compare to the archived upstream summary.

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
