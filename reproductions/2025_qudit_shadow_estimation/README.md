# Qudit Shadow Estimation Based on the Clifford Group and the Power of a Single Magic Gate

Reproduction of Chengsi Mao, Changhao Yi, and Huangjun Zhu,
[*Phys. Rev. Lett.* **134**, 160801 (2025)](https://doi.org/10.1103/PhysRevLett.134.160801)
([arXiv:2410.13572](https://arxiv.org/abs/2410.13572)).

## Target Scope & Status (`partial`)

All five numerical figures of the published Letter are executed at full paper
scale in double precision (`float64` / `complex128`) strictly following the
printed equations. Under the current repository status criteria, this entry
remains **`partial`** because four panels—Figure 1 (small-$n$, $d = 2$),
Figure 3 (right), Figure 5(a) ($d = 17$, $k = 1, 2$ bars below $(D + 1)/D$),
and Figure 6 (lower row as $p \to 1$, plus upper-row scatter)—show quantitative
discrepancies against the published plots even though every estimator matches
exact analytical benchmarks (pending any general exception rule established via
[#120](https://github.com/tensorcircuit/TenCirLab/issues/120)).

- **Quantitative agreement**:
  - **Figure 1** (`outputs/figure1.png`): odd primes $d \in \{3, 5, 7, 11, 13, 17, 19\}$
    for $n \in [1, 50]$, $k \in \{0, 1\}$, and $d = 2$ large-$n$ asymptote ($3$).
  - **Figure 3 (left)** (`outputs/figure3.png`): 1D open-boundary spin-1 AKLT
    two-point correlation $\langle S_0^z S_i^z \rangle$ ($n = 10$, $10^5$ shots).
  - **Figure 4(a–f)** (`outputs/figure4.png`): global Clifford $+ kT$ ($k \in \{0, 1, 2\}$)
    fidelity inverse MSE at $n = 100$ for $|\mathrm{GHZ}\rangle$ and $T_1|\mathrm{GHZ}\rangle$
    across all eight primes ($N \in [10^3, 10^4]$, 100 runs).
  - **Figure 6 (upper-row mean line & low-$p$ SD)** (`outputs/figure6.png`):
    fidelity $F = 1 - p + p/D$, GME threshold $F > 1/d$, and small-$p$ SD reduction
    at $n = 100$, $N = 5{,}000$, 100 runs ($d \in \{3, 5, 7\}$).
- **Unspecified sampling measure (distributional agreement)**:
  - **Figure 5(b)** (`outputs/figure5.png`): $2{,}000$ random diagonal two-qudit
    observables per odd prime $d \in \{3, 5, 7, 11, 13, 17\}$, $k \in \{0, 1, 2\}$
    (plotted using uniform random nontrivial diagonal projectors; Gaussian
    diagonal norms are also saved in `outputs/observables.npz`).
- **Quantitative discrepancies vs. published plots (exact printed formulas retained)**:
  - **Figure 1 ($d = 2$, small $n$)**, **Figure 3 (right, ground-energy MSE under Eq. (14))**,
    **Figure 5(a)** ($2{,}000$ random traceless normalized observables per odd
    prime; sampling measure unspecified in Appendix C, plotted with GUE
    traceless Hermitian matrices, where $d = 17$ obeys the exact 2-design lower
    bound $(D + 1)/D = 290/289 \approx 1.0035$ while the published $k = 1, 2$
    bars fall near $0.98$–$0.99$),
    and **Figure 6 (upper-row scatter & lower-row SD as $p \to 1$)**.

*Figure 2* in the Letter is a schematic circuit diagram and is out of scope.

## Method & Reusable Components

The calculation combines `tencirlab.qudit_clifford` and `tencirlab.qudit_shadows`.
Both use JAX for tensor operations and NumPy for static integer $\mathbb{F}_d$ setup.

1. **Magic gates, complete stabilizer MUBs, and local MPS shadows**
   `qudit_clifford` provides `qudit_magic_t` and `qudit_mub_unitaries` (reusing
   `tc.quditgates.h_matrix_func` for the Fourier gate). The lookup-table estimators
   `local_shadow_lookup_1site` and `local_shadow_lookup_2site` live in
   `qudit_shadows`. The paper-specific cumulative AKLT energy reduction lives
   in `main.py`.
2. **Exact third-moment stochastic Lagrangian commutant (odd primes $d \ge 3$)**
   `qudit_clifford.stochastic_lagrangian_basis` enumerates all $2(d + 1)$ subspaces of
   $\Sigma_{3,3}(d)$ in $O(d)$ integer $\mathbb{F}_d$ setup. In `qudit_shadows`,
   `clifford_orbit_kappa_hat` solves the overflow-safe Gram system $d^{n(g_{ij}-3)}$
   via minimum-norm `jax.numpy.linalg.lstsq` (handling the exact rank-$(2d + 1)$
   $n = 1$ case). For traceless Hermitian operators, `prepare_shadow_norm_plan`
   decomposes $\Sigma_{3,3}(d)$ into
   $(d - 1)/2$ $B \leftrightarrow C$-paired direct-sum GEMMs and $(d + 1)/2$
   conjugate-paired batched $n$-dimensional prime-length DFT convolutions
   for `shadow_norm_dense_batch` (JIT-compiled over the whole chunk), plus
   $O(D \log D)$ FFT convolutions for `shadow_norm_diagonal_batch`.
3. **Exact global Born sampling**
   `qudit_shadows.symplectic_intersection_probs` and `sample_global_fidelity_shots`
   use a four-stratum stabilizer-isometry cover over all $(d^2 + 1)(d + 1)$
   projective lines in $\mathbb{F}_d^4$ for $k = 2$.

AKLT MPS canonicalization at site 0 reuses
`tc.MPSCircuit(..., center_position=None).get_tensors()`. The open-boundary site
tensors and the MUB unitaries feed `tencirlab.mps_sampling.sample_mps_local_bases`.
Every local unitary preserves right-canonicality, so each conditional draw only
needs the left bond vector. Exact energies and correlations are checked with
`tc.MPSCircuit`. The identity-basis distribution is cross-checked against
`tencirlab.mps_sampling.sample_mps` in `tests/test_qudit_shadows.py`.

## Key Numerical Results (Default / Full Paper Scale)

### Figure 1: Exact $\|\mathfrak{O}_0\|_{\mathrm{sh}}^2$ at $n = 50$

| $d$ | $k = 0$ (exact $2d - 1$) | $k = 1$ (1 canonical $T$) | $k = 2$ (2 canonical $T$) |
| --- | ------------------------ | ------------------------- | ------------------------- |
| 2   | 3.000000                 | 3.000000                  | 3.000000                  |
| 3   | 5.000000                 | 4.333333                  | 3.888889                  |
| 5   | 9.000000                 | 5.400000                  | 3.960000                  |
| 7   | 13.000000                | 7.336812                  | 4.890186                  |
| 11  | 21.000000                | 6.272727                  | 3.595041                  |
| 13  | 25.000000                | 5.575409                  | 3.592808                  |
| 17  | 33.000000                | 6.529412                  | 3.415225                  |
| 19  | 37.000000                | 7.024148                  | 3.706031                  |

### Figure 3: Open-Boundary Spin-1 AKLT Chain ($d = 3$)

- Ground energy via `tc.MPSCircuit` ($n = 10$, pure $|+x, +y\rangle$ boundary):
  $-2.14 \times 10^{-16}$.
- Two-point correlation ($n = 10$, $10^5$ shots): max $|\hat{C}_i - C_i| = 0.0090$
  (max $|z| = 1.07$); at $i = 1$: $-0.4426 \pm 0.0083$ vs exact $-4/9 = -0.4444$.
- Energy MSE ($100$ runs, exact Eq. (14)):
  - $n = 10$: $2.94 \times 10^{-3}$ ($N = 10^4$) to $2.43 \times 10^{-4}$ ($N = 10^5$),
    vs exact analytical $\mathrm{Var}(H) / N$ with $\mathrm{Var}(H) = 31.69$.
  - $n = 50$: $1.61 \times 10^{-2}$ ($N = 10^4$) to $1.91 \times 10^{-3}$ ($N = 10^5$),
    vs exact analytical $\mathrm{Var}(H) / N$ with $\mathrm{Var}(H) = 175.29$.

### Figure 4: Inverse MSE $1/\langle \varepsilon^2 \rangle$ at $N = 10{,}000$ ($n = 100$, 100 runs)

| State / Protocol | $d=2$ | $d=3$ | $d=5$ | $d=7$ | $d=11$ | $d=13$ | $d=17$ | $d=19$ |
| ---------------- | ----- | ----- | ----- | ----- | ------ | ------ | ------ | ------ |
| $\lvert\mathrm{GHZ}\rangle$, $k=0$ | 4094 | 2384 | 1152 | 917 | 560 | 311 | 312 | 255 |
| $\lvert\mathrm{GHZ}\rangle$, $k=1$ | 5239 | 2569 | 2524 | 1414 | 1774 | 2071 | 1898 | 2014 |
| $\lvert\mathrm{GHZ}\rangle$, $k=2$ | 4831 | 3322 | 3959 | 2349 | 4235 | 3852 | 4567 | 3155 |
| $T\lvert\mathrm{GHZ}\rangle$, $k=0$ | 5552 | 2802 | 1614 | 1736 | 1969 | 2459 | 2063 | 1616 |
| $T\lvert\mathrm{GHZ}\rangle$, $k=1$ | 5485 | 3195 | 3182 | 2750 | 3788 | 4767 | 4309 | 3244 |
| $T\lvert\mathrm{GHZ}\rangle$, $k=2$ | 5885 | 3798 | 5212 | 3348 | 4098 | 4193 | 4892 | 5078 |

### Figure 5: Two-Qudit Shadow-Norm Distributions ($2{,}000$ draws per $d$)

| $d$ | GUE dense median ($k=0,1,2$) | Diag. projector max ($k=0,1,2$) | Diag. Gaussian max ($k=0$) |
| --- | ---------------------------- | ------------------------------- | -------------------------- |
| 3   | 1.606, 1.524, 1.486          | 3.89, 3.26, 2.85                | 3.57                       |
| 5   | 1.342, 1.240, 1.225          | 7.63, 4.38, 3.08                | 4.45                       |
| 7   | 1.215, 1.143, 1.127          | 11.48, 6.32, 4.09               | 4.25                       |
| 11  | 1.111, 1.056, 1.054          | 19.33, 5.60, 3.10               | 5.00                       |
| 13  | 1.087, 1.041, 1.039          | 23.28, 5.03, 3.17               | 3.77                       |
| 17  | 1.058, 1.024, 1.023          | 31.22, 6.05, 3.08               | 4.02                       |

## Honest Notes on Differences from the Published Figures

Below we explicitly separate facts established by exact checks from candidate explanations treated as hypotheses:

1. **Figure 1 ($d = 2$ at small $n$)**: Exact check: by Eq. (3) and the qubit 3-design identity,
   a rank-1 projector's traceless part has $\|\mathfrak{O}_0\|_{\mathrm{sh}}^2 = 0.75, 1.5625, 2.1656$
   at $n = 1, 2, 3$ (verified against full $\mathrm{Cl}(1, 2)$ averaging), while all odd primes $d \ge 3$ include $1 - d^{-n}$ and match our curves. Hypothesis: the published Fig. 1 markers at $d = 2$ ($1.50, 2.08, 2.48$) appear consistent with omitting the factor $1 - 2^{-n}$ (i.e., normalizing by $\|\mathfrak{O}_0\|_2^2$).
2. **Figure 3 right panel (AKLT energy MSE)**: Exact check: for our chosen pure open-boundary AKLT ground state $|+x, +y\rangle$ and the printed spin-2 projector Hamiltonian Eq. (14) (including the overall $1/2$ prefactor), `verify.py` computes the exact single-shot variances via MPS transfer matrices: $\mathrm{Var}(H) = 31.691$ ($n = 10$) and $175.285$ ($n = 50$, including nearest-neighbor bond covariance $\mathrm{Cov}(\hat{h}_{01}, \hat{h}_{12}) = 0.3086$), which match our 100-run MSEs ($0.0161$ at $N = 10^4$ and $0.00191$ at $N = 10^5$). The published Fig. 3 right panel sits near $0.074$ ($N = 10^4$) and $0.0067$ ($N = 10^5$), giving empirical ratios of $\approx 3.5\text{–}4.6\times$ at $n = 50$. Hypothesis: because the paper leaves the open-boundary ground-space choice unspecified and the empirical ratio aligns within the $\sqrt{2/100} \approx 14\%$ sampling uncertainty of 100-run MSEs with $4\times$, two plausible explanations are that the published calculation omitted the $1/2$ prefactor in Eq. (14) ($\mathrm{Var}(2H) = 4\,\mathrm{Var}(H) = 701.14 \Rightarrow 0.0701$ at $N = 10^4$) or used a different state in the degenerate AKLT ground space.
3. **Figure 5 (random observable measure)**: Exact check: Appendix C does not specify the exact
   sampling measure beyond traceless Hilbert–Schmidt-normalized two-qudit (and
   diagonal) observables. At $d = 17$, exact 2-design unbiasedness establishes the strict lower bound $\|\mathfrak{O}_0\|_{\mathrm{sh}}^2 \ge (D + 1)/D = 290/289 \approx 1.0035$ for every $k \ge 0$; our GUE traceless Hermitian draws give medians $1.022$–$1.061$ and our uniform random nontrivial diagonal projectors give maxima in `outputs/observables.npz`. Whereas the published Fig. 5(a) $k = 1, 2$ bars at $d = 17$ sit near $0.98$–$0.99$, below the exact 2-design bound.
4. **Figure 4 (y-axis ceiling)**: To match the published Figure 4 range
   ($0$–$5.4 \times 10^3$), default-scale panels use `ylim=(0, 5.4)`, which
   clips three high-end $d = 2$ markers at $N = 10{,}000$ in panels (d)–(f)
   (just as the published figure clips $d = 2$ outliers in panels (b) and (e)).
5. **Figure 6 (depolarized branch and upper-row scatter)**: Exact check: genuine Born sampling of
   $\rho = p\mathbb{I}/D + (1 - p)|\mathrm{GHZ}\rangle\langle\mathrm{GHZ}|$ at full depolarization ($p = 1$) has exact 2-design variance
   $\mathrm{Var}_{\mathbb{I}/D}[\hat{o}] = 1 - D^{-2}$,
   giving $\mathrm{SD} = \sqrt{(1 - D^{-2}) / 5000} \approx 0.0141$ (our runs measure $0.0135$–$0.0155$ across all $d, k$), and our 100-run empirical means in the upper row satisfy $\max |\hat{F} - F| < 0.0057$. By contrast, the published Fig. 6 lower-row curve drops to $\mathrm{SD} = 0$ at $p = 1$ and the published upper-row markers scatter by $\approx \pm 0.05$. Hypothesis: the published $\mathrm{SD}(p=1)=0$ behavior is consistent with substituting the exact expectation $1/D$ on the depolarizing branch rather than sampling outcomes from $\mathbb{I}/D$, and the $\approx \pm 0.05$ upper-row scatter is consistent with plotting single-run-scale spreads rather than 100-run means.
6. **AKLT open-chain boundary**: Open-boundary AKLT has a four-fold degenerate
   ground space. We pick the pure state with orthogonal virtual boundary states
   $|+x\rangle$ and $|+y\rangle$, which has $H|\psi\rangle = 0$ and exact bulk
   correlation $\frac{4}{3}(-3)^{-i}$ for every finite $n \ge 2$.

## Running

```bash
python reproductions/2025_qudit_shadow_estimation/main.py --scale test
python reproductions/2025_qudit_shadow_estimation/main.py
python reproductions/2025_qudit_shadow_estimation/verify.py
```

Measured wall-clock times (single CPU, double precision):

- `--scale test`: see `meta.yaml` (`test` entry).
- `--scale default`: `475 s` wall clock (`471.4 s` timed stages), `2147 MiB` peak RSS
  (`figure1`: 6.5 s, `figure3`: 78.0 s, `figure4`: 71.9 s, `figure5`: 288.5 s,
  `figure6`: 25.1 s, `plot`: 1.0 s).
