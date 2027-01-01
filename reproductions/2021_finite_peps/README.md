# Accurate simulation for finite projected entangled pair states in two dimensions

W.-Y. Liu, Y.-Z. Huang, S.-S. Gong and Z.-C. Gu,
[Phys. Rev. B **103**, 235155 (2021)](https://doi.org/10.1103/PhysRevB.103.235155).
Equation, figure and table numbers follow [arXiv:1908.09359v3](https://arxiv.org/pdf/1908.09359v3).

**Partial reproduction.** We obtain the eight triangular-lattice energies and the
$D=3$ kagome energy to high accuracy. We also compare the two Monte Carlo samplers
on the same square-lattice wavefunction. The square-lattice calculation uses smaller
virtual bonds and a restricted ansatz, and its energy is visibly above the paper's.

## Table III · Frustrated clusters

![Projected PEPS energies alongside the paper's PEPS and ED columns](outputs/table3.png)

All energies are per spin in units of $J_1=1$. The Hamiltonian is
$H=\sum_{ij}J_{ij}(X_iX_j+Y_iY_j+Z_iZ_j)/4$. The open $4\times4$ triangular
model has first-neighbor offsets $(1,0),(0,1),(1,1)$ and second-neighbor
offsets $(1,-1),(2,1),(1,2)$. The virtual links form a square grid as in
Fig. 7(a). The 12-site periodic kagome graph comprises $2\times2$ cells of three
spins with virtual links on the nearest-neighbor bonds.

The small systems permit a direct contraction with all physical legs open.
We sum exactly over the $S^z=0$ sector (12,870 and 924 states, respectively)
and evaluate the Rayleigh quotient using TenCirPauli's `U1Sector` and
`PauliOperator.restrict_charge`. We project the amplitudes onto even spin inversion
and, for the triangle, diagonal reflection and 180-degree rotation. $D$ describes
the tensors **before** projection. These projections can increase the effective
variational capacity. We optimize real site tensors with JAX reverse-mode
differentiation and L-BFGS-B, using seed 90. The published energies are used
only for comparison.

- At $D=8$ all eight triangular points are within $1.9\times10^{-6}$ of the
  six-decimal PEPS column. The largest excess over independently diagonalizing
  the spin-exchange Hamiltonian is $6.24\times10^{-10}$ per site.
  The first point used 180 iterations and subsequent points used 90 each,
  warm-started at the preceding coupling. Every point reached the iteration cap.
- On kagome we start each $D$ independently. At $D=3$ we obtain
  $-0.453739601414$ after 130 iterations, within $2.0\times10^{-14}$ of ED.
  At $D=2$ we hit 1,350 iterations at $-0.453512711060$ compared with the
  published $-0.4519551985$. Our projected state remains $2.27\times10^{-4}$
  above ED. The ansatz and optimizer differ, so this comparison does not
  establish a better optimum for the original ansatz. We omit $D=4$ through 8.

## Figures 1 and 2 · Square-lattice sampling and optimization

![Running energy versus pooled Monte Carlo sweeps, with a late-time zoom](outputs/figure1.png)

The state is a bosonic `PEPS` on an open $8\times8$ square at half filling.
Virtual bond dimension $D=2$ and boundary dimension $D_c=3$ replace the
paper's $D=8$ and $D_c=24$ in Fig. 1. The two samplers start from the same
32 chains after three global exchange sweeps and use distinct random streams.

| Method | Energy per site | Staggered $M^2$ |
| --- | ---: | ---: |
| Random | $-0.607875\pm0.000266$ | $0.15352\pm0.00074$ |
| Sequential | $-0.607973\pm0.000332$ | $0.15233\pm0.00079$ |
| Liu et al., Table IV, $L=8$ | $-0.619019$ | $0.13503$ |

Uncertainties are the standard errors across 32 chain means at fixed optimized
parameters. Each chain contributes 320 sweeps. The horizontal axis pools the
chains, giving 10,240 sweeps per sampler. The inset enlarges the last three
quarters of the run. The two energy estimates differ by 0.000098, much less than
their approximately 0.011 gap to the $D=8$ reference. The chain errors exclude
training variability, finite-$D$ bias and contraction errors.

- For Eq. (8), `exchange_sweep` chooses an antiparallel nearest-neighbor pair
  uniformly and attempts $N$ exchanges per sweep. If $K(s)$ counts eligible bonds,
  `exchange_metropolis` uses the acceptance ratio
  $|\psi(s')/\psi(s)|^2 K(s)/K(s')$. Both warmup and random proposals evaluate
  `BoundaryMPS.amplitude` rather than exact `PEPS.amplitude`, so the sampling
  path scales polynomially with lattice width.
- For Eq. (9), `BoundaryMPS.sweep` visits every horizontal and vertical bond
  once per sweep, reusing the environments of two adjacent rows. The boundary
  compression makes the sampling approximate. Both methods use `pauli_local`
  and `local_energy` with `BoundaryMPS.ratios` for the energy.
- We estimate $M^2=N^{-2}\sum_{ij}\eta_i\eta_j\langle\mathbf S_i\cdot\mathbf S_j\rangle$ with checkerboard sign $\eta_i$. Each sample includes
  every longitudinal pair, the on-site transverse term $1/(2N)$, and 16
  uniformly drawn up-down pairs with replacement. Half filling gives the
  transverse exchange average a prefactor of $1/4$. Their amplitude ratios
  also use `BoundaryMPS.amplitude`, keeping exact `PEPS.amplitude` solely as
  the small-system reference check in `verify.py` and `cutoff_errors`.

![Energy during the four-stage gradient schedule with the last 20 steps in the inset](outputs/figure2.png)

The $D=2$ tensors tie coefficients by coordination (corner, edge, bulk),
number of occupied virtual legs and whether two occupied legs are opposite.
For physical spin bit $s$, checkerboard bit $a$ and virtual count $k$, their
sign is $(-1)^{sa+(s+a)k}$. This incorporates Marshall signs and constrains
the wavefunction under global spin inversion. We omit a separate fit without
spin inversion. Each coordination starts with weights
$(1,0.40,0.09,0.04,0.01,0.09)$.

For the tied reproduction we use eight burn-in sweeps with `sample_sweeps` and one stochastic
reconfiguration step (`sr_solve`, shift 0.25, step 0.055) in place of the
paper's simple-update initialization. The following 170 updates use the
random sign-gradient rule in Eq. (10). `BoundaryMPS.estimators` computes
scores and amplitude ratios together, and `vmc.energy_gradient` streams the
energy-score covariance in chunks without forming a $P\times P$ metric matrix.
For independent site tensors, `optimize(..., tied=False)` initializes a
staggered product of $+x$ and $-x$ spinors with `simple_update.square_peps`.
The four imaginary-time steps 0.2, 0.1, 0.05 and 0.025 are our choice.
Each step applies $I-\tanh(\delta\tau/2)\,\mathrm{SWAP}$, proportional to
the Heisenberg imaginary-time gate, on the two horizontal and two vertical
bond colours. The bond weights are split equally between endpoints.
Each parameter receives an independent uniform step
multiplier. Step lengths 0.005, 0.002, 0.001 and 0.0005 last 25, 65, 60 and
20 iterations respectively.

Our first 10 and final 20 steps average $-0.60136$ and $-0.60693$.
With one sweep per chain per update the trace is noisier than Fig. 2, where
the authors used 45,000 sweeps per update on $32\times32$ at $D=8$.
The comparison tests the update rule and energy trend only.

## Figure 11(a) · Boundary compression

![Relative error in four amplitudes versus boundary dimension](outputs/figure11.png)

Four independent uniform configurations in the zero-magnetization sector
(seed 275) give a median relative amplitude error of 0.186 at $D_{c1}=1$,
$4.39\times10^{-5}$ at 3 and $2.05\times10^{-11}$ at 8. At this small $8\times8$,
$D=2$ lattice the default denominator uses exact `PEPS.amplitude`; passing
`reference_chi` to `cutoff_errors` switches the denominator to a sequential
`BoundaryMPS.amplitude` reference (such as $D_{c1}=200$ at $32\times32$, $D=8$)
and `verify.py` checks both paths against each other. Individual errors need
not decrease monotonically. We omit panel (b).

## Representative scaling benchmarks

Earlier single-process CPU benchmarks before exact boundary initialization
(warmed medians, synchronized via
`block_until_ready`, seed 42 real bosonic PEPS for Fig. 1 and Fig. 11(a),
independent `complex128` site tensors for Fig. 2):

| Benchmark | Representative point | Median time | Peak RSS |
| --- | --- | ---: | ---: |
| Fig. 1 sequential sweep | $8\times8$, $D=4/8$, $D_c=12/24$ | 0.0144 / 0.395 s | 0.38 / 0.45 GiB |
| Fig. 1 random boundary sweep | $8\times8$, $D=4/8$, $D_c=12/24$ | 0.146 / 3.702 s | 0.35 / 0.40 GiB |
| Fig. 1 local energy (`ratios`) | $8\times8$, $D=4/8$, $D_c=12/24$ | 0.0113 / 0.432 s | 0.42 / 1.12 GiB |
| Fig. 1 16-pair $M^2$ | $8\times8$, $D=4/8$, $D_c=12/24$ | 0.0344 / 0.462 s | 0.40 / 0.59 GiB |
| Fig. 2 full step (`chunk=1`) | $8\times8$, $D=4$, $D_c=12$, $P=21{,}632$ | 0.121 s/sample | 0.56 GiB |
| Fig. 2 full step (`chunk=1`) | $12\times12$, $D=4$, $D_c=12$, $P=56{,}448$ | 0.288 s/sample | 0.66 GiB |
| Fig. 2 full step (`chunk=1/2`) | $8\times8$, $D=8$, $D_c=24$, $P=320{,}000$ | 3.40 s/sample | 2.56 / 3.36 GiB |
| Fig. 11(a) 4-config reference | $8\times8$, $D=8$, $D_{c1}=64/96/128$ | 1.41 / 3.18 / 7.21 s | 0.45 / 0.55 / 0.56 GiB |

At $8\times8$, $D=8$, $D_c=24$, sequential sampling is $9.4\times$ faster than
random boundary-MPS proposals ($10.1\times$ at $D=4, D_c=12$). Over 160,000
sweeps on CPU, sweep plus local energy takes 36.8 h sequential and 183.7 h
random (57.3 h and 204.3 h when also evaluating 16-pair $M^2$ on every sweep).
For Fig. 2 ($32\times32$, $D=8$, $P=7{,}496{,}192$), scaling the original compiled
independent-parameter full step (`sweep` + `estimators` + `vmc.energy_gradient`)
suggested 115,000–128,000 unbatched CPU hours and ~13 GiB working memory per chunk
sample (~36 GiB at `chunk=1`) due to unstreamed band environments. For
Fig. 11(a), the 4-configuration $32\times32$, $D=8$, $D_{c1}=200$ reference
extrapolates to 6.5–9.2 min on CPU (10–14 min with a $D_{c1}=16\dots128$ scan)
and ~2.6 GiB peak RSS. Remaining large-lattice component gaps are tracked in
[#142](https://github.com/tensorcircuit/TenCirLab/issues/142).

### Boundary initialization and contraction checks

For a PEPS of bond dimension $D$, a boundary made of $r$ rows has a
representation of width at most $D^r$. Applying a width-$D_c$ QR fit to
a narrower product can fill the extra columns with an arbitrary basis
of the null space. Two fits can represent the same state and still seed
different subspaces on the first truncated row. We now contract the row
and the boundary directly while $D^r \le D_c$, pad the result with zeros,
then use the existing variational fit. Amplitudes, scores, flip ratios and
the sequential sampler share this rule. The largest directly fused bond
fits in $D_c$.

On the checkerboard of the $8\times8$ lattice, we used the same real
tensors in float64 and complex128, drawn with
`np.random.default_rng(123).normal(size=model.nparams) / 8`.
For $D=8$ and $D_c=128$, the first two rows have widths 8 and 64. Their
old normalized state overlaps were 1 to rounding. At rows 3 and 6 these
fell to 0.8203 and 0.1686. With exact initialization the overlap stays
within $10^{-14}$ of 1 over all six bottom rows.

The table compares all 112 nearest-neighbour flip ratios with one fit
sweep. The error is the maximum absolute difference between dtypes.
The local energy is for this single configuration. It can be very
sensitive to small band amplitudes.

| $D_c$ | Previous error | New error | New local energy per site |
| ---: | ---: | ---: | ---: |
| 24 | 11.74 | 8.14e-13 | -0.518396 |
| 48 | 104.96 | 1.09e-12 | -0.660168 |
| 64 | 3.46e-11 | 5.51e-12 | 0.151597 |
| 96 | 12.90 | 1.55e-11 | -0.158519 |
| 128 | 10.62 | 4.75e-9 | -3.547642 |

At cutoff 128, the relative two-norm difference was $1.83\times10^{-11}$.
The first band at $D_c=128$ had amplitude $-1.8863\times10^{-11}$.
An independent dense contraction through the eight rows gave
$7.6775\times10^{-8}$. Exchanging the first two spins in the bottom
row gave an amplitude ratio of 67.18 with one sweep, 0.289 with two
and $-0.02376$ by dense contraction. This stress test is unconverged.
For the same flip on the simple-update initial state, the dense ratio
was $-0.5295228364$. Relative errors were below $4\times10^{-14}$ at
cutoffs 24, 48 and 128. This checks a single configuration before
optimization.

**Check against exact contraction.** On $6\times6$ at $D=3$ with the
same seed and normalization $1/D$, $D_c=12$ fits the first two rows.
The relative two-norm error in all flip ratios on the checkerboard was
6.28% in the previous real fit and 13.06% in the new one. Two and four
fit sweeps reduced the latter to 5.65% and 4.26%. At $D_c=27$ the error
was below $10^{-12}$. Over 16 further uniform half-filled configurations
(seed 275), the one-sweep median was 7.46% before and 7.54% after the
change. The default remains one sweep. Agreement between dtypes does
not establish convergence in the cutoff.

### Streamed estimator measurements

For the $8\times8$ checkerboard above at $D_c=24$, the maximum absolute
score difference between dtypes fell from 13.03 to 7.12e-13.
`optimize` defaults to complex contraction and accepts `real=True` for
real bosonic inputs. We timed the second synchronized call to
`jax.jit(boundary.estimators)` on the same four shared CPU cores in
separate processes. These measurements exclude sampling and gradient
reduction. RSS is the process high-water mark.

| Initialization | Parameter type | Seconds | Peak RSS (KiB) |
| --- | --- | ---: | ---: |
| Variational from the edge | float64 | 5.93 | 453,248 |
| Exact while the product fits | float64 | 5.38 | 462,204 |
| Variational from the edge | complex128 | 31.11 | 608,696 |
| Exact while the product fits | complex128 | 27.76 | 614,328 |

A separate comparison before the initialization change isolated band
streaming. Complex scores and ratios matched the all-band implementation
elementwise. Peak RSS fell from 4,277,860 to 602,784 KiB on the same
lattice, with warm times of 24.63 and 28.63 s. Host load varied.

### Streamed sign-gradient step

The following float64 measurements include a sequential sweep on each of
two opposite checkerboards, all local ratios and scores, streamed
`vmc.energy_gradient` with chunk size one and a sign update. We ran two
synchronized calls with the same initial parameters, fresh random keys,
$D=8$, $D_c=24$ and four shared CPU cores. The first call includes
compilation. Peak process RSS includes initialization and, for side 8,
the preceding cutoff checks. Initialization is timed separately.

| Side | Simple update (s) | First step (s) | Warm step (s) | Peak RSS (KiB) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 4.35 | 29.33 | 19.50 | 1,455,208 |
| 32 | 15.31 | 336.22 | 304.75 | 2,030,808 |

The two-sample warm step gives $170 \times 45{,}000 \times 304.75 / (2 \times 3600) \simeq 324{,}000$ four-core wall hours for the streamed float64 path.
This assumes linear scaling at the same throughput, with no gain from
larger batches or additional workers. It excludes compilation and
initialization. The earlier 115,000–128,000 hour projection extrapolated
from smaller lattices with the unstreamed complex estimator.

The reference plots still use tied
parameters. The 170 updates of 45,000 sweeps, multiworker throughput
and the full cutoff-200 reference remain open in #142.

## Checks and scope

Run from this folder in the project environment with 64-bit JAX on CPU.

```sh
python main.py --scale test --out test_output
python verify.py --out test_output
python main.py --scale default
python verify.py
```

`verify.py` constructs each sparse Hamiltonian independently from diagonal
spin products and opposite-spin swaps. It compares `vmc.scores` with boundary
scores on $3\times3$, verifies `cutoff_errors(..., reference_chi=...)` against
exact-denominator errors, exercises an independent-tensor `optimize(..., tied=False)`
step with `vmc.energy_gradient` in both dtypes, and checks four sampled local energies and
amplitudes against exact contraction. The maximum local-energy difference is
$6.79\times10^{-7}$ per site and the maximum relative amplitude difference is
$1.97\times10^{-5}$ at the default scale.

A separate quadratic fit in $1/L$ to the **published** 11 whole-lattice rows of
Table IV gives $E_\infty=-0.669402$, $M_\infty^2=0.09266$ and
$M_\infty=0.3044$, compatible with Table I. This reanalysis uses the rounded
tabulated values. The only square size simulated at default scale is $L=8$.
The independent size scans, large frustrated square lattice and correlation
curves of Figs. 3–6 and Table II remain outside this calculation.

`outputs/observables.npz` holds the optimized tensors, sampled checks, update
history, acceptance rates, cluster energies and cutoff errors. The `series`
axes are sampler (random, sequential), sweep, chain and observable ($E,M^2$).
The metadata records runtime and the cost of increasing $D$.
