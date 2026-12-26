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
  the spin-exchange Hamiltonian is $7.53\times10^{-10}$ per site.
  The first point used 180 iterations and subsequent points used 90 each,
  warm-started at the preceding coupling. Every point reached the iteration cap.
- On kagome we start each $D$ independently. At $D=3$ we obtain
  $-0.453739601414$ after 130 iterations, within $2.2\times10^{-14}$ of ED.
  At $D=2$ we hit 1,350 iterations at $-0.453519395935$ compared with the
  published $-0.4519551985$. Our projected state remains $2.20\times10^{-4}$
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
| Random | $-0.607896\pm0.000271$ | $0.15332\pm0.00076$ |
| Sequential | $-0.607973\pm0.000332$ | $0.15233\pm0.00079$ |
| Liu et al., Table IV, $L=8$ | $-0.619019$ | $0.13503$ |

Uncertainties are the standard errors across 32 chain means at fixed optimized
parameters. Each chain contributes 320 sweeps. The horizontal axis pools the
chains, giving 10,240 sweeps per sampler. The inset enlarges the last three
quarters of the run. The two energy estimates differ by 0.000077, much less than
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
$6.14\times10^{-5}$ at 3 and $2.05\times10^{-11}$ at 8. At this small $8\times8$,
$D=2$ lattice the default denominator uses exact `PEPS.amplitude`; passing
`reference_chi` to `cutoff_errors` switches the denominator to a sequential
`BoundaryMPS.amplitude` reference (such as $D_{c1}=200$ at $32\times32$, $D=8$)
and `verify.py` checks both paths against each other. Individual errors need
not decrease monotonically. We omit panel (b).

## Representative scaling benchmarks

Isolated single-process CPU benchmarks (warmed medians, synchronized via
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
originally suggested 115,000–128,000 unbatched CPU hours and ~13 GiB working memory per chunk
sample (~36 GiB at `chunk=1`) due to unstreamed band environments. For
Fig. 11(a), the 4-configuration $32\times32$, $D=8$, $D_{c1}=200$ reference
extrapolates to 6.5–9.2 min on CPU (10–14 min with a $D_{c1}=16\dots128$ scan)
and ~2.6 GiB peak RSS. Remaining large-lattice component gaps are tracked in
[#142](https://github.com/tensorcircuit/TenCirLab/issues/142).

### Streamed estimator measurements

A separate four-core CPU test uses one checkerboard configuration, all
nearest-neighbour flips and independent site entries from
`np.random.default_rng(123).normal(size=model.nparams) / 8`. The table
times the second synchronized call to `jax.jit(boundary.estimators)` at
$D=8$, $D_c=24$ and one fit sweep. RSS is the process high-water mark.
These runs exclude Markov sampling and gradient reduction.

| Side | Storage | Parameter type | Seconds | Peak RSS (KiB) |
| ---: | --- | --- | ---: | ---: |
| 8 | All bands | complex128 | 24.63 | 4,277,860 |
| 8 | One band | complex128 | 28.63 | 602,784 |
| 8 | One band | float64 | 8.80 | 465,336 |
| 32 | One band | float64 | 104.14 | 1,233,800 |

At side 8 the complex scores and ratios agree elementwise with the original
implementation (maximum absolute difference zero). The timings were taken
on a shared host under variable load. The comparison supports the memory
reduction. It does not establish a throughput gain for the complex path.
### Real and complex boundary fits

`optimize` keeps complex contractions by default. Pass `real=True` for
real-valued bosonic contractions. For the same random tensors at side 8,
the maximum absolute score difference at cutoff 24 was 13.03. The table
compares all 112 nearest-neighbour flip ratios and the resulting local
energy per site on that one checkerboard. These are single configurations,
not estimates of the ground-state energy.

| Cutoff | Maximum ratio difference | Real local energy | Complex local energy |
| ---: | ---: | ---: | ---: |
| 24 | 11.74 | -0.908130 | -0.447456 |
| 48 | 104.96 | -0.633019 | 0.731896 |
| 64 | 3.46e-11 | 0.151597 | 0.151597 |
| 96 | 12.90 | -0.290609 | -0.467633 |

The discrepancy is sensitive to the fitted subspace. Increasing the cutoff
from 24 to 48 made it larger. The close agreement at 64 did not persist
at 96. After simple update on the
same lattice, the maximum differences in scores and ratios were 5.57e-13
and 2.59e-13 at cutoff 24, and 5.33e-15 and 1.05e-14 at cutoff 48.
Both dtypes gave local energy -0.776619 per site at both cutoffs. The
small untruncated test checks the score against exact differentiation
and the ratios against direct contractions.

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
| 8 | 5.03 | 28.49 | 13.40 | 1,493,224 |
| 32 | 12.64 | 379.24 | 365.87 | 2,039,004 |

This measures a two-sample step. The reference plots still use tied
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
$8.87\times10^{-7}$ per site and the maximum relative amplitude difference is
$5.42\times10^{-6}$ at the default scale.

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
