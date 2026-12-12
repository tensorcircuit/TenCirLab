# Simulating Quantum Circuits with Arbitrary Local Noise Using Pauli Propagation

[Angrisani et al., PRX Quantum **7**, 020313 (2026)](https://doi.org/10.1103/fb28-wlv2) · [arXiv:2501.13101](https://arxiv.org/abs/2501.13101)

**Figures 3 and 4** ask how much error a classical simulation incurs by
discarding Pauli paths with large cumulative weight. On the periodic
$6\times6$ lattice the error falls rapidly with the cutoff. At $k=10$ the
zero-input mean square error (MSE) falls from about $2.26\times10^{-3}$
without noise to $2.98\times10^{-4}$ at $\gamma=0.1$ and $4.84\times10^{-4}$ at $p=0.1$.
All 72 Frobenius error estimates lie at or below the corresponding bounds.

![Figure 3. Amplitude damping on 36 qubits](outputs/figure3.png)

![Figure 4. Dephasing on 36 qubits](outputs/figure4.png)

**Figure 6** shows why a small truncation error can coexist with a nonzero
signal. At depth 30 the second moment on 60 sites is $0.00240$ without
noise and $0.06134$ at $\gamma=0.2$. The latter retains a centered variance
of $0.02134$. This finite-depth calculation tests the trend in the paper.
The complexity guarantees require assumptions on the gate ensemble.

![Figure 6. Second moment for four damping rates on 60 sites](outputs/figure6.png)

## Comparison to the journal figures

| Panel | Visible markers | Absolute RMS difference | Median relative difference |
| --- | ---: | ---: | ---: |
| 3(a) · Frobenius error | 36 | 3.27e-4 | 0.14% |
| 3(b) · Zero-input MSE | 20 | 6.62e-5 | 0.27% |
| 4(a) · Frobenius error | 36 | 1.07e-3 | 0.35% |
| 4(b) · Zero-input MSE | 21 | 2.08e-4 | 0.74% |
| 6 · Second moment | 120 | 2.06e-4 | 0.32% |

The reference archive contains marker centers extracted from the journal PDF
on pages 9, 10 and 43. We map their heights to the published ticks in linear
or log coordinates. The two MSE panels clip at $10^{-4}$. Missing markers
are NaN in the reference and excluded from comparisons. The simulation saves
all estimates, including those below the plot floor. Only `verify.py` reads
the archive.

The largest relative discrepancy is at $p=0.02$, $k=15$ in Figure 4(b).
Our estimate is $(1.0112\pm 0.0051)\times10^{-4}$ (one sampling standard
error), compared with $1.1661\times10^{-4}$ read from the paper, a difference
of 13.3%. An independent deterministic sum gives $1.01155\times10^{-4}$.
The simulation and deterministic result are within 0.08 standard errors of each
other. For context, the paper's own two plots of the identical noiseless
circuit ($\gamma=0$ in Figure 3 and $p=0$ in Figure 4) differ from each other
by 4.8% at $k=25$ in panel (a) ($1.406\times10^{-2}$ vs $1.473\times10^{-2}$,
exact $1.399\times10^{-2}$) and by 4.3% at $k=15$ in panel (b)
($1.525\times10^{-4}$ vs $1.460\times10^{-4}$, 7.3% below the exact
$1.576\times10^{-4}$). This scatter is consistent with finite Monte Carlo
sampling in the source plots, though the paper does not report the path count,
seed or sampling errors for Figures 3 and 4.

## Circuit and estimator

Start with a central $Z$ and propagate backwards through local noise, $R_X$,
$R_Z$ and nearest-neighbor $R_{ZZ}$ rotations. Every angle is independently
uniform over a full period. Each square block includes every horizontal
and vertical bond. Each chain block uses both alternating bond sets on a
ring. The square depth and precise schedule are reconstruction choices.
The exact path sum at four blocks gives noiseless tail masses of 0.81924,
0.49778 and 0.01399 at $k=5,10,25$, consistent with the two noiseless
series. Translation symmetry makes the origin immaterial.

* Use the path weight $W$ of Eq. (18), adding the number of nonidentity
  Paulis before every adjoint noise step. Retain $W\leq k$, following the
  prose next to Eq. (19), equivalent to using $k+1$ in its strict inequality.
  The instantaneous support cutoff in `low_weight_evolution` would discard different
  terms and would omit the identity created by amplitude damping.
* Build the single-site Heisenberg transfer with `tencirpauli.PropagationCircuit`.
  Its `amplitudedamping` channel maps $Z$ to $(1-\gamma)Z+\gamma I$ and contracts $X,Y$ by
  $\sqrt{1-\gamma}$. Set the `phasedamping` parameter to $4p(1-p)$ to
  realize the paper's coherence factor $1-2p$ in the plotted range.
* Sample squared transfer coefficients as in Supplemental Theorem A1.
  For each local column, retain its squared norm in the path mass and draw
  a branch with the normalized squared coefficients. Independent Pauli
  rotations split anticommuting strings equally between two branches.
  Two unsigned 64-bit words encode each string.
* The discarded mass estimates the mean squared normalized Frobenius error.
  Its part ending on $I/Z$ strings estimates the zero-input MSE. For every
  depth, the last noise and rotation block is averaged exactly for readout.
  `tencirlab.pauli_propagation.two_site_transfers` gives the two-site
  rotation moments. Each squared rotation transfer at $\pi/4$ equals its full-period average.
  Diagonal gates preserve the $I/Z$ sector so this readout factors over
  sites. Sample the block only to continue to later depths.
* The dashed bounds are $(1-\gamma+\gamma^2)^k$ and
  $[(1+(1-2p)^2)/2]^k$ from the figure captions. Figure 6 retains the
  published axis label “Variance”. Its markers match the second moment
  $\mathbb E[\langle Z\rangle^2]$ in Eqs. (A115–A116). With this final
  noise layer $\mathbb E[\langle Z\rangle]=\gamma$, so the centered
  variance subtracts $\gamma^2$. At depth one and $\gamma=0.2$ the two
  predictions are $0.36$ and $0.32$, respectively.

## Independent checks

`verify.py` compares two-qubit noisy circuits against `tc.DMCircuit` and resolves
all 16 Pauli strings by cumulative weight for three layers. For Figure 4
it also sums the four-block paths deterministically on the full lattice.
Given transverse support $X$, the diagonal rotations randomize the $Z$
bits on $X$ and its nearest neighbors. Enumerate the first three transverse
supports inside regions of 1, 5 and 13 sites, then sum the remaining
independent neighbor bits with a binomial distribution. All 72 dephasing
estimates, including those below the plot floor, agree within 2.66
sampling standard errors.

### Figure 5 diagnostic

The three targets above cover random circuits. As a separate check,
`verify.py` propagates the middle $Z$ on the open $11\times11$ Ising
lattice for three second-order Trotter steps with $\delta t=0.04$.
The first plotted marker has a single unit coefficient and is used as the
initial condition. We check all three subsequent markers for each noisy solid
curve. The table shows the third step.

| $\gamma$ | Published $\langle Z\rangle$ | Calculated $\langle Z\rangle$ | Published norm | Calculated norm |
| ---: | ---: | ---: | ---: | ---: |
| 0.20 | 0.943490 | 0.943488 | 0.701530 | 0.701554 |
| 0.10 | 0.926209 | 0.926211 | 0.775787 | 0.775803 |
| 0.05 | 0.916412 | 0.916409 | 0.868549 | 0.868564 |

Two conventions matter. The first step gives
$\gamma+(1-\gamma)\cos^4(2J\delta t)$. At $\gamma=0.2$ the printed
$J=3.004438$ gives 0.911902. Exchanging the field and coupling to
$h=3.004438$, $J=1$ gives 0.989814 against 0.989815 in panel (a).
Panel (b) labels a squared norm, while the first point after the initial
condition matches $\sqrt{(1-\gamma)^2+\gamma^2}=0.82462$.

We prune coefficients below $2^{-23}$ after each sublayer. The cumulative
weight at these three noise insertions is at most $1+5+13=19$, below the
$k=40$ cutoff. The first step gives 113 strings at every rate. Counts at
steps two and three differ by up to 8% from panel (c), with the precise
pruning schedule unknown. The long-time calculation with hundreds of millions
of retained strings and the cutoff sweep are outside this reproduction.

## Running

From this directory in the [repository environment](../../README.md), run

```bash
python main.py --scale default
python verify.py
python main.py --scale test
python verify.py --out test_output
```

The default uses four million paths per rate and channel for Figures 3 and
4, and the published one million per rate for Figure 6. The test retains all
sites and depths with 16,384 and 8,192 paths respectively. Both use seed
13101. Successive depths and cutoffs share paths within a curve.
[`observables.npz`](outputs/observables.npz) contains the estimates, their standard errors, the bounds
and the centered variance. The default took 74.9 s and 554 MiB peak RSS on
four CPU cores including compilation and plotting. The test took 21.6 s
and 532 MiB.
