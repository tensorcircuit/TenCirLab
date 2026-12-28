# Quantum Complexity and Chaos in Many-Qudit Doped Clifford Circuits

Beatrice Magni and Xhek Turkeshi, [Quantum **9**, 1956 (2025)](https://doi.org/10.22331/q-2025-12-24-1956) · [arXiv:2506.02127v5](https://arxiv.org/abs/2506.02127v5) · [Authors' data and code](https://doi.org/10.5281/zenodo.17201805)

At odd prime dimension $d$, the density of generalized stabilizer entropy saturates near
$q_c=\log d/\log(d/2)$. The relative six-point out-of-time-order correlator (OTOC) approaches
one near $2q_c$. A circuit can therefore have nearly Haar-typical magic while its six-point
correlator still substantially exceeds the Haar value.

## Run

From this directory with TenCirLab installed, run

```bash
python main.py --scale test --out /tmp/doped-test
python verify.py --out /tmp/doped-test
python main.py --scale default
python verify.py
```

The default recomputes every published series. The small run keeps both analytical panels,
uses six sites for both replica circuits, and samples 512 two-qutrit circuits at five depths.
Only `verify.py` reads the published data. A cold test run took 73 s. The default took
4 min 57 s on four CPU cores with 1.42 GiB peak RSS, including compilation and plotting.

## Figure 1 · Generalized stabilizer entropy

![Global and local magic](outputs/figure1.png)

**Panel (a).** For $D=d^N$, use $M_\Omega=-\log\mathbb E[\zeta_\Omega]$ and
$m_\Omega=M_\Omega/N$. The diagonal overlap of a non-permutation three-replica
Clifford operator with its T conjugate gives $\mu=2/d$. Equation (20) then gives
the 15 curves on the authors' grid, $0\le q<3.1$ in steps of 0.001. The largest
absolute difference at 270 vector vertices of the original plot is below $10^{-7}$.

The numerical collapse uses `scaling.spline_collapse` with $N=8,16,32,64$,
$x=N(q-q_*)$ and $y=M_\Omega-N\log d$. Minimize the leave-one-size-out loss over
$q_*$ on a grid refined to 0.0002. This fits the analytic finite-size curves with
the scaling exponent fixed to one.

| $d$ | Predicted $q_c$ | Collapse $q_*$ | Predicted $2q_c$ |
| ---: | ---: | ---: | ---: |
| 3 | 2.70951 | 2.7096 | 5.41902 |
| 5 | 1.75647 | 1.7564 | 3.51294 |
| 11 | 1.40660 | 1.4066 | 2.81320 |

**Panel (b).** Initialize an open chain with independent uniformly twirled pairs.
Let $G$ be the one-site Gram matrix divided by $d^3$, and $K$ its T-conjugated
counterpart. Enumerate the eight stochastic Lagrangians at $d=3$ and build each
two-site transfer from the overlaps. In the coefficient basis the output labels coincide,

$$
|x,y\rangle\ \longmapsto\ \sum_z A_{zxy}|z,z\rangle,\qquad
A_{zxy}=\sum_w [(G\circ G)^{-1}]_{zw}\,B_{wx}B_{wy},
$$

where $\circ$ denotes the entrywise product, $B=G$ for a bare bond and $B=K$
for a doped bond. This makes the Schmidt split block diagonal in $z$.
`brickwork_mps.apply_copy_sweep` moves the canonical center and uses eight small
SVDs to select the largest $\chi$ singular values
over all blocks. `brickwork_mps.mps_overlap` contracts the result with the
$\Omega_3$ product boundary. An independent dense contraction checks the entire
six-site trace.

The order matters. The text writes $(T\otimes T)C$. The deposited transfer in
`Weing_Contracted_CliffDoped.csv` dresses both incoming legs, equivalent to
$C(T\otimes T)$ after pair preparation. With the latter convention the first
two six-site entropies are 0.597837 and 1.328440. Putting T after C gives
1.358751 at the second point. The solver constructs both transfer tensors from
the gates and uses the archived convention throughout.

| Architecture | $N$ | $\chi$ | Points | RMS error vs Zenodo | Max error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Brickwork | 6 | 64 | 15 | 0.00000257 | 0.00000457 |
| Brickwork | 10 | 96 | 25 | 0.0000211 | 0.0000472 |
| Brickwork | 18 | 128 | 45 | 0.00505 | 0.0296 |
| Staircase | 18 | 128 | 44 | 0.00448 | 0.0264 |

For injection number $s=1,2,\ldots$, the central pair receives two T gates every
other layer. The authors plot the odd layer index $q=(2s-1)/N$ for the circles
and evaluate the global dashed line at that coordinate. The staircase moves
the doped bond by one position per sweep and uses $q=2s/N$ for the triangles.
The first local value exceeds the global line by about 0.19. The two traces
follow similar growth and saturation despite that finite offset.

At $N=18$ the archived values reach 18.6764 at injection 28. The two calculations
give 18.64682 and 18.64999 there and approach the plateau smoothly. Increasing
$\chi$ from 96 to 128 changes the respective curves by at most $7.3\times10^{-5}$
and $3.2\times10^{-5}$. This truncation check is much smaller than the residual
at the plateau onset.

## Figure 2 · Relative six-point OTOC

![Haar-normalized OTOC](outputs/figure2.png)

These are evaluations of global-Clifford formulas. Panel (a) uses Eqs. (50–51).
Panel (b) uses the authors' $d=5$ expression in `plot_otoc.ipynb`. With $t=qN$ and
$\lambda_\pm=(2D^2\pm6D-5)/(5(D^2-1))$, the latter is

$$
1+\frac{D}{24}\left[(D^2-3D-10)\lambda_+^t-(D^2+3D-10)\lambda_-^t\right].
$$

The archived `plot_otoc.ipynb` ([Zenodo](https://doi.org/10.5281/zenodo.17201805))
switches to its large-$N$ approximation for $N=16, 20, 24$. This implementation
evaluates the exact two-eigenvalue expression at all sizes, factoring the
difference with hyperbolic functions so that nearly equal powers remain
distinguishable up to $N=24$ (on the stored grids for $N=16, 20, 24$, the
leading large-$D$ form $1 + D^2(t-1)(2/5)^t/4$ differs by at most
$5.4\times10^{-15}$ in $\log_{10}$ units). The horizontal
coordinate in both panels is the density $q$, starting at $2/N$ in steps of
0.01. The paper prints $N_T$ on panel (a). The reproduction labels it $N_T/N$ to
match the plotted values. The maximum discrepancy
across 199 extracted vertices is below $2\times10^{-7}$ in $\log_{10}$ units.

## Additional check · Qutrit antiflatness

![Physical circuits and orbit-averaged antiflatness](outputs/antiflatness.png)

The extra plot tests Eqs. (39) and (46). We evolve 8,192
independent two-site and 128 six-site brickwork circuits, with the Clifford layers
applied by `brickwork_layer`. Each injection applies two T gates together on the
central pair through TensorCircuit-NG's `QuditCircuit`, so the points use the physical
count $N_T=2s$. The dashed curves describe a circuit with an independent global
Clifford between successive single T gates, as in Eq. (12). Error bars show one
standard error from 256 bootstrap draws, resampling whole circuits jointly
across observables and depths.

Local Clifford factors randomize both sides of a two-site symplectic
representative. At $d=3$ the identity, swap, SUM, swapped SUM and invertible
mixed graph have weights $1,1,32,32,24$ out of 90. The common cubic gate
convention is converted to $T_3=Z^{1/3}$ by a diagonal Clifford. For each state,
Fourier transforms of shifted amplitude products give the Weyl expectations.
The qutrit third moment uses $P^{\otimes3}$ as embedded in Eq. (22). With
$z_3=\mathrm{Re}\sum_P\langle P\rangle^3/D$ and
$z_4=\sum_P|\langle P\rangle|^4/D$, the equal-cut orbit averages are

$$
\mathcal F=\frac{2(1+z_3-2z_4)}{(D+1)(D+3)},\qquad
\mathcal A=\frac{D-1}{2}\mathcal F .
$$

**Finite-size correction to panel (b).** The text following Eq. (22) prescribes
Eq. (20) with $\xi_3=-1/9$ for $z_4$. This gives the correct first injection,
but misses the coupling to $z_3$ at subsequent injections. For $D=3^N$ and
$t=N_T$, the four-replica transfer in Eqs. (17–18) gives

$$
z_4(t+1)=\frac{(5D^2-12D-9)z_4(t)+4D[z_3(t)+3]}{9(D^2-1)}.
$$

Starting from $z_3(0)=z_4(0)=1$, the dashed curves use Eq. (20) with
$\xi_3=0$ for $z_3$ and the solution

$$
z_4(t)=\frac{3+4z_3(t)+(D-1)\lambda_4^t}{D+6},\qquad
\lambda_4=\frac{5D^2-12D-9}{9(D^2-1)}.
$$

`verify.py` independently builds the Pauli sums in Eq. (22). Permuting the
input and output replicas groups the 80 operators into three classes represented
by $I,\Omega_{3,1},\Omega_4$. For one-site overlaps $g$ and their T-conjugated
values $\tilde g$, averaging over permutations gives $G=\langle g^N\rangle$
and $H=\langle g^{N-1}\tilde g\rangle$. Applying $HG^{-1}$ to $(1,z_3,z_4)^T$
checks both moments and both normalized orbit averages at every plotted count.

At $N=2$, two gates give $z_4=17/40$ instead of $0.42$.
At four gates the corrected global ratio
is $1.01805$, below the paired-injection estimate $1.02743\pm0.00186$.
The single exponential gives $1.03712$. The largest change in the six-site
ratio is $0.000286$. This correction affects only the extra global comparison.

For six sites the largest third-moment residual against the replica network
is 1.10 bootstrap standard errors or less. At two sites the final Clifford
twirls the entire system, allowing a direct check using $I_3-I_2^2$ and
$\mathrm{tr}(\rho_X^3)-\mathrm{tr}(\rho_X^2)^2$. The largest paired residuals
are 1.80 and 1.35 standard errors or less. At six sites the final layer is local.
The orbit formulas determine the plotted averages. The archive also retains
the direct measurements of the unrotated final states.

The two Haar-normalized antiflatness measures coincide. At six sites they
reach $0.9484\pm0.0092$ at four T gates and $1.0214\pm0.0008$ at eight. The
inset resolves this small overshoot. The few-gate crossover precedes the
extensive magic threshold. These data give no evidence of a separate sharp
antiflatness transition.

## Data and attribution

`outputs/observables.npz` contains the size grids, densities, critical estimates,
brickwork and staircase entropies, relative OTOCs and trajectory statistics.
Rows of `globalN` store $z_3,z_4,\mathcal F,\mathcal A$ for the single-gate
ensemble. Rows of `meanN` and `errorN` store the same four quantities for
brickwork circuits, the two direct measurements and their paired differences
from the orbit estimators. Seeds are $2025+N$. All calculations use double precision.

`reference/published.npz` contains the four plotted subsets of `magicAlt_N*.csv`
and `magicStair_N18.csv` from Magni and Turkeshi, plus the vertices of the
published vector paths converted into axis coordinates. The OTOC ordinates
are in base-ten logarithms. Both sources use CC BY 4.0.
[Zenodo archive](https://doi.org/10.5281/zenodo.17201805) · [Figure sources](https://arxiv.org/src/2506.02127v5) · [License](https://creativecommons.org/licenses/by/4.0/)
