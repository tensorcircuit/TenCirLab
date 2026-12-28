# Quantum Mpemba Effect in Random Circuits

Xhek Turkeshi, Pasquale Calabrese and Andrea De Luca,
[Phys. Rev. Lett. **135**, 040403 (2025)](https://doi.org/10.1103/5d6p-8d1b).
Figure numbers and plotting conventions follow [arXiv:2405.14514v2](https://arxiv.org/pdf/2405.14514v2).

**A more asymmetric initial state can restore charge symmetry sooner.**
In [Figure 1(a)](outputs/figure1.png), increasing the tilt from $0.4$ to
$1.2$ raises the initial asymmetry from $0.900$ to $1.894$. After 254
periods the corresponding values are $0.290$ and $0.000080$.
The tilted ferromagnet (TF) curves cross. For the tilted antiferromagnet
(TAF) the ordering persists in Figure 1(b) and [Figure S3](outputs/figureS3.png).

## Numerical comparisons

Each RMS difference compares independent calculations with the archive or
with the plotted coordinates described below. The figures contain only the
calculated curves, markers and fits.

| Target | Calculation | Comparison |
| --- | --- | --- |
| [1(a)](outputs/figure1.png) | Open chain, $N=512$, $N_A=16$, four tilts, 255 points each | RMS 0.00540, maximum 0.0168 |
| [1(b)](outputs/figure1.png) | Ring, $N=20$, $N_A=3$, 2,048 circuits | RMS 0.00257 quenched and 0.00287 annealed |
| [1(c)](outputs/figure1.png) | $N=256,512,1024$, all 128 published crossing times | RMS 2.03 periods, largest difference 8 at $N=1024,N_A=30$ (371 vs 379) |
| [1(d)](outputs/figure1.png) | $N=80$, central site, four tilts | Natural-log RMS 0.00991 over the 45 common samples per tilt |
| [3(a,b)](outputs/figure3.png) | $N=80$, two colors, seven tilts | Natural-log RMS 0.0101 over 83 points above the plot floor and 0.0452 over all 105 |
| [S2(a)](outputs/figureS2.png) | $N=12$, $N_A=3$, 562 four-level circuits | RMS 0.00925 in $\log_{10}$ asymmetry |
| [S2(b)](outputs/figureS2.png) | $N=128$, $N_A=8$, two colors | RMS 0.00779 in $\log_{10}$ asymmetry |
| [S2(c)](outputs/figureS2.png) | $N=8$, $N_A=2$, 1,024 four-level circuits | RMS 0.00256 |
| [S3](outputs/figureS3.png) | $N=256$, $N_A=2$, four TAF tilts | RMS 0.00227 |

A period consists of the odd bonds followed by the even bonds, with
zero-based site indices. The shifted layer of the qubit state-vector
calculation includes $(N-1,0)$. The four-level circuits and replica MPS
use open ends. We use the first $N_A$ sites. The initial state is plotted
at 1 in 1(a,d), 3, S2(a,c) and S3, and at 0 in 1(b) and S2(b).
The paper's Figure 2 is a schematic of the operator argument.

### How the crossing time scales

We count completed periods at the **left endpoint** of the first interval
where the initially lower curve overtakes the other. This recovers the
archive convention when applied to its Figure 1(a) traces. At $N_A=16$
the results are 151 and 95, compared with 151 and 94. For each angle
pair we fit $t_M=aN_A^2+bN_A+c$ on the largest available chain.

| Tilts | $N$ | $N_A$ | $a$ | $a$ fitted to archive | RMS of quadratic fit | RMS of linear fit |
| --- | --- | --- | --- | --- | --- | --- |
| 0.4, 0.6 | 1024 | 1–30 | 0.2413 | 0.2618 | 0.423 | 16.15 |
| 0.6, 0.8 | 512 | 1–27 | 0.2276 | 0.2436 | 0.361 | 12.33 |

These finite windows support quadratic growth. The fitted curvatures are
about 7–8% low. The positive linear terms matter on these sizes.

### What the circuits measure

Write $P=\mathrm{Tr}(\rho_A^2)$ and $D=\mathrm{Tr}(\rho_{A,Q}^2)$, where
charge dephasing removes entries between different subsystem charges.
The colored lines show $\mathbb E[\log(P/D)]$ and the black crosses show
$\log(\mathbb E[P]/\mathbb E[D])$, following the captions. In 1(b) the
archived plotting notebook assigns the line and marker in the opposite
order. We compare by the definition of each average. The maximum
separation of the two computed means in that panel is 0.0240.

Each independent draw supplies the same gates for all three tilts.
The simulation uses complex64 amplitudes and float64 reductions across
circuits. The archive of results includes the two purities for every draw,
as well as standard errors from 256 paired bootstrap resamples via
`tencirlab.scaling.bootstrap_resample`. The largest bootstrap errors in
1(b), S2(a) and S2(c) are 0.00428, 0.00268 and 0.00208. At the final S2(c)
point the difference between tilts 1.2 and 0.8 is
$-1.54\times10^{-5}$ with paired standard error $8.24\times10^{-6}$.
This single reversal is too small to establish a systematic crossing.
As an independent check of the boundary and gate conventions, the six
one-period annealed averages in S2(a,c) agree with separate two-copy
calculations on the same open chains within 2.2 bootstrap standard errors.

`charge_haar_gates` draws Haar blocks of dimensions $q^2,2q^2,q^2$ for
the charge of two spins, with local basis index $q\,s+c$ for spin $s$
and color $c$. `brickwork_layer` applies them to all three tilts at once,
with local dimension $2q$. For $q=1$ it evolves all sectors together. A separate
six-site check decomposes each gate into two diagonal gates and an iSWAP,
runs all seven `tc.U1Circuit` sectors and adds their amplitudes coherently.
The largest error against direct tensor multiplication is $2.3\times10^{-16}$
or less. A single total-charge sector would remove the coherence
we want to measure. In the charge-three sector, `sector_renyi_entropies`
gives 1.356314 for the conditional half-chain entropy, checked against a
Schmidt decomposition. This conditional entropy is a control observable.

### Replica calculation and precision

The two-copy Haar projector is the orthogonal projector onto the span
of direct and exchanged replica pairings at each pair of spin charges.
The effective local dimension is 6 for $q=1$ and 8 for $q=2$.
For the TF state a diagonal charge weight balances the input against
the trace bra. This commutes with the projector. A discrete Fourier
average over one more phase than the maximum string length selects
equal subsystem charges exactly. `brickwork_string_overlaps` reuses
the environments of every boundary string and divides by the
all-background overlap to remove the common scale.

The MPS uses float64 and fixed bond dimensions. The paper uses an adaptive
$10^{-15}$ SVD cutoff. The TF runs use $\chi=16$. An independent $N=96$,
$N_A=16$ check increasing $\chi$ from 16 to 22 moved the two crossings from
151 and 95 to 149 and 93. The largest RMS change over the first 255 samples
was 0.00531 across the three tilts. For S3, increasing $\chi$ from 16 to
32 reduced RMS against the figure from 0.00710 to 0.00227. We retain 32.

For the central spin-raising signal we follow the plotted data. The
orthonormal operator basis in the text uses $S^+=(X+iY)/\sqrt{2}$,
giving $\sin^2(\theta)/2$ initially and a $\theta^2/2$ prefactor in Eq. (5).
The Figure 1(d) archive uses $(X+iY)/2$, halving the squared signal.
For Figure 3 the two-copy probe in the color-pairing subspace has
initial value $\sin^2(\theta)/(4q)$, as in the archive. The extra $1/q$
at the initial point comes from projecting the probe onto that subspace.
The unprojected spin-only initial expectation is independent of color.

Figure 1(d) uses $\chi=20$. The dashed curves fit $(\theta^2/4)\exp(-r\sqrt{t})$ to the last 11
samples in the original signal, giving $r=0.0613,0.2408,0.5319,0.9351$
in increasing tilt order. With two colors, Figure 3 uses $\chi=24$
through $\theta=0.2$, 36 for $0.4,0.6$ and 48 for $0.8$. At the largest
tilt $\chi=36$ gave negative values below the visible range. At 48
all 15 values are positive. Log slopes over $t=7,\dots,11$ range from
$-1.05$ to $-1.07$ for the four small tilts and from $-1.13$ to $-1.37$
for the larger tilts. Finite time and truncation limit the accuracy of
the smallest signals.

## Running and checking

Run from this directory with TenCirLab installed.

```bash
python main.py --scale test
python verify.py --out test_output
python main.py
python verify.py
```

`main.py` runs the stages in sequence. The saved default results were
computed in independent batches on four shared CPU cores for the MPS and
one GPU for the physical circuits, then combined by the same estimators
and plotting code. The CPU stages overlapped over about 24 min. The
GPU job took 18 min 17 s including compilation, with peak JAX allocation
1.53 GiB. See [meta.yaml](meta.yaml) for batch timings. `--scale paper`
increases the sampled counts to 10,000, 1,000 and 10,000 while keeping
the same bond dimensions. S2(a) explicitly gives 1,000, while the
supplement's general methods section gives at least 10,000. The measured
throughput implies about 44 min of GPU sampling for those counts.

For the sequential command, summing the measured durations of the
retained MPS traces gives 6,332 s (about 106 min). These include time
spent sharing cores. Allowing another 1–2 min for calibration, reduction
and plots gives estimates of about 2 h 5 min for the default command and
2 h 32 min for the paper command, including sampling. These estimates
use the same fixed bond dimensions. The test scale uses four-site physical
circuits and a four-site sector check to reduce compilation time.

## Reference data

Only `verify.py` reads [published.npz](reference/published.npz).
The main-figure arrays are adapted from Xhek Turkeshi,
[Data and Code for “Quantum Mpemba Effect in Random Circuits”](https://doi.org/10.5281/zenodo.15710877)
(2025), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We selected the plotted angles and windows, differenced the entropy
columns in `TN_TF_N512NA16.csv` and used `P_AQ` and `EA - EAQ` in
`ED_TAF_N20NA3.csv`. The five crossing arrays come from
`delta_theta0406.csv` and `delta_theta0608.csv`. The operator signals
come from `TN_OS_N80.csv` and `TN_OS2_N80.csv`.

For the supplement we digitized the centers of unobscured colored lines
on pages 15–16 of the linked preprint. S2(a,c) use 9 and 4 midpoints per
tilt to avoid the crosses, interpolating in the plotted coordinates.
S2(b) uses 19 integer times per tilt and S3 uses the first 12 samples
per tilt. These are approximate figure readings. No reference enters
the simulation, fits or rendering.
