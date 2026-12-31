# Nonstabilizerness and error resilience in noisy quantum circuits

Fabian Ballar Trigueros and José Antonio Marín Guzmán, *Physical Review Letters* **136**, 240602 (2026). This entry follows version 3, in which the main figures differ from the first preprint. [Paper](https://arxiv.org/abs/2506.18976v3) · [Journal](https://doi.org/10.1103/cbjz-x45n) · [Authors' data](https://doi.org/10.5281/zenodo.15688890)

## Protocol

The code encodes $k=N/2$ logical qubits and $N-k$ ancillas, all initialized to zero, with $4N$ alternating layers. Odd layers contain independent, uniform single-qubit Cliffords. Even layers apply $\exp(-i\pi XX/4)$ to uniformly shuffled disjoint pairs. Each physical qubit then undergoes amplitude damping of strength $p$ followed by $R_z(\alpha)$. The inverse encoder and projection of the ancillas onto zero yield a logical state and a syndrome probability. Each curve reuses a seeded set of encoders across noise strengths. Error bars are one standard error across independent encoders.

TensorCircuit-NG supplies the Clifford tableaus, Kraus maps, single-qubit density matrices and pure-state stabilizer Rényi entropy. The transfer map preserves the physical $X$ mask. Grouping paths by this mask avoids constructing a density matrix for each encoder. Identical coherent rotations give a polynomial in the flip mask and Pauli weight. Seeded complex128 tests at $N=4,6,8$ compare an independent dense encoder, noisy density matrix and ancilla projection with the syndrome probability, every conditional logical Pauli expectation and the coherent amplitudes, at absolute tolerance $2\times10^{-12}$. [Dense-circuit tests](../../tests/test_stabilizer_codes.py)

The robustness $\mathcal R$ is the signed stabilizer-decomposition norm of each normalized logical state. We average over encoders whose postselection succeeds and archive the count at each strength. One logical qubit uses the Bloch octahedron, and two or three use a full linear program. At larger sizes a conserved Pauli, when present, labels two orthogonal blocks. Measuring that Pauli preserves each block, and mixing their optimal stabilizer decompositions attains the probability-weighted sum of their norms.

For a general state, a restricted linear program supplies an upper bound. Walsh–Hadamard transforms find violated constraints in fixed-size tiles, and a complete scan certifies a new feasible witness. An existing feasible lower bound can also close the gap. The simplex path reuses its basis within each noise sweep, with an absolute gap tolerance of $2\times10^{-6}$. The four-qubit regression test compares this method with a full primal LP over 36,720 stabilizers on a seeded mixed state. The test generates its vertices from the Clifford orbit of the all-zero state using Stim. [Column generation](https://doi.org/10.22331/q-2024-09-05-1461) · [Robustness tests](../../tests/test_magic.py)

A single-qubit depolarizing control in the verifier uses the same three inputs. Its robustness is $\max(1,(1-p)\lVert\mathbf r\rVert_1)$ throughout the sweep. For any system size, convexity bounds the robustness after global depolarization by $(1-p)\mathcal R(\rho)+p$.

## Figure comparisons

| Panel | Simulation and comparison |
| --- | --- |
| 1(B), decoding fidelity | Independent $N=8,10,12$ Clifford ensembles on all 21 published strengths. Lines show Eq. (3), including $N=20,100$ and the infinite-size step at $p_c=2^{7/4}-2^{3/2}$. The archive also stores the success-weighted mean to compare with the annealed formula. RMS differences from Zenodo are 0.00329, 0.00286 and 0.00255, respectively. The success-weighted estimator differs from Eq. (3) by at most 0.00120 RMS. |
| 1(C), pure damping | Exact per-encoder robustness at $N=4,6,8$. The peak sampled robustness decreases from $1.1214\pm0.0064$ to $1.1111\pm0.0071$ and $1.0924\pm0.0242$. The $N=8$ curve has RMS difference 0.00859 from the authors' values. That curve uses 16 encoders, so the peak position and the size dependence have sizeable sampling uncertainty. |
| 2(A,B), local generation and fidelity boundary | The $\lvert+\rangle$ input attains $\mathcal R=1.25$ at $p=0.75$, the phase state $\lvert H\rangle$ attains $1.50$ at $p=0.5$, and $\lvert0\rangle$ remains at one. The three sampled traces agree with Zenodo. The phase boundary solves $2-p+2\sqrt{1-p}\cos\alpha=2^{1+r}$ at $r=1/2$. |
| 2(C), competing noise | At $\alpha=1.3$, local damping suppresses logical magic even on the error-vulnerable side of the fidelity boundary. The $N=6,8$ curves have RMS differences 0.00666 and 0.02198 from the published traces. For $N=8$ the robustness goes from $2.209\pm0.080$ at $p=0$ to $1.059\pm0.015$ at $p=0.5$. |
| 3(A), concentration under damping | Four sizes $N=6,8,10,12$, each at the 20 published strengths. The plot shows the mean squared Hilbert–Schmidt distance. The numerical archive also includes the mean of $D=\Vert \tilde\rho_U-\bar\rho\Vert _2$ specified by the caption. For the four sizes in ascending order the squared-distance RMS differences from the published artwork are 0.00316, 0.00178, 0.00161 and 0.00045. For the mean distance specified by the paper they are 0.1643, 0.1509, 0.1372 and 0.1248. |
| 3(B,C), coherent contrast | The logical density matrix remains pure for each successful encoder. Panel B uses $N=6,8,10,12,14,16$. The five unlabeled traces in C match $N=8,10,12,14,16$ in order of peak height. The entropy uses natural logarithms as in Eq. (7). RMS differences range from 0.00140 to 0.00889 for distance and from 0.00675 to 0.01249 for entropy. |
| 4, heralded preparation | A two-qubit TCNG circuit prepares a Bell pair, postselects the no-jump Kraus outcome on the system and measures that qubit in the $X$ basis. Applying $Z^b$ to the ancilla gives the same pure state in both branches. Its stabilizer Rényi entropy peaks at $\ln(4/3)=0.287682$ at $p=2(\sqrt{2}-1)=0.828427$. The success probability there is $2-\sqrt{2}=0.585786$. The entropy curve agrees with the 200 published vector vertices to RMS $6.51\times10^{-6}$. |

The Fig. 4 inset in the source artwork labels the feedback gate $X^b$. The manuscript describes a Pauli-$Z$ phase correction. Both simulated measurement branches give $(|0\rangle+\sqrt{1-p}|1\rangle)/\sqrt{2-p}$ after $Z^b$, which is the correction shown here.

For the Fig. 2(C) inset the printed axis reads $\ln\mathcal R/N$. On all 32 shared interior vertices, the main-panel data predict the inset with RMS $1.10\times10^{-5}$ using $\ln\mathcal R/k$ and $0.05475$ using $\ln\mathcal R/N$. Our inset labels $k=N/2$ and shades one standard error. For $N=6$ and 8 the two adjacent points bracketing the apparent crossing at $p\approx0.215$ differ by less than one combined standard error. The simulation does not resolve this crossing or establish a thermodynamic magic threshold.

## Reference data and cost

The calculation and figures run from scratch. Only the verifier reads the compact reference archive. The authors' CC BY 4.0 Zenodo deposit supplies the numerical tables (archive paths below). The v3 source artwork supplies the revised panels absent from the deposit. The plotted markers in this reproduction are independent simulations.

| Reference keys | External data |
| --- | --- |
| `fidelity`, `rom`, `local` | Zenodo 15688890, `Fidelity_ED.csv`, `Rom_AD.csv` and `AD_traces.csv`. The archived column `T` is the phase state labelled $H$ in v3. |
| `mixed`, `mixed_inset` | Vector line vertices from `Images/Fig3_v3.pdf` in the arXiv v3 source, calibrated on the tick marks. The main panel has $p=0,0.05,\ldots,0.95$. The inset comparison uses the shared $0.10$ through $0.45$ vertices. |
| `hs_ad`, `hs_coherent`, `sre` | The v3 source figure `Images/Concent_Bound.pdf`. Straight segments spanning more than one published grid interval are linearly sampled on that grid. |
| `heralded` | The 200 blue curve vertices of `Images/Disitll_AD.pdf` from the same source, calibrated against the published $p$ and entropy ticks. |

Two four-core default runs returned identical values for all 50 archived arrays in 9 min 4 s and 10 min 1 s. The archived run peaked at 2.30 GiB summed RSS across the parent and workers, including shared pages. The two robustness cuts took 1 min 2 s, 4 min 19 s and 1 min 54 s at $N=4,6,8$. Across both runs the $N=8$ stage took 103–114 s for 16 encoders. Scaling this stage to 1,000 encoders gives 1.8–2.0 four-core wall hours for both cuts. A matched run of two encoders at five strengths over both cuts took 19.6 s with the revised solver and 68.5 s with the previous solver on the same four cores and software versions. Peak process RSS was 450 MiB and 439 MiB respectively. Their largest absolute difference was $1.02\times10^{-10}$. On the revised solver alone, clearing HiGHS solver state before every solve took 33.2–36.8 s, versus 16.3–18.1 s with reuse, across two runs in opposite orders. The results agreed within $6.51\times10^{-10}$. [Decision 0014](../../docs/records/decisions/0014-incremental-highs.md)

The test scale includes two independent $N=8$ encoders at five strengths on each cut and took 45 s with 516 MiB peak process RSS.

Figure 1(C) specifies 1,000/500/300 encoders at $N=8,10,12$ on 21 strengths, including two stabilizer endpoints. Figure 2(C) adds $N=6,8,10,12$ at $\alpha=1.3$ on 20 strengths, including the coherent endpoint, where the published $N=12$ robustness reaches 3.84. Its caption gives no ensemble counts. Using the Fig. 1(C) counts at their shared sizes is an extrapolation assumption.

In the initial benchmark, a complete warm pricing pass took 0.0024, 0.087 and 14.1 s on four CPU cores at $k=4,5,6$. At $k=6$ the 2.27 MiB lookup tables cover 315,057,600 stabilizers and the process peaked at 456 MiB. Four simultaneous pricing workers sharing four cores used 1.72 GiB summed RSS, including shared pages. As a unit-cost illustration, 300 encoders at 39 strengths times one unsplit pass of 14.1 s gives 46 four-core wall hours. A solver can need several passes or avoid them by symmetry. This arithmetic alone cannot predict the elapsed time of the ensemble.

| Physical qubits | Encoder index | $(p,\alpha)$ | Certified $\mathcal R$ | Timing |
| --- | --- | --- | --- | --- |
| 10 | 0 | $(0.5,0)$, $(0,1.3)$, $(0.5,1.3)$ | 1.063178, 3.163217, 1.011178 | Complete five-logical-qubit solves with a conserved Pauli. |
| 12 | 2 | $(0.5,0)$ | 1.061122 | 5.63 s solving, 7.08 s including encoder and solver setup. |
| 12 | 2 | $(0.5,1.3)$ | 1.047808 | 11.54 s solving, 12.47 s including setup. |
| 12 | 0 | $(0.5,0)$, $(0,1.3)$ | Open, 4.524479 | The initial runs timed out after 240 and 180 s (502 MiB peak RSS). The real-frame solver below now certifies the second point in 23.31 s. |

An independent check reconstructed the six-qubit density matrix and diagonalized two commuting Pauli flags. In each of the four sectors we solved the full signed primal over all 36,720 four-qubit stabilizers generated by a Clifford orbit. The resulting primal–dual gaps at $p=0.5$ were $8.4\times10^{-12}$ or less for damping and $1.16\times10^{-9}$ or less for competing noise. Both primal optima agreed with the single-point solver values to $5\times10^{-11}$.

At $N=12$, encoder 2 splits into four four-qubit sectors at $p=0.5$. Complete 21-strength sweeps on both cuts took 43.94 s and 467 MiB peak RSS at $N=10$ (seed 0), and 87.16 s and 497 MiB at $N=12$ (seed 2), including one extra stabilizer endpoint on the competing-noise cut. If all 500 or 300 encoders cost as much as those symmetry-reduced examples, the two cuts would take 6.1 or 7.3 four-core wall hours at the respective sizes. At $p=0.5$ we checked both cuts for all 300 seeded $N=12$ encoders. At each cut 52 reduced to blocks of at most four logical qubits, 103 needed blocks of up to five, and 145 had no conserved Pauli. These early timings apply only to the tested encoders and algorithm. The paper-scale ensemble runtime and GPU cost remain open. [Five- and six-logical-qubit solver work](https://github.com/tensorcircuit/TenCirLab/issues/99)

To repeat the two timed sweeps, call `configure()` followed by `magic_chunk((n, [seed], np.linspace(0, 1, 21)))` from the reproduction's `main` module for the $(N,\mathrm{seed})$ values $(10,0)$ and $(12,2)$. Sweep times cover encoder generation, postselection and all LP solves, with Python imports excluded.

Run from the repository root with the project installed.

~~~sh
python reproductions/2026_noisy_circuit_magic/main.py
python reproductions/2026_noisy_circuit_magic/verify.py
~~~

### Certified sweeps at larger sizes

The optional pilot for [#99](https://github.com/tensorcircuit/TenCirLab/issues/99) takes the same predeclared encoder indices 0, 1 and 2 for each size and both cuts. This includes the difficult unsplit $N=12$ encoder 0 and the reduced encoder 2. The default and test scales do not run the pilot.

~~~sh
for n in 10 12
do
    python reproductions/2026_noisy_circuit_magic/main.py --ensemble "$n" --count 3 --seconds 35
    python reproductions/2026_noisy_circuit_magic/verify.py --ensemble "$n"
done
~~~

The simplex solver reuses its basis along a cut and resets between encoders. Pure damping uses 21 strengths including the two endpoints. The competing channel uses the 20 published strengths through 0.95. Each encoder and cut has its own solver deadline. The remaining budget is passed to the incremental HiGHS master on each solve, accounting for its cumulative run time. Pricing tiles, compilation and the small-sector LPs can still overrun the deadline. The first timed-out point is marked in `censored`, and later eligible points on that sweep remain unattempted. The agreement checks compare only strengths with a complete eligible sample.

The separate `ensemble_output` directory holds raw moments and witnesses by seed, postselection probabilities (the identity sum divided by $2^{N/2}$), lower and upper bounds, retained counts, sample means, standard errors, and solver, master and pricing seconds. The process RSS high-water mark is cumulative (KiB on Linux). The largest LP block records the actual logical width after symmetry reduction. A zero-probability postselection contributes no conditional state. One unfinished eligible solve suppresses both the mean and the error at that strength. With fewer than two retained encoders the error is undefined.

Verification reconstructs every witness objective, checks the gaps and recomputes the ensemble statistics. For the two pure-damping samples below it also projects the state and the witness into their conserved Z sectors. Each sector is four qubits. An independent Clifford orbit gives 36,720 stabilizers per sector. We check all witness overlaps, solve a primal LP on nearly tight signed columns and charge any residual Pauli coefficients their full absolute sum. This gives an independent upper bound, since each normalized Pauli admits a unit-cost signed stabilizer decomposition. The tests also solve the full four-qubit primal for a generic mixed state.

| $N$ | Encoder | $p$ | Conserved Z masks | Independent lower | Independent upper |
| ---: | ---: | ---: | --- | ---: | ---: |
| 10 | 0 | 0.5 | 18 | 1.063177537230 | 1.063177537240 |
| 12 | 2 | 0.5 | 2, 60 | 1.061122102037 | 1.061122102275 |

#### A certificate without a symmetry reduction

Before starting the restricted LP, try to pay for each off-diagonal entry of $\rho$ using two-term stabilizers $(|i\rangle+u|j\rangle)/\sqrt{2}$ with $u\in\{1,-1,i,-i\}$. The real and imaginary parts require total weight $2(|\Re\rho_{ji}|+|\Im\rho_{ji}|)$ for each unordered pair. A signed sum of basis states accounts for the residual diagonal.

For a lower bound, select the strongest real or imaginary coherence relative to one endpoint population. Use $W=I-2|i\rangle\langle i|+u|j\rangle\langle i|+\bar u|i\rangle\langle j|$ with the matching phase. A stabilizer has equal probabilities on its support. When both indices are present the expectation lies between $1-4/s$ and $1$ for support size $s\ge2$. With either index absent only the diagonal contributes. This proves dual feasibility. The solver accepts a certificate at an absolute gap of at most $2\times10^{-6}$.

For the unsplit $N=12$ encoder 0 at $p=0.05$ on the pure cut, the interval was $[1.000003993149,1.000004392948]$. An additional full pricing pass over 315,057,600 stabilizers found maximum absolute witness overlap 1 in 14.59 s. The shortcut applies only when both bounds agree to tolerance.

#### Four-qubit blocks without an exact symmetry

For a near-stabilizer state with five or more logical qubits, the solver can keep four independent X masks and partition the basis into cosets of their span. It prioritizes coherences that consume more than the available diagonal population in the pair decomposition. The extra LP is attempted only if that decomposition has at most 0.5% negative weight and the full master has not started.

* **Lower bound.** Each coset is an outcome of measuring commuting Z operators. A projected stabilizer is either zero or proportional to a stabilizer on four qubits. The direct sum of the block witnesses is therefore feasible. Its objective uses the original state.
* **Upper bound.** Pay for cross-block entries with the two-term states above. Subtract their diagonal contributions before solving each signed block LP. A residual block may have negative populations, so the normalized-state shortcuts do not apply. Sum the block bounds and the cost of the pairs. The same absolute gap of $2\times10^{-6}$ determines acceptance. Wider intervals go on to the symmetry reduction or full LP.

For the first five block certificates we also scanned the full five- or six-qubit stabilizer set. The largest absolute witness overlap was within $10^{-14}$ of 1. The verification script independently constructs four-qubit atoms by Clifford orbits and pays for cross-sector terms directly in the density matrix. For the unsplit $N=12$ encoder 0 at $p=0.10$, it obtained $[1.000034453088,1.000035359813]$.

#### Restricted master in the computational basis

For the simplex path at five or more logical qubits, a sparse linear map converts Pauli moments into populations and twice the real and imaginary off-diagonal components. In these coordinates a two-term stabilizer has only three nonzero entries. The master starts with all such rows. A diagonal unit vector is a computational-basis state, and a coherence unit vector is half the difference of two opposite-phase stabilizer states. Each coordinate therefore has a signed decomposition of unit cost.

For the upper bound, sum the absolute row multipliers and charge the residual its full coordinate one-norm. Half the difference of the two reduced costs recovers each residual component because the common penalty cancels. The common objective scale is removed from both terms. For the lower bound, keep the best feasible witness from the four-qubit blocks. When a block has a large gap, optimize its witness on the original block while reusing the shifted LP basis. The unrestricted master tries violated constraints on supports of size at most four first. A new unrestricted witness must still pass the complete stabilizer scan. A previously feasible witness can close the gap without another full scan.

#### Dense signed master

At five logical qubits, a dense Pauli vector can make each simplex reoptimization expensive. The interior-point solver adds cuts **between Newton steps**. For the active stabilizer rows $A$, it maximizes $p^T w$ subject to $-1\le Aw\le1$, with $p$ the conditional Pauli moments. A Mehrotra predictor and corrector share one Cholesky factor of the weighted normal matrix. JAX scores each trial witness against stabilizers in tiles. The host LP adds up to 512 violated rows, shortens steps that cross many constraints, and drops inactive rows. It starts with the 4,096 largest absolute overlaps. Dense five-qubit pricing covers all 2,423,520 stabilizers. The sparse coherence master remains useful for weak damping.

The row multipliers give signed weights $x$. A weighted least-squares correction reduces the final residual. The primal bound charges $\lVert x\rVert_1+\lVert p-A^T x\rVert_1$, since a normalized Pauli is a signed mixture of stabilizer eigenstates of unit total cost. The lower bound divides the witness by the maximum absolute overlap whenever it exceeds 1. A shortened step cannot certify a witness until it is priced again. Only a gap at most $2\times10^{-6}$ passes. After a stall or the iteration limit the simplex master can use the remaining time. The limit is 128 steps, or 320 for an unrestricted five-qubit master.

For five qubits a small barrier parameter can coexist with a poor primal residual. After 128 steps we try one primal LP on rows with absolute overlap above 0.998 if the barrier parameter falls below $10^{-11}$, a full scan supplies a feasible witness and the gap still exceeds tolerance. Waiting for the usual step budget lets easier cases converge directly. On encoder 1 at $p=0.65$, invoking this LP early took 132.69 s for the point. Delaying it reduced that time to 12.36 s. Each row takes the sign of its overlap. Adding positive and negative coordinate vectors lets the LP pay for missing directions. Subtracting the witness from the objective changes it by a constant under the equality constraint. The solver scales the right-hand side by $10^5$, rescales the weights and charges the actual residual against the original moments. The reduced LP alone cannot establish feasibility of the witness.

#### Unrestricted six-qubit master

A dense complex state with no conserved Pauli can require all 4,096 witness coordinates. The early Newton directions use up to 30 iterations of conjugate gradients with diagonal preconditioning. This applies the weighted normal matrix through two sparse products. The predictor and corrector switch to a shared Cholesky factor as the complementarity decreases. Only the final primal and dual bounds determine acceptance.

Each of the 4,922,775 commuting groups contributes 64 signed indices. Bit 12 selects the negative copy of the witness. The solver builds this 630,115,200-byte table once per solver on first use. It scores the 64 sign choices with a tiled JAX transform. Intermediate steps rotate through one sixteenth of the groups and recheck up to 45,000 near-tight cuts. The solver also makes periodic full passes. Only an exhaustive pass on the actual trial point can supply the normalization for a certificate. A shortened step invalidates its trial score.

Between adjacent unrestricted solves the solver keeps the active row IDs, candidate pool, signed primal coefficients, dual witness and previous objective. It scales the witness by 0.97, recomputes both slacks and rescales the positive and negative coefficients by the ratio of witness objectives (clipped to $[0,2]$). Adding $3\times10^{-6}$ divided by the slack restores strictly positive weights. The initial point may have a nonzero primal residual. Every new target requires a new certificate. The restart prunes rows below 0.895 absolute overlap unless their weights are significant. A fresh solve uses 0.75. Call `reset()` between encoders and cuts.

When the Paulis for the 64 largest absolute moments commute and the smallest of those is more than three times the next largest, a Clifford permutation diagonalizes their group. The gap only selects coordinates. The solver retains all 4,096 moments, applies the pair and simplex methods above and maps the signed witness back. It can reuse the simplex basis while the frame stays fixed.

#### Pure states in a real Clifford frame

At zero damping the coherent rotation remains present. Check a candidate diagonal Clifford by requiring every conjugated X mask to have one Walsh frequency. In that frame, search for invertible binary permutations preserving the populations and group real Paulis into signed orbits. The X and Z masks transform by the binary matrix and its inverse transpose. Averaging a stabilizer under these permutations preserves the stabilizer polytope. Distributing a residual uniformly within a signed orbit preserves its one-norm. The upper bound also pays for the full projection error.

For a real witness, only real stabilizers are needed. A stabilizer has uniform support on an affine subspace, with phases given by powers of $i$ times a real quadratic sign. The real and imaginary parts occupy complementary affine slices. Averaging a stabilizer projector with its conjugate therefore gives a mixture of real stabilizers. At six qubits this reduces pricing from 315,057,600 to 9,694,080 states. For $N=12$ encoder 0 the projected master has 1,120 variables. The solver checks the frame anew at each strength. A dense complex state can use the unrestricted interior-point master above.

#### Mixed states near the stabilizer polytope

At five or six logical qubits the dense solver first tries a nonnegative stabilizer fit for purity at most $2/d$. After a successful six-qubit fit it reuses positive weights and tries the next state up to purity $8/d$. A five-qubit round selects correlated atoms from one tile. A six-qubit round takes up to 512 candidates from each of eight windows of up to 8,192 groups, scored in tiles. Shifting the identity component ranks positive residual correlations. L-BFGS-B fits the weights and retains only positive entries. During six-qubit fitting the squared trace error has weight $1/8$. Certification charges it in full.

For moments $p$, atom matrix $A$ (one stabilizer per row) and weights $x$, the identity witness gives 1 and the primal upper bound is $\|x\|_1+\|p-A^T x\|_1$. Each residual Pauli divided by $d$ has a unit-cost expansion in stabilizer eigenstates. The signed LP takes over if the fit stalls or the round limit (24 or 60) is reached without a certificate. Fit time counts toward master time.

#### Fixed-budget pilot before the six-qubit extension

Each sweep had a 35 s solver deadline on four shared CPU cores. Counts are certified strengths in encoder order (0, 1, 2), out of 21 on pure damping or 20 on competing noise. The previous run used the simplex master with real orbits. This pilot used a 40-step interior iteration limit. All its dense LP certificates closed within that limit. The longer sweeps motivated raising the limit to 128. Wall times include moment generation and writes. Peak RSS is the process high-water mark. A timeout stops the sweep at the first unfinished strength. Host load can affect the last point reached.

| Cut | N | Simplex counts | Pilot counts | Censored sweeps | Wall (s) | Peak RSS (MiB) |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| Pure damping | 10 | 21, 3, 4 | 21, 3, 4 | 2 | 79.95 | 567.1 |
| Competing | 10 | 20, 1, 1 | 19, 5, 6 | 3 | 105.98 | 684.5 |
| Pure damping | 12 | 4, 7, 21 | 4, 7, 21 | 2 | 86.89 | 581.0 |
| Competing | 12 | 0, 0, 8 | 1, 2, 9 | 3 | 106.47 | 789.6 |

Both previously censored $N=10$ encoders now certify $p=0.05$ on the competing cut. The three-encoder mean is 2.902418 (SEM 0.068284), compared with 2.706379 in the paper. At $N=12$ the first complete mean is 4.033797 (SEM 0.343477) at $p=0$, compared with 3.835576. Three encoders do not establish agreement with the published ensembles.

| N | Encoder | p | Robustness | Solve (s) | Master (s) | Pricing (s) | Gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 1 | 0.05 | 2.984385 | 8.17 | 6.53 | 1.63 | 1.30e-6 |
| 10 | 2 | 0.05 | 2.956033 | 6.36 | 5.08 | 1.28 | 9.24e-8 |
| 12 | 0 | 0 | 4.524479 | 23.31 | 14.37 | 8.62 | 1.33e-7 |
| 12 | 1 | 0 | 4.204812 | 10.08 | 7.36 | 2.66 | 9.70e-7 |
| 12 | 1 | 0.05 | 3.602793 | 18.86 | 14.33 | 4.51 | 3.31e-7 |

Separate full scans in the original frame checked all five witnesses above, including 315,057,600 stabilizers per six-qubit witness. No absolute overlap exceeded 1 by more than $10^{-9}$. For the first four rows we checked the signed Pauli multiplication tables of the active stabilizers and reconstructed the primal bounds within $10^{-10}$. The largest gap over both cuts was below $1.974\times10^{-6}$.

Pure damping at $p=0$ gives 1 at both sizes. The complete interior pure-damping means are unchanged.

| N | p | Retained | Pilot mean | SEM | Published mean | Difference |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.05 | 3 | 1.000550 | 0.000105 | 1.008728 | −0.008179 |
| 10 | 0.10 | 3 | 1.002313 | 0.000420 | 1.016099 | −0.013785 |
| 12 | 0.05 | 3 | 1.000450 | 0.000223 | 1.005318 | −0.004868 |
| 12 | 0.10 | 3 | 1.001939 | 0.000952 | 1.010208 | −0.008270 |
| 12 | 0.15 | 3 | 1.004674 | 0.002279 | 1.018525 | −0.013851 |

Earlier standalone solves with a separate 120 s limit certified two more pure-damping points. For $N=10$ encoder 1 at $p=0.15$ the interval was $[1.003556692488,1.003557441189]$ in 55.96 s. For $N=12$ encoder 0 at $p=0.20$ it was $[1.000277313071,1.000279183904]$ in 34.00 s. These standalone checks are excluded from the pilot statistics.

#### Extended competing-noise sweeps

Before adding cross-strength interior-point restarts, we replayed the stored conditional moments with a fresh solver per encoder and a 420 s deadline for the *entire* competing cut. Times below start after moment generation. They include saving intermediate results. Each row is a separate four-core process.

| N | Encoder | Largest block (qubits) | Certified | Wall (s) | Peak RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0 | 4 | 20/20 | 22.73 | 415.4 |
| 10 | 1 | 5 | 20/20 | 184.13 | 617.6 |
| 10 | 2 | 5 | 20/20 | 157.17 | 620.5 |
| 12 | 0 | 6 | 2/20 | 421.86 | 1,419.9 |
| 12 | 1 | 5 | 19/20 | 274.74 through $p=0.90$ | 614.0 through $p=0.90$ |
| 12 | 2 | 4 | 20/20 | 50.72 | 437.5 |

For $N=12$ encoder 1, a 64-step limit handed $p=0.90$ back to simplex and the sweep timed out after 18 strengths. Raising the limit to 128 certifies this point in 38.65 s, with bounds $[1.019740708,1.019741900]$. One sector needs 70 Newton steps. A separate scan over all 315,057,600 stabilizers confirmed feasibility in the original frame. At $p=0.95$ the simplex fallback returned `Unknown` before the deadline. The table reports the certified prefix only. A separate 145 s trial with up to 256 interior steps timed out on the same point. Neither attempt contributed a value.

For $N=10$ a separate pass over all 2,423,520 stabilizers for each of the 60 witnesses found a largest absolute overlap of 1.0000000000000004. The largest gap was $1.7635\times10^{-6}$. The table uses the lower bounds for encoders 0, 1 and 2 at every strength. SEM is the sample standard deviation divided by $\sqrt{3}$. The RMS difference from the published means is 0.104680.

| $p$ | $N=10$ mean | SEM | Published mean | Difference |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 3.178104 | 0.012067 | 2.938594 | +0.239510 |
| 0.05 | 2.902418 | 0.068284 | 2.706379 | +0.196039 |
| 0.10 | 2.634215 | 0.085343 | 2.423430 | +0.210785 |
| 0.15 | 2.351660 | 0.078057 | 2.173571 | +0.178089 |
| 0.20 | 2.061298 | 0.062547 | 1.900415 | +0.160883 |
| 0.25 | 1.782121 | 0.044924 | 1.665751 | +0.116370 |
| 0.30 | 1.531246 | 0.027377 | 1.465440 | +0.065806 |
| 0.35 | 1.320137 | 0.011250 | 1.283025 | +0.037112 |
| 0.40 | 1.158005 | 0.011863 | 1.151016 | +0.006990 |
| 0.45 | 1.045931 | 0.016956 | 1.062799 | -0.016868 |
| 0.50 | 1.003726 | 0.003726 | 1.030970 | -0.027244 |
| 0.55 | 1.000000 | 0.000000 | 1.013024 | -0.013024 |
| 0.60 | 1.000000 | 0.000000 | 1.007799 | -0.007799 |
| 0.65 | 1.000000 | 0.000000 | 1.010753 | -0.010753 |
| 0.70 | 1.000000 | 0.000000 | 1.010576 | -0.010576 |
| 0.75 | 1.000623 | 0.000623 | 1.012166 | -0.011543 |
| 0.80 | 1.002619 | 0.001642 | 1.011989 | -0.009371 |
| 0.85 | 1.004017 | 0.002604 | 1.014993 | -0.010976 |
| 0.90 | 1.004097 | 0.002795 | 1.016735 | -0.012637 |
| 0.95 | 1.003362 | 0.001705 | 1.010197 | -0.006835 |

For a seeded run that produces a verifier archive, see [Repeating the competing-noise pilot and checking its certificates](#repeating-the-competing-noise-pilot-and-checking-its-certificates) below.

At $p=0.05$ both previously censored $N=10$ states have rank 32 and no conserved nonidentity Pauli. They have 1,023 and 1,024 moments with magnitude above $10^{-12}$, respectively. Both certificates use the full five-qubit problem.

#### Six-qubit mixed-state certificates

For $N=12$ encoder 0 at $p=0.05$, the density matrix has rank 64 and purity 0.580541. Of its 4,096 Pauli moments, 4,094 exceed $10^{-12}$ in magnitude. No nonidentity Pauli commutes with the state. The $p=0$ witness alone gives a lower bound of 3.35817.

For a cold-start baseline we solved two competing-noise points independently on four shared CPU cores, starting with a fresh solver for each. Times include table preparation, compilation and the complete final scan. They exclude generation of the saved Pauli moments. RSS is the process high-water mark.

| $p$ | Lower | Upper | Gap | Solve (s) | Master (s) | Pricing (s) | Peak RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 3.978576195 | 3.978577076 | 8.81e-7 | 208.50 | 154.64 | 53.84 | 1,360.1 |
| 0.10 | 3.444355695 | 3.444356029 | 3.33e-7 | 200.12 | 151.45 | 48.07 | 1,376.0 |

In a separate comparison both solvers exhausted a 35 s deadline. The simplex version spent 32.32 s in the master and 1.98 s in pricing (445 MiB). The interior-point version spent 17.34 s and 17.83 s (1,076 MiB). The earlier simplex path still had no certificate at 750.02 s for $p=0.05$ (746.31 s master, 2.81 s pricing, 495.6 MiB peak RSS). This cutoff only bounds that solve.

For the same $p=0.05$ witness, building the packed table took 2.87 s. The first packed scan took 10.33 s including compilation. Two further full scans took 8.05 and 5.09 s, compared with 10.44 and 12.99 s for the original streaming scan on the same host and thread settings. Scanning one sixteenth took 0.63 and 0.32 s, excluding the near-tight rows. Peak process RSS rose from 427 MiB for the first streamed scan to 1,033 MiB with the table. The additional memory buys faster repeated pricing.

We rechecked each witness with the original streaming scan over 315,057,600 stabilizers. Both maximum absolute overlaps were at most 1 within $10^{-10}$. We also checked all signed Pauli products within each of the 14,968 and 15,095 retained stabilizer states, respectively, and independently accumulated their signed coefficients by Pauli label. The residual one-norms were $1.23\times10^{-12}$ and $1.45\times10^{-12}$. The reconstructed upper bounds agreed within $10^{-10}$.

To repeat the standalone measurements, use the imports and JAX configuration above and run each index in a fresh process.

~~~python
with np.load("ensemble_output/mixed_12_seed0.npz") as record:
    moments = record["moments"]
for j in (1, 2):
    row = moments[j]
    solver = RobustnessSolver(6)
    start = perf_counter()
    cert = solver.certificate(row / row[0], deadline=start + 420)
    print(j, cert.lower, cert.upper, perf_counter() - start, solver.stats)
~~~

Before cross-strength restarts, with a 420 s deadline for the entire $N=12$ encoder 0 sweep, $p=0$ and $0.05$ finished in 24.95 and 219.60 s. The $p=0.05$ interval matched the standalone one. The sweep stopped at $p=0.10$ after 421.86 s total, with 1,420 MiB peak RSS. Deadlines are checked between Newton steps and pricing tiles. The standalone $p=0.10$ result is excluded from this sweep count.


#### Complete competing-noise sweeps at $N=12$

Each timing starts with saved logical moments and a fresh solver. The same solver processes $p=0,0.05,\ldots,0.95$ in order. We used four shared CPU cores per process with single-threaded BLAS. The wall time includes table construction, compilation, diagnostics and checkpoints. Independent checks ran separately. The master and pricing timers exclude small amounts of setup and I/O.

| Encoder | Largest block | Certified | Wall (s) | Master (s) | Pricing (s) | Peak RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 6 | 20/20 | 2,156.13 | 1,666.10 | 481.83 | 1,438.0 |
| 1 | 5 | 20/20 | 466.74 | 350.78 | 114.81 | 695.8 |
| 2 | 4 | 20/20 | 50.72 | 45.43 | 3.31 | 437.5 |

For encoder 0, $p=0$ uses the real Clifford frame. The unrestricted master starts cold at $p=0.05$ and reuses the primal and dual variables through $p=0.40$. Nonnegative mixtures certify $0.45$ to $0.80$. The final three points use the diagonal Clifford frame. We timed this full sweep before the final change to append only new mixture rows. Replaying all eight mixture points with that change gave identical atom IDs and weights. The five-qubit refinement does not enter this sweep.

We paired two runs of the $p=0.10$ solve on the same four cores. The restart loaded the preceding active rows, pool and primal–dual state, then rebuilt the packed table. Shared-host timings vary. The two certified intervals overlap.

| Start | Lower | Upper | Wall (s) | Master (s) | Pricing (s) | Pricing calls | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 3.444355695 | 3.444356029 | 270.03 | 187.07 | 82.93 | 44 | 1,384.3 |
| Restart | 3.444355251 | 3.444356853 | 169.25 | 126.80 | 42.43 | 24 | 1,349.7 |

At $p=0.95$ encoder 1 splits into two five-qubit sectors. The near-tight primal LP handles the first sector and ordinary Newton corrections finish the second. We reconstructed both signed costs and combined the witnesses with their measurement probabilities, obtaining $[1.011844658,1.011845452]$. The two sector probabilities are 0.84910 and 0.15090.

For all 60 witnesses we checked the objective against the stored moments and separately scanned all 315,057,600 stabilizers in the original frame. No absolute overlap exceeded 1 by more than $10^{-10}$. The largest primal–dual gap was 1.772e-6. For encoder 0 over $0.05\le p\le0.80$, we also checked the signed Pauli multiplication tables of each active decomposition and recovered its cost by direct accumulation to within $10^{-10}$.

The table uses certified lower bounds. Times and gaps refer to encoder 0. The means and standard errors include encoders 0, 1 and 2 at every strength. RMS deviation from the published means is 0.048045. Three samples give a solver pilot with substantial sampling error.

| $p$ | Encoder 0 | Gap | Wall (s) | Retained | Mean | SEM | Published mean | Difference |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 4.524478823 | 1.33e-07 | 32.00 | 3 | 4.033797 | 0.343477 | 3.835576 | +0.198220 |
| 0.05 | 3.978576195 | 8.81e-07 | 245.09 | 3 | 3.541804 | 0.271495 | 3.472336 | +0.069468 |
| 0.10 | 3.444355251 | 1.60e-06 | 167.57 | 3 | 3.087087 | 0.208382 | 3.054879 | +0.032209 |
| 0.15 | 2.923978478 | 1.54e-07 | 185.38 | 3 | 2.655327 | 0.148848 | 2.652288 | +0.003040 |
| 0.20 | 2.441970036 | 1.77e-06 | 172.26 | 3 | 2.254917 | 0.097909 | 2.236269 | +0.018648 |
| 0.25 | 2.012725082 | 1.21e-06 | 226.39 | 3 | 1.895996 | 0.058380 | 1.893928 | +0.002068 |
| 0.30 | 1.645461902 | 1.46e-06 | 194.98 | 3 | 1.587468 | 0.034882 | 1.569735 | +0.017733 |
| 0.35 | 1.344120973 | 5.56e-08 | 242.42 | 3 | 1.333850 | 0.033384 | 1.320255 | +0.013594 |
| 0.40 | 1.111052158 | 5.45e-08 | 239.04 | 3 | 1.147935 | 0.038987 | 1.155332 | -0.007397 |
| 0.45 | 1.000000000 | 4.05e-07 | 63.91 | 3 | 1.047069 | 0.036112 | 1.043061 | +0.004008 |
| 0.50 | 1.000000000 | 1.24e-10 | 6.39 | 3 | 1.015953 | 0.015928 | 1.008885 | +0.007068 |
| 0.55 | 1.000000000 | 1.37e-10 | 7.55 | 3 | 1.002619 | 0.002619 | 1.004139 | -0.001520 |
| 0.60 | 1.000000000 | 1.31e-10 | 8.90 | 3 | 1.000172 | 0.000172 | 1.002272 | -0.002100 |
| 0.65 | 1.000000000 | 1.43e-07 | 8.19 | 3 | 1.000287 | 0.000287 | 1.002272 | -0.001985 |
| 0.70 | 1.000000000 | 4.30e-08 | 8.95 | 3 | 1.001971 | 0.001155 | 1.002650 | -0.000679 |
| 0.75 | 1.000000000 | 8.96e-07 | 8.36 | 3 | 1.004455 | 0.002258 | 1.004619 | -0.000164 |
| 0.80 | 1.000000000 | 7.46e-08 | 12.04 | 3 | 1.007171 | 0.003610 | 1.007017 | +0.000154 |
| 0.85 | 1.000469640 | 9.84e-07 | 142.77 | 3 | 1.009856 | 0.005166 | 1.007497 | +0.002360 |
| 0.90 | 1.000928956 | 9.83e-07 | 80.33 | 3 | 1.009416 | 0.005508 | 1.005805 | +0.003610 |
| 0.95 | 1.000498842 | 1.63e-06 | 100.40 | 3 | 1.005034 | 0.003467 | 1.003736 | +0.001298 |

#### Repeating the competing-noise pilot and checking its certificates

Run from the repository root on a CPU host. The output directory is separate from the 35 s pilot. For each size, the first command generates moments from the seeded encoders, solves the competing cut alone and writes `mixed_N_seedS.npz` (moments, witnesses, available signed decompositions) and `mixed_N.npz` (grid, bounds, success probabilities, censoring, timings, means and SEMs).

```sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" JAX_PLATFORMS=cpu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
paper=reproductions/2026_noisy_circuit_magic
for n in 10 12; do
    python "$paper/main.py" --ensemble "$n" --cut mixed --count 3 --seconds 6100 --out mixed_pilot
    python "$paper/verify.py" --ensemble "$n" --cut mixed --full --out mixed_pilot
done
```

Use single-threaded BLAS throughout, including during Python startup. On the same four-core CPU host, setting `OPENBLAS_NUM_THREADS=4` led to HiGHS `Unknown` for $N=12$, encoder 1 at $p=0.90$ and left the final two strengths incomplete. With one BLAS thread, the solver certified all 20 strengths for this encoder. The input moments agreed exactly.

The solver budget is per encoder, starting after moment generation. The historical $N=12$ runs used separate 6,100, 1,320 and 420 s limits. The uniform limit above leaves room for load variation. With `--cut both` (the default), failure to finish a pure-damping sweep does not block the competing cut. Timeouts and HiGHS `Unknown` mark the first unfinished point in separate `censored` and `unknown` arrays. Unfinished and unvisited bounds and witnesses remain NaN. A mean is available only when all eligible encoders at that strength have certificates.

The optional `--full` pass is outside CI. It uses a fresh solver to scan every certified competing witness against all 2,423,520 or 315,057,600 stabilizers in the original Pauli frame, accepting a maximum absolute overlap up to $1+10^{-10}$. It checks the objective against the normalized moments. For each unrestricted six-qubit interior-point solution, the archive includes the signed Pauli support of each stabilizer and the final polished weights. The verifier checks closure including multiplication phases, reconstructs the moments and charges the full one-norm of the residual on top of the absolute weight sum. The reconstructed upper bound must agree within $10^{-10}$. For encoder 0 it requires these proofs at certified $p=0.05$ and $0.10$, respectively the cold solve and its warm restart. A censored run can validate its prefix only. Check that each of the 20 strengths retained all three encoders before comparing full-pilot means.

For a planning estimate only, [#99](https://github.com/tensorcircuit/TenCirLab/issues/99) reports 145 unsplit encoders, 103 reaching five qubits and 52 reaching at most four at $p=0.5$. Assigning the respective sweep times above to these classes gives about 101 four-core wall hours for 300 encoders. Applying the observed three-sweep average at $N=10$ gives about 16.9 four-core wall hours for 500. These estimates cover the competing cut from saved moments only. The sample counts on this cut are assumptions. One timing per class cannot establish the cost distribution or a safe production limit.

#### Remaining work

[#99](https://github.com/tensorcircuit/TenCirLab/issues/99) tracks the missing ensembles and full-run cost. Figure 1(C) specifies 500 and 300 encoders. Applying those counts to Fig. 2(C) is a budgeting assumption. The reproduction remains `partial`. No production run is scheduled.
