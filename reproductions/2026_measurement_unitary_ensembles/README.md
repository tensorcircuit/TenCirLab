# Ensemble phase transitions in measurement-unitary hybrid quantum circuits

A reference qubit starts in a Bell pair with site one of an open chain. For a given circuit, the outcomes of its bulk measurements define an ensemble of reference density matrices. A second ensemble comes from taking one bulk trajectory and then measuring every remaining system qubit. At strong measurement the first ensemble moves toward Haar, while the second moves away. Random Clifford gates give a third test, since the six Pauli poles match the Haar moment through order three and differ at order four. [Mandal and Roy, arXiv:2611.17322v1](https://arxiv.org/html/2611.17322v1)

| Target | Calculation | Comparison |
| --- | --- | --- |
| [Figure 2(a)](outputs/figure2.png) | Haar trajectories at $N=8,10,12$ across the rate scan and $N=14$ at four rates | Across 18 paper markers per target, the mean absolute errors are 0.0132 to Haar and 0.0105 to identity. At $N=12,r=0.30$ both simulated panels give 0.02978 (95% interval 0.01664–0.04305). The paper markers are 0.02480 in (a) and 0.02406 in (b). |
| [Figure 2(b)](outputs/figure2b.png) | All nine sizes $N=12,13,\ldots,20$ at four rates | Every fit decays. Both high-rate slope intervals include the paper. The independent weak-rate test gives a lower bound above the paper marker. [Point estimates](outputs/figure2b_points.csv) |
| [Figure 3(a–d)](outputs/result.png) | 8,277 Clifford circuits at $N=32,64,128,256,512$ | The free fit gives $r_c=0.15931$ (95% interval 0.15863–0.16000) and $\nu=1.394$ (1.21–1.60). The paper uses about 0.16 and 1.3. The rarest tails fall below the sampled resolution. |
| [Figure 4(a,b)](outputs/figure4.png) | All boundary outcomes of 3,840 independent trajectories at $N=12,14,16$ and four rates at $N=18$ | Mean absolute error 0.0113 over 43 shared coordinates. The largest paper size, $N=24$, has a separate timing measurement. |

At strong measurement all 1,008 Clifford circuits at $r=0.30,0.40$ purified the probe. The observed X, Y and Z axis counts were 331, 339 and 338. Reconstructing the moments from those frequencies gives Haar distances 0.00374 at order three and 0.10000 at order four. The drawn collapse insets use the paper's scaling parameters. The independent fits and errors against the authors’ graphical readings are available separately. [Numerical summary](outputs/summary.json) · [Reference coordinates](reference/paper_points.csv)

## Circuit and measurements

The open circles at the four sampled rates for $N=14$ in Figure 2(a) and $N=18$ in Figure 4(a) also appear in their collapse insets. These sparse series have no connecting line.

The primary protocol uses $N$ scrambling layers and $2N$ monitored layers. Even and odd bonds alternate across both stages. Each site is measured independently with probability $r$ after each monitored layer. For Figure 2 the simulation fixes the gates and measurement locations, averages $\rho_R^{\otimes 4}$ over Born histories, takes the trace distance, then averages distances over circuits. For Figure 4 it takes the distance of each individual trajectory's Born-weighted boundary ensemble first. In Figure 3, Eq. (12) pools Clifford trajectories before taking the distance. The Clifford probe’s unsigned axis is independent of its measurement signs. The paper specifies the scrambling depth up to an order-one factor. [Model and observables](https://arxiv.org/html/2611.17322v1#S2)

## Figure 2(a)

Across the rate scan, 1,635 circuits contribute 238,016 sampled histories and 172 exact circuit evaluations. At the eight coordinates shared with panel (b), both targets use the same physical circuits, history tiers and bootstrap draws as the size study. The other coordinates use the grouped conditional estimator with up to 128 histories per circuit. Circles show the mean upper estimate in expectation. Vertical bars span the lower witnesses and upper estimate with circuit-sampling uncertainty. The table gives the sample source, actual history count, exact circuit count and both lower witnesses. [Rate estimates](outputs/estimates.csv)

At $N=12,r=0.30$, 20 circuits contribute 45,056 histories. The previous direct 128-history estimate was 0.09129, with an interval of 0.08211–0.10047 that measured only variation between circuits. The shared estimator gives 0.02978 and covers both published markers. A separate eight-circuit diagnostic records how the direct estimate changes from 256 to 1,024 histories. [Numerical summary](outputs/summary.json)

## Figure 2(b)

The primary sample comprises 2,732 independent circuits, including 169 exact Born trees and 591,840 sampled histories on the other circuits. The open circles are simulation estimates. Both the fits and the vertical uncertainty bars use simulated circuits. The two panels of the paper have separate vector markers, so the numerical comparison uses the right-hand panel's coordinates. [Simulated records](reference/figure2b_circuits.csv) · [Vector readings](reference/figure2b_reference.csv) · [Paper figure](https://arxiv.org/html/2611.17322v1#S3.F2)

| $r$ | Fitted decay $\lambda$ | 95% interval | Paper $\lambda$ | Paper markers within pointwise intervals |
| ---: | ---: | ---: | ---: | ---: |
| 0.02 | 0.2835 | 0.2462–0.3262 | 0.2448 | 6/9 |
| 0.10 | 0.0890 | 0.0757–0.1028 | 0.0659 | 7/9 |
| 0.20 | 0.0352 | 0.0209–0.0515 | 0.0339 | 9/9 |
| 0.30 | 0.1549 | 0.0616–0.2710 | 0.1795 | 9/9 |

Each simulated circuit supplies a terminal Bloch-monomial estimate and an estimate corrected by conditional measurement increments. The first moment is exactly $I/2$ after averaging all outcomes. Terminal radial moments and conditional angular moments determine the four-copy matrix. Convexity gives an upper estimate in expectation. A projector trained on one half of the history batches and evaluated on the other provides a lower estimate. A second lower witness measures the symmetric-sector weight. The error bars use 10,000 stratified resamples of whole circuits. The high-rate intervals also cover the analysis with a fixed 1,024 histories per circuit, before additional histories were allocated by precision. [Fits](outputs/figure2b_slopes.csv) · [Fixed-history fits](outputs/figure2b_slopes_1024.csv)

At $N=12,r=0.02$, 512 independent circuits give a one-sided finite-sample 95% lower bound of 0.004937 for the true distance at scrambling depth $N$. The paper marker is 0.003915. Doubling the warm-up changes the weak-rate slope to 0.402 (0.364–0.446). At $r=0.30$, eight fixed $N=12$ circuits with 4,096 histories give upper and lower estimates of 0.02363(337) and 0.02206(369), around the paper marker 0.02406. The weak-rate discrepancy and reduced coverage of Figures 2(a) and 4 determine the **partial** status. [Weak-rate independent test](outputs/figure2b_confirmation.csv) · [Depth sensitivity](outputs/figure2b_warmup.csv) · [Independent size fits](outputs/figure2b_disorder.csv)

## Running the example

From this folder in an installed TenCirLab checkout, run

```sh
python main.py --scale test --out test-run
python verify.py
python main.py --records base-run --out full-run
```

The test command generates 64 independent size-study circuits at $N=4,6$ and the four rates, writes 72 per-tier records to CSV and reads them back. It exercises exact Born trees, sampled and grouped histories, the nested 256/512-history selection, and 128 bootstrap draws. Each circuit contributes once to its size point. Pass `--records test-records` to keep the CSV. The default command resumes the base ensembles in `base-run` and uses the archived size observations for the paper-size panels. Use a separate records directory for each scale. To redraw all figures from measured observations, unpack the base archive first.

```sh
python -m zipfile -e reference/base_records.zip archived-base
python main.py --records archived-base --out redraw
```

The optional size-study generator reads only circuit seeds, warm-up depths, batch sizes, exact-enumeration choices and history counts from its design. It can run the entire study from scratch, or select individual cells. The original CPU studies used a variable-size instrument that releases measured qubits. The `formal` study uses grouped JAX measurements and runs on CPU or GPU. A complete run can be passed to the standard entry point. [Sampling design](reference/sampling_design.csv) · [Paper’s vector figure source](https://arxiv.org/src/2611.17322v1)

```sh
python replay_size.py --study confirm --n 12 --rate .02 --first 2003 --stop 2006 --out check.csv
python replay_size.py --out all-circuits.csv
python main.py --records archived-base --size-circuits all-circuits.csv --out replay
```

## Cost and validation

To extend Figure 2(a) or Figure 4 from random seeds, use the optional rate-scan entry point. Here `te` computes both trajectory distances and `pe` the projected Haar distance. Omitting the size and rate options selects the paper's vector-marker grid. The sample counts are chosen by the caller. The `te` command writes per-circuit bounds for both targets and `te_estimates.csv` with the same stratified circuit bootstrap as the main figure. A separately chosen circuit or history budget gives its own sampling uncertainty.

```sh
python haar_scan.py --ensemble te --sizes 15 --rates .16 --circuits 2 --histories 8 --out one-te-cell
python haar_scan.py --ensemble pe --sizes 12 --rates .16 --circuits 2 --out one-pe-cell
```

For planning, the complete Figure 2(a) grid has nine sizes and 23 rates, including a deterministic zero-rate case. At 16 circuits and 128 histories per nonzero rate, serial four-core execution with `--batch 1` projects to about 315 hours. The grouped estimator took 0.342 and 15.49 s per warmed history at $N=16,20$, with peak process RSS of 424 and 711 MiB. The estimate extrapolates log cost in size from those measurements. Figure 4 has seven even sizes and 26 rates. For 128 trajectories per cell the corresponding estimate is about 1,160 serial four-core hours. It interpolates log cost between $N=16,18,20,24$ and extrapolates $N=12,14$ from the two smallest timings. Both estimates apply costs measured at $r=0.16$ throughout the respective grids. Gate preparation, repeated compilation, measurement-rate dependence and independent-worker parallelism affect wall time. These are estimates for stated sample budgets.

At the same grid sizes and sample counts, the monitored evolution and readout on one H200 are projected to take about **22 minutes for Figure 2(a)** and **30 minutes for Figure 4**. Warm complex128 benchmarks at $r=0.16$ give 0.78 and 15.9 ms per grouped history at $N=16,20$ with `--batch 64`. The $N=20$ benchmark peaked at 6.2 GiB of device memory. Projected trajectories including boundary readout took 13.9, 34.6, 92.7 and 341 ms at $N=16,20,22,24$, with 2.5 GiB peak at $N=24$. The Figure 2(a) estimate fits log time against size at $N=16,20$. For Figure 4, the same two sizes give estimates at $N=12,14,18$, and the remaining sizes use measured timings.

Both projections apply the timings at $r=0.16$ to all rates and exclude the initial $N$ scrambling layers, gate preparation and compilation. Figure 2(a) shares the scrambling across 128 histories per circuit. Figure 4 scrambles anew for each trajectory. The benchmark report estimates that this could add up to half the monitored cost, bringing the Figure 4 planning estimate to roughly 45 minutes with scrambling. [H200 benchmarks](https://github.com/tensorcircuit/TenCirLab/issues/36)

The updated base calculation uses complex128 and projects to about 77 minutes from the measured ensemble work, allowing eight workers for the Clifford scan. A four-core redraw from archived records took 24 s. The full test-scale run took 30 s on two CPU cores and peaked at 489 MiB RSS. The separate formal size scan used 2.430 hours on one shared A800, in addition to the CPU reference samples. Batched trajectories at $r=0.30$ reached 348, 78 and 10 histories/s at $N=12,16,20$ with peaks of 35, 278 and 926 MB in the accelerator allocator. At $r=0.16$, projected CPU trajectories took 1.39, 10.19 and 49.32 s at $N=16,18,20$ after warm-up. One cold, fully measured $N=24$ trajectory took 974 s and 5.45 GiB peak RSS. The authors do not report their sample counts. [Size-scan timings](reference/figure2b_timings.json) · [Trajectory timings](reference/te_timings.json) · [Projected timings](reference/timings.json)

Small systems are checked against a separate dense TCNG circuit with explicit Born branches, full tensor powers and sign-resolved Pauli states. A fixed small-circuit replay checks both target triplets against independently computed dense histories, serializes and reloads the estimates, and checks that nested tiers count the circuit once. For the paper-size study, recomputing both target distances from the retained moment batches recovered all 5,346 previously recorded target triplets exactly. [Independent checks](verify.py)
