# Learning transitions in classical Ising models and deformed toric codes

Malte Pütz, Samuel J. Garratt, Hidetoshi Nishimori, Simon Trebst, and Guo-Yi Zhu, *Physical Review Letters* 136, 190402 (2026). [Article](https://doi.org/10.1103/4dwm-kn11) · [Supplement](https://arxiv.org/html/2504.12385v3) · [Author data](https://doi.org/10.5281/zenodo.15227834)

## Targets

- Figure 2 at $\beta=\beta_c$ measures the entropy across the finite tricritical threshold $\gamma_T$.
- Figure 3 at $\gamma=0.30$ measures the thermal crossing at $\beta_c$ and its Ising finite-size scaling.
- The $\beta=0$ cut independently checks the Nishimori endpoint used in Figures 1(b) and 4(a). The full phase diagram and the exponent scans across the transition lines are outside the target.

The boundary moments stored alongside the entropy check the Bayes identity from Appendix E.1. The linear mean $[C_s]$ stays at its prior value, while $[C_s^2]$ and $[|C_s|]$ change with $\gamma$.

## Strip and measurement

The distance-$d$ graph has $d-1$ columns of $d$ bulk spins and a single spin wired to each end column. It has $d^2+(d-1)^2$ observable bonds. The transverse edges are free. Every bond, including the end stars, enters the Ising prior and the measurement channel.

We draw teacher configurations from the ferromagnetic prior with Swendsen–Wang updates. Each chain discards 40 sweeps (24 in the broad thermal scan) and retains one configuration every four sweeps. An independent binary flip of probability $(1-\gamma)/2$ converts each teacher bond to its outcome. For repeated measurement strengths at the same temperature, the draws and uniforms are shared between strengths. Standard errors and the bootstrap use entire independent chains.

For each record $s$, the posterior has bonds $K_e=\beta+\mathrm{atanh}(\gamma)s_e$. We rotate the longitudinal transfer matrices into a parity basis and propagate their real fermionic Gaussian frame. Retaining the left end spin as an ancilla gives a Gaussian boundary state. The right end contraction extracts the ratio between the odd and even amplitudes, which equals the signed $C_s=\langle \sigma_L\sigma_R\rangle_s$. This transfer is exact up to floating-point precision. It uses `tc.FGSSimulator.orthogonal` between blocks of short transfer steps (`window=4`), switching to per-step orthogonalization (`window=1`) for strong measurement ($\gamma\ge 0.68$) or near-cancellation couplings ($|\tanh(\beta-\mathrm{atanh}\gamma)|<0.05$). The entropy is $I_c=[H_2((1+C_s)/2)]$.

The verification compares this transfer to TensorCircuit-NG's dense Gaussian evolution and to direct enumeration with both signs of the posterior couplings. A separate `tc.Circuit` check applies the weak-measurement Kraus operators for all 32 records on the $d=2$ strip. Recording the end-spin parity in a reference qubit gives the same two posterior weights as the Gaussian contraction.

## Results

| Quantity | This run | Paper |
| --- | ---: | ---: |
| Figure 2 tricritical measurement strength $\gamma_T$ | 0.600(8) | 0.598(2) |
| Figure 2 scaling exponent $\nu_\gamma$ | 2.62(20) | 2.66(5) |
| Figure 2 scaling exponent $\eta_\gamma$ | 0.035(23) | 0.042(3) |
| Figure 3 thermal crossing $\beta_c'/\beta_c$ | 0.99934(11) | 1.001 |
| Figure 3 thermal exponent $\nu_\beta$ | 1.031(3) | 0.998(5) |
| Nishimori measurement strength $\gamma_N$ | 0.7810(7) | 0.782 |
| Nishimori exponent $\nu_\gamma$ | 1.589(25) | 1.564(46) |

At $\gamma=0,\beta=\beta_c$, the independent transfer in `verify.py` gives $C_s=\sqrt{2}-1$ (exact $I_c=0.872429$). At $d=128$, $I_c$ falls to approximately 0.058 at $\gamma=0.6813$ and 0.0040 at $\gamma=0.7087$, above the tricritical threshold. The $\nu_\gamma$ estimates distinguish the tricritical and Nishimori endpoints. The Monte Carlo uncertainty in the tricritical $\eta_\gamma$ is comparable to its fitted value. On Figure 3, relative to chain-bootstrap errors alone, the baseline fit gives $\beta_c'/\beta_c=0.99934(11)$ ($15.1\sigma$ below the paper's 1.001 and $6.0\sigma$ below exact 1.0) and $\nu_\beta=1.031(3)$ ($5.7\sigma$ above the paper's $0.998(5)$ and $10.3\sigma$ above exact 1.0); varying the window and polynomial order shifts $\nu_\beta$ across 1.003–1.087, demonstrating that finite-size and fit-window systematics substantially exceed bootstrap sampling uncertainty.

Comparison with the Zenodo entropy gives per-size RMS residuals of 0.0023–0.0084 for Figure 2 (0.0084 at $d=128$, across all 360 published `betac.jld2` points), 0.0031–0.0079 in the focused Figure 3 sweep, about $6.1\times10^{-5}$ in the far regions of Figure 3, and 0.0035–0.0051 along the Nishimori cut.

A shared local polynomial estimates $\gamma_c$ or $\beta_c'/\beta_c$, $\nu$, and $\eta$ using only the simulated entropy curves inside fixed shrinking windows (`FIT_SPECS`). Note that the pre-selected window centers ($0.60, 1.0, 0.78$) and shrinking exponents ($0.39, 0.86, 0.60$) incorporate prior knowledge of the published thresholds and approximate $1/\nu$ exponents so that the selected points remain fixed during nonlinear optimization. The reported bootstrap standard errors describe the chain statistics, and the saved `*_fit_window` entries record variation across window widths and polynomial degrees to expose finite-size and fitting effects. The author data are used solely for independent curve comparisons.

## Scale and runtime

Figure 2 uses $d=8,16,32,64,128$ directly on the exact 360-point staggered published `betac.jld2` grid (63, 72, 75, 75, and 75 points, aligned to $<10^{-12}$, matching the published Figure 2 layout with no separate wide wings or off-grid markers). Points inside the widest fit window (21, 21, 19, 18, and 17 points) use 8,192, 8,192, 6,144, 2,048, and 384 records per field ($24\times$–$521\times$ reduction vs 200,000 published), and the remaining outer-wing points (42, 51, 56, 57, and 58 points) use 1,024, 1,024, 768, 256, and 128 records per field ($195\times$–$1{,}563\times$ reduction). Both tiers share the same Swendsen–Wang chain prefix and measurement uniforms at $\beta=\beta_c$, keeping curves smooth across the tier boundary and every fit-window point uniformly sampled and chain-paired. In total Figure 2 simulates and plots 360 points using 664,448 stochastic records vs 72.0M published (a $108\times$ reduction overall and $1{,}075\times$ total at $d=128$). Figure 3 uses $d=8,16,32,64$ on the published 50-point critical grid and the portions of the published 100-point wide grid outside that interval (25, 59, 79, and 89 points). The high-statistics anchor points (14, 11, 9, and 7 points) use 4,096 records through $d=32$ and 1,536 at $d=64$; the 50-point focused scans use 512 through $d=32$ ($98\times$ reduction) and 192 at $d=64$ ($260\times$ reduction) versus 50,000 published; the complementary wide scans use 512, 512, 256, and 64 ($20\times$–$156\times$ reduction) versus 10,000 published (305,344 total vs 12.52M published, a $41\times$ reduction overall and $130\times$ at $d=64$). The plotted range contains respectively 84, 120, 138, and 146 simulated points. The Nishimori cut uses 15 fields per size with 4,096 records through $d=32$ and 2,048 at $d=64$ (215,040 vs 9.15M published, a $43\times$ reduction). The `--scale test` run (`d=4, 8`, 8 bootstrap replicates) runs all three `collapse` fits, their window/degree variations, and both Figure 2 and Figure 3 collapse insets.

In the [Zenodo archive](https://doi.org/10.5281/zenodo.15227834), each `average_*.jl` script pools `n_samples` batches of `N_sweeps = 100` draws per field: Figure 2 (`betac/29`, 1 folder, `n_samples = 2,000`) aggregates **200,000** records per field across 63, 72, 75, 75, and 75 fields for $d=8\text{–}128$ (confirmed exactly by $N = 1 + ([C_s^2] - [C_s]^2)/\mathrm{SEM}(C_s)^2 = 200{,}000$ on every field in `reference/author_observables.npz`); Figure 3 focused (`sweep_pd_vertical`, 5 folders, `n_samples = 100`) and Nishimori (`sweep_pd_horizontal`, 5 folders, `n_samples = 100`) aggregate **50,000** records per field (consistent with the bundled entropy SEM ratios); and the broad Figure 3 cut (`sweep_pd_singlespinupdates`, 1 folder, `n_samples = 100`) aggregates **10,000** records per field.

The committed `outputs/` archive retains the exact $\beta>0$ chain statistics from a single serial invocation of `python reproductions/2026_learning_transitions/main.py` (**30 min 01 s** on 8 CPU cores, **585 MiB** peak process RSS; verified identical to `0.0e+00` against the streamed sampler across all 63 $d=8$ Figure 2 fields and positive-$\beta$ Figure 3 anchors), and replaces the 64 $\beta=0$ fields (60 Nishimori fields plus 4 Figure 3 fields at zero deformation, 216,384 records) with the streamed Bernoulli sampler (17 min 58 s summed over independent four-core stages, 579 MiB peak RSS; Figure 3 zero-deformation entropy agrees to `0.0e+00` and Nishimori `I_c` within $5.8\times 10^{-7}$). Covering the dense published `betac.jld2` grid hits $\gamma\approx\tanh\beta_c=\sqrt{2}-1\approx 0.414214$, where `window=4` loses precision on anti-aligned bonds (e.g., $d=64,\gamma=0.416039$ exceeds $|C_s|\le 1$ by $6.5\times 10^{-4}$ with $|C_s^{(w=4)}-C_s^{(w=1)}|=7.3\times 10^{-4}$, and $d=128,\gamma=0.414261$ loses all 16 digits with $|C_s^{(w=4)}-C_s^{(w=1)}|=1.00$). Setting `window=1` whenever $\gamma\ge 0.68$ or $|\tanh(\beta-\mathrm{atanh}\gamma)|<0.05$ keeps all near-cancellation fields accurate inside $[-1, 1]$. At the four-core default-run rates at $d=128$ (0.19 s/record at $\gamma=0.598$, `window=4`; 0.45 s/record at $\gamma=0.82$, `window=1`), the 75-field $d=128$ Figure 2 transfers alone (15.0M records) require **792–1,875 four-core CPU hours** (**~1,066 h** for the 56/19 $\gamma\ge 0.68$ split, or **~1,239 h** for the 44/31 split adding `window=1` where $|\tanh(\beta-\mathrm{atanh}\gamma)|<0.05$). Warm multi-core CPU rates measured across all widths (including steady-state Swendsen–Wang prior sampling at $\beta_c$ with `thin=4`, plus 10% `burn=40` or 6% `burn=24` overhead per 100-draw chain, excluding exact $\beta=0$ Bernoulli points) give the following full published workload under the guarded `window=1` schedule:

| Cut (published grid × records/field) | Transfer (CPU h) | Prior SW (CPU h) | Total (CPU h) | Default vs archive |
| --- | ---: | ---: | ---: | ---: |
| Figure 2 (`d=8..128`, 360 fields × 200k; shared prior) | 679.2 | 1.9 | 681.1 | 664k vs 72.0M (108×) |
| Figure 2 (if independent prior per $\gamma$ field) | 679.2 | 143.8 | 823.0 | 664k vs 72.0M (108×) |
| Figure 3 (`d=8..64`, 50×50k + comp. wide×10k) | 9.8 | 7.3 | 17.1 | 305k vs 12.52M (41×) |
| Nishimori (`d=8..64`, 183 fields × 50k) | 19.4 | ~0 | 19.4 | 215k vs 9.15M (43×) |

(Without the near-cancellation `window=1` guard at $|\tanh(\beta-\mathrm{atanh}\gamma)|<0.05$, transfer totals are 555.5 CPU h for Figure 2 and 9.0 CPU h for Figure 3.) Per-record warm benchmark rates (`window=4` / `window=1` / Swendsen–Wang `thin=4` at $\beta_c$) are 0.047 / 0.068 / 0.053 ms ($d=8$), 0.157 / 0.306 / 0.230 ms ($d=16$), 1.20 / 3.21 / 1.63 ms ($d=32$), 8.17 / 25.5 / 5.33 ms ($d=64$), and 75.0 / 245 / 24.1 ms ($d=128$); using all 100 wide fields per size in Figure 3 adds 0.7 CPU h (~17.8 CPU h). The combined full archive (~718 CPU h with shared Figure 2 priors, or ~860 CPU h with independent priors; ~1,239+ four-core CPU hours at $d=128$ alone) far exceeds a single-device two-day budget on CPU (~4.0–7.4 GFLOP/s effective QR throughput). The GPU measurements below cover the two largest widths.

**Bottleneck and memory.** At large widths ($d=128$ is 89% of Figure 2 transfer time, 605.3 h of 679.2 h), dense $O(d^3)$ QR orthogonalization (`tc.FGSSimulator.orthogonal`) and the boundary linear solve over $O(d)$ columns dominate, increasing $3.3\times$ per record when `window` drops from 4 to 1 for $\gamma\ge 0.68$ or near-zero posterior coupling $|\tanh(\beta-\mathrm{atanh}\gamma)|<0.05$ (e.g. $\gamma\approx 0.4142$ at $\beta=\beta_c$ and $\beta/\beta_c\approx 0.70$ at $\gamma=0.30$). Along Figure 3 ($\gamma=0.30$, $d\le 64$), $\beta$ changes at every field, so Shiloach–Vishkin Swendsen–Wang cluster sampling accounts for ~43% of runtime. Teacher spins are sampled and thinned on the device via `ising_sample_means`. For QR width $Q$ and $M$ chains, the sampler processes at most $\max(Q,\min(M,64))$ records at a time, retaining at most 64 simultaneous chain states in the configured paper sweeps. A separate block of at most $Q$ records goes through the Gaussian transfer, sharing its teacher spins and bond noise across fields at the same temperature, and returns the four moments per field and chain. At $d=128$ an eight-record block contains 127 KiB of spin data (0.99 MiB for 64 records), compared with 3.03 GiB for the full 200,000 configurations.

### Streaming CPU check

The sampler uses public JAX random draws with separate keys for chain updates, independent-spin blocks and bond measurements. For positive $\beta$, every retained spin in the Figure 2 prior matches the materialized sampler (`0.0e+00` observable difference across all 63 $d=8$ fields and positive-$\beta$ Figure 3 checks; all 23,069,440 spin entries matched in the five-width prior check). At $\beta=0$, the streamed Bernoulli draws select a new teacher gauge across the 60 Nishimori fields and the four Figure 3 points at zero deformation (216,384 records). Each signed $[C_s]$ remains within 2.25 chain standard errors of zero (largest shift 0.03320 vs the materialized baseline), while the gauge-invariant $I_c$, $[C_s^2]$ and $[|C_s|]$ differ by at most $5.78\times 10^{-7}$, $1.63\times 10^{-7}$ and $8.15\times 10^{-8}$ (and $0.0$ on the four Figure 3 $x=0$ entropies). The Nishimori central fit and bootstrap errors changed by at most $6.7\times 10^{-9}$ and $1.7\times 10^{-9}$, leaving both figures visually unchanged.

The paired CPU comparison used four cores, one BLAS thread and JAX 0.12.1. Every chain had four burn-in sweeps and two retained draws spaced four sweeps apart. The two strengths $\gamma=0.598$ and $0.82$ shared the same prior and used QR windows 4 and 1. Each time includes sampling, measurement, transfer and reduction. Warm times are medians of two calls after the first, in a separate process for each implementation.

| Width | Chains / QR batch | Records per field | First call, original / streamed (s) | Warm, original / streamed (s) | Peak process RSS, original / streamed (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 16 / 16 | 32 | 36.49 / 23.64 | 1.294 / 1.418 | 637.5 / 608.1 |
| 128 | 8 / 8 | 16 | 41.30 / 32.97 | 11.316 / 11.621 | 617.3 / 614.0 |

At fixed $d=64$, batch 16 and $\gamma=0.598$, raising the draw count from four to 64 per chain (64 to 1,024 records) changed the streamed process peak RSS from 576.1 to 609.5 MiB. At $d=128$, eight chains and two fields, XLA reported 13,608,312 bytes of temporaries and 512 output bytes for both 32 and 200,000 records (4 and 25,000 draws per chain), whereas the materialized prior alone returned 508 KiB and 3.03 GiB.

### GPU transfer benchmark

The table gives median signed Gaussian transfers per second on one A800 80 GB (JAX 0.7.0, float64). Each entry has one warm-up and three synchronized timings. The inputs were couplings sampled from the critical Ising prior and binary bond channel on CPU. Each GPU call propagates the frame across the full strip, performs the specified QR steps and solves for the signed boundary correlation.

| Width | Batch | QR every 4 columns, $\gamma=0.598$ | QR every column, $\gamma=0.82$ |
| ---: | ---: | ---: | ---: |
| 64 | 16 | 199.2 | 53.4 |
| 64 | 64 | 501.0 | 126.2 |
| 128 | 8 | 12.27 | 3.05 |
| 128 | 32 | 43.13 | 10.79 |

The full benchmark took 63.32 s, including compilation (1.06–1.60 s per shape) and 960 transfers. The JAX allocator high-water mark was 40.63 MiB, with 24.19 MiB of temporary storage reported by XLA for the largest compiled shape. Increasing the batch from 8 to 32 at $d=128$ raised throughput by 3.52–3.54 times. Applying the measured batch-32 rates to the 44 and 31 published fields in the two QR groups (200,000 records per field) gives about 216 A800 hours for the $d=128$ transfers alone. Batch 8 gives about 764 hours. Prior sampling, bond generation, reductions, fits and other sizes are additional work.

### QR kernel attribution and full counts

Run `python scripts/profile_ising.py --trace new_trace_dir` with one visible accelerator and GPU profiling enabled. Omit `--trace` for timings only. The driver uses the same signed strip transfer on paired critical-prior inputs. At each width and batch it warms the compiled executable, takes two synchronized measurements on resident couplings and traces one additional batch separately. The QR interval is shared by all records in a batch. A strip performs $\lfloor(d-2)/w\rfloor$ orthogonalizations of a $2(d+1)\times(d+1)$ frame per record.

The driver prints the XProf trace path. Run `python scripts/profile_ising.py --report TRACE.json.gz` on a CPU host after releasing the accelerator. XProf can use a kernel name for its host launch. The report matches those events by CUDA context and correlation ID and also includes explicit launch calls. GPU coverage counts the union of stream intervals, with summary tracks excluded. The QR and `geqrf` shares are nested subsets of GPU coverage. Launch and sync show only the portions of those host calls outside recorded GPU work. Host categories can overlap.

#### Shared A800 measurements

The float64 run used JAX 0.7.0 on one shared A800. It took 120.00 s including compilation, warm-up, timings and trace collection, with a peak of 62.63 MiB allocated by JAX. Records/s uses the two untraced calls. All percentages use the duration of the separately traced batch. Device sharing and profiler overhead affect the durations, so the percentages describe this capture only.

| d | Batch | w | Records/s | Trace (ms) | GPU % | QR % | geqrf % | Launch % | Sync % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 16 | 4 | 209.47 | 283.1 | 41.59 | 40.80 | 31.72 | 6.32 | 45.32 |
| 64 | 16 | 1 | 52.87 | 770.6 | 65.55 | 65.10 | 50.61 | 8.31 | 17.99 |
| 64 | 64 | 4 | 521.08 | 420.8 | 42.89 | 41.83 | 22.27 | 5.74 | 46.29 |
| 64 | 64 | 1 | 128.77 | 1294.7 | 61.10 | 60.36 | 30.55 | 6.92 | 26.11 |
| 128 | 8 | 4 | 12.33 | 1789.4 | 82.20 | 81.88 | 80.47 | 2.19 | 13.21 |
| 128 | 8 | 1 | 1.33 | 6311.7 | 94.65 | 94.48 | 93.02 | 2.16 | 1.01 |
| 128 | 32 | 4 | 15.84 | 2037.7 | 78.32 | 77.61 | 70.95 | 2.39 | 17.06 |
| 128 | 32 | 1 | 4.42 | 7312.9 | 88.20 | 87.86 | 80.50 | 2.28 | 7.60 |

For each `strip_d*` interval, `--report` selects overlapping complete events (`ph=X`) on GPU stream tracks. It counts device names containing `geqr2_batch_kernel` and takes the median of their individual durations in microseconds. It pairs `MemcpyD2H*` events with a `conditional*` HLO and the token `size:4` in `memcpy_details` with host `cuStreamSynchronize` calls. Each pair consumes one event of each kind with the same nonmissing `(context_id, scope_range_id)` within the batch. Correlation IDs identify launches, not these waits.

At $d=128$, labelled QR work covered 77.6–94.5% of the traced batch, with just 2.2–2.4% in exposed launches. The `geqr2_batch_kernel` ran once per scheduled QR. Its median duration was about 47 ms at both batch sizes, so four times as many records shared a similar factorization time. The main cost here is device-side factorization. Stream durations alone cannot establish arithmetic saturation or separate time lost to other workloads.

At $d=64$ and $w=4$, exposed synchronization took 45–46%, slightly more than QR. The dynamic window condition produced one four-byte device-to-host predicate copy and one `cuStreamSynchronize` per interior step at **both** intervals. Each batch had 62 such pairs at width 64 and 126 at width 128. At $w=1$, QR dominated at both widths. An independent sweep over host and device intervals confirmed the reported shares and matched all 752 copies to waits by scope. Grouping columns into fixed QR windows would be worth testing at width 64. This profiler leaves the transfer and its numerical guards unchanged.

On four CPU cores with JAX 0.12.1, two captures each contained the same 468 scheduled factorizations and 468 Householder products across the eight batches. At width 128 and batch 32 the QR share ranged from 15.79–17.39% for interval 4 and 43.48–48.07% for interval 1.

#### Full-statistics estimates

| Cut | Full record count | Scope |
| --- | ---: | --- |
| Fig. 2 | 72,000,000 | 200,000 per field across widths 8 through 128 |
| Fig. 3 | 12,520,000 | 50 focused fields per width at 50,000 plus 25, 59, 79 and 89 wide fields at 10,000 |
| Nishimori | 9,150,000 | 38, 45, 50 and 50 fields at 50,000 |

For each cut and width the driver estimates $N(n_4/r_4 + n_1/r_1)/3600$ transfer hours for $N$ records per field. The field counts $n_w$ include both QR guards on the archived grids. The estimates below use the earlier A800 rates $r_w$ at batch 64 for width 64 and batch 32 for width 128. They use the two critical-prior timings as proxies for all fields with the same width and QR interval, including the other cuts.

| Cut | Width | Fields at intervals 4 / 1 | Hours at interval 4 | Hours at interval 1 |
| --- | ---: | ---: | ---: | ---: |
| Fig. 2 | 64 | 43 / 32 | 4.77 | 14.09 |
| Fig. 2 | 128 | 44 / 31 | 56.68 | 159.61 |
| Fig. 3 focused | 64 | 50 / 0 | 1.39 | 0 |
| Fig. 3 wide | 64 | 74 / 15 | 0.41 | 0.33 |
| Nishimori | 64 | 2 / 48 | 0.06 | 5.28 |

Together these widths project to **242.6 A800 hours** before smaller widths, sampling, bond generation, reductions and fits. At width 128 each QR group alone exceeds 48 hours. Fitting both groups into that budget would require a combined throughput improvement of at least $4.5\times$ even if all other work were free. At the slower shared-device rates in the trace run, the width-128 projection alone rises from 216.3 to about 544 hours. Both projections use untraced calls. The full scan was not run. No fit or stored result changes.

The default writes one array archive for both figures and the Nishimori cut. The columns in each `*_value` entry are $I_c$, $[C_s]$, $[C_s^2]$, and $[|C_s|]$, with corresponding `*_sem` entries. The reference archive extracts numerical values and standard errors from `betac.jld2`, `sweep_pd_vertical.jld2` and `sweep_pd_singlespinupdates.jld2` at $\gamma=0.30$, and `sweep_pd_horizontal.jld2` at $\beta=0$. The [Zenodo record](https://doi.org/10.5281/zenodo.15227834) makes these data available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

```bash
python reproductions/2026_learning_transitions/main.py --scale test
python reproductions/2026_learning_transitions/main.py
python reproductions/2026_learning_transitions/verify.py
```
