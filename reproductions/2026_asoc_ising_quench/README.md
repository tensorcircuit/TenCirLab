# Fig. 2(a,b) · Central magnetization after a critical Ising quench

The calculation uses the open 11 × 11 lattice, the all-`+X` product state, $h/J=3.04438$, and symmetric Trotter steps of $J\Delta t=0.04$. The column snake and the six groups of commuting $ZZ$ gates follow Fig. S3(a,b). Each folded group has bond dimension at most 16. The local real Pauli transfer matrices come from TensorCircuit-NG. [Paper](https://arxiv.org/abs/2612.46167)

The first target starts from a state-only successive deterministic compression (SDC) pass. Thereafter the calculation extends the preceding target and alternates the backward observable and forward density-matrix sweeps. Sites are stored in two spin-flip parity blocks of equal size $\chi/2$. The folded layers, the product state and the probe conserve the charge that counts $Y$ and $Z$ as odd and $I$ and $X$ as even, so every tensor carries explicit charge indices and only parity-conserving blocks are contracted. Each reduced transition matrix (RTM) projection retains the row space visible to the guide: a Gaussian sketch of the transition supplies orthonormal rows and their weights, rows whose weight falls below $8\sqrt{\varepsilon}$ of the largest are dropped, and any vacant directions are filled from the residual by two steps of randomized subspace iteration. A full-rank live guide skips the fill. Each target runs 4 to 12 half-sweeps, stopping when the mean cut overlap changes by less than $10^{-3}$ between forward sweeps. The reported magnetization is a separate contraction of the final compressed state with $X_c$.

The guide cuts live in a host archive in float32 (complex64 for complex sites) while the computation runs in float64. By default each cut is spooled to a file in a temporary directory, which bounds resident host memory to the cuts in use; `--archive-dir DIR` places the files in `DIR` instead. The scratch space must hold the cuts: up to 841 cuts including the 96-cut extension tail, 50 GB at $\chi=256$, 200 GB at $\chi=512$, 791 GB at $\chi=1024$ and about 3.2 TB at $\chi=2048$. Each half-sweep prefetches the cut it will use next.

Compared with the paper's Supplement II A, two algorithmic choices differ. The paper applies spin-flip blocks only at $\chi=1024$ for $Jt>2$ and at $\chi=2048$; here every bond dimension, including $\chi=256$, stores two parity blocks of size $\chi/2$, which changes the variational space relative to the published dense $\chi=256$ series at the same total bond dimension. The paper's guided projection starts with CholeskyQR2 and falls back to a residual randomized SVD; here the guided rows come from a Householder QR of a Gaussian sketch, and vacant directions are filled by two steps of randomized subspace iteration, which the first SDC pass also uses.

```sh
python main.py
python main.py --archive-dir /path/to/dir
python main.py --scale test --out /tmp/asoc-test
python verify.py
```

## Figure and checks

Panel (a) overlays the computed $\chi=256$ series on the four published ASOC series and the PEPS, PEPO and hybrid comparisons. It retains the late-time inset and uses a sparser time grid than the paper. Panel (b) shows the same new series in the early-time comparison. PEPS and PEPO are published values. SPD, NTU, NQS, Cluster IF-BP and TTN+Pauli were read from the vector PDF using the printed axes. The authors' ASOC and tensor-network data are used only for plotting and verification. [Companion data and license](https://github.com/Chi-RZ/ASOC/tree/2fae999642e1a2602dd2a6f361748fd7675ab34b/figures)

The verifier checks the same Trotter circuit on 3 × 3 against an independently implemented bit-basis statevector in both the dense (one sector) and parity-block (two sectors) layouts; bond 256 is exact on nine sites, so the two layouts must agree with each other and with the statevector (maximum errors $2.6\times10^{-8}$ and $1.1\times10^{-8}$). It checks 4 × 4 against the statevector at $\chi=32$ (maximum error $4.9\times10^{-6}$) and 6 × 6 against the published exact values of Fig. S3(c) at $\chi=16$ (maximum error $7.2\times10^{-4}$). Dense and parity-block runs at $\chi=16$ differ by at most $1.6\times10^{-4}$ on 4 × 4 and $1.2\times10^{-4}$ on 6 × 6. The unit tests check the folded operator on intersecting edges, the parity-block layout against a dense folded layer, the guided truncation's preservation of a complex overlap under genuine truncation in both spatial sweep directions, and the archive's round trip and file-backed mode.

## Results at $\chi=256$

At the 15 positive times shared with the authors' $\chi=1024$ data, the RMS discrepancy is 0.00399 and the maximum is 0.01203; through $Jt=0.48$ the maximum discrepancy is $1.7\times10^{-5}$. Against each published series at the times it provides:

| Published series | Common times | Max difference | RMS |
| --- | ---: | ---: | ---: |
| $\chi=256$ | 13 | 0.00268 | 0.00096 |
| $\chi=512$ | 13 | 0.00429 | 0.00208 |
| $\chi=1024$ | 15 | 0.01203 | 0.00399 |
| $\chi=2048$ | 5 | 0.01674 | 0.00982 |

At $Jt=4.96$ the run gives 0.83378; the published $\chi=256$, 512, 1024 and 2048 values are 0.83318, 0.83807, 0.84172 and 0.84709. The run takes 4 to 12 half-sweeps per target, 80 in total, with cut-overlap ranges from $6.1\times10^{-7}$ at $Jt=0.16$ to $4.7\times10^{-3}$ at $Jt=3.04$. The $\chi=256$ run lies closest to the published $\chi=256$ series, and the late-time differences between the published series themselves grow with bond dimension.

## Cost and paper-scale estimate

The default run (11 × 11, 15 targets through $Jt=4.96$, 744 layers at the last target, $\chi=256$, file-backed archive in a temporary directory) takes 2 h 44 min on one H200: 80 half-sweeps and 28,320 layer updates, about 0.35 s per layer update including extension and the initial SDC pass. Peak device allocation is 1.68 GB, peak host RSS is 5.1 GB and the scratch files hold 841 cuts of 0.060 GB each, 50 GB in total. The half-sweep time grows from 33 s at $Jt=0.16$ to 236 s at $Jt=4.96$ as the depth grows.

Warm benchmarks on one H200 with the real 11 × 11 circuit layers, saturated random guides and the file-backed archive:

| Bond dimension | Forward s/layer | Backward s/layer | Peak device GB | Peak host RSS GB | Cut GB | 841 cuts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 0.28 | 0.28 | 1.5 | 1.9 | 0.060 | 50 GB |
| 512 | 0.48 | 0.48 | 5.8 | 2.6 | 0.238 | 200 GB |
| 1024 | 1.64 | 2.27 | 22.5 | 5.5 | 0.941 | 791 GB |

With the in-memory archive the peak host RSS at $\chi=1024$ is 20.3 GB instead of 5.5 GB. At $\chi=1024$ a 744-layer half-sweep projects to 20–28 minutes, inside the paper's reported one hour; the paper reports four hours at $\chi=2048$.

**Complete Fig. 2 schedule.** The companion data through $Jt=4.96$ have 57 positive targets at $\chi=1024$ and 15 at $\chi=2048$ (starting at $Jt=2.88$). Their circuit depths sum to 21,576 and 8,676 layers. At $\chi=1024$, 4 to 12 half-sweeps per target at the measured 1.64 and 2.27 s per forward and backward layer give 47 to 141 h, plus a 10 h extension pass (one forward pass over the same layers), or 57 to 150 h (2.4 to 6.3 days) on one H200. At $\chi=2048$, scaling the per-layer times fourfold (6.6 and 9.1 s, consistent with 1.5–2 h per 744-layer half-sweep) gives 75 to 226 h plus a 16 h extension, or 91 to 242 h (3.8 to 10 days); this is an extrapolation, not a measurement, as is the roughly 90 GB of device memory. These estimates use the warm benchmark with saturated random guides and a file-backed archive over short sweeps. The measured $\chi=256$ default averaged 0.35 s per layer update against 0.28 s warm, a factor 1.25; rank-deficient guides add residual-fill work, and sustained archive I/O on long sweeps may not stay in the page cache. [Issue #180](https://github.com/tensorcircuit/TenCirLab/issues/180) tracks the remaining large-bond runs.
