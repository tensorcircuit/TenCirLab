# Fig. 2(a,b) · Central magnetization after a critical Ising quench

The calculation uses the open 11 × 11 lattice, the all-`+X` product state, $h/J=3.04438$, and symmetric Trotter steps of $J\Delta t=0.04$. The column snake and the six groups of commuting $ZZ$ gates follow Fig. S3(a,b). Each folded group has bond dimension at most 16. The local real Pauli transfer matrices come from TensorCircuit-NG. [Paper](https://arxiv.org/abs/2612.46167)

The first target starts from a state-only successive deterministic compression (SDC) pass. Thereafter the calculation extends the preceding target and alternates the backward observable and forward density-matrix sweeps. Each reduced transition matrix (RTM) projection retains the row space visible to the guide, using QR for a full-rank guide and filling any vacant directions from the residual Gram matrix. Each target runs 4 to 12 half-sweeps, stopping when the mean cut overlap changes by less than $10^{-3}$ between forward sweeps. The reported magnetization is a separate contraction of the final compressed state with $X_c$. The convergence diagnostic uses the overlaps entering the projections, which the projections preserve to the rank threshold.

```sh
python main.py
python main.py --scale test --out /tmp/asoc-test
python verify.py
```

## Figure and checks

Panel (a) overlays the computed $\chi=8,16$ series on the four published ASOC series and the PEPS, PEPO and hybrid comparisons. It retains the late-time inset and uses a sparser time grid than the paper. Panel (b) shows the same new series in the early-time comparison. PEPS and PEPO are published values. SPD, NTU, NQS, Cluster IF-BP and TTN+Pauli were read from the vector PDF using the printed axes. The authors' ASOC and tensor-network data are used only for plotting and verification. [Companion data and license](https://github.com/Chi-RZ/ASOC/tree/2fae999642e1a2602dd2a6f361748fd7675ab34b/figures)

The verifier checks the same Trotter circuit on 4 × 4 against an independently implemented bit-basis statevector and checks 6 × 6 against the published exact values of Fig. S3(c). Both checks cover $Jt=0.16,0.32,0.48$. The unit tests check the folded operator on intersecting edges and the preservation of a complex overlap under genuine truncation in both spatial sweep directions.

At the 15 positive times shared with the authors' $\chi=1024$ data, the RMS discrepancy is 0.12424 for $\chi=8$ and 0.06567 for $\chi=16$. Through $Jt=0.48$ the maximum discrepancies are 0.00467 and 0.00064 respectively. At $Jt=4.96$ both series have drifted below the published oscillations: the runs give 0.59426 and 0.70068, and the published value is 0.84172. The sweeps hit the 12-half-sweep cap at nine and five target times respectively. At the last target the ranges of cut overlaps are 0.0335 and 0.0124.

The independently computed 4 × 4 reference gives a maximum absolute error of $4.25\times10^{-5}$ at $\chi=32$. On 6 × 6, the maximum absolute error against the authors' exact data is $4.55\times10^{-4}$ at $\chi=16$.

## Paper-scale limit

The implementation uses dense bonds and stores each current cut on the host in float32 while computing in float64. It overwrites the old guide after use and keeps the short tail needed for time extension. The paper additionally uses spin-flip symmetry blocks, randomized fill and CholeskyQR2 at large bond dimension. The dense host cache has an upper bound of $4(K+1)Nd\chi^2$ bytes, with $d=4$ and $K=744$ at the largest sampled time. This is about 1.4 TiB at $\chi=1024$ and 5.5 TiB at $\chi=2048$, before the short tail and working tensors. The paper reports one and four hours per half-sweep respectively on one H200 at those two bond dimensions. For the archived runs, the final target took 54.5 seconds for six half-sweeps at $\chi=8$ and 307.2 seconds for twelve at $\chi=16$, including time extension. The total default is 37.1 CPU minutes with 4.73 GB peak process RSS, including compilation. At the paper's two largest bonds, the bound for live layer environments and three MPSs rises to about 28 and 114 GB before temporary solver workspaces. Dense per-layer work is $O(N[D_W\chi^3+D_W^2\chi^2])$ for fixed physical dimension, with a full residual Gram spectrum in the fill. Follow-up tracks spin-flip blocking, bounded-memory guide storage and large-bond benchmarks. [Issue #180](https://github.com/tensorcircuit/TenCirLab/issues/180)

### Warm half-sweep benchmark

The benchmark starts on 11 × 11 at $Jt=0.16$ and extends to $Jt=0.32$ with 48 layers. The timings average the last backward and forward sweep at the second target after compilation. Both versions use the same bounds and host archive. RSS is the peak of the full benchmark process, including compilation.

| Bond dimension | Per-site dispatch | Six-site kernel blocks | Peak RSS before → after |
| --- | ---: | ---: | ---: |
| 8 | 0.69 s | 0.68 s | 0.92 → 1.63 GB |
| 16 | 2.46 s | 2.10 s | 1.02 → 1.63 GB |

Each block preserves the site's actual MPO and MPS widths and carries the log scale through its site updates. Reads of the completed cut use one PyTree device-get. On a warmed synthetic wide site with $D_W=16$, QR versus rank-deficient fill takes 25 versus 103 µs at $\chi=8$ and 34 versus 424 µs at $\chi=16$. The half-sweep timings mix both paths. With rank-deficient guides the residual path also builds and diagonalizes a $(4\chi)\times(4\chi)$ Gram matrix.

### Dense extrapolation

Fitting $a\chi^3+b$ to the two warm blocked measurements and scaling from 48 to 744 layers gives approximately 76 and 611 CPU days per half-sweep at $\chi=1024$ and 2048. This is an order-of-magnitude dense CPU extrapolation at the measured layer and solver mix. Guide rank, BLAS efficiency and accelerator throughput change with bond dimension. The sampled schedule with 4–12 half-sweeps per point has 17,376–52,128 layer updates before extension and SDC, or roughly 23–70 half-sweeps of depth 744.

A saturated 96-cut extension tail raises the host-archive budget to about 1.55 and 6.21 TiB. At the final depth, a saturated sweep reads and writes up to 6.0 and 24.2 TB over an accelerator link when each cut transfer uses float64. At 10 GB/s, those transfer volumes alone take about 10 and 40 minutes. In addition to the live arrays above, a dense wide-site residual solve with explicit projection, Gram and eigenvector buffers needs an estimated 1.8 and 7.3 GB of scratch when including a LAPACK-size eigensolver workspace. Device allocations depend on compiler reuse and the GPU solver workspace. The host archives exceed an H200's 141 GB device memory at both bonds. GPU timings and peak memory for the parity-blocked implementation remain measurements for the follow-up. [Issue #180](https://github.com/tensorcircuit/TenCirLab/issues/180)
