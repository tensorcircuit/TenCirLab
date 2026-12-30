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

The independently computed 4 × 4 reference gives a maximum absolute error of $4.60\times10^{-5}$ at $\chi=32$. On 6 × 6, the maximum absolute error against the authors' exact data is $4.55\times10^{-4}$ at $\chi=16$.

## Paper-scale limit

The implementation uses dense bonds and stores each current cut on the host in float32 while computing in float64. It overwrites the old guide after use and keeps the short tail needed for time extension. The paper additionally uses spin-flip symmetry blocks, randomized fill and CholeskyQR2 at large bond dimension. The dense host cache has an upper bound of $4(K+1)Nd\chi^2$ bytes, with $d=4$ and $K=744$ at the largest sampled time. This is about 1.4 TiB at $\chi=1024$ and 5.5 TiB at $\chi=2048$, before the short tail and working tensors. The paper reports one and four hours per half-sweep respectively on one H200 at those two bond dimensions. For the archived runs, the final target took 62.2 seconds for six half-sweeps at $\chi=8$ and 335.6 seconds for twelve at $\chi=16$, including time extension. The total default is 40.5 CPU minutes with 2.27 GB peak process RSS. At the paper's two largest bonds, the bound for live layer environments and three MPSs rises to about 28 and 114 GB before temporary solver workspaces. Dense per-layer work is $O(N[D_W\chi^3+D_W^2\chi^2])$ for fixed physical dimension, with a full residual Gram spectrum in the fill. Follow-up tracks spin-flip blocking, bounded-memory guide storage and large-bond benchmarks. [Issue #180](https://github.com/tensorcircuit/TenCirLab/issues/180)
