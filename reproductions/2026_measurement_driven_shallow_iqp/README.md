# Measurement-driven IQP sampling on a square grid

Chenfeng Cao and Jens Eisert use mid-circuit measurements and classical feedforward to generate long Pauli rotations at constant two-qubit depth. We reproduce the checkerboard and parity spectrum in Figure 2(a,b) and compare three finite-size collision distributions in Figure 3(b). The paper's sampling-hardness argument additionally assumes its average-case complexity conjecture. [Published paper](https://doi.org/10.1103/4b99-xmqn) · [Protocols and Supplemental Material](https://arxiv.org/html/2505.04705v3)

## Figure 2(a,b)

![Sampled checkerboard and parity-architecture spectrum](outputs/result.png)

The schematic shows a sampled Hamiltonian path through alternating system and auxiliary sites. Each of eight measured circuits on the 41 × 41 grid contains 841 systems and 840 auxiliaries. We propagate Z operators in the TensorCircuit-NG stabilizer simulator, diagonalize $(2A-1)(2A-1)^T/n$, and compare with eight 32-layer local CNOT circuits. The mean full-spectrum Kolmogorov distances to Marchenko–Pastur are **0.00639** and **0.58353**, respectively. In the displayed bins, the maximum cumulative-mass differences from the paper are **0.00541** and **0.00759**. Thin colored curves give Gaussian kernel estimates for the displayed eigenvalues. The comparison uses histogram masses.

## Figure 3(b)

![Per-circuit absolute Haar collision deviation versus system size](outputs/figure3b.png)

Blue circles denote measured IQP, red upward three-stroke markers denote $Z_\theta$ + CNOT, and gray downward three-stroke markers denote $Z_\theta$ + $\mathrm{CZ}_\theta$ + SWAP. The paper places their shared legend in panel (a). We use the published size coordinates, log axis, offsets and horizontal jitter.

For each circuit $C$ we compute the exact X-basis distribution $p_C$, its collision probability $\chi_C=\sum_xp_C(x)^2$, and the Haar ratio $R_C=(2^n+1)\chi_C/2$. Each dot gives $|R_C-1|$ for one independently sampled circuit. The **17,000 circuits** provide 1,000 draws per size and family. Each table entry gives the visible median as **simulation / paper**, using the same plot window $[0.0003,30]$.

| System qubits | Measured IQP | Z + CNOT | Z + controlled phase + SWAP |
|---:|---:|---:|---:|
| 5 | 0.1517 / 0.1443 | — | — |
| 6 | — | 0.1399 / 0.1399 | 0.2562 / 0.2277 |
| 8 | 0.09479 / 0.1006 | — | — |
| 9 | — | 0.1041 / 0.09586 | 0.6459 / 0.6185 |
| 12 | — | 0.07481 / 0.09036 | 1.227 / 1.143 |
| 13 | 0.03734 / 0.03898 | — | — |
| 16 | — | 0.09064 / 0.08322 | 2.199 / 2.139 |
| 18 | 0.01501 / 0.01565 | — | — |
| 20 | — | 0.09192 / 0.0858 | 3.952 / 3.529 |
| 25 | 0.004113 / 0.004011 | 0.08674 / 0.08708 | 5.84 / 6.21 |

The selected panels are **reproduced** at these sizes and sample counts. The largest residual is the 12-site CNOT control (median 0.07481 versus 0.09036), followed in CDF distance by the 20-site controlled-phase/SWAP control (3.952 versus 3.529). The smallest nominal two-sample p-value is 0.0105, or 0.179 after Holm adjustment across 17 comparisons. Maximum empirical CDF gaps within the plot window are **0.041 / 0.072 / 0.067** for measured IQP, CNOT and controlled phase with SWAP. At 25 sites the measured mean Haar ratio is **1.01050** (95% whole-circuit bootstrap interval 1.008–1.013). All 1,000 draws enter that mean, including points outside the window.

### The controlled-phase/SWAP schedule

The paper gives a nearest-neighbour square grid, a gate set and comparable depth. The local gate sequence is unpublished. Our grid IQP control covers four horizontal or vertical bond colors. On each color it applies controlled phase, SWAP, a fresh controlled phase and SWAP. This restores the sites before changing color. The two blocks have 16 native two-qubit layers each, with three independent single-Z epochs as in Eq. (1). Summing the independent uniform phases on each bond modulo $2\pi$ gives the law of one uniform phase per distinct grid edge.

On a 5 × 5 register this gives **40** logical bonds. Resampling a matching at every controlled phase and SWAP instead gave **112.9** distinct logical bonds on average over 256 routed 32-layer sequences. The earlier 25-qubit visible median was **0.0361** with 32 layers (96 circuits) or **0.977** with 16 layers (48 circuits). Keeping the grid bonds at 32 layers gives **5.84**, against **6.210** in the paper. The CNOT control uses 32 independent maximal grid matchings with random directions.

A fourth-moment calculation checks this mechanism independently. Averaging the on-site phases leaves two disjoint sets of flipped sites. Averaging a controlled phase rules out an edge between them. For the graph $G$ of distinct logical bonds this gives

$$
\mathbb{E} R_C = \frac{2^n+1}{2\,4^n}
\#\{(A,B): A\cap B=\varnothing,\ E_G(A,B)=\varnothing\}.
$$

On the 25-site grid the exact mean ratio is **9.85575** and the simulation gives **9.47** (95% interval 8.984–9.99). These are unconditional means. The plotted median uses an absolute deviation and a finite window. Agreement supports a fixed-logical-grid interpretation. The authors' routing remains unknown.

### The five-qubit point

Split-and-mend reroutes preserve both endpoints. A row snake on an intact odd square fixes opposite corners. In Figure 2(a), tracing the thick links gives **the upper-left and lower-left corners**. We seed odd squares with a path between same-side corners and sample all eight square symmetries. This choice is motivated by the schematic. Protocol 2 describes a zigzag initialization and gives no endpoint distribution for Figure 3(b). On even squares the same lower-left auxiliary is absent throughout the circuit, and every symmetry preserves that physical board.

Five systems and four auxiliaries form a 3 × 3 board with only 40 directed Hamiltonian paths. In independent runs of 10,000 circuits each, one fixed diagonal, both diagonals, and same-side corners admitted 4, 8 and 16 directed paths. Their respective median deviations were **0.280, 0.185 and 0.149**. Their empirical CDF distances to the paper were **0.285, 0.127 and 0.029**. The paper's median is **0.1443** (nominal 95% order-statistic interval 0.1356–0.1527). The primary 1,000 rerouted five-qubit circuits give **0.1517** (0.1417–0.1641). The optional sensitivity run also fixes each of 256 independently drawn architectures and varies its angles 1,000 times.

Each circuit uses two staircases with two forward/backward paths each, 2,000 reroutes per path, and $\mathfrak r_1=\mathfrak r_2=1$. Each directional round uses a forced copy/write pair and an extra pair on eligible neighbours in path order. Protocol 1 permits $j=i$ in the extra copy and requires $k>j+1$ in the extra write. The End Matter counts $4\mathfrak D$ layers per staircase. Scheduling all four native sublayers in every directional round gives $8\mathfrak D$. We count native sublayers in the controls. At 16 native layers the restored-bond control still covers every edge and has the same distribution as at 32. The independently routed control changes coverage with depth.

## Data and verification

The run writes two PNGs and one [numerical archive](outputs/samples.npz). Open it with `np.load("outputs/samples.npz", allow_pickle=False)`. The `collisions` table contains sample IDs, normalization, $\chi_C$, $R_C$ and plotted deviations. The `collision_summary` table contains unconditional means, 4,000-resample whole-circuit intervals, visible quartiles, source readings and two-sample Kolmogorov–Smirnov distances. The paper median intervals and two-sample p-values are nominal under independent published draws. Whether the authors varied angles on a shared architecture is unknown. The remaining arrays hold the path, eigenvalues, covariance diagnostics and displayed spectrum bins.

The separate [paper readings](reference/paper.npz) contain **16,863 visible marker heights** digitized from Figure 3(b) and **53 histogram bins** from Figure 2(b). We calibrated the source vectors using horizontal ticks 6 and 26 and logarithmic ticks 1 and 0.001 in Figure 3(b). Markers outside the axes are excluded. Spectral masses are normalized within their displayed bin edges. The article makes the underlying simulation data available from the authors upon request. [Author figure source](https://arxiv.org/src/2505.04705v3) · [Published article](https://doi.org/10.1103/4b99-xmqn)

Run the commands in this reproduction directory with the TenCirLab environment active.

```sh
python main.py --scale test --out test-results
python main.py --scale default
python verify.py
python verify.py --sensitivity
python main.py --scale default --routed-control --circuits-per-size 96 --out routed-results
```

The default uses six CPU workers. Seeds depend on family, size and sample ID. The physical TCNG check resolves all 16 X-readout branches in each five-system/four-auxiliary round, then compares the corrected X-basis probabilities with the Walsh result at absolute tolerance $2\times10^{-12}$. The maximum normalization error in the 17,000 archived distributions is 5.55e-16. Separate checks cover the restored and rerouted controlled-phase schedules at both supported depths, the fixed board, the single-bond angle average and the projector identity in Theorem 1.

The test took **13.3 s** on two CPU cores and **399 MiB** peak RSS. The complete paper-size run took **67 min 41 s** with six workers sharing 24 CPU cores, reaching **10.02 GiB** peak process-tree proportional memory sampled every two seconds. On the same four cores, two warmed evaluations per coordinate, including circuit construction, transforms and synchronized reduction, averaged **0.476 s** at 18 measured sites and **16.48 / 12.55 / 13.12 s** for the three 25-site families. Peak process RSS reached **1.67 GiB**. The measured 21 × 21 and 41 × 41 architectures including rank and spectrum diagnostics took **1.42 / 4.72 s**, respectively.

Figure 2(c,d)'s minimum-depth scans, Figure 3's entanglement and noise panels, and Figure 4's reservoir-classification task are outside the selected targets.
