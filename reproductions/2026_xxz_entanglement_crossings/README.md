# Symmetry spectroscopy in the disordered XXZ chain

[Chen and Wang, arXiv:2612.40495v1](https://arxiv.org/abs/2612.40495v1), Figure 1(d) and Table S1.

## Setup

The default uses the open 10-spin chain at longitudinal field 3, four disorder seeds (1–4), and two products of half-chain eigenstates per seed. Disorder uses NumPy's default generator, whose algorithm the paper does not specify. TenCirPauli constructs the half-chain Hamiltonians and the zero-magnetization reference directly in their fixed-charge bases. The $V_2$ and $V_3$ evolutions use the fixed down-spin number modulo two and three, respectively. The other two perturbations use the full Hilbert space. Each Hamiltonian's exact eigensystem is reused for both preparations and for all time windows.

The coarse search uses nine leading Schmidt weights from $Jt=0$ to 40 at intervals of 0.01. The candidate filter uses the adjacent gap, the lower weight, and the overlap test in Appendix III. Successively finer nine-point grids refine the gaps. The subsystem charges are read from the eigenvectors of the conserved reference reduced state immediately before each crossing. After the 0.2 temporal isolation cut the counts for $|\Delta|=1,2,3$ are 179, 65, and 5, matching the paper.

## Comparison

Figure 1(d) shows the six median-gap series at the four published breaking strengths. The three $V_1$ curves span the linear, quadratic, and cubic openings. The $V_{23}$ curve for $|\Delta|=1$ is quadratic and the parity-protected $V_2$ control is plotted at the $10^{-12}$ display floor. The paper's parity-control markers sit around $(5–6)\times10^{-12}$, and ours sit at the $10^{-12}$ plotting floor. Both are below the $10^{-9}$ fitting threshold. The difference is in the numerical residual, with no resolved physical gap. At the largest strength one of the 179 $V_2$, $|\Delta|=1$ gaps exceeds the fitting threshold because the crossing shifts beyond the search window. A separate parity-block solve located it at $Jt=38.42286$, in agreement with Appendix III. Event-wise fits require at least two points above $10^{-9}$.

Table S1 uses medians of event-wise log–log slopes. Each entry below is the calculated value with the published value in parentheses.

| Perturbation | $\lvert\Delta\rvert=1$ | $\lvert\Delta\rvert=2$ | $\lvert\Delta\rvert=3$ |
| --- | ---: | ---: | ---: |
| $V_1$ | 0.9958 (1.00) | 1.9941 (1.99) | 2.9699 (2.97) |
| $V_2$ | — | 0.9992 (1.00) | — |
| $V_3$ | — | — | 0.9995 (1.00) |
| $V_{23}$ | 1.9993 (2.00) | 0.9994 (1.00) | 0.9988 (1.00) |

Panels 1(a–c), Figures 2–3, and the larger-chain checks in Figure S1 are outside the selected target. The test scale runs two preparations of one 8-spin realization at spacing 0.02. At this size and seed the retained sample contains charge differences one and two. The published archive holds the raw gaps in perturbation, strength, event order. Its event columns are reference time, zero-based upper rank, and absolute subsystem charge difference.

## Run

```bash
python reproductions/2026_xxz_entanglement_crossings/main.py
python reproductions/2026_xxz_entanglement_crossings/verify.py
```
