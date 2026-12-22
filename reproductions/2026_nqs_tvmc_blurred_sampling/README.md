# Blurred-sampling tVMC

Figure 5(a,b) compares standard time-dependent variational Monte Carlo with Hamiltonian-induced blurred sampling at $q=0.5$. Both use the same Born chains, ansatz, step sizes, and regularizer. The blur moves a fraction of the sampled configurations to uniformly chosen off-diagonal Hamiltonian neighbors before the TDVP moments are estimated. The importance weights account for the different degrees of the source configurations. Direct amplitude derivatives retain contributions from wave-function nodes.

Run from this directory in the TenCirLab environment with access to the package:

```sh
python main.py
python verify.py
python main.py --scale test --out test_output
python verify.py --out test_output
```

| Panel | Dynamics | Observable | Default |
|---|---|---|---|
| 5(a) | $H=Y$ from $(1,1)/\sqrt{2}$ | $\langle Z\rangle$ | 8,192 chains, fixed Dormand–Prince fifth-order update, $\Delta t=0.001$, through $t=2$ |
| 5(b) | Open $2\times2$ Heisenberg square, $S^z=0$, with vertical bonds quenched from $+1$ to $-1$ | $\langle\mathbf S_0\cdot\mathbf S_1\rangle$ | 16,384 chains, Heun, physical $\Delta t=0.001$, through physical time 6 |

The published plot and its public driver use one vertical bond in panel (b) and plot physical time divided by four. The text describes a sum over the two vertical bonds. In panel (a), the $Z=-1$ node is the computational ket $\lvert1\rangle$. The caption calls it ket $\lvert0\rangle$. The fixed step follows the public driver and migration source. Table II instead describes adaptive RK45 and supplies the 8,192 chains used here. The companion notebook and its stored log use 16,384 chains in (a), which affects how often a near-nodal configuration is missed. Each stage refreshes the Markov chains with four proposals per chain. Both panels use float64/complex128. In (b), the paper defines the blur on nonzero Hamiltonian connections and assigns a degree to each source configuration. The companion implementation draws from padded connections and uses a fixed degree when evaluating the mixture density.

The four-spin, one-hidden-unit RBM is prepared at startup with stochastic reconfiguration in the Marshall gauge. The JAX preparation uses the seed, optimizer parameters, and estimated-energy stopping criterion of the migration source with its own samples and initializer. Both samplers and exact evolution start from the resulting state. For the Schmitt filter the nominal SNR threshold is 2 in the public driver's force-row convention, equivalent to $2/N_s$ when the signal is a mean and the noise is its standard error.

The supplied data include observables, variational parameters, normalized initial states in the working basis, infidelity, and effective sample fraction. We evaluate both observables by exact expectation on the evolved states. The companion notebook measures the standard and blurred observables by Monte Carlo, so its curves also include observable sampling noise. This measurement choice does not affect the evolved trajectories, since the metric and force in both implementations are Monte Carlo estimates. Each effective sample fraction after time zero uses the first force evaluation of the preceding step. The exact reference uses TensorCircuit-NG's Krylov evolution with the full sector dimension. The verifier checks it against the analytic single-spin result and a physical-basis matrix exponential for the square.

## Comparison with the TensorCircuit-NG migration source

In panel (a), the standard curve matches the stored trajectory, and the blurred curve differs by less than $6\times10^{-16}$. In panel (b), the standard trajectory first exceeds an absolute error of 0.05 at plotted time 0.729, compared with 0.72525 in TensorCircuit-NG at seed 1500; Appendix B.4 of the paper places the breakdown near $t\approx0.7$. Its largest error is 0.111 versus 0.499 in the source, so the post-breakdown trace has a similar shape but a much smaller excursion. The blurred error against the run's own exact reference is $4.8\times10^{-6}$ versus $4.4\times10^{-6}$ in the source. The two exact reference curves for panel (b) differ by at most 0.00786 with the independently prepared initial states.

The reproduction is marked partial because the standard four-spin curve does not match the published trace quantitatively after breakdown. Both implementations estimate the TDVP metric and force by Monte Carlo. The failure onset is reproduced, but near the node ordinary tVMC has a finite-sample support-mismatch bias: the changed initial state, samples, random streams, and MCMC proposals here are plausible contributors to the different post-breakdown trace, and no controlled comparison isolates their effects. Our JAX stochastic reconfiguration preparation stops after 76 updates with energy error 0.00410 and infidelity 0.00138, whereas the migration source's initial state stops after 39 updates with energy error 0.00375. Evaluating observables as exact expectations on the evolved states rather than by the authors' Monte Carlo measurement removes only measurement noise from the plotted curves; it does not change the trajectories or explain the standard-trace difference. The blurred curves agree with exact evolution to $4.1\times10^{-15}$ in panel (a) and $4.8\times10^{-6}$ in panel (b).
