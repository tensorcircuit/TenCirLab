# Figure 2(a) · Dynamical response on random regular graphs

The simulation starts with a graph state on a random 3-regular graph. The transverse field is $h=1$, the bond couplings are uniform on $[-1,1]$, and the single-site depolarization rates follow Eq. (57). The edge observable from Eq. (59) starts at zero, rises at rate $2J_{ij}$, and decays back toward zero. The local-noise ratios straddle the parity-frame positivity threshold at $\alpha=1$. [Paper](https://arxiv.org/abs/2612.30780)

The word-changing jumps use the absolute Pauli transfer coefficients and carry their signs. For a fixed word path, averaging the same-word sign flips together with their Feynman–Kac correction gives the weight $\exp[\int (L_{PP}+\sum_{R\ne P}|L_{PR}|)\,dt]$. The word path is independent of the noise ratio, so all five curves use the same trajectories. Each shaded band shows one Monte Carlo standard error. Figure 2(b), which isolates the growth of the Feynman–Kac weights on square lattices, is outside the target.

The default uses 10,000 sites and 500,000 independent paths, each evaluated at 51 observation times. The paper gives no graph, coupling, or edge seed. The run samples one positive-coupling edge to match the sign of the published response, obtaining $J_{ij}=0.178$. The weakest-noise curve peaks at 0.0145 near $t=0.10$ versus approximately 0.025 near $t=0.12$ in the paper. The other peaks retain the reported ordering, and by $t=0.5$ every response is within one standard error of zero.

The four-site exact check builds the graph state and vectorized Lindbladian through public TensorCircuit APIs. It compares every nonzero time in the test run with exact evolution and checks the derivative at zero against $2J_{ij}$.
