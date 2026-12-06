# W-state tomography with binary RBMs

This migration covers the 20-qubit traces in Figure 1 of Torlai et al., using the protocol contributed by Junzi (Wow-01). The figure follows the printed panels: (a) histograms of the 20 superposed states for 50, 1,000 and 20,000 training shots, (b) overlap against the training-set size, (c) the exact phases and (d) the phases learned by the RBM. Each phase dial gives one wedge per singleton state, with the wave-function phase relative to the first state, modulo 2π, along the radius. The paper's caption describes (a) and (b) the other way round; the printed letters and the main text agree with each other, and this reproduction follows them. The random-phase experiment reconstructs the same single-excitation components from one Z basis and 38 adjacent XX/XY settings. [Paper](https://arxiv.org/abs/1703.05334) · [TensorCircuit-NG PR #280](https://github.com/tensorcircuit/tensorcircuit-ng/pull/280)

## Run and verify

From the repository root with the project dependencies installed:

```sh
folder=reproductions/2018_neural_quantum_tomography
PYTHONPATH=. python "$folder/main.py"
PYTHONPATH=. python "$folder/main.py" --scale test --out /tmp/w-tomography
PYTHONPATH=. python "$folder/verify.py"
PYTHONPATH=. python "$folder/verify.py" --out /tmp/w-tomography
```

The verifier uses NumPy to check the Z support and rotated conditional parity, recompute the final rotated likelihood, and independently check the largest positive-W fit and the random-phase amplitude normalization for each seed.

## Protocol

Each seed draws a positive-W Z stream whose prefixes feed the six shot budgets. The amplitude RBM models the full bit space with 20 visible and 20 hidden units. Training uses fresh 128-observation minibatches drawn with replacement, one block Gibbs step, and SGD. Positive-W learning starts at 1.0 and uses 2,000-update windows. Once reconstruction cross-entropy falls below one-quarter of the first window's mean, each two-window plateau with less than 25% improvement reduces the learning rate to 0.3 and then to 0.09. The next such plateau stops training. The cap is 60,000 updates. The random-phase amplitude RBM instead runs 150,000 updates at 1.0, the endpoint selected in the upstream PR. Another 6,400 independent Z shots measure held-out negative log likelihood.

The phase RBM starts from a direct relative phase estimate. Conditional on zero bits outside the two rotated sites, the measured XX and XY parities estimate the cosine and sine of the adjacent phase difference. With fitted amplitudes frozen, 48 empirical natural-gradient steps use the complete rotated data. Duplicate outcomes are weighted by multiplicity. The Fisher diagonal shift is 0.01 and the trust radius is 0.20. Phase angles are shown relative to site 1 and wrapped into the principal interval.

The direct W-sector initializer and optimizer schedule follow the upstream PR. The paper's Appendix A.3 draws a random minibatch for each phase update and scales the step by the inverse Fisher norm of the mean gradient (Eq. A23). The migrated fit uses the full grouped dataset at each step and caps the Fisher length of the damped solve direction. The paper estimates overlaps by Gibbs sampling. Here, the exact amplitude partition at 20 qubits uses 8,192-state blocks. The paper builds the histograms in (a) by Gibbs sampling the trained RBM. Here, 20,000 outcomes are drawn directly from the RBM's exact probabilities of the 20 singleton states plus one outcome for everything outside the single-excitation sector, so the bars carry the paper's finite-sample noise without Gibbs burn-in bias. The archived `populations` field keeps those exact probabilities. The plotted phase in (c, d) is the wave-function argument, half the phase RBM's log weight in the paper's Eq. (1), referenced to the first state. The 40- and 80-qubit positive-state curves in the paper are outside the migrated scope.

## Results

Every positive-W fit stopped at the final learning rate in 32,000–42,000 updates. The positive-state curves approach the exact per-site probability of 0.05 as the shot budget increases.

| Quantity | TenCirLab | TensorCircuit-NG PR #280 |
| --- | ---: | ---: |
| Positive overlap, 50 Z shots | 0.93250 | 0.89936 |
| Positive overlap, 1,000 Z shots | 0.99327 | 0.99482 |
| Positive overlap, 20,000 Z shots | 0.99376 | 0.99461 |
| Random-phase overlap, Z only | 0.16390 | 0.19205 |
| Random-phase overlap, direct XX/XY | 0.98523 | 0.99033 |
| Random-phase overlap, trained | 0.98530 | 0.99110 |
| Random-phase held-out Z NLL | 3.04769 | 3.02135 |

These are three-seed means from separate RNG streams. After phase training, overlaps range from 0.98166 to 0.98959, compared with the paper's 0.997. With exact target phases and the same learned amplitudes, the mean overlap would be 0.98739. The rotated training NLL decreases for all three seeds, while absolute overlap increases for two.

The default 20-qubit CPU run took 116 seconds from process launch to exit and peaked at 823 MiB RSS. The 8-qubit test took 8 seconds and 634 MiB. Both include compilation, simulation and plotting.

## Archive

`metrics.json` gives the per-seed outcomes, update counts and learning stops. In `raw_data.npz`, the first axis indexes seeds. Outcome arrays pack bits in site order with the first site in the most significant bit. Decode with `np.unpackbits(..., axis=-1, count=n)`. The `rotated` axis lists XX then XY for each adjacent pair from left to right. `amplitudes` gives one fit per increasing positive shot budget and finally the random-phase amplitude fit. Each parameter vector contains the visible biases, hidden biases and a row-major visible-by-hidden weight matrix.
