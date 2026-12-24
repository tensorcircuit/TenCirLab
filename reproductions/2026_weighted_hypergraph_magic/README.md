# An Efficient Classical Algorithm for Computing Magic in Weighted Hypergraph States, with Applications to T-Count Estimation

[Funata, Salazar, and Chuan, arXiv:2612.38655](https://arxiv.org/abs/2612.38655)

Figure 5(a) shows the largest second stabilizer Rényi entropy over 300 equally spaced phases from 0 to \(2\pi\) for each complete \(k\)-uniform weighted hypergraph with \(2\leq k\leq n\leq20\). The outlines and dots mark the maximizing \(k\) for each \(n\). Figure 5(b) shows the row maximum divided by \(n\), with the paper's 0.5 guide.

Each Pauli class is determined by the number of flipped sites and the counts of \(Y\) and \(Z\). The symmetric-state component contracts the Hamming weights on the flipped and unflipped subsets separately. It weights each representative by its multiplicity before evaluating the second stabilizer Rényi entropy. The physical state, entropy definition, and phase grid are those of the paper.

Run `python main.py` for the published grid and `python verify.py` to compare its row maxima with the published figure. The test scale uses \(n\leq6\) and 24 phases. The component test expands an arbitrary symmetric state to a full statevector and checks the entropy with TensorCircuit-NG's exact fast Walsh–Hadamard transform.
