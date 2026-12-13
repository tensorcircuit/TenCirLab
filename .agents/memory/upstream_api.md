# Upstream API

- Upstream names can differ from the paper's: `tc.quantum.anti_flatness` and `tc.quantum.entanglement_anti_flatness` (the latter takes a state, the kept subsystem, and `dim` for qudits) are missed by a search for `antiflatness`. Search by a separator-tolerant stem and read `dir(tc.quantum)`.
- `tc.quantum.trace_distance(rho, rho0, eps=1e-12)` computes `0.5 * sum(sqrt(lambda**2 + eps))` for smooth gradients, so identical 2x2 states give `1e-6`. Pass `eps=0.0` for checks with tight tolerances that are not differentiated.
- `tc.quantum.u1_inds(n, m)` returns a NumPy array for `m == 0` and a backend tensor otherwise; wrap it in `np.asarray` when the indices are used as static NumPy indices.
- TenCirPauli's `restrict_charge` requires exact conservation: the canonical commutator with the charge must cancel to zero terms, so a one-ulp imbalance between the `XY` and `YX` coefficients of an operator built from floating-point commutators raises a sector-leakage `ValueError`. Average such an operator with its quarter turn about Z (X → Y, Y → −X on every site) before restricting it; `commutator_layers` does this.
