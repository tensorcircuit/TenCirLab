# Differentiating Through Truncated MPS Evolution

- `tc.backend.svd(..., max_singular_values=k)` under JAX is differentiable through the truncation: its custom VJP uses the full compact SVD, so the discarded singular values enter the backward pass. No separate truncated-SVD rule is needed.
- Keep every MPS site at a fixed padded shape `(D, d, D)` so that every evolution step compiles once. The padding rows carry zero singular values and do not change values or gradients.
- A brickwork evolution is latency-bound: a moving-center sweep is a chain of `N tau` tiny SVDs, and a GPU runs it slower than a CPU. Truncate each layer at once in Vidal form (`vmap` over disjoint pairs with Schmidt-weighted SVDs) so the chain is `tau` long; the approximate gauge after truncation changed no optimized error at four digits.
- Accumulate `log` of the kept norm per gate and renormalize the updated tensors; the product of raw norms underflows long before the cost does.
- Riemannian L-BFGS on unitary gates: storing tangent vectors in the Lie algebra (`U^dagger dU`, skew-Hermitian) makes vector transport the identity, which keeps the two-loop recursion trivial and stable.
- The default CPU SVD of JAX can return NaN on a well-conditioned matrix (seen for a 32×32 complex128 pair tensor in a long L-BFGS run; `SvdAlgorithm.QR` and SciPy's drivers handled it, and a 1e-14 perturbation removed it). An optimizer that accepts such a point never recovers, so the Armijo test in `unitary_lbfgs` treats a NaN value as a failed decrease and backtracks.
