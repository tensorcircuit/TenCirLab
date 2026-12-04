# Differentiating Through Truncated MPS Evolution

- `tc.backend.svd(..., max_singular_values=k)` under JAX is differentiable through the truncation: its custom VJP uses the full compact SVD, so the discarded singular values enter the backward pass. No separate truncated-SVD rule is needed.
- Keep every MPS site at a fixed padded shape `(D, d, D)` so that a whole brickwork layer is one `lax.scan` over bonds. The padding rows carry zero singular values and do not change values or gradients.
- Accumulate `log` of the kept norm per gate and renormalize the center tensor; the product of raw norms underflows long before the cost does.
- Riemannian L-BFGS on unitary gates: storing tangent vectors in the Lie algebra (`U^dagger dU`, skew-Hermitian) makes vector transport the identity, which keeps the two-loop recursion trivial and stable.
