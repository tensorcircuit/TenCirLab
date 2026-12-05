# Variational MPS preparation with truncated brickwork circuits

The circuit is a depth-τ brickwork of general two-qubit unitaries acting on |0…0⟩.
`tencirlab.brickwork_mps` applies it layer by layer in Vidal form (right-canonical
tensors and the Schmidt values of every bond). All gates of a layer are applied and
truncated at once as one batched SVD, keeping χ singular values after every gate
without renormalizing, so the cost

F = −log |⟨ψ_targ | T U_τ … T U_1 | 0⟩|

is exact for the truncated state. It does not bound the error of the untruncated
circuit, since a discarded component can cancel part of the overlap.
The paper truncates with the center moving along a sweep. Truncating a whole layer at
once uses Schmidt weights that are only approximate after earlier truncations, so its
kept subspace differs slightly from the sweep's. Circuits optimized with the default
protocol for ξ = 1, 2, 5 up to τ = 8–10, evaluated again with the moving-center sweep
of the previous version, give the same ε to a relative 3×10⁻⁹. With strong truncation
the two differ: at N=10, χ=2, ξ=5, τ=3 they give ε = 0.0412 and 0.0411. The layer form
makes one evaluation a chain of τ batched SVDs instead of about Nτ sequential ones,
which is 2.2× faster per step on CPU.
JAX differentiates F through every truncated SVD. `tencirlab.unitary_lbfgs` updates
all gates at once by Riemannian L-BFGS on U(4)ⁿ. Tangent vectors are stored in the
Lie algebra and the retraction is U·expm(tX).

Depths grow sequentially, as in the paper's main text. Depth 1 is the warm start
of Jaderberg et al.: the target is compressed to bond dimension 1, and the gates
are products of the single-site unitaries that prepare that product state. Each
further depth appends one random layer close to the identity, exp(10⁻² A) with A
anti-Hermitian, and continues the optimization from the previous circuit. L-BFGS
runs in windows of 100 steps (1000 in the paper). A depth stops when one window
lowers F by less than a relative 10⁻² (10⁻³ in the paper), or after the iteration
cap. A run for one ξ stops early when a new layer lowers ε by less than 10%: at
that point the result is set by the iteration budget, not by depth.

The target family is the bond-dimension-2 MPS of Wolf et al. (2006), used by Malz
et al. (2024), with A⁰ = [[0, 0], [1, 1]] and A¹ = [[1, g], [0, 0]], so ξ = 1/|ln((1−g)/(1+g))|.
The paper gives no boundary condition. Here both ends are closed with the open
boundary vector (1, 1), and the state is normalized in canonical form.
`verify.py` checks ξ from the transfer matrix and from a connected ⟨Z Z⟩
correlator in the bulk.

The plotted ε = 1 − e^(−F) is therefore an estimate of the circuit's error. Every
point is recomputed by applying the optimized circuit at 2χ, as the paper does, and
in the default run the two agree to four digits at every point. This 2χ check uses
the same layer truncation, so it tests the bond cutoff, not the choice of truncation.

The paper's code is not public. Its points were read from the published figure by
pixel position, so they are accurate to a few percent in log ε.
