"""
Brickwork circuits applied to a matrix product state at fixed bond dimension.

An MPS of ``N`` sites is a static-shape array ``(N, D, d, D)`` with indices (left
bond, physical, right bond); unused bond entries are zero, and the open boundaries
use bond index 0. Gates of a depth-``tau`` brickwork are an array ``(tau, N // 2,
d*d, d*d)``: layer ``l`` acts on bonds ``(2i + l % 2, 2i + l % 2 + 1)``, so odd layers
use the first ``N // 2 - 1`` entries. ``N`` is even. Gate matrices use the order
(left, right) for both output and input, as in TensorCircuit.

Each gate is followed by a truncated SVD that keeps ``bond_dim`` singular values
without renormalizing the state; the discarded weight enters the logarithm of the
norm, which is accumulated separately so that the stored tensors stay normalized.
Every function is differentiable through the truncations, as used for variational
state preparation by R. Cioli and D. A. Korbany, arXiv:2612.04521.
"""

import jax
import jax.numpy as jnp
import tensorcircuit as tc


def product_mps(states: jax.Array, bond_dim: int) -> jax.Array:
    """Product state of normalized single-site vectors ``states`` of shape (N, d)."""
    n_sites, dim = states.shape
    tensors = jnp.zeros((n_sites, bond_dim, dim, bond_dim), dtype=states.dtype)
    return tensors.at[:, 0, :, 0].set(states)


def pad_mps(tensors: list[jax.Array], bond_dim: int) -> jax.Array:
    """Stack MPS tensors of shapes (D_l, d, D_r) into the padded array layout."""
    return jnp.stack(
        [
            jnp.pad(t, ((0, bond_dim - t.shape[0]), (0, 0), (0, bond_dim - t.shape[2])))
            for t in tensors
        ]
    )


def compress_mps(tensors: jax.Array, bond_dim: int) -> jax.Array:
    """
    Normalized SVD compression of an MPS to ``bond_dim``, centered on site 0.

    The MPS is brought to left-canonical form and then truncated bond by bond from
    the right, keeping the ``bond_dim`` largest Schmidt values of each cut. The
    result keeps the padded layout at the new bond dimension.
    """
    n_sites = tensors.shape[0]
    sites = [tensors[0, :1], *tensors[1:-1], tensors[-1, :, :, :1]]
    mps = tc.MPSCircuit(n_sites, tensors=sites, center_position=0)
    mps.position(n_sites - 1)
    for site in range(n_sites - 2, -1, -1):
        mps.reduce_dimension(site, split={"max_singular_values": bond_dim})
    mps.normalize()
    return pad_mps(mps.get_tensors(), bond_dim)


def _sweep(tensors: jax.Array, gates: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Apply gates on every bond from left to right with the center moving along."""
    bond, dim = tensors.shape[1:3]

    def step(carry, inputs):
        center, log_norm = carry
        right, gate = inputs
        theta = jnp.einsum("asb,btc->astc", center, right)
        theta = jnp.einsum("uvst,astc->auvc", gate.reshape((dim,) * 4), theta)
        left, s, vh, _ = tc.backend.svd(
            theta.reshape(bond * dim, dim * bond), max_singular_values=bond
        )
        norm = jnp.linalg.norm(s)
        center = ((s / norm)[:, None] * vh).reshape(bond, dim, bond)
        return (center, log_norm + jnp.log(norm)), left.reshape(bond, dim, bond)

    (last, log_norm), lefts = jax.lax.scan(
        step, (tensors[0], jnp.zeros((), tensors.real.dtype)), (tensors[1:], gates)
    )
    return jnp.concatenate([lefts, last[None]]), log_norm


def _flip(tensors: jax.Array) -> jax.Array:
    return tensors[::-1].transpose(0, 3, 2, 1)


def _layer_gates(gates: jax.Array, n_sites: int) -> jax.Array:
    """
    Gates on all N - 1 bonds of every layer, in the sweep frame of that layer.

    Even layers sweep left to right; odd layers sweep the reversed chain, where a
    gate on original sites (j, j+1) acts on reversed sites with swapped legs.
    """
    tau, half, size = gates.shape[:3]
    dim = round(size**0.5)
    swapped = gates.reshape(tau, half, *(dim,) * 4).transpose(0, 1, 3, 2, 5, 4)
    swapped = swapped.reshape(gates.shape)
    full = jnp.broadcast_to(
        jnp.eye(size, dtype=gates.dtype), (tau, n_sites - 1) + (size, size)
    )
    full = full.at[0::2, 0::2].set(gates[0::2])
    return full.at[1::2, 1::2].set(swapped[1::2, : half - 1][:, ::-1])


def apply_brickwork(
    tensors: jax.Array, gates: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """
    Apply a brickwork to a normalized MPS with its orthogonality center on site 0.

    Returns the normalized tensors and the logarithm of the norm the truncations
    kept. The center ends on the last site after an odd number of layers and on
    site 0 after an even number. The bond dimension is that of the input.
    """
    layers = _layer_gates(gates, tensors.shape[0])

    def layer(carry, layer_gates):
        state, log_norm = carry
        state, lost = _sweep(state, layer_gates)
        return (_flip(state), log_norm + lost), None

    (state, log_norm), _ = jax.lax.scan(
        layer, (tensors, jnp.zeros((), tensors.real.dtype)), layers
    )
    if gates.shape[0] % 2:
        state = _flip(state)
    return state, log_norm


def mps_overlap(bra: jax.Array, ket: jax.Array) -> jax.Array:
    """``<bra|ket>`` for two MPS of any bond dimensions."""

    def step(env, sites):
        a, b = sites
        return jnp.einsum("ab,asc,bsd->cd", env, a.conj(), b), None

    env = jnp.zeros((bra.shape[1], ket.shape[1]), ket.dtype).at[0, 0].set(1)
    env, _ = jax.lax.scan(step, env, (bra, ket))
    return env[0, 0]


def brickwork_log_fidelity(
    gates: jax.Array, start: jax.Array, target: jax.Array
) -> jax.Array:
    """
    ``-log |<target| T U_tau ... T U_1 |start>|``, truncating by ``T`` after each gate.

    The bond dimension of ``start`` sets the truncation. This is the cost of the
    truncated state. It is not a bound on the untruncated fidelity: a discarded
    component can cancel part of the overlap. Compare with a larger bond dimension
    to estimate the error of the circuit itself.
    """
    state, log_norm = apply_brickwork(start, gates)
    return -jnp.log(jnp.abs(mps_overlap(target, state))) - log_norm


def product_layer(states: jax.Array) -> jax.Array:
    """
    One even brickwork layer of products of single-site unitaries mapping ``|0>`` to
    the normalized ``states`` of shape (N, d), shape ``(1, N // 2, d*d, d*d)``.

    Used with ``compress_mps(target, 1)`` as the warm start of B. Jaderberg et al.,
    Phys. Rev. Res. 8, 013081 (2026).
    """
    dim = states.shape[1]
    basis = jnp.eye(dim, dtype=states.dtype)
    rows = jnp.concatenate(
        [
            states[:, None, :],
            jnp.broadcast_to(basis[1:], (states.shape[0], dim - 1, dim)),
        ],
        axis=1,
    )
    q, r = jnp.linalg.qr(rows.swapaxes(1, 2))
    # The first column of q maps |0> to the state; a site equal to a basis state
    # makes later columns of r vanish, and their phase is then arbitrary.
    phases = jnp.diagonal(r, axis1=1, axis2=2)
    phases = jnp.where(jnp.abs(phases) > 0, phases / jnp.abs(phases), 1)
    unitaries = q * phases[:, None, :]
    pairs = jnp.einsum("iab,icd->iacbd", unitaries[0::2], unitaries[1::2])
    return pairs.reshape(1, states.shape[0] // 2, dim * dim, dim * dim)
