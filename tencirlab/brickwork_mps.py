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
All gates of a layer are truncated together, so one evolution is a chain of
``tau`` batched SVDs rather than ``tau (N - 1)`` sequential ones.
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


def _pair(
    weights: jax.Array, left: jax.Array, right: jax.Array, gate: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Gate and truncate one pair of right-canonical sites with left Schmidt values."""
    bond, dim = left.shape[:2]
    theta = jnp.einsum("asb,btc->astc", left, right)
    theta = jnp.einsum("uvst,astc->auvc", gate.reshape((dim,) * 4), theta)
    _, s, vh, _ = tc.backend.svd(
        (weights[:, None, None, None] * theta).reshape(bond * dim, dim * bond),
        max_singular_values=bond,
    )
    vh = vh.reshape(bond, dim, bond)
    s = jnp.real(s)
    norm = jnp.linalg.norm(s)
    left = jnp.einsum("astc,ktc->ask", theta, vh.conj()) / norm
    return left, vh, s / norm, jnp.log(norm)


def _layer(
    tensors: jax.Array, schmidt: jax.Array, gates: jax.Array, offset: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """All gates of one layer on pairs ``(offset + 2i, offset + 2i + 1)`` at once."""
    pairs = (tensors.shape[0] - offset) // 2
    stop = offset + 2 * pairs
    sites = tensors[offset:stop].reshape(pairs, 2, *tensors.shape[1:])
    left, right, s, lost = jax.vmap(_pair)(
        schmidt[offset:stop:2], sites[:, 0], sites[:, 1], gates[:pairs]
    )
    pair_sites = jnp.stack([left, right], 1).reshape(2 * pairs, *tensors.shape[1:])
    tensors = tensors.at[offset:stop].set(pair_sites)
    return tensors, schmidt.at[offset + 1 : stop : 2].set(s), jnp.sum(lost)


def apply_brickwork(
    tensors: jax.Array, gates: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """
    Apply a brickwork to a normalized product MPS, truncating each layer at once.

    The state is kept in right-canonical form together with the Schmidt values of
    every bond (M. B. Hastings, J. Math. Phys. 50, 095207 (2009)). All gates of a
    layer act on disjoint pairs, so they are applied and truncated as one batched
    SVD of the Schmidt-weighted pair tensor, and the sequential chain has length
    ``tau``. After truncations the stored weights are only approximately the Schmidt
    values, so the kept subspace of each gate is close to, but not exactly, the
    optimal one of a moving-center sweep. The returned tensors represent the
    truncated state divided by the exponential of the returned logarithm of the
    kept norms, exactly, whatever the gauge error. The bond dimension is that of
    the input.
    """
    n_sites, bond = tensors.shape[:2]
    schmidt = jnp.zeros((n_sites + 1, bond), tensors.real.dtype).at[:, 0].set(1)
    depth = gates.shape[0]

    def two_layers(carry, pair):
        state, schmidt, log_norm = carry
        state, schmidt, even = _layer(state, schmidt, pair[0], 0)
        state, schmidt, odd = _layer(state, schmidt, pair[1], 1)
        return (state, schmidt, log_norm + even + odd), None

    pairs = gates[: depth - depth % 2].reshape(-1, 2, *gates.shape[1:])
    (state, schmidt, log_norm), _ = jax.lax.scan(
        two_layers, (tensors, schmidt, jnp.zeros((), tensors.real.dtype)), pairs
    )
    if depth % 2:
        state, _, last = _layer(state, schmidt, gates[-1], 0)
        log_norm = log_norm + last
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
