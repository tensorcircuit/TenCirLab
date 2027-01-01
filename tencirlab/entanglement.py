"""Entanglement diagnostics and collective spin symmetry."""

from collections.abc import Sequence
from functools import partial

import jax
import jax.numpy as jnp
import tensorcircuit as tc


def sector_renyi_entropies(
    vectors: jax.Array,
    basis: jax.Array,
    sites: int,
    cuts: Sequence[Sequence[int]],
    order: int = 2,
    batch_size: int | None = 32,
) -> jax.Array:
    """
    Rényi entropies of the columns of ``vectors``, returned as (cuts, columns).
    Row i represents the full computational-basis index ``basis[i]`` with site
    zero most significant. Embed at most ``batch_size`` columns at a time.
    Use ``batch_size=None`` to process columns one at a time.
    ``cuts`` lists the sites kept for each reduced density matrix. Order one
    gives the von Neumann entropy. Higher orders give the Rényi entropy.
    Entropies use the natural logarithm.
    """
    kept = tuple(tuple(cut) for cut in cuts)
    return _sector_entropies(vectors, basis, sites, kept, order, batch_size)


@partial(jax.jit, static_argnames=("sites", "cuts", "order", "batch_size"))
def _sector_entropies(vectors, basis, sites, cuts, order, batch_size):
    entropy = (
        tc.quantum.entropy if order == 1 else partial(tc.quantum.renyi_entropy, k=order)
    )

    def measure(column):
        state = jnp.zeros(1 << sites, dtype=column.dtype).at[basis].set(column)
        return jnp.stack(
            [
                entropy(tc.quantum.reduced_density_matrix(state, subsystem_to_keep=cut))
                for cut in cuts
            ]
        )

    return jax.lax.map(measure, vectors.T, batch_size=batch_size).T


def _spin_basis(sites, dtype):
    """Real coupled-spin basis, keyed by twice the spin."""
    basis = {0: jnp.ones((1, 1, 1), dtype=dtype)}
    for _ in range(sites):
        next_basis = {}
        for spin, vectors in basis.items():
            dim, copies, order = vectors.shape
            weights = jnp.sqrt(jnp.arange(1, order + 1, dtype=dtype) / order)
            identity = jnp.eye(order + 1, dtype=dtype)
            up = identity[:-1] * weights[::-1, None]
            down = identity[1:] * weights[:, None]
            larger = jnp.stack((vectors @ up, vectors @ down), axis=1)
            next_basis.setdefault(spin + 1, []).append(
                larger.reshape(2 * dim, copies, order + 1)
            )
            if spin:
                identity = jnp.eye(order - 1, dtype=dtype)
                up = -(vectors[..., 1:] @ (identity * weights[:-1, None]))
                down = vectors[..., :-1] @ (identity * weights[:-1][::-1, None])
                smaller = jnp.stack((up, down), axis=1)
                next_basis.setdefault(spin - 1, []).append(
                    smaller.reshape(2 * dim, copies, order - 1)
                )
        basis = {
            spin: jnp.concatenate(sectors, axis=1)
            for spin, sectors in next_basis.items()
        }
    return tuple(basis.values())


@jax.jit
def collective_su2_twirl(rho: jax.Array) -> jax.Array:
    """
    Haar average of a qubit density matrix under identical local SU(2) rotations.

    In the spin-coupled basis it traces each spin irrep, replaces it by the
    maximally mixed state on that irrep, and preserves its multiplicity matrix.
    """
    with jax.ensure_compile_time_eval():
        basis = _spin_basis(rho.shape[0].bit_length() - 1, rho.real.dtype)
    twirled = jnp.zeros_like(rho)
    for vectors in basis:
        order = vectors.shape[-1]
        reduced = jnp.einsum("ami,ab,bni->mn", vectors, rho, vectors)
        twirled += jnp.einsum("ami,mn,bni->ab", vectors, reduced / order, vectors)
    return twirled
