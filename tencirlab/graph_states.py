"""Sparse graph-state observables."""

import jax
import jax.numpy as jnp


def graph_state_expectation(
    sites: jax.Array, codes: jax.Array, neighbors: jax.Array
) -> jax.Array:
    """
    Evaluate a Pauli word in a graph state.

    ``sites`` is sorted and has a fixed length. Pad a sparse word with the
    out-of-range site ``neighbors.shape[0] - 1`` and code zero. Pauli codes
    use I, X, Y, Z as 0, 1, 2, 3. ``neighbors`` stores graph adjacency with
    the same out-of-range site as padding.
    """
    sentinel = neighbors.shape[0] - 1
    has_x = (codes == 1) | (codes == 2)
    has_z = (codes == 2) | (codes == 3)
    adjacent = neighbors[sites]
    required_z = jnp.where(has_x[:, None], adjacent, sentinel).reshape(-1)
    parity = jnp.sort(jnp.concatenate([required_z, jnp.where(has_z, sites, sentinel)]))
    matches = jnp.all(parity[::2] == parity[1::2])
    adjacent_codes = sparse_pauli_at(sites, codes, adjacent)
    xx = has_x[:, None] & ((adjacent_codes == 1) | (adjacent_codes == 2))
    exponent = (jnp.sum(codes == 2) + jnp.sum(xx)) // 2
    return jnp.where(matches, 1 - 2 * (exponent % 2), 0)


def sparse_pauli_at(
    sites: jax.Array, codes: jax.Array, indices: jax.Array
) -> jax.Array:
    """Gather Pauli codes from a sorted, padded sparse Pauli word."""
    positions = jnp.searchsorted(sites, indices, method="scan_unrolled")
    positions = jnp.minimum(positions, sites.size - 1)
    return jnp.where(sites[positions] == indices, codes[positions], 0)
