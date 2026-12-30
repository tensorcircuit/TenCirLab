"""Pauli-basis MPOs for layers of commuting two-site channels."""

from functools import partial
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np


@partial(jax.jit, static_argnames=("left", "right", "touch"))
def _site(start, end, left, right, touch):
    rank, d, _ = start.shape
    n_lines = len(set(left) | set(right))
    labels = np.asarray(list(product(range(rank), repeat=n_lines)))
    a = np.zeros(len(labels), dtype=np.int32)
    b = np.zeros_like(a)
    for k in left:
        a = rank * a + labels[:, k]
    for k in right:
        b = rank * b + labels[:, k]
    value = jnp.broadcast_to(jnp.eye(d, dtype=start.dtype), (len(labels), d, d))
    for k, incoming in touch:
        value = (end if incoming else start)[labels[:, k]] @ value
    shape = (rank ** len(left), d, d, rank ** len(right))
    return jnp.zeros(shape, start.dtype).at[a, :, :, b].set(value, unique_indices=True)


def commuting_layer(
    n_sites: int,
    edges: tuple[tuple[int, int], ...],
    transfer: jax.Array,
    *,
    rank: int,
) -> tuple[jax.Array, ...]:
    """
    Build an MPO of one real two-site transfer repeated on commuting edges.

    Use ordered endpoints i < j, physical axes in the lexicographic basis,
    and a transfer matrix with outgoing rows and incoming columns. The left
    and right Schmidt factors must commute at all shared sites in the layer.
    Each virtual line has the given operator Schmidt rank. Return open
    tensors with axes (left, output, input, right).
    """
    d = int(transfer.shape[0] ** 0.5)
    matrix = transfer.reshape(d, d, d, d).transpose(0, 2, 1, 3).reshape(d * d, d * d)
    u, s, vh = jnp.linalg.svd(matrix, full_matrices=False)
    weight = jnp.sqrt(s[:rank])
    start = (u[:, :rank] * weight).T.reshape(rank, d, d)
    end = (vh[:rank] * weight[:, None]).reshape(rank, d, d)
    sites = []
    left = ()
    for site in range(n_sites):
        right = tuple(k for k, (i, j) in enumerate(edges) if i <= site < j)
        active = tuple(sorted(set(left) | set(right)))
        position = {k: i for i, k in enumerate(active)}
        touch = tuple(
            (i, edges[k][1] == site) for i, k in enumerate(active) if site in edges[k]
        )
        sites.append(
            _site(
                start,
                end,
                tuple(position[k] for k in left),
                tuple(position[k] for k in right),
                touch,
            )
        )
        left = right
    return tuple(sites)
