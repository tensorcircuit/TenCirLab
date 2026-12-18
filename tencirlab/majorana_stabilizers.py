"""Unsigned Majorana stabilizer evolution by Clifford matchgates and SWAPs."""

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from .iqp import gf2_rank


def vacuum_colors(n: int) -> jax.Array:
    """
    Packed generator supports of the n-site computational vacuum.

    Row 2*j or 2*j+1 lists the generators containing that Majorana.
    Generator k occupies bit k % 32 in word k // 32.
    """
    sites = jnp.arange(n, dtype=jnp.uint32)
    words = jnp.arange((n + 31) // 32, dtype=jnp.uint32)
    colors = jnp.where(
        sites[:, None] // 32 == words, jnp.uint32(1) << (sites[:, None] % 32), 0
    )
    return jnp.repeat(colors, 2, axis=0)


def clifford_matchgate_layer(
    colors: jax.Array, permutations: jax.Array, swaps: jax.Array, offset: int = 0
) -> jax.Array:
    """
    Conjugate packed stabilizer supports on disjoint consecutive two-site bonds.

    Bond j starts at site offset + 2*j. Each permutation lists the source
    Majorana indices (0 to 3) of the four outputs. Where swaps[j] is true,
    apply a qubit SWAP instead, using Eq. (15) of arXiv:2612.28837.
    The inputs and outputs omit stabilizer phases.
    """
    start = 2 * offset
    stop = start + 4 * permutations.shape[0]
    block = colors[start:stop].reshape(-1, 4, colors.shape[1])
    permuted = jnp.take_along_axis(block, permutations[..., None], axis=1)
    block_parity = jnp.bitwise_xor.reduce(block, axis=1, keepdims=True)
    swapped = block_parity ^ block[:, ::-1]
    updated = jnp.where(swaps[:, None, None], swapped, permuted)
    return jnp.concatenate(
        (colors[:start], updated.reshape(stop - start, colors.shape[1]), colors[stop:]),
        axis=0,
    )


def bilinear_stabilizer_count(colors: jax.Array) -> jax.Array:
    """
    Count Majorana bilinears in an even pure stabilizer state's group.

    Two Majoranas form a stabilizer iff their packed generator columns agree.
    No three columns can agree because their pairwise bilinears anticommute.
    Lexicographic sorting makes the equality test exact across all words.
    """
    ordered = jnp.stack(jax.lax.sort(tuple(colors.T), num_keys=colors.shape[1]), axis=1)
    return jnp.sum(jnp.all(ordered[1:] == ordered[:-1], axis=1))


def occupation_parity_colors(colors: jax.Array) -> jax.Array:
    """
    Project packed Majorana generator supports onto on-site parities Z_j.

    Row j gives the commutation bit with Z_j for each generator. The output
    stays packed so a checkpointed simulation can transfer it to host for rank.
    """
    return colors[::2] ^ colors[1::2]


def diagonal_stabilizer_dimension(parity_colors: ArrayLike) -> int:
    """
    Count independent diagonal stabilizers of a pure stabilizer state.

    Pass one packed matrix from occupation_parity_colors. Binary combinations
    of on-site parities are stabilizers up to sign exactly when they commute
    with every generator. The nullity is N minus the host GF(2) rank.
    """
    n = parity_colors.shape[0]
    return n - gf2_rank(jax.device_get(parity_colors), packed=True)
