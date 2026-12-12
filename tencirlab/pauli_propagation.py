"""Pauli transfer blocks, truncated Heisenberg evolution and noisy path sampling."""

from collections.abc import Callable
from itertools import combinations
from math import comb

import jax
import jax.numpy as jnp
import tencirpauli as tp
import tensorcircuit as tc

# Lexicographic codes 4*a + b in the packed basis, ordered by Pauli weight.
TWO_SITE_CODES = (0, 4, 8, 12, 1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15)


def two_site_transfers() -> Callable:
    """
    Build TCNG's Heisenberg transfer map for a batch of 4-by-4 unitaries.

    Columns are incoming Paulis. Both axes use the packed order
    II, XI, YI, ZI, IX, IY, IZ, XX, XY, ..., ZZ.
    """
    engine = tc.pauliprop.PauliPropagationEngine(2, 2)
    order = jnp.asarray(TWO_SITE_CODES)

    def transfer(unitary):
        return engine.get_ptm_2q(unitary)[order[:, None], order]

    return jax.jit(jax.vmap(transfer))


def _insertions(weight, count):
    """Place the active Pauli axes last, for every possible insertion slot."""
    size = weight + count
    codes = jnp.arange(3**size, dtype=jnp.int32).reshape((3,) * size)
    slots = combinations(range(size), count)
    return jnp.stack(
        [
            jnp.moveaxis(codes, axes, range(weight, size)).reshape(3**weight, -1)
            for axes in sorted(slots, key=lambda axes: axes[::-1])
        ]
    )


def low_weight_evolution(n_sites: int, cutoff: int) -> tuple[int, Callable]:
    """
    Build a compiled sweep of directed bonds (i < j) and its coefficient count.

    The observable must be traceless because the identity term is omitted.
    Pack nonidentity supports by weight, then by colex rank, then lexicographic
    X,Y,Z labels. Pass a real coefficient vector, bonds in Heisenberg order,
    and two matrices per bond in two_site_transfers order without II. The
    15-by-15 matrix acts away from the cutoff. The 6-by-6 matrix acts with
    cutoff-1 spectator sites, so even intermediate two-site terms are pruned.
    The sweep consumes the vector and returns its replacement and <0|O|0>.
    See arXiv:2409.01706 for the low-weight truncation.
    """
    offsets = [0]
    for w in range(1, cutoff + 1):
        offsets.append(offsets[-1] + comb(n_sites, w) * 3**w)
    choose = jnp.asarray(
        [[comb(i, j) for i in range(n_sites)] for j in range(1, cutoff + 1)],
        dtype=jnp.int32,
    )
    weights = range(min(cutoff, n_sites - 1))
    spectators = [
        jnp.asarray(list(combinations(range(n_sites - 2), w)), dtype=jnp.int32)
        for w in weights
    ]
    permutations = {
        (w, d): _insertions(w, d) for w in weights for d in (1, 2) if w + d <= cutoff
    }

    def fibers(w, i, j):
        # Lift subsets of n-2 spectator sites to the lattice with i,j skipped.
        rest = spectators[w]
        sites = rest + (rest >= i) + (rest >= j - 1)
        left = jnp.sum(sites < i, axis=1)
        right = jnp.sum(sites < j, axis=1)

        def indices(active, slot):
            size = w + len(active)
            extra = jnp.broadcast_to(jnp.stack(active), (len(rest), len(active)))
            group = jnp.sort(jnp.concatenate([sites, extra], axis=1), axis=1)
            # Colex rank of sorted sites s is sum_r binomial(s[r], r+1).
            rank = jnp.sum(choose[jnp.arange(size), group], axis=1)
            base = offsets[size - 1] + rank * 3**size
            return base[:, None, None] + permutations[w, len(active)][slot]

        parts = [indices([i], left), indices([j], right)]
        if w + 2 <= cutoff:
            parts.append(indices([i, j], right * (right + 1) // 2 + left))
        return jnp.concatenate(parts, axis=2).reshape(-1, 6 if w + 1 == cutoff else 15)

    def step(state, data):
        (i, j), full, boundary = data
        for w in weights:
            idx = fibers(w, i, j)
            matrix = boundary if w + 1 == cutoff else full
            updated = state[idx] @ matrix.T
            state = state.at[idx].set(updated, unique_indices=True)
        return state, None

    def evolve(state, bonds, full, boundary):
        state, _ = jax.lax.scan(step, state, (bonds, full, boundary))
        value = sum(
            state[offsets[w - 1] + 3**w - 1 : offsets[w] : 3**w].sum()
            for w in range(1, cutoff + 1)
        )
        return state, value

    return offsets[-1], jax.jit(evolve, donate_argnums=(0,))


def local_transfer(circuit: tp.PropagationCircuit) -> jax.Array:
    """
    Heisenberg transfer of a single-site channel in I, X, Y, Z order.

    Column j expands the image of Pauli j. Keep the identity row, including
    the displacement of a non-unital channel. Build once outside JAX traces.
    """
    labels = "IXYZ"
    basis = [tp.PauliOperator.from_strings([(p, 1)]) for p in labels]
    columns = [circuit.propagate_operator(op).to_dict() for op in basis]
    return jnp.asarray([[col.get(p, 0).real for col in columns] for p in labels])


def sample_damping(
    key: jax.Array, x: jax.Array, z: jax.Array, transfer: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """
    Sample the squared Heisenberg transfer on bit-packed Pauli strings.

    The local channel maps X and Y to a common multiple of themselves and
    Z to a combination of I and Z. The X support is unchanged. Return the
    new Z mask and the product of squared column norms for path sampling.
    """
    longitudinal = transfer[0, 3] ** 2 + transfer[3, 3] ** 2
    diagonal = z & ~x
    factor = (transfer[1, 1] ** 2) ** jax.lax.population_count(x)
    factor *= longitudinal ** jax.lax.population_count(diagonal)
    probability = transfer[0, 3] ** 2 / longitudinal

    def drop_one(carry):
        remaining, current, rng = carry
        rng, draw = jax.random.split(rng)
        low = remaining & -remaining
        drop = jax.random.bernoulli(draw, probability, z.shape)
        return remaining ^ low, current ^ jnp.where(drop, low, 0), rng

    active = jnp.where(probability > 0, diagonal, 0)
    _, updated, _ = jax.lax.while_loop(
        lambda carry: jnp.any(carry[0]), drop_one, (active, z, key)
    )
    return updated, factor
