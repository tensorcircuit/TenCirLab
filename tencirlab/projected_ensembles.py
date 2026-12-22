"""
Born-weighted two-copy moments of pure-state ensembles and their Scrooge limit.

The symmetric basis uses lexicographic unordered pairs (i, j), i <= j.
See Chang et al., arXiv:2408.15325, Eqs. (11) and (21)-(23).
"""

from functools import partial
from itertools import combinations_with_replacement
from math import comb, factorial, prod, sqrt

import jax
import jax.numpy as jnp
import tensorcircuit as tc


def sector_haar_state(
    key: jax.Array, charges: jax.Array, weights: jax.Array
) -> jax.Array:
    """Draw an independent complex Haar direction in each occupied charge sector."""
    dtype = jnp.result_type(weights, jnp.complex64)
    z = jax.random.normal(key, charges.shape, dtype=dtype)
    norms = jnp.bincount(charges, weights=jnp.abs(z) ** 2, length=len(weights))
    return z * jnp.sqrt(weights[charges] / norms[charges])


def projected_moment(
    amplitudes: jax.Array, order: int = 2, block_size: int = 2**18
) -> jax.Array:
    """
    Return the Born-weighted tensor power in the ordered symmetric basis.

    Stream the Gram matrix over bath outcomes. A zero Born weight contributes
    zero through its zero amplitude column.
    """
    dim, outcomes = amplitudes.shape
    if order == 2:
        i, j = jnp.triu_indices(dim)
        indices = (i, j)
        factors = jnp.sqrt(1 + (i != j).astype(amplitudes.real.dtype))
    else:
        fields = list(combinations_with_replacement(range(dim), order))
        indices = tuple(jnp.array(slot) for slot in zip(*fields))
        factors = jnp.array(
            [
                sqrt(factorial(order) / prod(factorial(f.count(k)) for k in set(f)))
                for f in fields
            ],
            dtype=amplitudes.real.dtype,
        )
    width = min(outcomes, block_size)
    padded = jnp.pad(amplitudes, ((0, 0), (0, -outcomes % width)))
    blocks = padded.reshape(dim, -1, width).swapaxes(0, 1)

    def accumulate(total, columns):
        born = jnp.sum(jnp.abs(columns) ** 2, axis=0)
        norm = jnp.sqrt(jnp.where(born > 0, born, 1))
        copies = factors[:, None] * columns[indices[0]]
        if order == 2:
            copies = copies * columns[indices[1]] / norm
        else:
            normalized = columns / norm
            for slot in indices[1:]:
                copies = copies * normalized[slot]
        return total + copies @ copies.conj().T, None

    initial = jnp.zeros((len(factors), len(factors)), dtype=amplitudes.dtype)
    return jax.lax.scan(accumulate, initial, blocks)[0]


def projected_second_moment(amplitudes: jax.Array) -> jax.Array:
    """Born-weighted two-copy specialization for projected ensembles."""
    return projected_moment(amplitudes, 2)


@partial(jax.jit, static_argnames=("n_keep",))
def rotated_bath_moment(state: jax.Array, angle: jax.Array, n_keep: int) -> jax.Array:
    """
    Measure the trailing qubits in the Ry(angle) basis and keep the leading ones.

    The bath rotation is contracted four sites at a time as a 16-by-16 block.
    """
    bath = state.size.bit_length() - 1 - n_keep
    gate = tc.gates.ry_gate(theta=-angle).tensor.astype(state.dtype)
    for done in range(0, bath, 4):
        block = gate
        for _ in range(min(4, bath - done) - 1):
            block = jnp.kron(block, gate)
        state = jnp.einsum("ij,ajb->aib", block, state.reshape(-1, len(block), 2**done))
    return projected_second_moment(state.reshape(2**n_keep, -1))


def rotated_string_charges(
    n_sites: int, ones: jax.Array, angle: jax.Array
) -> jax.Array:
    """Charge probabilities of a computational string after equal Ry rotations."""
    flip = jnp.sin(angle / 2) ** 2
    probabilities = jnp.where(jnp.arange(n_sites) < ones, 1 - flip, flip)

    def add_spin(weights, probability):
        shifted = jnp.pad(weights[:-1], (1, 0))
        return (1 - probability) * weights + probability * shifted, None

    initial = jnp.zeros(n_sites + 1, dtype=flip.dtype).at[0].set(1)
    return jax.lax.scan(add_spin, initial, probabilities)[0]


def scrooge_second_spectrum(eigenvalues: jax.Array) -> jax.Array:
    """
    Diagonal of the second moment in the symmetric eigenbasis of a density matrix.

    Integrate 2 lambda_i lambda_j / [(1+t lambda_i)(1+t lambda_j)
    prod_k(1+t lambda_k)] from zero to infinity. On t=exp(u), the tails of
    the log-grid have negligible absolute weight for a normalized spectrum.
    """
    i, j = jnp.triu_indices(len(eigenvalues))
    t = jnp.exp(jnp.arange(-40, 48, 0.25, dtype=eigenvalues.dtype))
    inverse = 1 / (1 + t[:, None] * eigenvalues)
    factors = eigenvalues * inverse
    measure = 0.5 * t * jnp.prod(inverse, axis=1)
    return measure @ (factors[:, i] * factors[:, j])


@partial(jax.jit, static_argnames=("n_keep",))
def charge_scrooge_spectrum(
    weights: jax.Array, angle: jax.Array, n_keep: int
) -> jax.Array:
    """
    GSE spectrum for a spin chain with total-charge probabilities `weights`.

    Condition the charge-diagonal mean state on a rotated bath string and mix
    its Scrooge moment over strings of equal Hamming weight (Eqs. 21-23).
    """
    n_sites = len(weights) - 1
    bath = n_sites - n_keep
    counts = jnp.arange(bath + 1)
    system = jax.lax.population_count(jnp.arange(2**n_keep, dtype=jnp.uint32))
    degeneracy = jnp.array([comb(n_sites, k) for k in range(n_sites + 1)])
    per_string = (weights / degeneracy)[system[:, None] + counts]
    rotations = jax.vmap(lambda k: rotated_string_charges(bath, k, angle))(counts)
    joint = rotations @ per_string.T
    probability = joint.sum(axis=1)
    conditional = joint / jnp.where(probability > 0, probability, 1)[:, None]
    multiplicity = jnp.array([comb(bath, k) for k in range(bath + 1)])
    return (multiplicity * probability) @ jax.vmap(scrooge_second_spectrum)(conditional)


@partial(jax.jit, static_argnames=("n_rungs", "n_keep", "shots"))
def sample_pauli_choi_projections(
    key: jax.Array,
    words: jax.Array,
    coefficients: jax.Array,
    angles: jax.Array,
    n_rungs: int,
    n_keep: int,
    shots: int,
) -> jax.Array:
    """
    Sample Choi projections onto rotated Pauli bases on the trailing rungs.

    The sparse input is a normalized operator in the X^x Z^z basis, with
    distinct words packed as (z << n_rungs) | x. The retained rungs occupy
    the low bits. Bath rung j is measured in the basis |Rz(angles[j]) P>,
    for P in {I, X, Y, Z}. Return Born-sampled normalized statevectors with
    left-copy bits followed by right-copy bits.

    Measure the bath X masks first. The basis rotation mixes Z masks only,
    so only the sectors selected by the first draw need dense storage.
    """
    kept = 1 << n_keep
    bath = 1 << (n_rungs - n_keep)
    x = words & ((1 << n_rungs) - 1)
    z = words >> n_rungs
    bath_x, bath_z = x >> n_keep, z >> n_keep
    tail_key, phase_key = jax.random.split(key)
    weights = jnp.bincount(bath_x, jnp.abs(coefficients) ** 2, length=bath)
    chosen = jax.random.categorical(
        tail_key, jnp.log(weights), shape=(shots,), mode="high"
    )

    groups, inverse = jnp.unique(
        chosen, size=min(shots, words.size, bath), fill_value=bath, return_inverse=True
    )
    lookup = jnp.full((bath + 1,), groups.size).at[groups].set(jnp.arange(groups.size))
    head = (x & (kept - 1)) * kept + (z & (kept - 1))
    states = jnp.zeros((groups.size, bath, kept**2), dtype=coefficients.dtype)
    states = states.at[lookup[bath_x], bath_z, head].set(coefficients, mode="drop")

    for j in range(n_rungs - n_keep):
        flip = jnp.arange(bath) ^ (1 << j)
        sign = 1 - 2 * ((groups >> j) & 1)
        c, s = jnp.cos(angles[j] / 2), jnp.sin(angles[j] / 2)
        states = c * states + (1j * s * sign[:, None, None]) * states[:, flip, :]

    phase_weights = jnp.sum(jnp.abs(states) ** 2, axis=-1)[inverse]
    outcome = jax.random.categorical(phase_key, jnp.log(phase_weights), mode="high")
    result = states[inverse, outcome].reshape(shots, kept, kept)

    indices = jnp.arange(kept, dtype=jnp.uint32)
    parity = jax.lax.population_count(indices[:, None] & indices) & 1
    amplitudes = result @ (1 - 2 * parity.astype(jnp.int32)).astype(result.dtype)
    left = indices[:, None]
    matrices = amplitudes[:, left ^ indices, indices]
    vectors = matrices.reshape(shots, kept**2)
    return vectors / jnp.linalg.norm(vectors, axis=1, keepdims=True)
