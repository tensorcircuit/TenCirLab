"""
Born-weighted two-copy moments of pure-state ensembles and their Scrooge limit.

The symmetric basis uses lexicographic unordered pairs (i, j), i <= j.
See Chang et al., arXiv:2408.15325, Eqs. (11) and (21)-(23).
"""

from functools import partial
from math import comb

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


def projected_second_moment(amplitudes: jax.Array) -> jax.Array:
    """
    Return the Born-weighted moment for A-by-outcome unnormalized amplitudes.

    Stream the Gram matrix over bath outcomes. A zero Born weight contributes
    zero through its zero amplitude column.
    """
    dim, outcomes = amplitudes.shape
    i, j = jnp.triu_indices(dim)
    factor = jnp.sqrt(1 + (i != j).astype(amplitudes.real.dtype))[:, None]
    width = min(outcomes, 2**18)
    padded = jnp.pad(amplitudes, ((0, 0), (0, -outcomes % width)))
    blocks = padded.reshape(dim, -1, width).swapaxes(0, 1)

    def accumulate(total, columns):
        born = jnp.sum(jnp.abs(columns) ** 2, axis=0)
        pairs = (
            factor * columns[i] * columns[j] / jnp.sqrt(jnp.where(born > 0, born, 1))
        )
        return total + pairs @ pairs.conj().T, None

    initial = jnp.zeros((len(i), len(i)), dtype=amplitudes.dtype)
    return jax.lax.scan(accumulate, initial, blocks)[0]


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
