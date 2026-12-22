"""Uniform qubit Clifford sampling and conjugation of Pauli products."""

from functools import partial

import jax
import jax.numpy as jnp


def _symplectic(a, b, n_qubits):
    mask = (1 << n_qubits) - 1
    cross = ((a >> n_qubits) & b) ^ (a & (b >> n_qubits))
    return jax.lax.population_count(cross & mask) & 1


@partial(jax.jit, static_argnames=("n_qubits",))
def sample_clifford(key: jax.Array, n_qubits: int) -> tuple[jax.Array, jax.Array]:
    """
    Draw signed X and Z generator images from a uniform Clifford modulo phase.

    Both outputs have shape (n_qubits, 2), in X, Z order. A Pauli word is
    packed as (z << n_qubits) | x in uint32, with qubit zero at the low bit
    of each mask. This representation holds up to 16 qubits. Signs are
    binary, with 1 denoting a negative image.
    """
    basis = jnp.uint32(1) << jnp.arange(2 * n_qubits, dtype=jnp.uint32)
    basis_key, sign_key = jax.random.split(key)

    def add_pair(remaining, pair_key):
        def draw(draw_key):
            bits = jax.random.bernoulli(draw_key, shape=remaining.shape)
            return jnp.bitwise_xor.reduce(jnp.where(bits, remaining, 0))

        def nonzero(carry):
            draw_key, _ = carry
            draw_key, subkey = jax.random.split(draw_key)
            return draw_key, draw(subkey)

        xkey, zkey = jax.random.split(pair_key)
        _, x = jax.lax.while_loop(
            lambda carry: carry[1] == 0, nonzero, (xkey, jnp.uint32(0))
        )
        z = draw(zkey)
        dual = remaining[jnp.argmax(_symplectic(x, remaining, n_qubits))]
        z = z ^ jnp.where(_symplectic(x, z, n_qubits), 0, dual)
        # Project the spanning set onto the symplectic complement of the pair.
        cross_x = _symplectic(remaining, x, n_qubits)
        cross_z = _symplectic(remaining, z, n_qubits)
        remaining = remaining ^ (cross_x * z) ^ (cross_z * x)
        return remaining, jnp.stack((x, z))

    pairs = jax.lax.scan(add_pair, basis, jax.random.split(basis_key, n_qubits))[1]
    signs = jax.random.bernoulli(sign_key, shape=pairs.shape).astype(jnp.uint32)
    return pairs, signs


def _phase_correction(a, b, n_qubits):
    return 2 * (jax.lax.population_count((a >> n_qubits) & b) & 1)


@jax.jit
def conjugate_pauli_product(
    images: jax.Array, signs: jax.Array, factors: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """
    Conjugate a product of local Pauli expansions by signed generator images.

    The rows of factors describe successive qubits, with columns I, X, Y, Z
    (a trailing zero column may be omitted). Other qubits carry I. Return
    packed words and coefficients in the ordered operator basis X^x Z^z.
    """
    n_qubits = images.shape[0]
    factors = factors.astype(jnp.result_type(factors, 1j))
    mask = (1 << n_qubits) - 1
    local_phase = jax.lax.population_count((images & mask) & (images >> n_qubits))
    local_phase = local_phase + 2 * signs
    x, z = images.T
    px, pz = local_phase.T
    table = jnp.stack((jnp.zeros_like(x), x, x ^ z, z), axis=-1)
    phases = jnp.stack(
        (jnp.zeros_like(px), px, 1 + px + pz + _phase_correction(x, z, n_qubits), pz),
        axis=-1,
    )
    powers = jnp.array([1, 1j, -1, -1j], dtype=factors.dtype)
    words = jnp.zeros((1,), dtype=images.dtype)
    coeffs = jnp.ones((1,), dtype=factors.dtype)

    for k in range(factors.shape[0]):
        terms = table[k, : factors.shape[1]]
        phase = phases[k, : factors.shape[1]]
        exponent = _phase_correction(words[:, None], terms, n_qubits) + phase
        coeffs = (coeffs[:, None] * factors[k] * powers[exponent & 3]).reshape(-1)
        words = (words[:, None] ^ terms).reshape(-1)
    return words, coeffs
