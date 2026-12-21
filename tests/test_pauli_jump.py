"""Check sampled Pauli paths against an exactly solvable rotation."""

import jax
import jax.numpy as jnp
import numpy as np

from tencirlab.graph_states import sparse_pauli_at
from tencirlab.pauli_jump import local_terms, sample_pauli_paths


def zero_state_expectation(_sites, codes, _):
    """A word has unit expectation in the zero state if it contains only I/Z."""
    return jnp.all((codes == 0) | (codes == 3))


def test_sample_pauli_paths():
    terms = local_terms(
        1, np.array([[0, 1]]), np.array([[1, 0]]), np.array([0.8], dtype=np.float32)
    )
    keys = jax.random.split(jax.random.key(4), 8192)
    times = jnp.array([0.0, 0.25, 0.5])
    damping = jnp.array([[0.2, 0], [2.0, 0]])
    samples, overflow = sample_pauli_paths(
        keys,
        terms,
        jnp.array([0]),
        jnp.array([2]),
        damping,
        times,
        zero_state_expectation,
        jnp.empty(0),
    )
    expected = -jnp.sin(1.6 * times[:, None]) * jnp.exp(-times[:, None] * damping[:, 0])
    assert not np.any(overflow)
    np.testing.assert_allclose(samples.mean(axis=0), expected, atol=0.028, rtol=0)


def test_sparse_pauli_at():
    sites, codes = jnp.array([1, 3]), jnp.array([2, 1])
    np.testing.assert_array_equal(
        sparse_pauli_at(sites, codes, jnp.arange(5)), [0, 2, 0, 1, 0]
    )
