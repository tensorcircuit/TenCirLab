"""Check exact Slater amplitudes and sampling on a small charge sector."""

from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np

from tencirlab.fermion import slater_amplitude, slater_sample


def test_slater_born_distribution():
    matrix = np.array([[1, 0.3j], [1j, 0.8], [0.1, -0.6j], [0.9j, 1]])
    orbitals, _ = np.linalg.qr(matrix)
    pairs = list(combinations(range(4), 2))
    states = np.zeros((len(pairs), 4), dtype=np.int32)
    states[np.arange(len(pairs))[:, None], pairs] = 1
    expected = np.array([np.linalg.det(orbitals[list(pair)]) for pair in pairs])
    orbitals = jnp.asarray(orbitals.astype(np.complex64))

    amplitudes = jax.vmap(slater_amplitude, (None, 0))(orbitals, jnp.asarray(states))
    np.testing.assert_allclose(amplitudes, expected, atol=1e-6)
    draw = jax.jit(jax.vmap(slater_sample, (None, 0)))
    samples = np.asarray(draw(orbitals, jax.random.split(jax.random.key(7), 16_384)))
    np.testing.assert_array_equal(samples.sum(axis=1), 2)
    histogram = (samples[:, None] == states).all(axis=2).mean(axis=0)
    np.testing.assert_allclose(histogram, np.abs(expected) ** 2, atol=0.012)
