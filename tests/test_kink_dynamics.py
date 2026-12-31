"""Compare single-particle gate sweeps with explicit unitaries."""

from itertools import permutations
from math import factorial

import jax
import jax.numpy as jnp
import numpy as np

from tencirlab.kink_dynamics import (
    adjacent_gate_trajectory,
    random_adjacent_sweep_channels,
)


def test_random_adjacent_sweep_channels():
    gate = np.exp(0.37j) * np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    gate = gate.astype(np.complex64)
    channels = random_adjacent_sweep_channels(jnp.asarray(gate), 4)
    for length in (1, 3, 4):
        dim = length + 1
        basis = jnp.eye(dim, dtype=gate.dtype)
        expected = np.zeros((dim,) * 4, dtype=gate.dtype)
        for order in permutations(range(length)):
            unitary = np.eye(dim, dtype=gate.dtype)
            for index in order:
                unitary[index : index + 2] = gate @ unitary[index : index + 2]
            trajectory = jax.vmap(
                adjacent_gate_trajectory, in_axes=(None, 1, None), out_axes=2
            )(jnp.asarray(gate), basis, jnp.asarray([order]))
            np.testing.assert_allclose(trajectory[-1], unitary, atol=1e-6)
            expected += np.einsum("ik,jl->ijkl", unitary, unitary.conj())
        np.testing.assert_allclose(
            channels[length, :dim, :dim, :dim, :dim],
            expected / factorial(length),
            atol=1e-6,
        )
