"""Computational-basis sampling with canonical qubit and qutrit MPSs."""

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab import mps_sampling


def test_mps_samples_match_born_probabilities():
    tc.set_backend("jax")
    state = np.array([0, 0.5j, np.sqrt(0.75), 0], dtype=np.complex64)
    mps = tc.MPSCircuit(2, wavefunction=jnp.asarray(state))
    counts = np.asarray(
        mps_sampling.sample_mps(tuple(mps.get_tensors()), jax.random.key(2), 8192)
    ) @ np.array([2, 1])
    np.testing.assert_allclose(
        np.bincount(counts, minlength=4) / len(counts), abs(state) ** 2, atol=0.02
    )


def test_qutrit_mps_block_uses_the_supplied_uniforms():
    tc.set_backend("jax")
    state = jnp.zeros(9, dtype=jnp.complex64).at[2].set(0.5j).at[7].set(np.sqrt(0.75))
    mps = tc.MPSCircuit(2, dim=3, wavefunction=state)
    uniforms = jnp.array([[0.1, 0.3], [0.4, 0.9], [0.95, 0.1]])
    measured = jax.jit(mps_sampling.sample_mps_block)(
        tuple(mps.get_tensors()), uniforms
    )
    np.testing.assert_allclose(measured, [[0, 2], [2, 1], [2, 1]])
