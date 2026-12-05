"""Check Clifford propagation and Walsh IQP probabilities against physical gates."""

import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab.iqp import (
    iqp_probabilities,
    parity_masks,
    routed_phase_terms,
    z_architectures,
)


def test_phases_between_noncommuting_cx_blocks():
    blocks = [[(2, 0), (0, 1)], [(1, 2), (0, 2)]]
    angles = np.random.default_rng(352).normal(size=(3, 3))
    architectures = z_architectures(3, blocks)
    masks = parity_masks(np.concatenate(architectures))
    measured = iqp_probabilities(
        3, jnp.asarray(masks), jnp.asarray(angles.ravel(), dtype=jnp.float32)
    )
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex64"):
        circuit = tc.Circuit(3)
        for j in range(3):
            circuit.h(j)  # pylint: disable=no-member
        for layer, angles_j in enumerate(angles):
            for j, angle in enumerate(angles_j):
                circuit.rz(j, theta=-2 * angle)  # pylint: disable=no-member
            if layer < len(blocks):
                for a, b in blocks[layer]:
                    circuit.cnot(a, b)  # pylint: disable=no-member
        for j in range(3):
            circuit.h(j)  # pylint: disable=no-member
        expected = np.abs(np.asarray(circuit.state())) ** 2
    np.testing.assert_allclose(measured, expected, atol=1e-6)


def test_repeated_masks_and_uniform_phase():
    masks = jnp.array([0, 3, 3, 1])
    angles = jnp.array([0.83, 0.41, -0.41, np.pi / 4], dtype=jnp.float32)
    np.testing.assert_allclose(
        iqp_probabilities(2, masks, angles), [0.5, 0.5, 0, 0], atol=1e-6
    )


def test_routed_controlled_phase():
    operations = [("cp", 0, 1, np.pi), ("swap", 1, 2, 0.0)]
    masks, angles = routed_phase_terms(3, operations)
    expected = np.zeros(8)
    expected[[0, 1, 4, 5]] = 0.25
    np.testing.assert_allclose(iqp_probabilities(3, masks, angles), expected, atol=1e-6)
