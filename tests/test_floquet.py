"""Compare Majorana propagation against a noisy two-qubit spin circuit."""

import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab.floquet import autocorrelation, majorana_rotation_layer


def test_majorana_channel_agrees_with_spin_channel():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex64"):
        rotations = (tc.gates.rx_gate, tc.gates.ry_gate, tc.gates.rz_gate)
        x, y, z = (1j * gate(theta=np.pi).tensor for gate in rotations)
    identity = jnp.eye(2, dtype=x.dtype)
    gamma = jnp.stack(
        [jnp.kron(x, identity), jnp.kron(y, identity), jnp.kron(z, x), jnp.kron(z, y)]
    )
    gates = (jnp.kron(x, x), jnp.kron(z, identity), jnp.kron(identity, z))
    pairs = (jnp.array([[1, 2]]), jnp.array([[0, 1], [2, 3]]))
    angles = (0.73, 0.41)
    damping = (0.67, 0.93)
    channel = majorana_rotation_layer(jnp.eye(4), pairs[0], angles[0], damping[0])
    channel = majorana_rotation_layer(channel, pairs[1], angles[1], damping[1])
    operators = jnp.array([0, 1])
    actual = autocorrelation(channel, operators, steps=4)

    def period(observed):
        for generator, angle, factor in zip(
            gates,
            (angles[0], angles[1], angles[1]),
            (damping[0], damping[1], damping[1]),
        ):
            unitary = (
                jnp.cos(angle / 2) * jnp.eye(4) + 1j * jnp.sin(angle / 2) * generator
            )
            probability = (1 - factor) / 2
            rotated = unitary.conj().T @ observed @ unitary
            observed = (
                1 - probability
            ) * rotated + probability * generator @ rotated @ generator
        return observed

    observed = period(gamma)
    np.testing.assert_allclose(
        channel, jnp.einsum("gij,hji->gh", gamma, observed) / 4, atol=1e-6
    )
    correlations = [jnp.ones(2)]
    for _ in range(4):
        overlap = jnp.einsum("gij,gji->g", gamma, observed) / 4
        correlations.append(overlap[operators])
        observed = period(observed)
    np.testing.assert_allclose(actual, correlations, atol=1e-6)
