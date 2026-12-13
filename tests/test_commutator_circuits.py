"""Sector rotations checked against full exponentiation of commutators."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm
import tencirpauli as tcp

from tencirlab.commutator_circuits import (
    commutator_layers,
    compile_rotations,
    rotate_sector,
)


def test_real_charge_preserving_layers_and_tangents():
    hamiltonian = tcp.PauliOperator.from_strings(
        [("XXI", 0.25), ("YYI", 0.25), ("IXX", 0.25), ("IYY", 0.25), ("ZII", 0.6)]
    )
    parent = tcp.PauliOperator.from_strings([("ZII", -1), ("IZI", 1), ("IIZ", -1)])
    layers = commutator_layers(hamiltonian, parent, max_depth=4, levels=2)
    h, h0 = hamiltonian.dense(), parent.dense()
    commutator = 1j * (h @ h0 - h0 @ h)
    np.testing.assert_allclose(
        layers[0].dense() + layers[1].dense(), commutator, atol=1e-14
    )
    basis = np.array([1, 2, 4])
    partners, rates = compile_rotations(layers, tcp.U1Sector(3, 1), len(layers))
    angles = jnp.linspace(-0.24, 0.31, len(layers))
    psi = jnp.array([0.3, 0.4, np.sqrt(0.75)])

    def simulate(parameters):
        return rotate_sector(psi, parameters, partners, rates)

    def reference(parameters):
        vector = np.zeros(8, dtype=complex)
        vector[basis] = psi
        for theta, layer in zip(parameters, layers):
            vector = expm(-1j * theta * layer.dense()) @ vector
        np.testing.assert_allclose(
            vector[np.setdiff1d(np.arange(8), basis)], 0, atol=1e-14
        )
        return vector[basis].real

    np.testing.assert_allclose(jax.jit(simulate)(angles), reference(angles), atol=1e-7)
    step = 1e-5
    reference_angles = np.asarray(angles, dtype=np.float64)
    axis = np.eye(len(layers))
    gradient = np.column_stack(
        [
            (
                reference(reference_angles + step * e)
                - reference(reference_angles - step * e)
            )
            / (2 * step)
            for e in axis
        ]
    )
    np.testing.assert_allclose(jax.jacfwd(simulate)(angles), gradient, atol=2e-5)
