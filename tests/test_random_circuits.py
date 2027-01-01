"""Test the local charge blocks and the bond order against dense evolution."""

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab.random_circuits import (
    brickwork_layer,
    charge_haar_gates,
    charge_haar_twirl,
    haar_gates,
    swap_brickwork,
)


def test_charge_conserving_brickwork():
    gates = charge_haar_gates(jax.random.key(9), (2, 2), jnp.complex64)
    _, phase_key = jax.random.split(jax.random.key(9))
    expected_phases = jnp.exp(
        2j * jnp.pi * jax.random.uniform(phase_key, (2, 2, 2), dtype=jnp.float32)
    )
    np.testing.assert_allclose(gates[..., 0, 0], expected_phases[..., 0], atol=1e-7)
    np.testing.assert_allclose(gates[..., 3, 3], expected_phases[..., 1], atol=1e-7)
    charge = np.diag([0, 1, 1, 2])
    for gate in np.asarray(gates).reshape(-1, 4, 4):
        np.testing.assert_allclose(gate.conj().T @ gate, np.eye(4), atol=1e-6)
        np.testing.assert_allclose(gate @ charge, charge @ gate, atol=1e-7)
    real_gates = np.asarray(charge_haar_gates(jax.random.key(11), (8,), jnp.float32))
    assert real_gates.dtype == np.float32
    np.testing.assert_array_equal(np.abs(real_gates[:, 0, 0]), 1.0)
    np.testing.assert_array_equal(np.abs(real_gates[:, 3, 3]), 1.0)
    for gate in real_gates:
        np.testing.assert_allclose(gate.T @ gate, np.eye(4), atol=1e-6)
        np.testing.assert_allclose(gate @ charge, charge @ gate, atol=1e-7)
    initial = jnp.eye(16, dtype=jnp.complex64)[5]
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex64"):
        even = brickwork_layer(initial, gates[0], 0)
        final = brickwork_layer(even, gates[1], 1)
    dense_even = np.kron(*np.asarray(gates[0]))
    dense_odd = np.kron(np.eye(2), np.kron(gates[1, 0], np.eye(2)))
    np.testing.assert_allclose(final, dense_odd @ dense_even @ initial, atol=2e-6)


def test_brickwork_spectators_and_odd_bonds():
    gates = charge_haar_gates(jax.random.key(16), (2,), jnp.complex64)
    rng = np.random.default_rng(1)
    rows = rng.normal(size=(2, 3, 32)) + 1j * rng.normal(size=(2, 3, 32))
    expected = np.kron(np.eye(2), np.kron(*np.asarray(gates))) @ rows.reshape(-1, 32).T
    actual = brickwork_layer(jnp.asarray(rows), gates, 1, batched=True)
    np.testing.assert_allclose(actual, expected.T.reshape(rows.shape), atol=2e-6)


def test_qudit_brickwork():
    rng = np.random.default_rng(7)
    for dim, n in ((3, 5), (4, 4)):
        size = dim**n
        rows = rng.normal(size=(2, 3, size)) + 1j * rng.normal(size=(2, 3, size))
        gates = haar_gates(jax.random.key(dim), (2,), jnp.complex64, dim=dim**2)
        for parity in (0, 1):
            dense = np.eye(dim**parity)
            for gate in np.asarray(gates)[: (n - parity) // 2]:
                dense = np.kron(dense, gate)
            dense = np.kron(dense, np.eye(size // len(dense)))
            actual = brickwork_layer(jnp.asarray(rows), gates, parity, batched=True)
            expected = np.einsum("ij,abj->abi", dense, rows)
            np.testing.assert_allclose(actual, expected, atol=5e-6)
            flat = brickwork_layer(jnp.asarray(rows[0, 0]), gates, parity)
            np.testing.assert_allclose(flat, expected[0, 0], atol=5e-6)


def test_haar_gates():
    for dim, shape in ((4, (4, 3)), (2, (5,))):
        gates = np.asarray(haar_gates(jax.random.key(3), shape, jnp.complex64, dim=dim))
        assert gates.shape == (*shape, dim, dim)
        assert np.max(np.abs(gates.imag)) > 0.1
        for gate in gates.reshape(-1, dim, dim):
            np.testing.assert_allclose(gate.conj().T @ gate, np.eye(dim), atol=1e-6)


def test_charge_haar_gates_with_color():
    """Colors mix within each of the 4-, 8- and 4-dimensional spin blocks."""
    gates = charge_haar_gates(jax.random.key(41), (2,), jnp.complex64, colors=2)
    spin = np.arange(4) // 2
    charges = np.add.outer(spin, spin).ravel()
    for gate in np.asarray(gates):
        np.testing.assert_allclose(gate.conj().T @ gate, np.eye(16), atol=1e-6)
        np.testing.assert_array_equal(
            np.abs(gate) > 0, charges[:, None] == charges[None, :]
        )


def test_two_copy_haar_purity():
    """A Haar state at charge one has two orthogonal q-by-q Schmidt blocks."""
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        for q in (1, 2):
            gate, direct, swap = map(np.asarray, charge_haar_twirl(q))
            up, down = (direct + swap)[[0, 3]] / (q * (q + 1))
            state = gate @ np.kron(up, down)
            trace = direct.sum(0)
            np.testing.assert_allclose(np.kron(trace, trace) @ state, 1, atol=1e-12)
            # The fourth moment of a complex unit vector in D=2q² dimensions
            # gives 4q³ / (D(D+1)) after tracing out one site.
            purity = np.kron(swap.sum(0), trace) @ state
            np.testing.assert_allclose(purity, 2 * q / (2 * q**2 + 1), atol=1e-12)


def test_periodic_swap_brickwork():
    gates = jnp.array([[1, 0, 1], [0, 1, 1], [0, 1, 0]], dtype=bool)
    expected = [
        [0, 1, 2, 3, 4, 5],
        [5, 2, 1, 3, 4, 0],
        [5, 2, 3, 1, 0, 4],
        [5, 2, 3, 0, 1, 4],
    ]
    np.testing.assert_array_equal(swap_brickwork(jnp.arange(6), gates), expected)


def test_periodic_brickwork_gate_order():
    rng = np.random.default_rng(36)
    rows = rng.normal(size=(2, 16)) + 1j * rng.normal(size=(2, 16))
    gates = haar_gates(jax.random.key(37), (2,), jnp.complex64)
    # Independent dense application on site order (1, 2, 3, 0).
    reordered = rows.reshape(2, 2, 2, 2, 2).transpose(0, 2, 3, 4, 1)
    evolved = reordered.reshape(2, 16) @ np.kron(*np.asarray(gates)).T
    expected = evolved.reshape(2, 2, 2, 2, 2).transpose(0, 4, 1, 2, 3)
    actual = brickwork_layer(jnp.asarray(rows), gates, 1, batched=True, periodic=True)
    np.testing.assert_allclose(actual, expected.reshape(2, 16), atol=2e-6)
