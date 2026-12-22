"""Check Born weights, charge-sector sampling and the Haar limit."""

from itertools import combinations_with_replacement, permutations, product

import jax
import jax.numpy as jnp
import numpy as np
from stim import PauliString  # pylint: disable=no-name-in-module
import tensorcircuit as tc

from tencirlab import projected_ensembles as pe
from tencirlab.clifford import conjugate_pauli_product, sample_clifford


def test_projected_moment_against_full_tensor_product():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2, 1025)) + 1j * rng.normal(size=(2, 1025))
    x[:, 0] = 0
    x /= np.linalg.norm(x)
    columns = x[:, 1:]
    copies = np.einsum("ib,jb->ijb", columns, columns).reshape(4, -1)
    full = (copies / np.sum(abs(columns) ** 2, axis=0)) @ copies.conj().T
    sym = np.array([[1, 0, 0], [0, 2**-0.5, 0], [0, 2**-0.5, 0], [0, 0, 1]])
    moment = pe.projected_second_moment(jnp.asarray(x, dtype=jnp.complex64))
    np.testing.assert_allclose(moment, sym.T @ full @ sym, atol=2e-6)


def test_charge_probabilities_and_sector_haar_norms():
    angle = 0.63
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    state = np.kron(np.kron([c, s], [-s, c]), [c, s])
    labels = np.array([i.bit_count() for i in range(8)])
    expected = np.bincount(labels, weights=state**2)
    weights = pe.rotated_string_charges(3, 1, jnp.array(angle))
    np.testing.assert_allclose(weights, expected, atol=1e-6)
    draw = pe.sector_haar_state(jax.random.key(2), jnp.asarray(labels), weights)
    np.testing.assert_allclose(
        np.bincount(labels, weights=abs(draw) ** 2), expected, atol=1e-6
    )


def test_scrooge_haar_limit():
    weights = jnp.array([1, 4, 6, 4, 1]) / 16
    spectrum = pe.charge_scrooge_spectrum(weights, 0.73, 2)
    np.testing.assert_allclose(spectrum, np.full(10, 0.1), atol=8e-7)


def test_rotated_bath_moment_against_circuit():
    rng = np.random.default_rng(5)
    state = rng.normal(size=128) + 1j * rng.normal(size=128)
    state = jnp.asarray(state / np.linalg.norm(state))
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        circuit = tc.Circuit(7, inputs=state)
        for site in range(2, 7):
            circuit.apply_general_gate(tc.gates.ry_gate(theta=-0.41), site)
        expected = pe.projected_second_moment(circuit.state().reshape(4, -1))
        moment = pe.rotated_bath_moment(state, jnp.array(0.41), 2)
    np.testing.assert_allclose(moment, expected, atol=1e-6)


def test_four_copy_moment_streams_zero_weight_columns():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(3, 11)) + 1j * rng.normal(size=(3, 11))
    x[:, 2] = 0
    x /= np.linalg.norm(x)
    full = np.zeros((81, 81), complex)
    for v in x.T:
        weight = np.vdot(v, v).real
        if weight:
            pair = np.kron(v, v)
            power = np.kron(pair, pair)
            full += np.outer(power, power.conj()) / weight**3
    symmetric = []
    for basis in combinations_with_replacement(range(3), 4):
        column = np.zeros((3,) * 4)
        for term in set(permutations(basis)):
            column[term] = 1
        symmetric.append(column.ravel() / np.linalg.norm(column))
    matrix = np.stack(symmetric)
    actual = pe.projected_moment(jnp.asarray(x), 4, block_size=4)
    np.testing.assert_allclose(actual, matrix @ full @ matrix.T, atol=2e-6)


def test_sparse_choi_projections_against_dense_measurement():
    words = np.array([0b000000, 0b000011, 0b101010, 0b001110, 0b011110])
    coeffs = np.array([1, 2j, 3j, 4, -1j], dtype=np.complex64) / np.sqrt(31)
    angles = np.array([np.pi / 2, np.pi / 3])
    cols = np.arange(8)
    op = np.zeros((8, 8), dtype=complex)
    for word, amp in zip(words, coeffs):
        x, z = word % 8, word // 8
        op[cols ^ x, cols] += amp * np.array(
            [(-1) ** int(z & c).bit_count() for c in cols]
        )

    bath_basis = []
    for low, high in product("_XYZ", repeat=2):
        local = (
            np.diag(np.exp(0.5j * angle * np.array([-1, 1])))
            @ PauliString(p).to_unitary_matrix(endian="little")
            for angle, p in zip(angles, (low, high))
        )
        low_matrix, high_matrix = local
        bath_basis.append(np.kron(high_matrix, low_matrix) / 2)
    projections = np.einsum(
        "aibj,oab->oij", op.reshape((4, 2, 4, 2)), np.conj(bath_basis)
    ).reshape(-1, 4) / np.sqrt(8)
    weights = np.sum(np.abs(projections) ** 2, axis=1)
    keep = weights > 1e-10
    normalized = projections[keep] / np.sqrt(weights[keep, None])
    draws = pe.sample_pauli_choi_projections(
        jax.random.key(70),
        jnp.asarray(words, dtype=jnp.uint32),
        jnp.asarray(coeffs, dtype=jnp.complex64),
        jnp.asarray(angles, dtype=jnp.float32),
        n_rungs=3,
        n_keep=1,
        shots=4096,
    )
    overlaps = np.abs(draws @ normalized.conj().T)
    np.testing.assert_allclose(overlaps.max(axis=1), 1, atol=4e-7)
    exact_copies = np.einsum("si,sj->sij", normalized, normalized).reshape(-1, 16)
    sampled_copies = np.einsum("si,sj->sij", draws, draws).reshape(-1, 16)
    np.testing.assert_allclose(
        sampled_copies.conj().T @ sampled_copies / len(draws),
        exact_copies.conj().T @ (exact_copies * weights[keep, None]),
        atol=0.013,
    )


def test_sparse_choi_sampling_skips_zero_weight_bath_sectors():
    # With a float32 parallel CDF this batch can select an empty X sector.
    with jax.enable_x64():
        size = 12
        key = jax.random.fold_in(jax.random.fold_in(jax.random.key(20261222), size), 4)
        factor = jnp.array([1, 1j, 1j], dtype=jnp.complex64) / np.sqrt(np.float32(3))
        angles = jnp.full(size - 2, jnp.pi / 2, dtype=jnp.float32)

        def sample(index):
            clifford, measurement = jax.random.split(jax.random.fold_in(key, index))
            images, signs = sample_clifford(clifford, size)
            words, coeffs = conjugate_pauli_product(
                images, signs, jnp.tile(factor, (4, 1))
            )
            return pe.sample_pauli_choi_projections(
                measurement, words, coeffs, angles, size, n_keep=2, shots=128
            )

        states = jax.jit(jax.vmap(sample))(jnp.arange(1564, 1568))
        np.testing.assert_allclose(np.linalg.norm(states, axis=-1), 1, atol=4e-7)
