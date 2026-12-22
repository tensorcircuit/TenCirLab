"""Checks of uniform Clifford sampling and sparse Pauli conjugation."""

import jax
import jax.numpy as jnp
import numpy as np
from stim import PauliString, Tableau  # pylint: disable=no-name-in-module

from tencirlab.clifford import conjugate_pauli_product, sample_clifford


def test_uniform_single_qubit_cliffords():
    keys = jax.random.split(jax.random.key(123), 4096)
    images, signs = jax.vmap(sample_clifford, in_axes=(0, None))(keys, 1)
    codes = np.asarray((images[:, 0, 0] + 4 * images[:, 0, 1]) * 4)
    codes = codes + np.asarray(signs[:, 0, 0] + 2 * signs[:, 0, 1])
    unique, counts = np.unique(codes, return_counts=True)
    assert unique.size == 24
    np.testing.assert_allclose(counts / 4096, 1 / 24, atol=0.012)


def test_conjugate_pauli_product_matches_stim():
    size = 3
    images, signs = sample_clifford(jax.random.key(45), size)
    xout, zout = [], []
    for row, neg in zip(np.asarray(images), np.asarray(signs)):
        for word, sign, dest in zip(row, neg, (xout, zout)):
            xs = np.array([bool(word & (1 << i)) for i in range(size)])
            zs = np.array([bool(word & (1 << (size + i))) for i in range(size)])
            dest.append(PauliString.from_numpy(xs=xs, zs=zs, sign=(-1) ** int(sign)))
    tableau = Tableau.from_conjugated_generators(xs=xout, zs=zout)
    unitary = tableau.to_unitary_matrix(endian="little")
    factors = jnp.array([[1, 1j, 1j], [0.5, 0.2j, 0.8j], [0.3, 0.4j, 0.7j]])
    words, coeffs = conjugate_pauli_product(images, signs, factors)

    original = np.ones((1, 1), dtype=complex)
    for row in np.asarray(factors):
        local = sum(
            amp * PauliString(p).to_unitary_matrix(endian="little")
            for amp, p in zip(row, "_XY")
        )
        original = np.kron(local, original)
    actual = np.zeros_like(original)
    columns = np.arange(2**size)
    for word, amp in zip(np.asarray(words), np.asarray(coeffs)):
        x, z = word % 2**size, word >> size
        phases = np.array([(-1) ** int(z & c).bit_count() for c in columns])
        actual[columns ^ x, columns] += amp * phases
    np.testing.assert_allclose(actual, unitary @ original @ unitary.conj().T, atol=3e-7)
