"""Check sector-batched entropies against dense and analytic bipartitions."""

import numpy as np
import tensorcircuit as tc

from tencirlab.entanglement import collective_su2_twirl, sector_renyi_entropies


def test_sector_columns_and_cuts():
    rng = np.random.default_rng(27)
    basis = np.array([9, 3, 10, 12, 5, 6])
    vectors = rng.normal(size=(6, 5)) + 1j * rng.normal(size=(6, 5))
    vectors /= np.linalg.norm(vectors, axis=0)
    cuts = [(0, 2), (3,)]
    full = np.zeros((16, 5), dtype=complex)
    full[basis] = vectors
    expected = []
    for cut in cuts:
        axes = (*cut, *(i for i in range(4) if i not in cut))
        row = []
        for state in full.T:
            matrix = state.reshape((2,) * 4).transpose(axes).reshape(2 ** len(cut), -1)
            p = np.linalg.svd(matrix, compute_uv=False) ** 2
            row.append(-0.5 * np.log(np.sum(p**3)))
        expected.append(row)
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        values = sector_renyi_entropies(vectors, basis, 4, cuts, order=3, batch_size=2)
    np.testing.assert_allclose(values, expected, atol=2e-12, rtol=0)


def test_von_neumann_entropy_with_alternating_cut():
    basis = np.array([0b101, 0b010, 0b000])
    probabilities = np.array([0.25, 0.75])
    vectors = np.array([[1j * np.sqrt(probabilities[1]), 0], [0, 1], [0.5, 0]])
    entropy = -np.dot(probabilities, np.log(probabilities))
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        values = sector_renyi_entropies(
            vectors, basis, 3, [(0, 2), (0, 1)], order=1, batch_size=None
        )
    np.testing.assert_allclose(values, [[0, 0], [entropy, 0]], atol=2e-10, rtol=0)


def test_collective_su2_twirl_against_euler_integral():
    rng = np.random.default_rng(17)
    state = rng.normal(size=8) + 1j * rng.normal(size=8)
    state /= np.linalg.norm(state)
    rho = np.outer(state, state.conj())

    charges = np.array([i.bit_count() for i in range(len(state))])
    same_charge = charges[:, None] == charges[None, :]
    nodes, weights = np.polynomial.legendre.leggauss(4)
    expected = np.zeros_like(rho)
    for node, weight in zip(nodes, weights):
        theta = np.arccos(node) / 2
        c, s = np.cos(theta), np.sin(theta)
        single = np.array([[c, -s], [s, c]])
        rotation = np.kron(np.kron(single, single), single)
        expected += (weight / 2) * (rotation @ (rho * same_charge) @ rotation.T)
    expected *= same_charge
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        actual = collective_su2_twirl(rho)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
