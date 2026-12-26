"""Robustness of stabilizer extensions and independently solved mixed states."""

from functools import reduce
from math import comb

import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from stim import PauliString, Tableau  # pylint: disable=no-name-in-module
import tensorcircuit as tc

from tencirlab.magic import (
    RobustnessSolver,
    certified_ensemble,
    symmetric_stabilizer_renyi_entropy,
)


def clifford_orbit_atoms(n):
    """Enumerate signed Pauli expectations in the Clifford orbit of |0...0>."""
    d = 1 << n
    bits = 1 << np.arange(n - 1, -1, -1)
    paulis = [
        PauliString.from_numpy(xs=(x & bits) != 0, zs=(z & bits) != 0)
        for x in range(d)
        for z in range(d)
    ]
    gates = [(name, [i]) for name in ("H", "S") for i in range(n)]
    gates += [("CX", [i, i + 1]) for i in range(n - 1)]
    permutations = []
    for name, sites in gates:
        tableau = Tableau(n)
        tableau.append(Tableau.from_named_gate(name), sites)
        positive = []
        for pauli in paulis:
            image = tableau(pauli)
            xs, zs = image.to_numpy()
            label = int(xs @ bits) * d + int(zs @ bits)
            positive.append(label + (d * d if image.sign.real < 0 else 0))
        permutations.append(positive + [label ^ (d * d) for label in positive])

    zero_state = tuple(range(d))
    seen = {zero_state}
    pending = [zero_state]
    while pending:
        state = pending.pop()
        for permutation in permutations:
            other = tuple(sorted(permutation[label] for label in state))
            if other not in seen:
                seen.add(other)
                pending.append(other)

    labels = np.asarray(sorted(seen), dtype=np.int32).ravel()
    return sparse.csc_matrix(
        (
            np.where(labels < d * d, 1.0, -1.0),
            labels % (d * d),
            np.arange(len(seen) + 1) * d,
        ),
        shape=(d * d, len(seen)),
    )


def test_symmetric_entropy_against_full_statevector():
    n = 5
    rng = np.random.default_rng(503)
    dicke = rng.normal(size=n + 1) + 1j * rng.normal(size=n + 1)
    dicke /= np.linalg.norm(dicke)
    weights = np.array([i.bit_count() for i in range(2**n)])
    dense = dicke[weights] / np.sqrt([comb(n, w) for w in weights])
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        np.testing.assert_allclose(
            symmetric_stabilizer_renyi_entropy(jnp.asarray(dicke)),
            tc.quantum.stabilizer_renyi_entropy(dense),
            atol=1e-12,
        )


def test_two_magic_qubits():
    # Optimal two-copy H-state decomposition of Howard and Campbell (2017).
    d = 4
    one = np.array([[1.0, 0.0], [1 / np.sqrt(2), 1 / np.sqrt(2)]])
    paulis = np.array(
        [one[x >> 1, z >> 1] * one[x & 1, z & 1] for x in range(d) for z in range(d)]
    )
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        np.testing.assert_allclose(
            RobustnessSolver(2)(paulis), (1 + 3 * np.sqrt(2)) / 3, atol=2e-7
        )


def test_mixed_stabilizer_extension():
    # Tensoring |H> with a maximally mixed stabilizer register preserves ROM.
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        solver = RobustnessSolver(4, block_states=4096)
        points = np.zeros(256)
        points[0] = 1.0
        for strength in (1.0, 0.9):
            points[[16, 17]] = strength / np.sqrt(2)
            np.testing.assert_allclose(
                solver(points), strength * np.sqrt(2), atol=2.1e-6
            )


def test_four_qubit_mixed_state_against_full_primal():
    rng = np.random.default_rng(157)
    ket = rng.normal(size=16) + 1j * rng.normal(size=16)
    ket /= np.linalg.norm(ket)
    rho = 0.76 * np.outer(ket, ket.conj()) + 0.24 * np.eye(16) / 16
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        identity, x, y, z = [np.asarray(g.tensor) for g in tc.gates.pauli_gates]
        single = [[identity, z], [x, y]]
        paulis = [
            reduce(
                np.kron,
                [single[(a >> bit) & 1][(b >> bit) & 1] for bit in (3, 2, 1, 0)],
            )
            for a in range(16)
            for b in range(16)
        ]
        moments = np.einsum("ij,aji->a", rho, paulis).real
        # The full primal uses all 36,720 stabilizers and both coefficient signs.
        solver = RobustnessSolver(4, block_states=8192)
        atoms = clifford_orbit_atoms(4)
        assert atoms.shape == (256, 36720)
        columns = sparse.hstack((atoms, -atoms), format="csc")
        reference = linprog(
            np.ones(columns.shape[1]),
            A_eq=columns,
            b_eq=moments,
            bounds=(0, None),
            method="highs-ipm",
        )
        assert reference.success
        cert = solver.certificate(moments)
        np.testing.assert_allclose(cert.lower, reference.fun, rtol=0, atol=2e-6)
        np.testing.assert_allclose(moments @ cert.witness, cert.lower, atol=1e-12)
        assert np.max(np.abs(atoms.T @ cert.witness)) <= 1 + 1e-10
        assert reference.fun <= cert.upper + 1e-8
        assert 0 <= cert.upper - cert.lower <= 2e-6
        assert solver.stats.largest_block == 4
        assert solver.stats.pricing_calls > 0


def test_conserved_y_with_unequal_sector_probabilities():
    # The Y flag labels a three-qubit magic product or a maximally mixed state.
    bloch = np.array([[1, 1 / np.sqrt(3)], [1 / np.sqrt(3), 1 / np.sqrt(3)]])
    magic = reduce(np.kron, [bloch] * 3)
    mixed = np.zeros_like(magic)
    mixed[0, 0] = 1
    prob = 0.35
    moments = np.zeros((16, 16))
    moments[:8, :8] = prob * magic + (1 - prob) * mixed
    moments[8:, 8:] = prob * magic - (1 - prob) * mixed
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        reference = prob * RobustnessSolver(3)(magic.ravel()) + (1 - prob)
        cert = RobustnessSolver(4).certificate(moments.ravel())
        np.testing.assert_allclose(cert.lower, reference, atol=2e-6, rtol=0)
        np.testing.assert_allclose(moments.ravel() @ cert.witness, reference, atol=2e-6)
        assert np.max(np.abs(clifford_orbit_atoms(4).T @ cert.witness)) <= 1 + 1e-9
        assert cert.upper - cert.lower <= 2e-6


def test_streamed_pricing_with_bell_witness():
    # |Phi+> on the last two qubits saturates XX = ZZ = 1 and YY = -1.
    d = 32
    dual = np.zeros(d * d)
    dual[[0, 3 * d, 3, 3 * d + 3]] = [0.1, 0.2, 0.25, -0.3]
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        solver = RobustnessSolver(5, block_states=32768)
        # Check returned violations, then force a full scan from the new cursor.
        # pylint: disable=protected-access
        ids, maximum = solver._price(2 * dual)
        assert ids.size
        assert 1 < maximum <= 1.7 + 1e-12
        ids, maximum = solver._price(dual)
        assert not ids.size
        np.testing.assert_allclose(maximum, 0.85, rtol=0, atol=1e-12)


def test_censored_sweep_and_zero_success():
    values = np.array([[1.0, 1.0, 1.0], [3.0, np.nan, np.nan]])
    eligible = np.array([[True, True, True], [True, True, False]])
    mean, sem, count = certified_ensemble(values, eligible)
    np.testing.assert_array_equal(count, [2, 1, 1])
    np.testing.assert_allclose(mean, [2, np.nan, 1])
    np.testing.assert_allclose(sem, [1, np.nan, np.nan])
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        solver = RobustnessSolver(1)
        bloch = np.array([1.0, 0.6, 0.8, 0.0])
        with np.testing.assert_raises(TimeoutError):
            solver.certificate(bloch, deadline=0.0)
        np.testing.assert_allclose(solver(bloch), 1.4)
