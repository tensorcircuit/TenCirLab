"""Robustness of stabilizer extensions and independently solved mixed states."""

from functools import partial, reduce
from math import comb

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import linprog
import tensorcircuit as tc

from tencirlab._stabilizer_check import (
    _expectations,
    clifford_orbit_atoms,
    sector_bounds,
    signed_bound,
)
from tencirlab._stabilizer_lp import _face_cost, _six_price, dense_lp
from tencirlab.magic import (
    _diagonal_frame,
    _pack_groups,
    RobustnessSolver,
    certified_ensemble,
    symmetric_stabilizer_renyi_entropy,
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


def test_sector_bounds_with_conserved_z():
    # Flag 0 contains a magic qubit, flag 1 a maximally mixed state.
    moments = np.zeros((4, 4))
    moments[0, :2] = [1, 0.24]
    moments[1, :2] = [0.32, 0.0]
    moments[:, 2:] = moments[:, :2]
    moments[0, 2] = -0.2
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        cert = RobustnessSolver(2).certificate(moments.ravel())
    # Pinch the witness in the same Z sectors as the state.
    witness = cert.witness.reshape(4, 4).copy()
    witness[2:] = 0
    bounds = sector_bounds(moments.ravel(), witness.ravel(), (2,))
    np.testing.assert_allclose(bounds, [1.16, 1.16], atol=1e-8)


def test_pair_certificate_against_all_four_qubit_stabilizers():
    # The dominant coherence connects 3 to 12. Three stabilizer mixtures
    # span the remaining directions so there is no conserved Pauli.
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        basis = np.eye(16)
        atoms = clifford_orbit_atoms(4)
        for phase in (-1, 1j):
            ket = (3 * basis[3] + phase * basis[12]) / np.sqrt(10)
            rho = 0.7 * np.outer(ket, ket.conj())
            for flip in (1, 2, 4):
                pair = basis[3] + basis[3 ^ flip]
                rho += 0.05 * np.outer(pair, pair)
            solver = RobustnessSolver(4)
            moments = _expectations(rho)
            cert = solver.certificate(moments)
            assert solver.stats.largest_block == 4 and solver.stats.pricing_calls == 0
            np.testing.assert_allclose(
                [cert.lower, cert.upper], 1.28, atol=1e-12, rtol=0
            )
            assert np.max(np.abs(atoms.T @ cert.witness)) <= 1 + 1e-12


def test_affine_blocks_with_cross_sector_coherence():
    # Four independent flips in one sector. A fifth breaks the last Z
    # symmetry, so dropping the cross-sector entry would change the state.
    basis = np.eye(32)
    rho = np.zeros((32, 32), complex)
    for i, flip in zip((0, 4, 8, 3), (1, 2, 4, 8)):
        ket = 1000 * basis[i] + 1j * basis[i ^ flip]
        rho += np.outer(ket, ket.conj())
    pair = basis[0] + basis[16]
    rho += 0.1 * np.outer(pair, pair)
    moments = _expectations(rho / np.trace(rho))
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        solver = RobustnessSolver(5)
        cert = solver.certificate(moments)
        assert solver.stats.largest_block == 4
        assert solver.stats.pricing_calls > 0
        lo, hi = sector_bounds(moments, cert.witness, (16,))
        np.testing.assert_allclose(lo, cert.lower, rtol=0, atol=1e-10)
        assert 1 < lo <= hi + 1e-10 <= lo + 2e-6
        assert lo <= cert.upper <= lo + 2e-6


def test_unsplit_robustness_with_both_coherence_quadratures():
    # The input is a one-qubit state with X, Y, Z moments t on the low
    # bit, plus four stabilizer terms. Each added term gives +1 on
    # X + Y + Z and breaks a different ancilla Z symmetry.
    basis = np.eye(32)
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        solver = RobustnessSolver(5)
        for t in (0.55, 0.5):
            rho = np.zeros((32, 32), complex)
            rho[:2, :2] = 0.4 * np.array([[1 + t, t * (1 - 1j)], [t * (1 + 1j), 1 - t]])
            for flip in (2, 4, 8, 16):
                ket = basis[0] + basis[flip]
                rho += 0.025 * np.outer(ket, ket)
            moments = _expectations(rho)
            cert = solver.certificate(moments)
            assert solver.stats.largest_block == 5
            exact = 0.8 * 3 * t + 0.2
            np.testing.assert_allclose(cert.lower, exact, atol=2e-6, rtol=0)
            np.testing.assert_allclose(cert.witness @ moments, cert.lower, atol=1e-12)
            assert exact - 1e-9 <= cert.upper <= cert.lower + 2e-6


def test_unsplit_master_requires_larger_stabilizer_supports():
    # A stabilizer on at most four basis vectors has overlap squared at
    # most 1/2 with this eight-term state. Sparse pricing alone cannot
    # certify the positive mixture below, whose robustness is exactly one.
    basis = np.eye(32)
    ket = basis[:8].sum(axis=0) / np.sqrt(8)
    rho = 0.6 * np.outer(ket, ket) + 0.2 * np.outer(basis[0], basis[0])
    for flip in (8, 16):
        pair = basis[0] + basis[flip]
        rho += 0.05 * np.outer(pair, pair)
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        solver = RobustnessSolver(5)
        cert = solver.certificate(_expectations(rho))
        assert solver.stats.largest_block == 5
        np.testing.assert_allclose([cert.lower, cert.upper], 1, atol=2e-6, rtol=0)


def test_dense_phase_orbits_and_next_objective():
    # In the real frame |v>=(2,1,...,1)/sqrt(35). A tight witness is
    # (2|0><s| + 2|s><0| - I)/3 with s the unnormalized all-ones vector.
    # Apply S on every qubit and CZ on the two low bits.
    indices = np.arange(32)
    ket = 1j ** np.bitwise_count(indices) * (-1.0) ** ((indices & 3) == 3)
    ket[0] = 2
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        solver = RobustnessSolver(5)
        # X on every qubit moves the exceptional amplitude. Reusing
        # the previous orbit constraints would restrict the wrong state.
        for state in (ket, ket[::-1]):
            moments = _expectations(np.outer(state, state.conj()) / 35)
            cert = solver.certificate(moments)
            np.testing.assert_allclose(
                [cert.lower, cert.upper, cert.witness @ moments],
                229 / 105,
                atol=2e-6,
                rtol=0,
            )


def test_dense_mixture_certificate():
    # Each qubit mixes the +X and +Z stabilizers with white noise.
    x, z = np.indices((32, 32))
    moments = np.where(x & z, 0.0, 0.22 ** np.bitwise_count(x | z)).ravel()
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        solver = RobustnessSolver(5)
        cert = solver.certificate(moments)
        assert solver.stats.largest_block == 5 and solver.stats.pricing_calls > 0
        np.testing.assert_allclose(
            [cert.lower, cert.upper, cert.witness @ moments], 1.0, atol=2e-6, rtol=0
        )


def test_dense_mixed_robustness():
    # The witness above also saturates every (|0> + |j>)/sqrt(2).
    # Unequal mixture weights break the permutation symmetry but leave
    # the exact optimum affine on this segment of the stabilizer face.
    v = np.ones(32)
    v[0] = 2
    pairs = np.eye(32)[1:]
    pairs[:, 0] = 1
    weights = np.arange(1, 32, dtype=float)
    weights /= weights.sum()
    rho = 0.8 * np.outer(v, v) / 35 + 0.1 * (pairs.T * weights) @ pairs
    moments = _expectations(rho)
    exact = 0.8 * (229 / 105) + 0.2
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        solver = RobustnessSolver(5)
        cert = solver.certificate(moments)
        assert solver.stats.largest_block == 5 and solver.stats.pricing_calls > 0
        np.testing.assert_allclose(
            [cert.lower, cert.upper, cert.witness @ moments], exact, atol=2e-6, rtol=0
        )


def test_six_qubit_pricing_requires_complete_witness_scan():
    # The computational basis misses a violating Bell stabilizer in the
    # second group. Check the signed YY contribution and the final scan.
    d = 64
    witness = np.zeros(d * d)
    witness[[0, 3 * d, 3, 3 * d + 3]] = [0.2, 0.4, 0.5, -0.6]
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        solver = RobustnessSolver(6)
        groups = np.asarray(_pack_groups(solver.catalog, jnp.arange(127)))
        bell = np.flatnonzero((groups == 3 * d).any(axis=1))[0]
        table = groups[[0, bell]]
        price = partial(
            _six_price,
            witness,
            table,
            jnp.asarray(solver.characters, dtype=jnp.float64),
            1,
            solver.stats,
            np.array([0]),
            np.empty(0, dtype=int),
            None,
            0,
        )
        cuts, peak, _ = price(1e-3)
        assert not cuts.size and np.isinf(peak)
        cuts, peak, _ = price(1e-12)
        assert cuts.size and np.all(cuts >= d)
        np.testing.assert_allclose(peak, 1.7)


def test_dense_restart_changes_active_signs():
    # Three stabilizer bases on one qubit with five Z spectators give
    # the exact octahedron for a qubit tensored with maximally mixed noise.
    groups = np.array([np.r_[0:32, j : j + 32] for j in (32, 64, 96)])
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        solver = RobustnessSolver(6)

        def rows(ids):
            group, label = np.divmod(ids, 64)
            return sparse.csr_matrix(
                (
                    solver.characters[label].astype(float).ravel(),
                    groups[group].ravel(),
                    64 * np.arange(len(ids) + 1),
                ),
                shape=(len(ids), 128),
            )

        warm = None
        for z in (0.1, -0.08):
            p = np.zeros(128)
            p[::32] = [1.0, 0.6, 0.6, z]
            witness, upper, warm, primal = dense_lp(
                p,
                sparse.eye(128, format="csr"),
                groups,
                solver.characters,
                1,
                rows,
                solver.stats,
                warm,
            )
            assert warm is not None
            atoms, mass = primal
            np.testing.assert_allclose(
                np.abs(mass).sum() + np.abs(p - atoms.T @ mass).sum(),
                upper,
                rtol=0,
                atol=1e-12,
            )
            assert np.max(np.abs(rows(np.arange(192)) @ witness)) <= 1 + 1e-10
            np.testing.assert_allclose(
                [p @ witness, upper], 1.2 + abs(z), rtol=0, atol=2e-6
            )


def test_dominant_clifford_coordinates():
    # A Bell stabilizer with signed Y factors is diagonal in the selected frame.
    paulis = np.zeros(16)
    paulis[[0, 3, 12, 15]] = [1, -1, -1, -1]
    ids, signs = _diagonal_frame(4, paulis, [0, 3, 12, 15])
    np.testing.assert_array_equal(np.sort(ids), np.arange(16))
    np.testing.assert_array_equal(paulis[ids[:4]] * signs[:4], np.ones(4))
    assert _diagonal_frame(4, paulis, [0, 1, 4, 5]) is None


def test_aligned_dense_mixture_and_reset():
    # A large X-basis population plus dilute Pauli noise. Each nonidentity
    # Pauli term can use at most its magnitude of the white-noise budget.
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        solver = RobustnessSolver(6)
        for axis in (64, 65):
            p = np.full(4096, 1e-6)
            p[np.arange(64) * axis] = 0.8
            if axis == 65:
                p[np.arange(64) * axis] *= (-1.0) ** np.bitwise_count(np.arange(64))
            p[0] = 1
            cert = solver.certificate(p)
            np.testing.assert_allclose(
                [cert.lower, cert.upper, cert.witness @ p], 1.0, rtol=0, atol=2e-6
            )
            solver.reset()


def test_primal_refit_charges_out_of_face_residual():
    # Only the X and Y eigenstates saturate this feasible one-qubit
    # witness. The omitted Z term must still be charged in the bound.
    rows = sparse.csr_matrix(np.c_[np.ones(6), np.vstack((np.eye(3), -np.eye(3)))])
    p = np.array([1.0, 0.6, -0.6, 1e-5])
    w = np.array([0.0, 1.0, -1.0, 0.0])
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        stats = RobustnessSolver(1).stats
        np.testing.assert_allclose(
            _face_cost(p, rows, w, stats), 1.20001, atol=1e-10, rtol=0
        )


def test_independent_certificate_checks():
    # |00> and |11> have a common positive ZZ and opposite single-site Z.
    labels = np.tile(np.arange(4), (2, 1))
    signs = np.array([[1, 1, 1, 1], [1, -1, -1, 1]])
    weights = np.array([1.125, -0.125])
    p = np.zeros(16)
    p[:4] = weights @ signs
    p[5] = 0.03125
    assert signed_bound(p, labels, signs, weights) == 1.28125
    signs[1, 3] = -1
    with pytest.raises(AssertionError):
        signed_bound(p, labels, signs, weights)
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        solver = RobustnessSolver(2)
        witness = np.eye(16)[0]
        assert solver.check_witness(witness) == 1
        witness[3] = 0.125
        with pytest.raises(ValueError, match="Infeasible"):
            solver.check_witness(witness)
