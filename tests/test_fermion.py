"""Check fermionic operations against exact small references."""

from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np
import tencirpauli as tcp

from tencirlab.excitation_propagation import (
    ExcitationFactors,
    control_pairing,
    excitation_branch_deltas,
)
from tencirlab.fermion import (
    anderson_lyapunov,
    slater_amplitude,
    slater_distance_to_vacuum,
    slater_sample,
    slater_vacuum_probability,
)


def test_slater_born_distribution():
    matrix = np.array([[1, 0.3j], [1j, 0.8], [0.1, -0.6j], [0.9j, 1]])
    orbitals, _ = np.linalg.qr(matrix)
    pairs = list(combinations(range(4), 2))
    states = np.zeros((len(pairs), 4), dtype=np.int32)
    states[np.arange(len(pairs))[:, None], pairs] = 1
    expected = np.array([np.linalg.det(orbitals[list(pair)]) for pair in pairs])
    orbitals = jnp.asarray(orbitals.astype(np.complex64))

    amplitudes = jax.vmap(slater_amplitude, (None, 0))(orbitals, jnp.asarray(states))
    np.testing.assert_allclose(amplitudes, expected, atol=1e-6)
    for dtype in (jnp.uint8, jnp.bool_):
        typed = jax.vmap(slater_amplitude, (None, 0))(
            orbitals, jnp.asarray(states, dtype=dtype)
        )
        np.testing.assert_allclose(typed, expected, atol=1e-6)
    wrong = jnp.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]], dtype=jnp.uint8)
    np.testing.assert_allclose(
        jax.vmap(slater_amplitude, (None, 0))(orbitals, wrong), 0, atol=0
    )
    draw = jax.jit(jax.vmap(slater_sample, (None, 0)))
    samples = np.asarray(draw(orbitals, jax.random.split(jax.random.key(7), 16_384)))
    np.testing.assert_array_equal(samples.sum(axis=1), 2)
    histogram = (samples[:, None] == states).all(axis=2).mean(axis=0)
    np.testing.assert_allclose(histogram, np.abs(expected) ** 2, atol=0.012)


def test_slater_vacuum_probability():
    orbitals = jnp.array([[0.5, 0.0], [0.0, 0.5], [0.0, 0.0]])
    np.testing.assert_allclose(slater_vacuum_probability(orbitals), 0.5625)
    np.testing.assert_allclose(slater_distance_to_vacuum(orbitals), 0.4375)


def test_anderson_lyapunov_clean_chain():
    energies = jnp.array([0.0, 1.0, 3.0])
    disorder = jnp.zeros((64, 2))
    exponents = anderson_lyapunov(energies, disorder, 4.0)
    initial = np.array([1.0, 0.0])
    expected = [
        np.log(np.linalg.norm(np.linalg.matrix_power([[e, -1], [1, 0]], 64) @ initial))
        / 64
        for e in (0.0, 1.0, 3.0)
    ]
    np.testing.assert_allclose(exponents, np.tile(expected, (2, 1)), atol=1e-6)


def _factor_matrix(labels, factor, control=False, minus=False):
    forward = (
        tcp.FermionOperator.from_terms(
            len(labels),
            [
                (
                    tuple(
                        (mode, "create" if label > 0 else "annihilate")
                        for mode, label in enumerate(labels)
                        if abs(label) == factor
                    ),
                    1,
                )
            ],
        )
        .map_fermions()
        .dense()
    )
    adjoint = forward.conj().T
    if control:
        return adjoint @ forward + (-1 if minus else 1) * (forward @ adjoint)
    return 1j * (forward - adjoint) if minus else forward + adjoint


def test_excitation_branch_changes_against_commutator():
    gate_labels = [1, 1, -1, -1, 0, 0]
    generator = _factor_matrix(gate_labels, 1, minus=True)
    cases = (
        # Complete excitation overlap, with and without a residual excitation.
        ([1, 1, -1, -1, 0, 0], [], [], [[-4, 4, -1, 1], [0, 0, 0, 0]]),
        ([1, 1, -1, -1, -1, 0], [], [1], [[-4, 4, 0, 1], [0, 0, 1, 0]]),
        ([1, 1, -1, -2, 0, 0], [], [2], [[-4, 4, -2, 1], [0, 0, -1, 0]]),
        # Pure control overlap, and a mixed excitation/control overlap.
        ([1, 0, 0, 0, -1, 0], [1], [], [[4, -1, 1, 0], [0, 3, 0, 1]]),
        ([1, 1, -2, 0, -1, -2], [2], [], [[0, 1, 0, 0], [0, 1, 0, 0]]),
        # Symmetric single-mode controls in either branch are scalar.
        ([1, 0, 0, 0, 0, 0], [], [], [[2, 0, 0, 0], [0, 3, 0, 1]]),
        ([1, 1, -1, 0, 0, 0], [], [], [[-2, 3, 0, 1], [0, 0, 0, 0]]),
        ([1, 2, 0, 0, -1, 0], [1, 2], [2], [[4, -3, 1, -2], [0, 1, 0, -1]]),
        # Four one-mode Z controls are invariant under a double excitation.
        ([1, 2, -3, -4, 0, 0], [1, 2, 3, 4], [1, 2, 3, 4], None),
        ([1, 2, -3, 0, 0, 0], [1, 2, 3], [1, 2, 3], [[4, -3, 1, -3], [0, 1, 0, -2]]),
        # The fully covered excitation commutes when its occupation-basis
        # reversal parity matches the gate, including for two odd factors.
        ([1, 1, -1, -1, 0, 0], [], [1], None),
        ([1, 1, -1, -2, 0, 0], [], [], None),
        # The split of the excitation is incompatible with the gate.
        ([1, 0, 1, 0, -1, 0], [], [], None),
    )
    for labels, control_ids, minus_ids, expected in cases:
        ids = np.arange(7)
        controls = np.isin(ids, control_ids)
        minus = np.isin(ids, minus_ids)
        sizes = np.bincount(np.abs(labels), minlength=7)
        observable = np.eye(len(generator), dtype=complex)
        for factor in range(1, max(np.abs(labels)) + 1):
            observable = observable @ _factor_matrix(
                labels, factor, controls[factor], minus[factor]
            )
        norm = np.linalg.norm(generator @ observable - observable @ generator)
        factors = ExcitationFactors(jnp.asarray(labels), sizes, controls, minus)
        active, changes = excitation_branch_deltas(
            factors, jnp.arange(4), jnp.array([1, 1, -1, -1]), True
        )
        assert bool(active) == (norm > 1e-9) == (expected is not None)
        np.testing.assert_array_equal(
            changes, np.zeros((2, 4)) if expected is None else expected
        )


def test_control_pairing_against_diagonal():
    labels = [1, -2, -1, 2, -1, 0]
    states = (np.arange(64)[:, None] >> np.arange(5, -1, -1)) & 1
    observable = _factor_matrix(labels, 1, control=True) @ _factor_matrix(
        labels, 2, control=True, minus=True
    )
    np.testing.assert_array_equal(
        control_pairing(jnp.asarray(labels), states), np.diag(observable) != 0
    )
