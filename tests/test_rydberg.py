"""Check geometry, dynamics and observables against known Rydberg results."""

import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from scipy.integrate import solve_ivp

from tencirlab.rydberg import (
    basis_occupations,
    blockaded_basis,
    evolve_rydberg,
    facilitated_flip_weights,
    forward_scattering_levels,
    mean_rydberg_populations,
    rydberg_diagonal,
    single_site_observables,
    sinusoidal_detuning,
    sinusoidal_detuning_integral,
    site_populations,
    spin_flip_indices,
    split_rydberg,
    van_der_waals,
)


def test_van_der_waals_for_batched_chains():
    positions = np.array([[0, 2, 6], [0, 4, 12]], dtype=np.float32)
    expected = 3 * np.array(
        [[0, 1, 1 / 3**6], [1, 0, 1 / 2**6], [1 / 3**6, 1 / 2**6, 0]]
    )
    actual = van_der_waals(positions, reference_distance=2, reference_coupling=3)
    np.testing.assert_allclose(actual, [expected, expected / 64], atol=0, rtol=1e-6)


def test_van_der_waals_for_planar_coordinates():
    triangle = np.array([[0, 0], [3, 0], [3, 4]], dtype=np.float32)
    expected = np.array([[0, 3**-6, 5**-6], [3**-6, 0, 4**-6], [5**-6, 4**-6, 0]])
    points = np.stack((triangle, triangle + 7))
    actual = van_der_waals(points, 1, 1, vector_coordinates=True)
    np.testing.assert_allclose(actual, [expected, expected], rtol=1e-6)


def test_facilitation_and_blockade():
    occupation = np.array(
        [
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 1],
            [1, 0, 1, 0, 1],
            [0, 1, 0, 0, 0],
        ],
        dtype=bool,
    )
    amplitudes = np.array([0.5, 2 + 1j, 3 - 2j])
    weights = facilitated_flip_weights(occupation, amplitudes)
    np.testing.assert_allclose(weights[:, 2], [0.5, 2 + 1j, 3 - 2j, 3 + 2j, 0])
    np.testing.assert_allclose(weights[3, 0], 2 - 1j)


def test_rydberg_diagonal_on_selected_rows():
    rng = np.random.default_rng(7)
    pairs = rng.normal(size=(5, 5))
    pairs = pairs + pairs.T
    np.fill_diagonal(pairs, 0)
    shift = rng.normal(size=5)
    states = jnp.array([0b00000, 0b10100, 0b01011, 0b11111], dtype=jnp.int32)
    occupation = basis_occupations(states, 5)
    energy, population = rydberg_diagonal(occupation, pairs, shift)
    expected = []
    for row in np.asarray(occupation):
        occupied = np.flatnonzero(row)
        pair_sum = sum(pairs[i, j] for i in occupied for j in occupied if i < j)
        expected.append(pair_sum - shift[occupied].sum())
    np.testing.assert_allclose(energy, expected, atol=1e-5)
    np.testing.assert_allclose(population, [0, 2, 3, 5])


def test_projected_driven_evolution():
    time = np.linspace(0, 2, 11)
    rabi, detuning, modulation = 1.4, 0.5, 0.8
    site_shift = np.array([0.1, -0.2])
    initial = np.array([1, 0, 0], dtype=np.complex64)
    excitation = np.array([0, 1, 1])
    drive = rabi / 2 * np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]])

    def dense_rhs(t, state):
        diagonal = -excitation * (detuning + modulation * np.sin(t))
        diagonal -= [0, site_shift[1], site_shift[0]]
        return -1j * ((drive @ state) + diagonal * state)

    def detuning_at(t, parameters):
        return parameters[0] + parameters[1] * jnp.sin(t)

    expected = solve_ivp(
        dense_rhs,
        (time[0], time[-1]),
        initial.astype(np.complex128),
        t_eval=time,
        rtol=1e-10,
        atol=1e-12,
    ).y.T
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex64"):
        occupation, flips = spin_flip_indices(blockaded_basis(2, blockade=1), 2)
        np.testing.assert_array_equal(flips, [[2, 1], [3, 0], [0, 3]])
        actual = evolve_rydberg(
            initial,
            time,
            occupation,
            jnp.array([[0.0, 2.0], [2.0, 0.0]]),
            site_shift,
            rabi,
            detuning_at,
            jnp.array([detuning, modulation]),
            flips=flips,
            rtol=2e-6,
        )
    np.testing.assert_allclose(actual, expected, atol=7e-6, rtol=7e-6)


def test_mean_rydberg_populations_for_two_detunings():
    clock = np.linspace(0, 2, 9)
    rabi, detuning = 1.3, 0.4
    shift = np.array([[0.1], [-1.2]])
    frequency = np.sqrt(rabi**2 + (detuning + shift[:, 0]) ** 2)
    probability = (rabi / frequency[:, None]) ** 2 * np.sin(
        frequency[:, None] * clock / 2
    ) ** 2

    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        actual = mean_rydberg_populations(
            jnp.array([1, 0], dtype=jnp.complex128),
            clock,
            basis_occupations(blockaded_basis(1), 1),
            jnp.zeros((2, 1, 1)),
            shift,
            rabi,
            sinusoidal_detuning,
            jnp.array([detuning, 0, 0]),
        )
    np.testing.assert_allclose(actual, probability.mean(axis=0)[:, None], atol=2e-8)


def test_single_site_entropy_of_bell_and_product_states():
    trajectory = jnp.array([[1, 0, 0, 1], [1, 1j, 0, 0]]) / jnp.sqrt(2)
    occupation, flips = spin_flip_indices(jnp.arange(4, dtype=jnp.int32), 2)
    density, entropy = single_site_observables(trajectory, occupation, flips)
    population, error = site_populations(trajectory, occupation)
    np.testing.assert_allclose(density, [[0.5, 0.5], [0, 0.5]], atol=1e-6)
    np.testing.assert_allclose(population, density, atol=1e-6)
    np.testing.assert_allclose(error, 0, atol=1e-6)
    np.testing.assert_allclose(entropy, [[np.log(2)] * 2, [0, 0]], atol=2e-6)


def test_split_evolution_includes_clock_and_interaction_phases():
    clock = np.linspace(0, 1.5, 16)
    initial = np.array([0, 1, 0, 0], dtype=np.complex64)
    x = np.array([[0, 1], [1, 0]])
    rabi = 1.3
    depth, frequency = 0.55, 1.8
    drive = rabi / 2 * (np.kron(x, np.eye(2)) + np.kron(np.eye(2), x))

    def rhs(t, state):
        field = depth * frequency * np.sin(frequency * t)
        energies = [0, -field, -field, 1.7 - 2 * field]
        return -1j * ((drive @ state) + energies * state)

    expected = solve_ivp(
        rhs,
        (clock[0], clock[-1]),
        initial.astype(np.complex128),
        t_eval=clock,
        rtol=1e-11,
        atol=1e-13,
    ).y.T
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        occupation = basis_occupations(blockaded_basis(2), 2)
        couplings = jnp.array([[0, 1.7], [1.7, 0]])
        local = jnp.zeros(2)
        parameters = jnp.array([0, depth, frequency])
        actual = split_rydberg(
            initial,
            clock,
            occupation,
            couplings,
            local,
            rabi,
            sinusoidal_detuning_integral,
            parameters,
            substeps=5,
        )
        adaptive = evolve_rydberg(
            initial.astype(np.complex128),
            clock,
            occupation,
            couplings,
            local,
            rabi,
            sinusoidal_detuning,
            parameters,
        )
    assert actual.dtype == jnp.complex64
    np.testing.assert_allclose(actual, expected, atol=7e-6, rtol=7e-6)
    np.testing.assert_allclose(
        np.abs(np.asarray(adaptive)) ** 2, np.abs(expected) ** 2, atol=2e-8, rtol=0
    )


def test_forward_scattering_levels_in_a_blockaded_pair():
    states = jnp.array([0b00, 0b01, 0b10], dtype=jnp.int32)
    hamiltonian = jnp.array([[0.0, 1.0, 2.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    levels = forward_scattering_levels(hamiltonian, states, seed=1, steps=2)
    np.testing.assert_allclose(levels, [-np.sqrt(5), 0, np.sqrt(5)], atol=5e-7, rtol=0)
