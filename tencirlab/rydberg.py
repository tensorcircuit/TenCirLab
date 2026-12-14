"""Exact driven Rydberg dynamics on a computational basis and its projections."""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import tensorcircuit as tc
from jax.scipy.special import xlogy


@partial(jax.jit, static_argnames=("sites", "blockade"))
def blockaded_basis(sites: int, blockade: int = 0) -> jax.Array:
    """Return sorted int32 bitstrings satisfying the minimum excitation separation."""
    if blockade == 0:
        return jnp.arange(1 << sites, dtype=jnp.int32)
    prefixes = [jnp.zeros(1, dtype=jnp.int32)]
    for width in range(1, sites + 1):
        tails = prefixes[max(width - 1 - blockade, 0)]
        prefixes.append(jnp.concatenate((prefixes[-1], (1 << (width - 1)) | tails)))
    return prefixes[-1]


def _site_masks(states, sites):
    return 1 << jnp.arange(sites - 1, -1, -1, dtype=states.dtype)


@partial(jax.jit, static_argnames=("sites",))
def basis_occupations(states: jax.Array, sites: int) -> jax.Array:
    """Return the boolean occupation of each site in each basis state."""
    return (states[:, None] & _site_masks(states, sites)) != 0


@partial(jax.jit, static_argnames=("sites",))
def spin_flip_indices(states: jax.Array, sites: int) -> tuple[jax.Array, jax.Array]:
    """
    Return occupations and flip destinations for sorted computational basis states.
    Site zero is the most significant bit. A destination outside the basis is
    represented by the basis dimension.
    """
    occupation = basis_occupations(states, sites)
    flipped = states[:, None] ^ _site_masks(states, sites)
    if states.size == 1 << sites:
        return occupation, flipped
    destination = jnp.searchsorted(states, flipped)
    bounded = jnp.minimum(destination, states.size - 1)
    found = (destination < states.size) & (states[bounded] == flipped)
    return occupation, jnp.where(found, destination, states.size)


@partial(jax.jit, static_argnames=("vector_coordinates",))
def van_der_waals(
    positions: jax.Array,
    reference_distance: float,
    reference_coupling: float,
    *,
    vector_coordinates: bool = False,
) -> jax.Array:
    """Pair couplings for (..., N) scalars or (..., N, D) coordinate vectors."""
    count = positions.shape[-2 if vector_coordinates else -1]
    diagonal = jnp.eye(count, dtype=bool)
    if vector_coordinates:
        delta = positions[..., :, None, :] - positions[..., None, :, :]
        distance = jnp.sqrt(jnp.where(diagonal, 1, jnp.sum(delta**2, axis=-1)))
    else:
        delta = positions[..., :, None] - positions[..., None, :]
        distance = jnp.where(diagonal, 1, jnp.abs(delta))
    return jnp.where(
        diagonal, 0, reference_coupling * (reference_distance / distance) ** 6
    )


def sinusoidal_detuning(time: jax.Array, parameters: jax.Array) -> jax.Array:
    """Evaluate detuning from angular offset, modulation index and angular frequency."""
    offset, depth, frequency = parameters
    return offset + depth * frequency * jnp.sin(frequency * time)


def sinusoidal_detuning_integral(time: jax.Array, parameters: jax.Array) -> jax.Array:
    """Return an antiderivative of sinusoidal_detuning with the same parameters."""
    offset, depth, frequency = parameters
    return offset * time - depth * jnp.cos(frequency * time)


@partial(jax.jit, static_argnames=("distance",))
def facilitated_flip_weights(
    occupation: jax.Array, excitation: jax.Array, distance: int = 2
) -> jax.Array:
    """
    Return flip weights under nearest-neighbour blockade and distance-d facilitation.
    Excitation amplitudes are indexed by the number of occupied facilitators.
    A de-excitation uses the conjugate amplitude.
    """
    sites = occupation.shape[1]
    padded = jnp.pad(occupation, ((0, 0), (distance, distance))).astype(jnp.int32)
    blocked = (
        padded[:, distance - 1 : distance - 1 + sites]
        + padded[:, distance + 1 : distance + 1 + sites]
    )
    facilitators = padded[:, :sites] + padded[:, 2 * distance :]
    weights = excitation[facilitators]
    return jnp.where(blocked, 0, jnp.where(occupation, weights.conj(), weights))


@jax.jit
def rydberg_diagonal(
    occupation: jax.Array, interactions: jax.Array, site_detuning: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """
    Return the static energy and excitation count of each occupation row.
    The energy is 0.5 n.V.n - site_detuning.n for a symmetric pair-coupling
    matrix V with zero diagonal. The rows can be any set of basis states, such
    as symmetry-orbit representatives. The count has the dtype of V and the
    energy the promoted dtype of V and site_detuning.
    """
    occupied = occupation.astype(interactions.dtype)
    energy = 0.5 * jnp.sum((occupied @ interactions) * occupied, axis=1)
    return energy - occupied @ site_detuning, occupied.sum(axis=1)


@partial(jax.jit, static_argnames=("detuning", "rtol"))
def evolve_rydberg(
    initial: jax.Array,
    times: jax.Array,
    occupation: jax.Array,
    interactions: jax.Array,
    site_detuning: jax.Array,
    rabi: float,
    detuning: Callable[[jax.Array, jax.Array], jax.Array],
    parameters: jax.Array,
    *,
    flips: jax.Array | None = None,
    rtol: float = 1e-9,
) -> jax.Array:
    """
    Solve a Rydberg quench with constant Rabi frequency and detuning(t, parameters).
    Frequencies are angular and times start at the initial state. Interactions
    is a symmetric pair-coupling matrix with zero diagonal. The static local
    detunings add to the global detuning with the same sign. The state at each
    requested time remains in the specified computational basis. Supply the
    flip table for a projected basis. The mean initial diagonal energy is
    removed as a time-dependent global phase.
    """
    energy, population = rydberg_diagonal(occupation, interactions, site_detuning)
    initial_probability = jnp.abs(initial) ** 2
    energy = energy - initial_probability @ energy
    population = population - initial_probability @ population
    sites = occupation.shape[1]

    def derivative(psi, time, static, count, neighbors, half_rabi, drive_parameters):
        diagonal = static - detuning(time, drive_parameters) * count
        if occupation.shape[0] == 1 << sites:
            tensor = psi.reshape((2,) * sites)
            hopping = sum(jnp.flip(tensor, axis) for axis in range(sites)).reshape(-1)
        else:
            hopping = jnp.take(psi, neighbors, mode="fill", fill_value=0).sum(axis=1)
        return -1j * (diagonal * psi + half_rabi * hopping)

    return tc.timeevol.ode_evol_global(
        derivative,
        initial,
        times,
        None,
        energy,
        population,
        flips,
        rabi / 2,
        parameters,
        mode="raw",
        rtol=rtol,
        atol=rtol / 20,
        max_steps=100_000,
    )


@partial(jax.jit, static_argnames=("detuning", "rtol"))
def mean_rydberg_populations(
    initial: jax.Array,
    times: jax.Array,
    occupation: jax.Array,
    interactions: jax.Array,
    site_detuning: jax.Array,
    rabi: float,
    detuning: Callable[[jax.Array, jax.Array], jax.Array],
    parameters: jax.Array,
    *,
    flips: jax.Array | None = None,
    rtol: float = 1e-9,
) -> jax.Array:
    """
    Average site populations over a batch of pair couplings and local detunings.
    Stream over realizations with a shared initial state and drive.
    """

    def propagate(total, realization):
        pair, shift = realization
        psi = evolve_rydberg(
            initial,
            times,
            occupation,
            pair,
            shift,
            rabi,
            detuning,
            parameters,
            flips=flips,
            rtol=rtol,
        )
        return total + jnp.abs(psi) ** 2 @ occupation, None

    empty = jnp.zeros((times.size, occupation.shape[1]), dtype=initial.real.dtype)
    total, _ = jax.lax.scan(propagate, empty, (interactions, site_detuning))
    return total / interactions.shape[0]


@partial(jax.jit, static_argnames=("detuning_primitive", "substeps"))
def split_rydberg(
    initial: jax.Array,
    times: jax.Array,
    occupation: jax.Array,
    interactions: jax.Array,
    site_detuning: jax.Array,
    rabi: float,
    detuning_primitive: Callable[[jax.Array, jax.Array], jax.Array],
    parameters: jax.Array,
    *,
    substeps: int,
) -> jax.Array:
    """
    Evolve the full product basis on a uniform output grid using fourth-order splitting.
    The scalar detuning primitive has derivative Δ(t). The diagonal flow advances
    the clock and integrates its phase exactly. The transverse flow applies a
    layer of TCNG RX gates at fixed clock, using Yoshida's symmetric composition.
    """
    energy, population = rydberg_diagonal(occupation, interactions, site_detuning)
    dt = (times[1] - times[0]) / substeps
    outer = 1 / (2 - 2 ** (1 / 3))
    inner = 1 - 2 * outer
    intervals = (outer / 2, (outer + inner) / 2, (outer + inner) / 2, outer / 2)
    diagonal = tuple(
        jnp.exp(-1j * dt * width * energy).astype(initial.dtype) for width in intervals
    )
    rotations = tuple(
        tc.gates.rx_gate(theta=dt * weight * rabi).tensor.astype(initial.dtype)
        for weight in (outer, inner, outer)
    )

    def rotate(state, gate):
        def apply(_, amplitudes):
            first, second = amplitudes.reshape(2, -1)
            low = gate[0, 0] * first + gate[0, 1] * second
            high = gate[1, 0] * first + gate[1, 1] * second
            # Move the processed bit to the end. One pass restores the bit order.
            return jnp.stack((low, high), axis=1).reshape(state.shape)

        return jax.lax.fori_loop(0, occupation.shape[1], apply, state)

    def step(state, time):
        for width, phase, gate in zip(intervals, diagonal, (*rotations, None)):
            end = time + dt * width
            integrated = detuning_primitive(end, parameters)
            integrated -= detuning_primitive(time, parameters)
            field = jnp.exp(1j * integrated * population).astype(initial.dtype)
            state = state * phase * field
            if gate is not None:
                state = rotate(state, gate)
            time = end
        return state

    def advance(state, time):
        state = jax.lax.fori_loop(
            0, substeps, lambda i, psi: step(psi, time + i * dt), state
        )
        return state, state

    _, recorded = jax.lax.scan(advance, initial, times[:-1])
    return jnp.concatenate((initial[None, :], recorded), axis=0)


@jax.jit
def site_populations(
    trajectory: jax.Array, occupation: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return probabilities of site occupation and the maximum norm-squared error."""
    probability = jnp.abs(trajectory) ** 2
    return probability @ occupation, jnp.max(jnp.abs(probability.sum(axis=1) - 1))


@jax.jit
def single_site_observables(
    trajectory: jax.Array, occupation: jax.Array, flips: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """
    Return Rydberg probabilities and single-site von Neumann entropies in nats.
    The rows of trajectory are statevectors, and the results have axes time, site.
    """

    def measure(psi):
        probability = jnp.abs(psi) ** 2
        density = probability @ occupation
        partner = jnp.take(psi, flips, mode="fill", fill_value=0)
        coherence = psi.conj() @ (partner * ~occupation)
        length = jnp.sqrt((1 - 2 * density) ** 2 + 4 * jnp.abs(coherence) ** 2)
        large = (1 + jnp.minimum(length, 1)) / 2
        small = 1 - large
        entropy = -xlogy(large, large) - xlogy(small, small)
        return density, entropy

    return jax.lax.map(measure, trajectory)


@partial(jax.jit, static_argnames=("steps",))
def forward_scattering_levels(
    hamiltonian: jax.Array, states: jax.Array, seed: int | jax.Array, steps: int
) -> jax.Array:
    """Compute scar-ladder energies from successive forward Hamming shells."""
    distance = jax.lax.population_count(states ^ states[seed])
    forward = hamiltonian * (distance[:, None] == distance[None, :] + 1)

    def step(vector, _):
        advanced = forward @ vector
        norm = jnp.linalg.norm(advanced)
        return advanced / norm, norm

    initial = jax.nn.one_hot(seed, states.size, dtype=hamiltonian.dtype)
    _, hopping = jax.lax.scan(step, initial, None, length=steps)
    return jnp.linalg.eigvalsh(jnp.diag(hopping, 1) + jnp.diag(hopping, -1))
