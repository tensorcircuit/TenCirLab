"""
Reproduction of "Observation of Quantum Thermalization Restricted to Hilbert
Space Fragments and Z2k Scars"
Link: https://arxiv.org/abs/2403.09517

Description:
This script reproduces constrained scars and fragment-resolved thermalization
in published Figures 2(e), 4, 5 and 8 using TensorCircuit-NG and TenCirLab.
"""

import argparse
from functools import partial
from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from scipy.constants import atomic_mass, Boltzmann
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from figures import draw
from tencirlab.entanglement import sector_renyi_entropies
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.rydberg import (
    basis_occupations,
    blockaded_basis,
    evolve_rydberg,
    facilitated_flip_weights,
    forward_scattering_levels,
    mean_rydberg_populations,
    single_site_observables,
    sinusoidal_detuning,
    sinusoidal_detuning_integral,
    site_populations,
    spin_flip_indices,
    split_rydberg,
    van_der_waals,
)

SCALES = {
    "test": {
        "chain": 9,
        "z6_chain": 13,
        "z6_duration": 0.4,
        "duration": 0.5,
        "entropy_duration": 0.7,
        "disorder_samples": 2,
        "appendix": {
            "large_chain": 17,
            "mixed_left": 9,
            "mixed_right": 9,
            "spectral_chain": 13,
            "periods": 1,
        },
    },
    "default": {
        "chain": 13,
        "z6_chain": 19,
        "z6_duration": 2.5,
        "duration": 3.0,
        "entropy_duration": 7.0,
        "disorder_samples": 32,
        "appendix": {
            "large_chain": 45,
            "mixed_left": 13,
            "mixed_right": 9,
            "spectral_chain": 29,
            "periods": 6,
        },
    },
}
FIG4_RABI_MHZ = 1.48
SCAR_RABI_MHZ = 1.45
THEORY_FFT_RABI_MHZ = 1.48
MODULATION_DEPTH = 2.4
GROUND_READOUT = 0.99
RYDBERG_READOUT = 0.97
BOND_RMS_UM = 0.087
TEMPERATURE_K = 19e-6


class Connectivity(NamedTuple):
    """Coupling graphs and basis orderings for the two effective models."""

    occupation: np.ndarray
    qp: csr_matrix
    krt: csr_matrix
    sector_order: np.ndarray
    nearest_pairs: np.ndarray
    rotating_energy: np.ndarray
    sector: np.ndarray
    scar_labels: np.ndarray
    thermal_labels: np.ndarray


def seed_index(sites, excited):
    return sum(1 << (sites - 1 - site) for site in excited)


def times(duration):
    return np.linspace(0, duration, round(duration * 100) + 1)


def rydberg_quench(
    sites, seed, clock, rabi, nearest, detuning, modulation=0, substeps=40
):
    """Eq. (1) and Eq. (A1) in angular units with time measured in μs."""
    states = blockaded_basis(sites)
    occupation = basis_occupations(states, sites)
    couplings = van_der_waals(jnp.arange(sites), 1, 2 * np.pi * nearest)
    parameters = np.array(
        [2 * np.pi * detuning, MODULATION_DEPTH, 2 * np.pi * modulation]
    )
    state = jax.nn.one_hot(seed_index(sites, seed), states.size, dtype=jnp.complex128)
    trajectory = split_rydberg(
        state,
        clock,
        occupation,
        couplings,
        np.zeros(sites),
        2 * np.pi * rabi,
        sinusoidal_detuning_integral,
        parameters,
        substeps=substeps,
    )
    return trajectory, occupation


def fragment_trace(trajectory, occupation, labels, seed):
    sites = occupation.shape[1]
    order = hamming_order(fragment_states(labels, seed, sites), sites, seed)
    _, flips = spin_flip_indices(blockaded_basis(sites), sites)
    _, entropy = single_site_observables(trajectory, occupation, flips)
    microstates = jnp.abs(trajectory[:, order]) ** 2
    norm_error = jnp.max(jnp.abs((jnp.abs(trajectory) ** 2).sum(axis=1) - 1))
    return (
        np.asarray(entropy),
        np.asarray(microstates),
        float(norm_error),
    )


def constrained_matrix(occupation, flips, one_neighbor=0.0):
    """Eqs. (B11) and (B12), measured in the two-neighbor drive frequency."""
    excitation = jnp.array([0, 0.5j * one_neighbor, -0.5 if one_neighbor else 0.5])
    amplitude = np.asarray(facilitated_flip_weights(occupation, excitation))
    rows, sites = np.nonzero(amplitude)
    return csr_matrix(
        (amplitude[rows, sites], (flips[rows, sites], rows)),
        shape=(len(occupation), len(occupation)),
    )


def connectivity(sites):
    states = blockaded_basis(sites)
    occupation, flips = (np.asarray(a) for a in spin_flip_indices(states, sites))
    qp = constrained_matrix(occupation, flips)
    krt = constrained_matrix(occupation, flips, one_neighbor=1.2)
    e0 = np.sum(occupation[:, 1:] & occupation[:, :-1], axis=1)
    e1 = np.sum(occupation[:, 2:] & occupation[:, :-2], axis=1) - 2 * occupation.sum(
        axis=1
    )
    even, odd = occupation[:, 1::2].any(axis=1), occupation[:, ::2].any(axis=1)
    sector = np.select([odd & ~even, even & ~odd], [0, 2], default=1)
    sector_order = np.lexsort((states, e1, sector, e0))
    _, block = connected_components(abs(qp))
    _, fragment = connected_components(abs(krt))
    return Connectivity(
        occupation,
        qp,
        krt,
        sector_order,
        e0,
        e1,
        sector,
        block,
        fragment,
    )


def ordered_edges(matrix, order):
    row, col = matrix[order][:, order].nonzero()
    return np.stack((row, col))


def fragment_states(labels, seed, sites):
    return np.flatnonzero(labels == labels[seed_index(sites, seed)])


def hamming_order(component, sites, seed):
    initial = seed_index(sites, seed)
    distance = np.fromiter(
        ((int(config) ^ initial).bit_count() for config in component), dtype=int
    )
    return component[np.lexsort((component, distance))]


def microcanonical(matrix, labels, occupation, seed, active, weight):
    subspace = fragment_states(labels, seed, occupation.shape[1])
    energy, eigenstates = eigh(matrix[subspace][:, subspace].toarray())
    inside = eigenstates[:, abs(energy) <= 0.24]
    density = (abs(inside) ** 2).mean(axis=1) @ occupation[subspace][:, active]
    return float(density @ weight), inside.shape[1]


def disordered_quench(sites, period, sample_count, seed, clock, rabi, modulated=False):
    """Use the reported bond-length RMS error and the thermal Doppler width."""
    separation = period // 2
    spacing, resonance = (3.73, 5.0) if period == 4 else (3.89, 4.3)
    rng = np.random.default_rng(seed)
    offsets = rng.normal(0, BOND_RMS_UM / np.sqrt(2), (sample_count, sites))
    coordinate = spacing * np.arange(sites)[None, :] + offsets
    angular_resonance = 2 * np.pi * resonance
    pair_coupling = van_der_waals(coordinate, separation * spacing, angular_resonance)
    velocity = np.sqrt(Boltzmann * TEMPERATURE_K / (86.909 * atomic_mass))
    doppler = rng.normal(
        0, 2 * np.pi * (1 / 0.420 - 1 / 1.013) * velocity, (sample_count, sites)
    )
    states = blockaded_basis(sites, blockade=separation - 1)
    occupation, flips = spin_flip_indices(states, sites)
    index = jnp.searchsorted(states, seed_index(sites, np.arange(0, sites, period)))
    initial = jax.nn.one_hot(index, states.size, dtype=jnp.complex128)
    drive = (
        np.array([0, MODULATION_DEPTH, angular_resonance])
        if modulated
        else np.array([2 * angular_resonance, 0, 0])
    )
    return np.asarray(
        mean_rydberg_populations(
            initial,
            clock,
            occupation,
            pair_coupling,
            doppler,
            2 * np.pi * rabi,
            sinusoidal_detuning,
            drive,
            flips=flips,
        )
    )


def thermal_and_scar(chain, duration, entropy_duration, graph):
    scar = np.arange(0, chain, 4)
    even_seed = np.array([1, chain - 6, chain - 2])
    odd_seed = even_seed + 1
    clock, entropy_clock = times(duration), times(entropy_duration)
    qp = fragment_trace(
        *rydberg_quench(chain, scar, clock, FIG4_RABI_MHZ, 320, 10),
        graph.scar_labels,
        scar,
    )
    krt = fragment_trace(
        *rydberg_quench(
            chain, scar, entropy_clock, FIG4_RABI_MHZ, 320, 0, modulation=5
        ),
        graph.thermal_labels,
        scar,
    )
    opposite = [
        site_populations(
            *rydberg_quench(chain, seed, clock, FIG4_RABI_MHZ, 320, 0, modulation=5)
        )
        for seed in (even_seed, odd_seed)
    ]
    return {
        "t": clock,
        "t_entropy": entropy_clock,
        "scar_entropy": qp[0],
        "krt_entropy": krt[0],
        "opposite_density": np.stack([value[0] for value in opposite]),
        "scar_micro": qp[1],
        "krt_micro": krt[1],
        "norm_error": [qp[2], krt[2], max(value[1] for value in opposite)],
        "seeds": np.stack((even_seed, odd_seed)),
    }


def staggered(density, step, include_ends=False):
    active = density[..., ::step]
    sign = (-1) ** np.arange(1, active.shape[-1] + 1)
    if not include_ends:
        active, sign = active[..., 1:-1], sign[1:-1]
    return (2 * active - 1) @ sign / len(sign)


def scar_spectrum(clock, magnetization):
    """One-sided power on the theory grid used in the published Figure 2(e)."""
    dt = clock[1] - clock[0]
    transform = np.fft.rfft(magnetization - magnetization.mean())
    frequency = np.fft.rfftfreq(len(clock), dt) / THEORY_FFT_RABI_MHZ
    power = abs(transform) ** 2
    return frequency, power / power.sum()


def detection(density):
    return 1 - GROUND_READOUT + (GROUND_READOUT + RYDBERG_READOUT - 1) * density


def compute_observables(chain, result, geometry):
    """Reduce the computed trajectories and Hamiltonians to the plotted arrays."""
    occupation = geometry.occupation
    krt, fragment = geometry.krt, geometry.thermal_labels
    order = geometry.sector_order
    e0, e1, sector = geometry.nearest_pairs, geometry.rotating_energy, geometry.sector
    odd, even = np.arange(0, chain, 2), np.arange(1, chain, 2)
    weights = (-1) ** np.arange(1, len(odd) + 1)
    scar = np.arange(0, chain, 4)
    seeds = result["seeds"]
    m, mc_odd = microcanonical(
        krt, fragment, occupation, scar, odd, 2 * weights / len(odd)
    )
    pg_even, mc_even = microcanonical(
        krt, fragment, occupation, seeds[0], even, np.full(len(even), 1 / len(even))
    )
    pg_odd, _ = microcanonical(
        krt, fragment, occupation, seeds[1], odd, np.full(len(odd), 1 / len(odd))
    )
    primary = order[e0[order] == 0]
    ordered0, ordered1 = e0[order], e1[order]
    z4_read = detection(result["scar_disorder"])
    z6_read = detection(result["z6"])
    # Figure 2(e) uses boundary-inclusive signals with the archive's sign conventions.
    z4_signal = z4_read[:, ::4].mean(axis=1) - z4_read[:, 2::4].mean(axis=1)
    z6_signal = staggered(z6_read, 3, include_ends=True)
    z4_f, z4_power = scar_spectrum(result["t"], z4_signal)
    z6_f, z6_power = scar_spectrum(result["t_z6"], z6_signal)
    scar_read = detection(result["qp_disorder"])
    krt_read = detection(result["krt_disorder"])
    return {
        "v0": np.cumsum(np.bincount(e0[order])),
        "krt_sorted": ordered_edges(krt, order),
        "sectors": np.cumsum(np.bincount(sector[primary])),
        "v1": np.flatnonzero(
            (np.diff(ordered1) != 0)
            | (np.diff(ordered0) != 0)
            | (np.diff(sector[order]) != 0)
        )
        + 1,
        "thermal": np.array([m - weights.mean(), 1 - pg_even, 1 - pg_odd]),
        "ensemble_counts": np.array([mc_odd, mc_even]),
        "z4_frequency": z4_f,
        "z4_power": z4_power,
        "z6_frequency": z6_f,
        "z6_power": z6_power,
        "z4_imbalance": z4_signal,
        "z6_imbalance": z6_signal,
        "z6_pb": 1 - z6_read[:, 1::3].mean(axis=1),
        "z6_pc": 1 - z6_read[:, 2::3].mean(axis=1),
        "scar_m": staggered(scar_read, 2),
        "krt_m": staggered(krt_read, 2, include_ends=True),
        "scar_p": 1 - scar_read[:, 1::2].mean(axis=1),
        "krt_p": 1 - krt_read[:, 1::2].mean(axis=1),
        "opposite_ground": 1 - detection(result["opposite_density"]),
        **result,
    }


def scar_basis(sites, first_hole):
    """PXP on holes in the active interior of a QPXPQ segment."""
    interior = (sites - 3) // 2
    states = blockaded_basis(interior, blockade=1)
    occupation, flips = spin_flip_indices(states, interior)
    initial = seed_index(interior, range(first_hole, interior, 2))
    return states, occupation, flips, jnp.searchsorted(states, initial)


def scar_chain(sites, clock):
    states, occupation, flips, seed = scar_basis(sites, first_hole=0)
    interior = occupation.shape[1]
    trajectory = evolve_rydberg(
        jax.nn.one_hot(seed, states.size, dtype=jnp.complex128),
        clock,
        occupation,
        jnp.zeros((interior, interior)),
        jnp.zeros(interior),
        2 * np.pi,
        sinusoidal_detuning,
        jnp.zeros(3),
        flips=flips,
    )
    holes, error = site_populations(trajectory, occupation)
    density = np.zeros((clock.size, sites))
    density[:, (0, -1)] = 1
    density[:, 2:-2:2] = 1 - np.asarray(holes)
    return density, float(error)


@partial(jax.jit, static_argnames=("sites",))
def scar_eigensystem(sites):
    """Select the largest overlap per forward-scattering energy window in Fig. 8(c)."""
    states, occupation, flips, seed = scar_basis(sites, first_hole=1)
    interior = occupation.shape[1]
    rows = jnp.arange(states.size)[:, None]
    hamiltonian = (
        jnp.zeros((states.size, states.size)).at[rows, flips].set(1, mode="drop")
    )
    energy, vectors = jnp.linalg.eigh(hamiltonian)
    weight = jnp.abs(vectors[seed]) ** 2
    levels = forward_scattering_levels(hamiltonian, states, seed, interior)
    window = jnp.searchsorted((levels[1:] + levels[:-1]) / 2, energy)
    matching = window[:, None] == jnp.arange(levels.size)
    tower = jnp.argmax(jnp.where(matching, weight[:, None], -1), axis=0)
    partition = tuple(range(0, interior, 2))
    entropy = sector_renyi_entropies(
        vectors, states, interior, (partition,), order=1, batch_size=None
    )
    return {
        "scar_energy": energy,
        "scar_weight": weight,
        "scar_alternating_entropy": entropy[0],
        "scar_tower": tower,
    }


def appendix_scars(large_chain, mixed_left, mixed_right, spectral_chain, periods):
    clock = np.linspace(0, periods, 40 * periods + 1)
    large, large_error = scar_chain(large_chain, clock)
    left, left_error = scar_chain(mixed_left, clock)
    right, right_error = scar_chain(mixed_right, clock)
    return {
        "appendix_t": clock,
        "appendix_large": large,
        "appendix_mixed": np.hstack((left, np.zeros((clock.size, 2)), right)),
        "appendix_norm_error": np.array([large_error, left_error, right_error]),
        **jax.device_get(scar_eigensystem(spectral_chain)),
    }


def simulate(
    chain, z6_chain, z6_duration, duration, entropy_duration, disorder_samples, appendix
):
    start = perf_counter()
    geometry = connectivity(chain)
    print(f"Integrating the {chain}-site scar and modulated quenches", flush=True)
    result = thermal_and_scar(chain, duration, entropy_duration, geometry)
    print("Averaging the Z4 and Z6 spectra over disorder", flush=True)
    result["t_z6"] = times(z6_duration)
    result["scar_disorder"] = disordered_quench(
        chain, 4, disorder_samples, 240309517, result["t"], SCAR_RABI_MHZ
    )
    result["z6"] = disordered_quench(
        z6_chain, 6, disorder_samples, 240309518, result["t_z6"], SCAR_RABI_MHZ
    )
    print("Averaging the single-drive and modulated quenches for Figure 4", flush=True)
    result["qp_disorder"] = disordered_quench(
        chain, 4, disorder_samples, 240309517, result["t"], FIG4_RABI_MHZ
    )
    result["krt_disorder"] = disordered_quench(
        chain,
        4,
        disorder_samples,
        240309519,
        result["t_entropy"],
        FIG4_RABI_MHZ,
        modulated=True,
    )
    values = compute_observables(chain, result, geometry)
    print("Computing the large-chain, mixed-sector and spectral scars", flush=True)
    values.update(appendix_scars(**appendix))
    print(f"Simulation completed in {perf_counter() - start:.2f} s", flush=True)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    out.mkdir(parents=True, exist_ok=True)
    values = simulate(**SCALES[args.scale])
    paper_scale = args.scale == "default"
    np.savez_compressed(out / "observables.npz", paper_scale=paper_scale, **values)
    draw(out, values, compare=paper_scale)


if __name__ == "__main__":
    main()
