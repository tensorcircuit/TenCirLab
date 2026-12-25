"""
Reproduction of "Symmetry Spectroscopy from Dynamical Entanglement-Spectrum Crossings"
Link: https://arxiv.org/abs/2612.40495

Description:
This script reproduces Figure 1(d) and Table S1 using TenCirLab components.
"""

import argparse
from itertools import product
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from tencirpauli import PauliOperator, U1Sector

from figures import plot_gaps
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.level_crossings import exchange_candidates, refine_adjacent_gaps

tc.set_backend("jax")
tc.set_dtype("complex128")
jax.config.update("jax_enable_x64", True)

SCALES = {"test": (8, (1,), 0.02), "default": (10, (1, 2, 3, 4), 0.01)}
STRENGTHS = np.array([0.01, 0.02, 0.05, 0.1])
GAP_THRESHOLD = 1e-9
EVENT_BATCH = 16


def local_term(length, first, word, coupling):
    """Embed a Pauli word on consecutive sites."""
    return "I" * first + word + "I" * (length - first - len(word)), coupling


def dense(terms):
    """All the XXZ and breaking operators are real in the spin basis."""
    return jnp.asarray(PauliOperator.from_strings(terms).dense().real)


def xxz(fields):
    """Open XXZ Hamiltonian with J=1, anisotropy 0.6, and S=Pauli/2."""
    length = len(fields)
    bonds = [
        local_term(length, site, word, coupling / 4)
        for site in range(length - 1)
        for word, coupling in (("XX", 1), ("YY", 1), ("ZZ", 0.6))
    ]
    zeeman = [
        local_term(length, site, "Z", value / 2) for site, value in enumerate(fields)
    ]
    return PauliOperator.from_strings(bonds + zeeman)


def restricted_xxz(fields, down):
    """Construct the XXZ matrix directly in the ascending fixed-charge basis."""
    sector = U1Sector(len(fields), down)
    basis = sector.basis_words_packed()[:, 0]
    restricted = xxz(fields).restrict_charge(sector)
    return basis, jnp.asarray(restricted.dense().real)


def modular_basis(length, modulus):
    """Join the magnetization sectors in the initial state's residue class."""
    counts = range((length // 2) % modulus, length + 1, modulus)
    return np.sort(np.concatenate([tc.quantum.u1_inds(length, n) for n in counts]))


def breaking_terms(length):
    """Cut terms V1, V2, V3, and the cooperative perturbation V23."""
    c = length // 2 - 1
    v1 = dense([local_term(length, c, w, 1 / 4) for w in ("XZ", "ZX")])
    v2 = dense([local_term(length, c, w, s / 4) for w, s in (("XX", 1), ("YY", -1))])
    v3 = dense(
        [
            local_term(length, c, w, s / 8)
            for w, s in (("XXX", 1), ("XYY", -1), ("YXY", -1), ("YYX", -1))
        ]
    )
    return jnp.stack((v1, v2, v3, v2 + v3))


def half_preparations(fields, down):
    """The f=0.5 and f=0.25 energy ranks in one half-chain sector."""
    indices, hamiltonian = restricted_xxz(fields, down)
    _, eigenvectors = jnp.linalg.eigh(hamiltonian)
    ranks = jnp.asarray([int(f * (len(indices) - 1)) for f in (0.5, 0.25)])
    return jnp.zeros((1 << len(fields), 2)).at[indices].set(eigenvectors[:, ranks])


def initial_states(fields):
    """Two products with zero total magnetization."""
    half = len(fields) // 2
    left = half_preparations(fields[:half], half // 2)
    right = half_preparations(fields[half:], half - half // 2)
    return jax.vmap(jnp.kron, in_axes=1)(left, right)


@jax.jit
def spectral_preparation(hamiltonian, states):
    """Reuse the diagonalization across both preparations and all time windows."""
    energies, vectors = jnp.linalg.eigh(hamiltonian)
    return energies, vectors, states @ vectors


def density_matrices(times, energies, vectors, amplitudes, basis, charges):
    """Embed evolved wave functions and trace out the right half."""
    phase = times[:, None] * energies
    real = (jnp.cos(phase) * amplitudes) @ vectors.T
    imag = (-jnp.sin(phase) * amplitudes) @ vectors.T
    side = charges.size
    states = jnp.zeros((times.size, side**2), dtype=jnp.complex128)
    states = states.at[:, basis].set(jax.lax.complex(real, imag))
    cut = tuple(range(side.bit_length() - 1))
    return jax.vmap(
        lambda psi: tc.quantum.reduced_density_matrix(psi, subsystem_to_keep=cut)
    )(states)


def weights(times, *evolution):
    """Descending Schmidt weights at arbitrary times."""
    return jnp.linalg.eigvalsh(density_matrices(times, *evolution))[:, ::-1]


def ordered_eigensystem(times, *evolution):
    values, vectors = jnp.linalg.eigh(density_matrices(times, *evolution))
    return values[:, ::-1], vectors[:, :, ::-1]


@jax.jit
def coarse_spectrum(times, *evolution):
    """Keep only the nine leading eigenpairs at each sample time."""

    def measure(time):
        values, vectors = ordered_eigensystem(time[None], *evolution)
        return values[0, :9], vectors[0, :, :9]

    return jax.lax.map(measure, times, batch_size=64)


@jax.jit
def charge_differences(times, ranks, *evolution):
    """Read off both subsystem charges just before each reference crossing."""
    _, vectors = ordered_eigensystem(times - 1e-5, *evolution)
    pairs = jnp.take_along_axis(vectors, ranks[:, None, None] + jnp.arange(2), axis=2)
    mean_charge = jnp.sum(jnp.abs(pairs) ** 2 * evolution[-1][None, :, None], axis=1)
    return jnp.abs(jnp.rint(mean_charge[:, 0]) - jnp.rint(mean_charge[:, 1])).astype(
        int
    )


def event_batches(centers, ranks):
    """Use fixed-size chunks for compiled refinement and charge readout."""
    for start in range(0, len(centers), EVENT_BATCH):
        time = centers[start : start + EVENT_BATCH]
        rank = ranks[start : start + EVENT_BATCH]
        size = len(time)
        yield jnp.pad(time, (0, EVENT_BATCH - size), mode="edge"), jnp.pad(
            rank, (0, EVENT_BATCH - size), mode="edge"
        ), size


def reference_events(times, evolution, spacing):
    """Detect true crossings, then apply the paper's temporal isolation cut."""
    values, vectors = coarse_spectrum(times, *evolution)
    time_indices, rank = np.nonzero(
        np.asarray(exchange_candidates(values, vectors, 0.05, 1e-3))
    )
    events = []
    for center, ranks, size in event_batches(np.asarray(times)[time_indices], rank):
        refined, gaps = refine_adjacent_gaps(weights, evolution, center, ranks, spacing)
        delta = charge_differences(refined, ranks, *evolution)
        events.extend(
            zip(
                np.asarray(refined)[:size],
                np.asarray(ranks)[:size],
                np.asarray(delta)[:size],
                np.asarray(gaps)[:size],
            )
        )
    events = sorted(event for event in events if event[-1] < GAP_THRESHOLD and event[2])
    events = np.asarray(events).reshape(-1, 4)
    intervals = np.diff(events[:, 0], prepend=-np.inf, append=np.inf)
    isolated = (intervals[:-1] >= 0.2) & (intervals[1:] >= 0.2)
    return events[isolated, :3]


def broken_gaps(events, evolution):
    """Follow the same adjacent ranks within each reference event's window."""
    centers, ranks, _ = events.T
    gaps = []
    for center, rank, size in event_batches(centers, ranks.astype(int)):
        _, minimum = refine_adjacent_gaps(weights, evolution, center, rank, 0.1)
        gaps.extend(np.asarray(minimum)[:size])
    return np.asarray(gaps)


def run_disorder(length, seed, times, spacing, breaking):
    """Get events and collect their gaps for all four perturbations."""
    fields = 3 + np.random.default_rng(seed).uniform(-1, 1, size=length)
    states = initial_states(fields)
    half = length // 2
    charges = jax.lax.population_count(jnp.arange(1 << half, dtype=jnp.uint32))
    sector, conserved = restricted_xxz(fields, half)
    energies, vectors, initial = spectral_preparation(conserved, states[:, sector])
    events = [
        reference_events(times, (energies, vectors, coeff, sector, charges), spacing)
        for coeff in initial
    ]
    all_indices = jnp.arange(1 << length)
    bases = (
        all_indices,
        modular_basis(length, 2),
        modular_basis(length, 3),
        all_indices,
    )
    base = jnp.asarray(xxz(fields).dense().real)
    gaps = [[[] for _ in breaking] for _ in events]
    for op, (perturbation, basis) in enumerate(zip(breaking, bases)):
        restricted = base[jnp.ix_(basis, basis)]
        term = perturbation[jnp.ix_(basis, basis)]
        for strength in STRENGTHS:
            energies, vectors, initial = spectral_preparation(
                restricted + strength * term, states[:, basis]
            )
            for preparation, (reference, coeff) in enumerate(zip(events, initial)):
                evolution = (energies, vectors, coeff, basis, charges)
                gaps[preparation][op].append(broken_gaps(reference, evolution))
    return np.concatenate(events), np.concatenate(
        [np.asarray(g) for g in gaps], axis=-1
    )


def summarize(events, gaps):
    """Median gap per strength and median of event-wise log-log slopes."""
    median_gaps = np.full((4, 3, STRENGTHS.size), np.nan)
    exponents = np.full((4, 3), np.nan)
    log_strengths = np.log(STRENGTHS)
    for op, delta in product(range(4), (1, 2, 3)):
        selected = gaps[op][:, events[:, 2] == delta]
        if selected.size:
            median_gaps[op, delta - 1] = np.median(selected, axis=1)
        slopes = []
        for gap in selected.T:
            keep = gap > GAP_THRESHOLD
            if keep.sum() >= 2:
                slopes.append(np.polyfit(log_strengths[keep], np.log(gap[keep]), 1)[0])
        if slopes:
            exponents[op, delta - 1] = np.median(slopes)
    return median_gaps, exponents


def main():
    """Run the XXZ chain scan and write its numerical and visual results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    length, seeds, spacing = SCALES[args.scale]
    times = jnp.arange(round(40 / spacing) + 1) * spacing
    breaking = breaking_terms(length)
    scans = []
    start = perf_counter()
    for seed in seeds:
        seed_start = perf_counter()
        events, gaps = run_disorder(length, seed, times, spacing, breaking)
        scans.append((events, gaps))
        counts = np.bincount(events[:, 2].astype(int), minlength=4)[1:]
        print(
            f"seed={seed}: {counts} crossings in {perf_counter() - seed_start:.2f} s",
            flush=True,
        )
    events = np.concatenate([entry[0] for entry in scans])
    gaps = np.concatenate([entry[1] for entry in scans], axis=-1)
    medians, exponents = summarize(events, gaps)
    np.savez_compressed(
        out / "observables.npz",
        strengths=STRENGTHS,
        events=events,
        gaps=gaps,
        median_gaps=medians,
        exponents=exponents,
        length=length,
    )
    plot_gaps(out / "figure1d.png", STRENGTHS, medians, GAP_THRESHOLD)
    print(f"scan took {perf_counter() - start:.2f} s")
    print(exponents)


if __name__ == "__main__":
    main()
