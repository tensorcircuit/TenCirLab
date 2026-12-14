"""
Reproduction of "Observation of prethermal dynamical phase transitions
and resonant melting"
Link: https://arxiv.org/abs/2510.11706

Description:
This script reproduces the one-dimensional numerical panels of Figures 2 and 3
and Extended Data Figures 9(a–d) and 10(a) using TensorCircuit-NG and TenCirLab.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
import itertools
import os
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.optimize import brentq
from scipy.special import jv
import tensorcircuit as tc

from figures import plot
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.brickwork_mps import brickwork_observations, product_mps
from tencirlab.dynamics import krylov_observations
from tencirlab.rydberg import (
    basis_occupations,
    blockaded_basis,
    rydberg_diagonal,
    spin_flip_indices,
    van_der_waals,
)
from tencirlab.spectral import CyclicBasis

OMEGA = 2 * np.pi * 2.5


@dataclass
class Ring:
    sites: int
    drive: sparse.csr_matrix
    xx: sparse.csr_matrix
    bonds: np.ndarray
    flips: np.ndarray
    strength: np.ndarray
    excitation: np.ndarray
    pair_energy: np.ndarray
    diagonal: np.ndarray


def ring_couplings(sites):
    """Van der Waals kernel for a ring with unit nearest-neighbour spacing."""
    angle = np.arange(sites) * (2 * np.pi / sites)
    points = np.stack((np.cos(angle), np.sin(angle)), axis=1) / (
        2 * np.sin(np.pi / sites)
    )
    return np.asarray(
        van_der_waals(jnp.asarray(points), 1.0, 1.0, vector_coordinates=True)
    )


def ring(sites):
    states = np.asarray(blockaded_basis(sites))
    translation = ((states << 1) & ((1 << sites) - 1)) | (states >> (sites - 1))
    orbit = CyclicBasis(translation, sites).orbit
    reflected = np.zeros_like(states)
    for j in range(sites):
        reflected |= ((states >> j) & 1) << (sites - j - 1)
    _, reps, labels, sizes = np.unique(
        np.minimum(orbit, orbit[reflected]),
        return_inverse=True,
        return_index=True,
        return_counts=True,
    )
    occupation = np.asarray(basis_occupations(jnp.asarray(reps), sites), dtype=float)
    masks = 1 << np.arange(sites)
    rows = np.repeat(np.arange(len(reps)), sites)

    def operator(mask, factor):
        targets = labels[reps[:, None] ^ mask]
        weights = factor * np.sqrt(sizes[:, None] / sizes[targets])
        matrix = sparse.csr_matrix(
            (weights.ravel(), (rows, targets.ravel())), shape=(len(reps), len(reps))
        )
        return matrix, targets, weights

    drive, flips, strength = operator(masks, 0.5)
    xx, _, _ = operator(masks ^ np.roll(masks, -1), 1 / sites)
    pair_energy, excitation = map(
        np.asarray, rydberg_diagonal(occupation, ring_couplings(sites), np.zeros(sites))
    )
    adjacent = np.roll(occupation, -1, axis=1)
    density = occupation.mean(axis=1)
    nn = (occupation * adjacent).mean(axis=1)
    zz = 1 - 4 * density + 4 * nn
    islands = []
    cluster = 1 - occupation
    for k in (1, 2, 3):
        cluster = cluster * np.roll(occupation, -k, axis=1)
        islands.append(
            (cluster * (1 - np.roll(occupation, -k - 1, axis=1))).mean(axis=1)
        )
    return Ring(
        sites,
        drive,
        xx,
        zz,
        flips,
        strength,
        excitation,
        pair_energy,
        np.stack([nn, zz, *islands]),
    )


def eigenstates(model, radius, delta):
    matrix = model.drive.toarray(order="F")
    matrix.flat[:: matrix.shape[0] + 1] += (
        radius**6 * model.pair_energy - delta * model.excitation
    )
    energy, vec = np.linalg.eigh(matrix)
    return OMEGA * energy, vec


def vacuum_modes(model, radius, delta):
    energy, vec = eigenstates(model, radius, delta)
    # Bound the lost vacuum probability and hence the error in any norm-one observable.
    weights = vec[0] ** 2
    order = np.argsort(weights)
    keep = order[np.cumsum(weights[order]) > 1e-16]
    states = np.ascontiguousarray(vec[:, keep])
    c = vec[0, keep]
    return energy[keep], states * c


def spectral_readout(
    model, radius, delta, *, full=False, duration=10.0, dt=0.01, start=0.0
):
    energy, amplitudes = vacuum_modes(model, radius, delta)
    if not full:
        # The average of the real expectation is a cosine sum over energy gaps.
        weighted = amplitudes.T @ (model.bonds[:, None] * amplitudes)
        return (weighted * mean_kernel(energy, duration, dt, start)).sum()
    intervals = np.arange(1001) * dt
    # Real products avoid a complex copy of the observable.
    phase = np.outer(energy, intervals)
    real, imag = amplitudes @ np.cos(phase), amplitudes @ np.sin(phase)
    diagonal = model.diagonal @ (real**2 + imag**2)
    xx = ((model.xx @ real) * real + (model.xx @ imag) * imag).sum(axis=0)
    weighted = amplitudes.T @ (model.bonds[:, None] * amplitudes)
    ensemble = np.diag(weighted).sum()
    kernel = mean_kernel(energy, 100.0, dt)
    all_means = [
        (
            (weighted * kernel).sum()
            if j == 1
            else np.sum((amplitudes.T @ (obs[:, None] * amplitudes)) * kernel)
        )
        for j, obs in enumerate(model.diagonal)
    ]
    xx_mean = np.sum((amplitudes.T @ (model.xx @ amplitudes)) * kernel)
    return diagonal, xx, np.array(all_means), xx_mean, ensemble


def mean_kernel(energy, duration, dt, start=0.0):
    first = round(start / dt)
    steps = round(duration / dt) - first
    phase = (dt / (2 * np.pi)) * (energy[:, None] - energy[None, :])
    phase -= np.rint(phase)
    # Geometric sum of the sampled phases, including both endpoints.
    kernel = (
        np.cos(np.pi * (2 * first + steps) * phase)
        * np.sinc((steps + 1) * phase)
        / np.sinc(phase)
    )
    return kernel


@partial(jax.jit, static_argnames=("blocks", "dimension", "stride"))
def krylov_trace(flips, strength, diagonal, zz, *, blocks, dimension, stride):
    def action(psi):
        return OMEGA * (diagonal * psi + jnp.sum(strength * psi[flips], axis=1))

    def read(psi):
        probability = (psi.conj() * psi).real
        return jnp.stack((probability @ zz, probability.sum()))

    initial = jnp.zeros(len(zz), dtype=jnp.complex128).at[0].set(1.0)
    return krylov_observations(
        action, initial, read, 0.01 * jnp.arange(1, stride + 1), blocks, dimension
    )


def finite_curve_point(model, radius, delta, dimension=48, stride=5):
    trace = krylov_trace(
        jnp.asarray(model.flips, np.int32),
        jnp.asarray(model.strength),
        jnp.asarray(radius**6 * model.pair_energy - delta * model.excitation),
        jnp.asarray(model.bonds),
        blocks=1000 // stride,
        dimension=dimension,
        stride=stride,
    )
    data = np.asarray(trace)
    return data[:, 0].mean(), np.abs(data[:, 1] - 1).max()


def thermal_basis(sites, radius, blockade):
    """Cyclic geometry in units of the lattice spacing and Rabi frequency."""
    states = np.asarray(blockaded_basis(sites, int(blockade)))
    if blockade:
        states = states[((states & 1) * (states >> (sites - 1))) == 0]
    bits, flips = map(np.asarray, spin_flip_indices(states, sites))
    pair, pop = map(
        np.asarray, rydberg_diagonal(bits, ring_couplings(sites), np.zeros(sites))
    )
    bonds = np.sum(bits & np.roll(bits, 1, axis=1), axis=1)
    zz = 1 + 4 * (bonds - pop) / sites
    steps = np.arange(sites)
    interaction = radius**6 * pair
    rows, wires = np.nonzero(flips < states.size)
    h_x = sparse.csr_matrix(
        (np.full(rows.size, 0.5), (rows, flips[rows, wires])),
        shape=(states.size, states.size),
    )
    translated = ((states << 1) % (1 << sites)) | (states >> (sites - 1))
    cyclic = CyclicBasis(np.searchsorted(states, translated), sites)
    reflected = np.searchsorted(states, bits @ (1 << steps))
    return cyclic, reflected, h_x, interaction, pop, zz


def standing_waves(cyclic, reflected, representatives, momentum):
    """Choose a real basis under reflection followed by complex conjugation."""
    reflected_states = reflected[representatives]
    orbits = cyclic.orbit[representatives]
    partner = np.searchsorted(orbits, cyclic.orbit[reflected_states])
    phase = np.exp(
        2j * np.pi * momentum * cyclic.offset[reflected_states] / cyclic.order
    )
    identity = np.arange(orbits.size)
    both = identity[identity < partner]
    pair = partner[both]
    fixed = identity[identity == partner]
    row = np.concatenate([fixed, both, pair, both, pair])
    col = np.concatenate([fixed, both, both, pair, pair])
    vals = np.concatenate(
        [
            np.sqrt(phase[fixed]),
            np.ones(len(both)) / np.sqrt(2),
            phase[both] / np.sqrt(2),
            np.full(len(both), 1j / np.sqrt(2)),
            -1j * phase[both] / np.sqrt(2),
        ]
    )
    return sparse.csc_matrix((vals, (row, col)), shape=(orbits.size, orbits.size))


def thermal_sectors(sites, radius, blockade):
    """Group all momentum sectors with conjugate pairs counted twice."""
    cyclic, reflected, drive, interaction, pop, zz = thermal_basis(
        sites, radius, blockade
    )
    for momentum in range(sites // 2 + 1):
        row, col, val, shape = cyclic.projector(momentum)
        projector = sparse.csc_matrix((val, (row, col)), shape=shape)
        reps = row[cyclic.offset[row] == 0]
        xmat = projector.conj().T @ drive @ projector
        mult = 1 if 2 * momentum % sites == 0 else 2
        if mult == 2:
            change = standing_waves(cyclic, reflected, reps, momentum)
            xmat = change.conj().T @ xmat @ change
        yield xmat.real.toarray(), interaction[reps], pop[reps], zz[reps], mult


def canonical_curves(sites, radius, detunings, blockade):
    """Trace the Gibbs state at zero mean energy over all translated sectors."""
    energies = [[] for _ in detunings]
    observables = [[] for _ in detunings]
    multiplicities = []
    for drive, interaction, population, zz, mult in thermal_sectors(
        sites, radius, blockade
    ):
        multiplicities.extend(np.full(len(zz), mult))
        for i, delta in enumerate(detunings):
            h = drive.copy(order="F")
            h.flat[:: len(zz) + 1] += interaction - delta * population
            e, vec = np.linalg.eigh(h)
            energies[i].append(e)
            observables[i].append(zz @ np.square(vec))
    return np.array(
        [
            gibbs_average(np.concatenate(e), np.concatenate(z), multiplicities)
            for e, z in zip(energies, observables)
        ]
    ).T


def gibbs_average(energies, diagonal, multiplicity):
    """Find the canonical distribution with the energy of the empty ring."""

    def weights(beta):
        log_weights = -beta * energies
        return np.exp(log_weights - log_weights.max()) * multiplicity

    beta = brentq(lambda b: weights(b) @ energies, -64, 64, xtol=2e-14)
    p = weights(beta)
    return beta, p @ diagonal / p.sum()


def finite_shots(model, radius, delta, seed, shots=60):
    """Average nine independent shot sets with trapezoidal time weights."""
    times = 0.4 * np.arange(2, 11)
    weight = np.ones(len(times))
    weight[[0, -1]] = 0.5
    weight /= weight.sum()
    energy, amplitudes = vacuum_modes(model, radius, delta)
    phase = np.outer(energy, times)
    probability = (amplitudes @ np.cos(phase)) ** 2 + (amplitudes @ np.sin(phase)) ** 2
    count = np.rint(model.sites * model.diagonal[0]).astype(int)
    density = np.arange(model.sites + 1) / model.sites
    rng = np.random.default_rng(seed)
    draws, exact = [], []
    for p in probability.T:
        hist = np.bincount(count, weights=p, minlength=model.sites + 1)
        hist /= hist.sum()
        draws.append(rng.multinomial(shots, hist))
        exact.append(hist @ density)
    draws = np.stack(draws)
    means = draws @ density / shots
    variance = (draws * (density - means[:, None]) ** 2).sum(axis=1) / (
        shots * (shots - 1)
    )
    return weight @ means, np.sqrt((weight**2) @ variance), weight @ exact


def strang_gates(nsites, delta, dt):
    """One Strang step with nearest and next-nearest interactions on an open chain."""
    delta = jnp.asarray(delta, dtype=jnp.float32)
    omega_dt = 2 * np.pi * 2.5 * dt
    axis = jnp.sqrt(1 + delta**2)
    angle = omega_dt * axis / 4
    x = tc.gates.pauli_gates[1].tensor.astype(jnp.complex64)
    z = tc.gates.pauli_gates[3].tensor.astype(jnp.complex64)
    one = (
        jnp.cos(angle) * jnp.eye(2, dtype=x.dtype)
        - 1j * jnp.sin(angle) * (x + delta * z) / axis
    )
    pair = jnp.kron(one, one)
    v1 = 1.4**6 * omega_dt
    occupied_pair = jnp.array([0, 0, 0, 1], jnp.float32)
    nn = jnp.diag(jnp.exp(-1j * v1 * occupied_pair))
    nnn = jnp.diag(jnp.exp(-1j * (v1 / 64) * occupied_pair))
    cells = nsites // 2
    identity = jnp.eye(4, dtype=one.dtype)
    swap = identity.reshape(2, 2, 2, 2).swapaxes(0, 1).reshape(4, 4)
    even = (jnp.arange(cells) % 2 == 0)[:, None, None]

    def layer(gate):
        return jnp.broadcast_to(gate, (cells, 4, 4))

    # Swap alternating cells to expose both sets of distance-two bonds.
    return jnp.stack(
        [
            layer(nn @ pair),
            layer(nn),
            jnp.where(even, swap, identity),
            layer(nnn),
            layer(swap),
            layer(nnn),
            pair @ jnp.where(even, identity, swap),
        ]
    )


def bond_zz(tensors):
    """Normalized sum of nearest-neighbor ZZ correlations divided by the site count."""

    def step(carry, site):
        norm, prev, total = carry
        zero, one = site[:, 0], site[:, 1]

        def channel(matrix, tensor):
            return tensor.conj().T @ matrix @ tensor

        p, m = channel(norm, zero), channel(norm, one)
        total = channel(total + prev, zero) + channel(total - prev, one)
        return (p + m, p - m, total), None

    unit = jnp.ones((1, 1), dtype=tensors[0].dtype)
    carry, _ = step((unit, 0 * unit, 0 * unit), tensors[0])
    carry, _ = jax.lax.scan(step, carry, jnp.stack(tensors[1:-1]))
    (norm, _, total), _ = step(carry, tensors[-1])
    return (total[0, 0] / norm[0, 0]).real / len(tensors)


@partial(jax.jit, static_argnames=("nsites", "chi", "dt", "steps"))
def tebd_trajectory(nsites, chi, delta, dt, steps):
    # Reduced-precision matrix products accumulate visible errors over 400 periods.
    with jax.default_matmul_precision("highest"):
        gates = strang_gates(nsites, delta, dt)
        ground = jnp.tile(jnp.array([1, 0], gates.dtype), (nsites, 1))
        values, _ = brickwork_observations(
            product_mps(ground, chi), gates, steps, bond_zz
        )
        return values


def tebd_traces(nsites, periods, bond_caps, dt=0.01):
    """Evolve the two detunings in Extended Data Fig. 10(a) at each bond cap."""
    detunings = (0.0, 0.5)

    def history(chi, delta):
        readings = np.asarray(tebd_trajectory(nsites, chi, delta, dt, periods))
        if not np.isfinite(readings).all():
            raise FloatingPointError(f"Nonfinite TEBD readout at χ={chi}, Δ/Ω={delta}.")
        return readings

    traces = np.asarray(
        [[history(chi, delta) for delta in detunings] for chi in bond_caps]
    )
    return {
        "tebd_chi": np.asarray(bond_caps),
        "tebd_trace_delta": np.asarray(detunings),
        "tebd_t": dt * np.arange(periods + 1),
        "tebd_trace": traces,
    }


TRACE_FIELDS = np.array([-4.0, 0.2, 3.6, 4.6])
GIBBS_FIELDS = np.array([-4.0, -1.5, 0.0, 0.5, 2.0, 2.4, 3.0, 3.8, 4.5, 5.0, 5.7])
FIELDS = np.round(np.linspace(-4.0, 6.0, 101), 1)
SCALES = {
    "test": {
        "ring": 8,
        "sizes": (8, 10),
        "chain": 8,
        "periods": 8,
        "radius_rows": 3,
        "map_stride": 25,
        "cut_stride": 25,
        "size_stride": 25,
        "full_fields": (-4.0, 0.0, 2.4),
        "blockade_stride": 25,
        "loss_radii": 3,
        "shots": 6,
        "bond_caps": (4, 8),
    },
    "default": {
        "ring": 16,
        "sizes": (10, 12, 14, 16, 18, 20),
        "chain": 52,
        "periods": 400,
        "radius_rows": 65,
        "map_stride": 1,
        "cut_stride": 1,
        "size_stride": 1,
        "largest_fields": np.unique(
            np.r_[
                FIELDS[::5],
                [2.3, 2.4, 2.5, 3.5, 3.6, 3.7, 3.8, 3.9, 4.6, 4.9, 5.0, 5.1, 5.2],
                TRACE_FIELDS,
            ]
        ),
        "full_fields": GIBBS_FIELDS,
        "blockade_stride": 2,
        "loss_radii": 7,
        "shots": 60,
        "bond_caps": (8, 16, 32, 64),
    },
    "paper": {
        "ring": 16,
        "sizes": (10, 12, 14, 16, 18, 20),
        "chain": 52,
        "periods": 400,
        "radius_rows": 65,
        "map_stride": 1,
        "cut_stride": 1,
        "size_stride": 1,
        "full_fields": GIBBS_FIELDS,
        "blockade_stride": 2,
        "loss_radii": 7,
        "shots": 60,
        "bond_caps": (8, 16, 32, 64, 128, 256, 512),
    },
}


def cut_arrays(results, fields, diag_fields):
    """One spectrum supplies the instantaneous traces and three averaging windows."""
    clock = 0.01 * np.arange(1001)
    obs = np.stack([r[0] for r in results])
    means = np.stack([r[2] for r in results]).T
    xx = np.array([r[3] for r in results])
    zz = obs[:, 1]
    short = np.cumsum(zz[:, :51], axis=1) / np.arange(1, 52)
    diag_index = np.searchsorted(fields, diag_fields)
    return {
        "trace_delta": TRACE_FIELDS,
        "trace_t": clock[:401],
        "trace_zz": zz[np.searchsorted(fields, TRACE_FIELDS), :401],
        "cut_delta": fields,
        "cut_zz": means[1],
        "island_delta": fields,
        "island": means[2:],
        "ed9_delta": fields,
        "ed9_obs": np.stack([means[0], means[1], xx]),
        "time_delta": fields,
        "short_t": clock[:51],
        "short_zz": short.T,
        "long_zz": means[1],
        "diag_delta": diag_fields,
        "diag_zz": np.array([results[j][4] for j in diag_index]),
    }


def size_point(model, cut_sites, cut, delta):
    if model.sites == cut_sites and delta in cut:
        return cut[delta].mean(), 0.0
    if model.sites >= 18:
        return finite_curve_point(model, 1.4, delta)
    return spectral_readout(model, 1.4, delta), 0.0


@jax.jit
def phase_average(flips, strength, diagonal, bonds, coefficients):
    config = tc.matrixfunc.ChebyshevConfig(order=coefficients.shape[1], bounds=(-1, 1))

    def action(state):
        return diagonal * state + jnp.sum(strength * state[flips], axis=1)

    def evolve(state, weights):
        return tc.matrixfunc.chebyshev_action(action, state, weights, config)

    def block(state, _):
        states = evolve(state, coefficients)
        return states[-1], jnp.sum((states.real**2 + states.imag**2) @ bonds)

    vacuum = jnp.zeros(bonds.shape, dtype=jnp.complex128).at[0].set(1)
    # Each block lasts 0.25 µs. Include t=5 exactly once, then 500 later samples.
    middle = jax.lax.fori_loop(0, 20, lambda _, s: evolve(s, coefficients[-1]), vacuum)
    _, observations = jax.lax.scan(block, middle, None, length=20)
    return ((middle.real**2 + middle.imag**2) @ bonds + observations.sum()) / 501


def phase_map_cell(model, radius, delta):
    """Mean ZZ from 5 to 10 µs on the paper's 0.01 µs grid."""
    diagonal = radius**6 * model.pair_energy - delta * model.excitation
    # The transverse drive has norm N/2. The common energy shift cancels in ZZ.
    center = (diagonal.max() + diagonal.min()) / 2
    width = (diagonal.max() - diagonal.min() + model.sites) / 2
    times = OMEGA * width * 0.01 * np.arange(1, 26)
    # Pad the decaying Bessel tail to share JIT shapes across nearby detunings.
    required = int(times[-1] + 10 * np.cbrt(times[-1]) + 16)
    orders = np.arange(32 * ((required + 31) // 32))
    weights = 2 * (-1j) ** orders[:, None] * jv(orders[:, None], times)
    weights[0] *= 0.5
    return float(
        phase_average(
            jnp.asarray(model.flips, dtype=jnp.int32),
            model.strength / width,
            (diagonal - center) / width,
            model.bonds,
            weights.T,
        )
    )


def ring_panels(cfg, pool):
    """Quench the periodic rings with all long-range interactions retained."""
    model = ring(cfg["ring"])
    diag = np.asarray(cfg["full_fields"])
    fields = np.unique(np.r_[FIELDS[:: cfg["cut_stride"]], TRACE_FIELDS, diag])
    results = list(
        pool.map(lambda d: spectral_readout(model, 1.4, d, full=True), fields)
    )
    values = cut_arrays(results, fields, diag)
    cut = {round(float(d), 8): r[0][1] for d, r in zip(fields, results)}
    radii = np.linspace(1.2, 1.6, cfg["radius_rows"])
    field = FIELDS[:: cfg["map_stride"]]

    def map_point(point):
        radius, delta = point
        if np.isclose(radius, 1.4) and delta in cut:
            return cut[delta][500:].mean()
        return phase_map_cell(model, radius, delta)

    cells = list(pool.map(map_point, itertools.product(radii, field)))
    values.update(
        map_delta=field,
        map_radius=radii,
        map_zz=np.reshape(cells, (len(radii), len(field))),
    )

    field = np.unique(np.r_[FIELDS[:: cfg["size_stride"]], TRACE_FIELDS, 2.4])
    sizes = cfg["sizes"]
    size_rows, norm_errors = [], []
    for sites in sizes:
        current = model if sites == model.sites else ring(sites)

        evaluate = partial(size_point, current, model.sites, cut)
        selected = (
            np.isin(field, cfg.get("largest_fields", field))
            if sites == 20
            else np.ones(field.size, bool)
        )
        z, drift = np.full((2, field.size), np.nan)
        z[selected], drift[selected] = np.asarray(
            list(pool.map(evaluate, field[selected]))
        ).T
        size_rows.append(z)
        norm_errors.append(drift)
    values.update(
        sizes=np.asarray(sizes),
        size_delta=field,
        size_zz=np.asarray(size_rows),
        size_norm_drift=np.asarray(norm_errors),
    )
    loss_fields = np.array([0.8, 1.2, 1.6, 2.0, 2.4])
    radii = np.linspace(1.2, 1.44, cfg["loss_radii"])

    def sample(idx_point):
        idx, (d, r) = idx_point
        return finite_shots(model, r, d, 170602 + idx, cfg["shots"])

    counts = list(pool.map(sample, enumerate(itertools.product(loss_fields, radii))))
    avg, sem, exact = np.asarray(counts).T.reshape(3, len(loss_fields), len(radii))
    values.update(
        loss_delta=loss_fields,
        loss_v=radii**6,
        loss_nn=avg,
        loss_sem=sem,
        loss_exact=exact,
        loss_shots_per_time=cfg["shots"],
        loss_times=0.4 * np.arange(2, 11),
    )
    return values


def equilibrium_panels(cfg, pool, workers):
    values = {}
    for name, blockade, fields in (
        ("full", False, np.asarray(cfg["full_fields"])),
        ("blockade", True, FIELDS[:: cfg["blockade_stride"]]),
    ):
        groups = np.array_split(fields, min(len(fields), workers))
        evaluate = partial(canonical_curves, cfg["ring"], 1.4, blockade=blockade)
        blocks = pool.map(evaluate, groups)
        beta, mean = np.concatenate(list(blocks), axis=1)
        values.update(
            {
                f"thermal_{name}_delta": fields,
                f"thermal_{name}": mean,
                f"thermal_{name}_beta": beta,
            }
        )
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    available = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count()
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, available or 1),
        help="Concurrent CPU solves. Use one BLAS thread per worker.",
    )
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    jax.config.update("jax_enable_x64", True)
    cfg = SCALES[args.scale]
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        values = ring_panels(cfg, pool)
        rings = perf_counter()
        print(
            f"Periodic dynamics and finite measurements {rings-start:.1f} s", flush=True
        )
        values.update(equilibrium_panels(cfg, pool, args.workers))
    thermal = perf_counter()
    print(f"Canonical traces {thermal-rings:.1f} s", flush=True)
    values.update(tebd_traces(cfg["chain"], cfg["periods"], cfg["bond_caps"]))
    print(f"Open-chain TEBD {perf_counter()-thermal:.1f} s", flush=True)
    values.update(ring_n=cfg["ring"], tebd_n=cfg["chain"])
    np.savez_compressed(out / "observables.npz", **values)
    plot(out, values)


if __name__ == "__main__":
    main()
