"""
Reproduction of "Rainbow Scars: From Area to Volume Law"
Link: https://arxiv.org/abs/2107.03416

Description:
This script reproduces Figures 1, 2, 3 and 4(c,d) using TenCirLab components.
"""

import argparse
from functools import partial
from math import comb
from time import monotonic

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import curve_fit
from tencirpauli import PauliOperator
import tensorcircuit as tc

from figures import draw
from tencirlab.dynamics import krylov_observations, pauli_action
from tencirlab.entanglement import sector_renyi_entropies
from tencirlab._reproduction_io import add_output_argument, output_directory

# Figure 3(d) uses steps of 0.025 through 0.2, then 0.05 through 0.5.
DELTAS = np.concatenate((np.arange(9) / 40, np.arange(5, 11) / 20))
DISPLAY = (0, 0.125, 0.25, 0.5)
SCALES = {
    "test": {
        "cut_pairs": 10,
        "spectral_pairs": 4,
        "spin_sizes": (6, 8),
        "atoms": 8,
        "spin_duration": 6,
        "rydberg_duration": 2,
        "anisotropies": DISPLAY,
    },
    "default": {
        "cut_pairs": 100,
        "spectral_pairs": 6,
        "spin_sizes": (12, 14, 16, 18),
        "atoms": 16,
        "spin_duration": 30,
        "rydberg_duration": 15,
        "anisotropies": DELTAS,
    },
}


def word(sites, letters, positions):
    codes = ["I"] * sites
    for letter, position in zip(letters, positions):
        codes[position] = letter
    return "".join(codes)


def rainbow(pairs, phase=False, opposite=False):
    # TensorCircuit installs its named gate methods dynamically.
    # pylint: disable=no-member
    circuit = tc.Circuit(2 * pairs)
    for left in range(pairs):
        right = 2 * pairs - 1 - left
        circuit.h(left)
        circuit.cnot(left, right)
        if phase:
            circuit.z(left)
        if opposite:
            circuit.x(right)
    return circuit.state()


def translation_hamiltonian(sites):
    terms = []
    for i in range(sites - 1):
        for a, strength in (("X", 0.20), ("Y", 0.15)):
            terms.append((word(sites, a * 2, (i, i + 1)), strength / 4))
    for i in range(sites - 2):
        terms.append((word(sites, "ZZZ", (i, i + 1, i + 2)), 0.25 / 8))
    return PauliOperator.from_strings(terms)


def heisenberg(sites, strength):
    middle = sites // 2
    return [(word(sites, a * 2, (middle - 1, middle)), strength / 4) for a in "XYZ"]


def xyz_hamiltonian(sites, jx, jy):
    pairs = sites // 2
    terms = heisenberg(sites, 1.5)
    for i in range(pairs):
        for sites_on_left, letters, coefficient in (
            ((i, i + 1), "XX", jx / 4),
            ((i, i + 1), "YY", jy / 4),
            ((i, i + 1), "ZZ", 2.0 / 4),
            ((i, i + 2), "ZZ", 0.5 / 4),
        ):
            if sites_on_left[-1] < pairs:
                reflected = tuple(sites - 1 - j for j in sites_on_left)
                terms.append((word(sites, letters, sites_on_left), coefficient))
                terms.append((word(sites, letters, reflected), -coefficient))
    terms.extend((word(sites, "Z", (i,)), 0.5 / 2) for i in range(sites))
    return PauliOperator.from_strings(terms)


def rydberg_hamiltonian(sites, long_range, spacing):
    """Drive, central detunings and n_i n_j interaction of Eq. (5), in drive units."""
    middle = sites // 2
    positions = np.arange(sites, dtype=float)
    positions[middle:] += spacing - 1
    density = [
        PauliOperator.from_strings([("I" * sites, 0.5), (word(sites, "Z", (i,)), 0.5)])
        for i in range(sites)
    ]
    drive = spin_sum(sites, "X", ((i,) for i in range(sites)), 0.5)
    hamiltonian = drive - (6 / spacing**6) * (density[middle - 1] + density[middle])
    for i in range(sites - 1):
        for j in range(i + 1, sites if long_range else i + 2):
            interaction = 12 / (positions[j] - positions[i]) ** 6
            hamiltonian += interaction * (density[i] * density[j])
    return hamiltonian


def spin_sum(sites, letters, bonds, coefficient):
    return PauliOperator.from_strings(
        [(word(sites, letters, bond), coefficient) for bond in bonds]
    )


def real_sparse(operator):
    return operator.csr().to_scipy().real.tocsr()


def cut_average(pairs):
    """Count cuts by the number of split Bell pairs (Supplement, Sec. S1.1)."""
    mean = []
    for length in range(2 * pairs + 1):
        numerator = 0
        for split in range(length % 2, min(length, 2 * pairs - length) + 1, 2):
            both = (length - split) // 2
            numerator += (
                split * comb(pairs, split) * 2**split * comb(pairs - split, both)
            )
        mean.append(numerator * np.log(2) / comb(2 * pairs, length))
    return np.asarray(mean)


def resolve_projection(energy, vectors, state):
    """Choose a specified eigenstate within an exactly degenerate eigenspace."""
    weight = np.abs(vectors.conj().T @ state) ** 2
    same = np.abs(energy - energy[np.argmax(weight)]) < 1e-10
    np.testing.assert_allclose(weight[same].sum(), 1.0, atol=2e-9)
    block = vectors[:, same]
    coeff = block.conj().T @ state
    rotation = np.linalg.qr(np.column_stack((coeff, np.eye(len(coeff)))))[0]
    vectors[:, same] = block @ rotation


def random_spectrum(pairs, seed):
    size = 1 << pairs
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    half = (a + a.conj().T) / 2
    rev = np.array([int(f"{i:0{pairs}b}"[::-1], 2) for i in range(size)])
    h = np.kron(half, np.eye(size)) - np.kron(
        np.eye(size), half.conj()[np.ix_(rev, rev)]
    )
    coupling = real_sparse(PauliOperator.from_strings(heisenberg(2 * pairs, 5))).tocoo()
    h[coupling.row, coupling.col] += coupling.data
    energy, vectors = eigh(h, driver="evd", overwrite_a=True, check_finite=False)
    cuts = [tuple(range(pairs)), tuple(range(pairs // 2, pairs // 2 + pairs))]
    values = sector_renyi_entropies(vectors, np.arange(size**2), 2 * pairs, cuts)
    overlap = np.abs(np.asarray(rainbow(pairs)).conj() @ vectors)
    return energy, np.asarray(values), overlap


def translation_spectrum(pairs):
    sites = 2 * pairs
    h = real_sparse(translation_hamiltonian(sites))
    counts = np.array([i.bit_count() for i in range(1 << sites)])
    cuts = [tuple(range(pairs)), tuple(range(pairs // 2, pairs // 2 + pairs))]
    energies, tables = [], []
    for parity in (0, 1):
        basis = np.flatnonzero(counts % 2 == parity)
        energy, vectors = eigh(h[basis][:, basis].toarray(), driver="evd")
        energies.append(energy)
        tables.append(sector_renyi_entropies(vectors, basis, sites, cuts))
    return np.concatenate(energies), np.concatenate(tables, axis=1)


def tower_spectra(pairs):
    sites = 2 * pairs
    counts = np.array([i.bit_count() for i in range(1 << sites)])
    bell = np.asarray(rainbow(pairs)).real
    symmetric = real_sparse(xyz_hamiltonian(sites, 1.0, 1.0))
    broken = real_sparse(xyz_hamiltonian(sites, 1.0, 1.25))
    spectra = []
    for matrix, labels in ((symmetric, counts), (broken, counts % 2)):
        energies, overlaps = [], []
        for sector in np.unique(labels):
            basis = np.flatnonzero(labels == sector)
            sub = matrix[basis][:, basis].toarray()
            projected = bell[basis]
            norm = np.linalg.norm(projected)
            if norm:
                energy, vecs = eigh(sub, driver="evd")
                if matrix is symmetric:
                    resolve_projection(energy, vecs, projected / norm)
                weight = np.abs(projected @ vecs)
            else:
                energy = eigh(sub, eigvals_only=True)
                weight = np.zeros(len(energy))
            energies.append(energy)
            overlaps.append(weight)
        spectra.extend((np.concatenate(energies), np.concatenate(overlaps)))
    basis = np.flatnonzero(counts == pairs)
    matrix = real_sparse(xyz_hamiltonian(sites, 1.5, 1.5))[basis][:, basis].toarray()
    energy, vectors = eigh(matrix, driver="evd")
    projected = bell[basis]
    resolve_projection(energy, vectors, projected / np.linalg.norm(projected))
    entropy = sector_renyi_entropies(vectors, basis, sites, [tuple(range(pairs))])[0]
    return *spectra, energy, np.asarray(entropy)


def measurements(action, state, observable, dt, stride, blocks, dimension):
    def read(psi):
        return jnp.stack((observable(psi), jnp.vdot(psi, psi).real))

    return krylov_observations(
        action, state, read, dt * jnp.arange(1, stride + 1), blocks, dimension
    )


@partial(jax.jit, static_argnames=("duration", "dimension"))
def spin_trace(state, hamiltonian, sx, duration, dimension):
    def observe(psi):
        transverse = sx(psi)
        return jnp.vdot(transverse, transverse).real / (sx.sites // 2)

    return measurements(hamiltonian, state, observe, 0.1, 10, duration, dimension)


def spin_curves(sites, anisotropies, duration=30, dimension=26):
    state = rainbow(sites // 2)
    sx = pauli_action(spin_sum(sites, "X", ((i,) for i in range(sites)), 0.5))
    traces = []
    for delta in anisotropies:
        hamiltonian = pauli_action(xyz_hamiltonian(sites, 1, 1 + delta))
        traces.append(
            np.asarray(spin_trace(state, hamiltonian, sx, duration, dimension))
        )
    values = np.stack(traces)
    return values[:, :, 0], np.max(np.abs(values[:, :, 1] - 1))


@partial(jax.jit, static_argnames=("duration", "dimension"))
def rydberg_trace(state, hamiltonian, xx, zz, measure_x, duration, dimension):
    def observe(psi):
        measured = jax.lax.cond(measure_x, xx, zz, psi)
        return jnp.vdot(psi, measured).real

    return measurements(hamiltonian, state, observe, 0.01, 25, 4 * duration, dimension)


def rydberg_curves(sites, long_range, duration=15, dimension=45, spacing=12 ** (1 / 6)):
    hamiltonian = pauli_action(rydberg_hamiltonian(sites, long_range, spacing))
    pairs = sites // 2
    bonds = [(i, sites - i - 1) for i in range(pairs)]
    xx, zz = (
        pauli_action(spin_sum(sites, axis * 2, bonds, 1 / pairs)) for axis in "XZ"
    )
    bell = rainbow(pairs, phase=True)
    neel_index = sum(1 << i for i in range(0, sites, 2))
    neel = jax.nn.one_hot(neel_index, 1 << sites, dtype=jnp.complex128)
    x = np.asarray(rydberg_trace(bell, hamiltonian, xx, zz, True, duration, dimension))
    z = np.asarray(rydberg_trace(neel, hamiltonian, xx, zz, False, duration, dimension))
    return x[:, 0], z[:, 0], max(np.max(abs(x[:, 1] - 1)), np.max(abs(z[:, 1] - 1)))


def decay_parameters(time, curves):
    """Fit the oscillations with angular frequency 2 mu and offset 1/2 (Fig. S2)."""

    def damped(t, amplitude, rate):
        return 0.5 + amplitude * np.exp(-rate * t) * np.cos(t)

    return np.asarray(
        [curve_fit(damped, time, curve, p0=(0.5, 0.03))[0] for curve in curves]
    )


def simulate(
    cut_pairs,
    spectral_pairs,
    spin_sizes,
    atoms,
    spin_duration,
    rydberg_duration,
    anisotropies,
):
    deltas = np.asarray(anisotropies)
    values = {
        "cut_mean": cut_average(cut_pairs),
        "deltas": deltas,
        "sites": np.array(spin_sizes),
    }
    print("Calculating coupled-copy and translation-invariant spectra", flush=True)
    values["gue_e"], values["gue_s"], values["gue_overlap"] = random_spectrum(
        spectral_pairs, 210703416
    )
    values["trans_e"], values["trans_s"] = translation_spectrum(spectral_pairs)
    keys = ("u1_e", "u1_overlap", "broken_e", "broken_overlap", "zero_e", "zero_s")
    values.update(zip(keys, tower_spectra(spectral_pairs)))
    values["tower_entropy"] = np.log(
        [comb(spectral_pairs, k) for k in range(spectral_pairs + 1)]
    )
    values["spin_t"] = np.arange(10 * spin_duration + 1) / 10
    all_spins = []
    norms = []
    fits = []
    for sites in spin_sizes:
        print(f"Propagating {sites} spins at {len(deltas)} anisotropies", flush=True)
        curves, err = spin_curves(sites, deltas, spin_duration)
        all_spins.append(curves)
        fits.append(decay_parameters(values["spin_t"], curves))
        norms.append(err)
    parameters = np.stack(fits)
    values.update(
        spin=np.stack(all_spins), amplitude=parameters[..., 0], rate=parameters[..., 1]
    )
    powers = deltas**2
    values["alpha"] = values["rate"] @ powers / (powers @ powers)
    values["ryd_t"] = np.arange(100 * rydberg_duration + 1) / 100
    xs, zs = [], []
    for long_range in (False, True):
        print(f"Propagating {atoms} Rydberg atoms, long_range={long_range}", flush=True)
        x, z, err = rydberg_curves(atoms, long_range, rydberg_duration)
        xs.append(x)
        zs.append(z)
        norms.append(err)
    values.update(ryd_x=np.stack(xs), ryd_z=np.stack(zs), norm_error=np.asarray(norms))
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    start = monotonic()
    values = simulate(**SCALES[args.scale])
    np.savez_compressed(out / "results.npz", **values)
    draw(out, values)
    print(f"Completed {args.scale} in {monotonic() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
