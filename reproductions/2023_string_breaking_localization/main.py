"""
Reproduction of "Dynamical Localization Transition of String Breaking
in Quantum Spin Chains"
Link: https://arxiv.org/abs/2304.12957

Description:
This script reproduces Figures 2(b–e) and 3(b–d) using TenCirLab components.
"""

import argparse
from time import perf_counter

import jax
import numpy as np
import tensorcircuit as tc
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse import csr_matrix

from figures import plot_graph, plot_impurity
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.spectral import CyclicBasis, return_probability

SCALES = {
    "test": {
        "sites": 10,
        "sizes": [20, 40, 80, 160],
        "steps": 2000,
        "coupling_step": 0.025,
        "memory_step": 0.1,
    },
    "default": {
        "sites": 16,
        "sizes": [100, 200, 400, 800],
        "steps": 20000,
        "coupling_step": 0.01,
        "memory_step": 0.02,
    },
}

HX = 0.1
VELOCITY = HX**2 / 3


def ising_matrix(sites, field):
    """Equation (1) in units J=1, including the periodic bond."""
    words, weights = [], []
    for site in range(sites):
        for pauli, strength, bond in [
            (1, -HX, False),
            (3, -field, False),
            (3, -1, True),
        ]:
            word = [0] * sites
            word[site] = pauli
            if bond:
                word[(site + 1) % sites] = pauli
            words.append(word)
            weights.append(strength)
    return tc.quantum.PauliStringSum2COO(words, weights, numpy=True).real.tocsr()


def ising_spectrum(sites, field):
    """Return energies and local four-spin-string weights, with k and -k paired."""
    hamiltonian = ising_matrix(sites, field)
    labels = np.arange(1 << sites)
    translation = (2 * labels) % labels.size + (labels >> (sites - 1))
    basis = CyclicBasis(translation, sites)
    energies, weights = [], []
    string = 0b1111
    for momentum in range(sites // 2 + 1):
        rows, columns, values, shape = basis.projector(momentum)
        projector = csr_matrix((values, (rows, columns)), shape=shape)
        column = projector.getrow(string)
        block = (projector.conj().T @ (hamiltonian @ projector)).toarray(order="F")
        values, vectors = eigh(
            block, overwrite_a=True, check_finite=False, driver="evd"
        )
        copies = 1 if 2 * momentum % sites == 0 else 2
        energies.append(values)
        weights.append(copies * abs(column.data[0] * vectors[column.indices[0]]) ** 2)
        del block, vectors
    return np.concatenate(energies), np.concatenate(weights)


def hopping(field):
    """Meson hopping Delta_0 - Delta_+ at the chosen longitudinal field."""
    return HX**2 * (1 / (2 * field) - 1 / (2 * field + 4))


def graph_block(sites, momentum, field):
    """Fourier-space string and relative-coordinate mesons, Eq. (S9)."""
    momentum_angle = 2 * np.pi * momentum / sites
    dimension = sites // 2
    diagonal = np.full(dimension, 8 + 4 * field - 2 * VELOCITY)
    diagonal[0] = 4 + 8 * field
    velocity = hopping(field)
    diagonal[1] += 4.5 * velocity
    bonds = np.full(dimension - 1, -2 * velocity * np.cos(momentum_angle / 2))
    bonds[0] = 0
    matrix = np.diag(diagonal) + np.diag(bonds, 1) + np.diag(bonds, -1)
    matrix[0, 2] = matrix[2, 0] = HX**2 * (1 / (2 * field - 4) - 1 / (2 * field))
    return eigh(matrix)


def graph_spectrum(sites, field):
    """Keep each momentum once in the return amplitude and close the BZ in the plot."""
    momenta = np.arange(-sites // 2, sites // 2 + 1)
    values, string, ipr = [], [], []
    for momentum in momenta:
        energy, states = graph_block(sites, momentum, field)
        values.append(energy)
        string.append(states[0] ** 2)
        ipr.append(np.sum(states**4, axis=0))
    return np.array(values), np.array(string), np.array(ipr)


def impurity_states(size, coupling, *, lowest):
    """Eq. (S11) in dark, bright, bath order; drop the common (M-2T) shift."""
    diagonal = np.zeros(size + 2)
    bonds = np.full(size + 1, -1.0)
    bonds[0] = coupling
    if lowest:
        return eigh_tridiagonal(diagonal, bonds, select="i", select_range=(0, 0))[1][
            :, 0
        ]
    return eigh_tridiagonal(diagonal, bonds, lapack_driver="stemr")[1]


def mode_ipr(size, coupling):
    """IPR in the physical basis of the two impurity levels and N bath sites."""
    mode = impurity_states(size, coupling, lowest=True)
    dark, bright = mode[:2]
    plus, minus = (bright + dark) / np.sqrt(2), (bright - dark) / np.sqrt(2)
    return plus**4 + minus**4 + np.sum(mode[2:] ** 4)


def autocorrelation(size, coupling):
    """Infinite-time average from spectral projectors for the initial bright state."""
    if coupling == 0:
        # The isolated dark level overlaps a zero-energy bulk mode only for even N.
        return 2 / (size + 2) if size % 2 == 0 else 0.0
    dark, bright = impurity_states(size, coupling, lowest=False)[:2]
    return 2 * np.sum((dark * bright) ** 2)


def estimate_scaling(sizes):
    """Extrapolate the IPR minima, then measure the log-IPR slope and critical IPR."""
    minima = np.array(
        [
            minimize_scalar(
                lambda g, n=n: mode_ipr(n, g),
                bounds=(1, 1.5),
                method="bounded",
                options={"xatol": 1e-12},
            ).x
            for n in sizes
        ]
    )
    # Leading and subleading shifts in the position of the finite-chain minimum.
    critical = np.polynomial.polynomial.polyfit(1 / sizes, minima, 2)[0]
    critical_ipr = np.array([mode_ipr(n, critical) for n in sizes])
    # d log(IPR)/dg at the critical point scales as N**(1/nu).
    step = 1e-5
    slopes = [
        (np.log(mode_ipr(n, critical + step)) - np.log(mode_ipr(n, critical - step)))
        / (2 * step)
        for n in sizes
    ]
    power = -np.polyfit(np.log(sizes), np.log(critical_ipr), 1)[0]
    inv_nu = np.polyfit(np.log(sizes), np.log(slopes), 1)[0]
    return np.array([critical, 1 / inv_nu, power / inv_nu]), minima


def fit_collapse(sizes, seed):
    """Fit a collapse over a near-critical physical window fixed before optimization."""
    critical0, nu0, zeta0 = seed
    x_grid = np.linspace(-4, 4, 25)
    lengths = sizes + 2
    fixed_g = [critical0 + x_grid / length ** (1 / nu0) for length in lengths]
    fixed_log_ipr = [
        np.log([mode_ipr(int(n), float(g)) for g in couplings])
        for n, couplings in zip(sizes, fixed_g)
    ]

    def objective(parameters):
        critical, inv_nu, power = parameters
        if inv_nu <= 0:
            return 1e6
        xs = [(g - critical) * length**inv_nu for g, length in zip(fixed_g, lengths)]
        ys = [ly + power * np.log(length) for ly, length in zip(fixed_log_ipr, lengths)]
        splines = [CubicSpline(x, y) for x, y in zip(xs, ys)]
        residuals = []
        for i in range(len(sizes)):
            counts = np.zeros_like(xs[i])
            total = np.zeros_like(xs[i])
            for j in range(len(sizes)):
                if i == j:
                    continue
                mask = (xs[i] >= xs[j][0]) & (xs[i] <= xs[j][-1])
                total[mask] += splines[j](xs[i][mask])
                counts[mask] += 1
            valid = counts > 0
            if np.any(valid):
                residuals.append(ys[i][valid] - total[valid] / counts[valid])
        if not residuals:
            return 1e6
        pooled = np.concatenate(residuals)
        if pooled.size < 3 * x_grid.size:
            return 1e6
        return float(np.mean(pooled**2))

    initial = [critical0, 1 / nu0, zeta0 / nu0]
    fit = minimize(
        objective,
        initial,
        method="Nelder-Mead",
        options={"xatol": 1e-8, "fatol": 1e-13, "maxiter": 5000},
    )
    critical, inv_nu, power = fit.x
    xs_opt = [(g - critical) * length**inv_nu for g, length in zip(fixed_g, lengths)]
    ys_opt = [ly + power * np.log(length) for ly, length in zip(fixed_log_ipr, lengths)]
    lo = max(x[0] for x in xs_opt)
    hi = min(x[-1] for x in xs_opt)
    x_common = np.linspace(lo, hi, 25)
    log_profiles = np.array(
        [CubicSpline(x, y)(x_common) for x, y in zip(xs_opt, ys_opt)]
    )
    exponents = np.array([critical, 1 / inv_nu, power / inv_nu])
    return exponents, x_common, np.exp(log_profiles)


def impurity_curves(sizes, coupling_step, memory_step):
    """Return the coupling scans, finite-size estimates and IPR minima."""
    coupling = np.arange(round(10 / coupling_step) + 1) * coupling_step
    memory_coupling = np.arange(round(10 / memory_step) + 1) * memory_step
    ipr = np.array([[mode_ipr(n, g) for g in coupling] for n in sizes])
    memory = np.array([autocorrelation(sizes[-1], g) for g in memory_coupling])
    slope_scaling, minima = estimate_scaling(sizes)
    scaling, fit_x, fit_profiles = fit_collapse(sizes, slope_scaling)
    critical, nu, zeta = scaling
    length = sizes[:, None] + 2
    collapse_x = (coupling - critical) * length ** (1 / nu)
    collapse_y = ipr * length ** (zeta / nu)
    return {
        "sizes": sizes,
        "coupling": coupling,
        "impurity_ipr": ipr,
        "memory_coupling": memory_coupling,
        "memory": memory,
        "scaling": scaling,
        "slope_scaling": slope_scaling,
        "fit_x": fit_x,
        "fit_profiles": fit_profiles,
        "minima": minima,
        "collapse_x": collapse_x,
        "collapse_y": collapse_y,
    }


def spin_curves(sites, steps):
    times = np.linspace(0, 1e4, steps + 1)
    fields = np.array([1.0, 1.02])
    bands, colors, full, effective = [], [], [], []
    for field in fields:
        started = perf_counter()
        energy, weight = ising_spectrum(sites, field)
        full.append(np.asarray(return_probability(energy, weight, times)))
        graph, string, ipr = graph_spectrum(sites, field)
        bands.append((graph - (4 + 8 * field)) / hopping(field))
        colors.append(ipr)
        # Evolve the bare four-spin string without the Eq. (S10) SW initial dressing.
        graph_probability = return_probability(
            graph[:-1].ravel(), string[:-1].ravel() / sites, times
        )
        effective.append(np.asarray(graph_probability))
        print(f"L={sites} h_z/J={field:g}: {perf_counter()-started:.2f} s", flush=True)
    return {
        "fields": fields,
        "momentum": 2 * np.arange(-sites // 2, sites // 2 + 1) / sites,
        "vt": VELOCITY * times,
        "bands": np.array(bands),
        "band_ipr": np.array(colors),
        "full": np.array(full),
        "effective": np.array(effective),
    }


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
    config = SCALES[args.scale]
    spin = spin_curves(config["sites"], config["steps"])
    started = perf_counter()
    impurity = impurity_curves(
        np.array(config["sizes"]), config["coupling_step"], config["memory_step"]
    )
    print(f"Impurity scans: {perf_counter()-started:.2f} s", flush=True)
    np.savez_compressed(out / "observables.npz", **spin, **impurity)
    plot_graph(spin, out / "figure2.png")
    plot_impurity(impurity, out / "figure3.png")


if __name__ == "__main__":
    main()
