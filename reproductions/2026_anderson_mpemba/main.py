"""
Reproduction of "Exponential Pontus-Mpemba acceleration from spin-selective
Anderson localization"
Link: https://arxiv.org/abs/2612.36939

Description:
This script reproduces the limiting relaxation curves and localization scaling
of Figures 2--4 using free-fermion determinants and transfer matrices.
"""

import argparse

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

from figures import plot
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.fermion import anderson_lyapunov

jax.config.update("jax_enable_x64", True)

LAMBDA = 4 * np.pi**2 * 0.5 / (1 + 0.5**2)
U0 = np.log(5000.0) / LAMBDA
EPSILON = 1e-4
P_UP = 0.1
DISORDER = 4.0
KAPPA = 1.0

SCALES = {
    "test": {"modes": 24, "gamma_sites": 512, "samples": 3, "sizes": (8, 16, 32)},
    "default": {
        "modes": 64,
        "gamma_sites": 4096,
        "samples": 8,
        "sizes": (8, 12, 16, 24, 32, 48, 64, 80, 96, 128),
    },
}


def overlap_matrix(modes):
    indices = np.arange(1, modes + 1, dtype=float)
    difference = indices[:, None] - indices[None, :]
    summation = indices[:, None] + indices[None, :]
    difference_term = np.zeros_like(difference)
    np.divide(
        np.sin(np.pi * difference / 2),
        np.pi * difference,
        out=difference_term,
        where=difference != 0,
    )
    summation_term = np.sin(np.pi * summation / 2) / (np.pi * summation)
    matrix = difference_term - summation_term
    matrix[difference == 0] = 0.5
    return matrix


def clean_escape(u, modes):
    if u <= 0:
        return 0.0
    values = np.exp(-LAMBDA * u * np.arange(1, modes + 1, dtype=float) ** 2 / 2)
    kernel = values[:, None] * overlap_matrix(modes) * values[None, :]
    return float(np.linalg.det(np.eye(modes) - kernel) ** 2)


def inverse_escape(value, modes):
    return brentq(lambda u: clean_escape(u, modes) - value, 1e-8, 20.0)


def limiting_curves(modes):
    g = clean_escape(U0, modes)
    target = 1 - (EPSILON - P_UP * (1 - g)) / (1 - P_UP)
    u_completion = U0 + inverse_escape(target, modes)

    def direct(u):
        return 1 - (1 - P_UP) * clean_escape(u, modes)

    def controlled(u):
        if u <= U0:
            return 1 - P_UP * clean_escape(u, modes)
        return 1 - P_UP * g - (1 - P_UP) * clean_escape(u - U0, modes)

    crossing = brentq(lambda u: controlled(u) - direct(u), U0, 4.0)
    return g, crossing, u_completion, direct, controlled


def finite_direct_log_time(length, disorder, fallback_gamma, epsilon=EPSILON):
    hopping = np.diag(-np.ones(length - 1), 1) + np.diag(-np.ones(length - 1), -1)
    hamiltonian = hopping + np.diag(DISORDER * disorder)
    _, vectors = eigh(hamiltonian)
    weights = np.sum(vectors[length // 2 :] ** 2, axis=0)
    rates = KAPPA * vectors[0] ** 2
    candidates = (weights > epsilon) & (rates > 0) & (weights / epsilon > 1)
    if not np.any(candidates):
        return 2 * fallback_gamma * length + np.log(np.log(1 / epsilon))
    log_times = np.log(np.log(weights[candidates] / epsilon)) - np.log(
        rates[candidates]
    )
    return float(np.max(log_times))


def size_data(config, modes):
    sizes = np.asarray(config["sizes"], dtype=int)
    rng = np.random.default_rng(20000)
    log_gains = []
    gamma_mins = []
    gamma_maxs = []
    _, crossing, completion, _, _ = limiting_curves(modes)
    energies = jnp.linspace(-6.0, 6.0, 121)
    gamma_eta = rng.uniform(-1.0, 1.0, (config["samples"], config["gamma_sites"]))
    exponents = np.asarray(
        anderson_lyapunov(energies, jnp.asarray(gamma_eta), DISORDER)
    )
    sample_gamma_min = exponents.min(axis=1)
    sample_gamma_max = exponents.max(axis=1)
    for length in sizes:
        gamma_mins.append(sample_gamma_min)
        gamma_maxs.append(sample_gamma_max)
        values = []
        for sample in range(config["samples"]):
            eta = rng.uniform(-1.0, 1.0, length)
            log_direct = finite_direct_log_time(length, eta, gamma_maxs[-1][sample])
            values.append(log_direct - np.log(completion * (length + 1) ** 3))
        log_gains.append(values)
    return {
        "sizes": sizes,
        "log_gains": np.asarray(log_gains),
        "scaled_crossing": np.full(sizes.shape, crossing),
        "scaled_completion": np.full(sizes.shape, completion),
        "gamma_min": np.asarray(gamma_mins),
        "gamma_max": np.asarray(gamma_maxs),
    }


def lyapunov_curve(config):
    rng = np.random.default_rng(313337)
    eta = rng.uniform(-1.0, 1.0, (max(config["samples"], 8), config["gamma_sites"]))
    energies = jnp.linspace(0.0, 6.0, 121)
    exponents = np.asarray(anderson_lyapunov(energies, jnp.asarray(eta), DISORDER))
    return (
        np.asarray(energies),
        exponents.mean(axis=0),
        exponents.min(axis=1),
        exponents.max(axis=1),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    output = output_directory(parser, __file__, args.out, scale=args.scale)
    config = SCALES[args.scale]
    modes = config["modes"]
    g, crossing, completion, direct, controlled = limiting_curves(modes)
    time_ratio = np.linspace(0.0, 2.35, 240)
    curve_u = U0 * time_ratio
    disordered_direct = np.asarray([direct(u) for u in curve_u])
    disordered_controlled = np.asarray([controlled(u) for u in curve_u])
    clean = np.asarray([1 - clean_escape(u, modes) for u in curve_u])
    sizes = size_data(config, modes)
    energies, gamma_curve, gamma_min_samples, gamma_max_samples = lyapunov_curve(config)
    np.savez(
        output / "observables.npz",
        time_ratio=time_ratio,
        disordered_direct=disordered_direct,
        disordered_controlled=disordered_controlled,
        clean=clean,
        g=g,
        crossing_ratio=crossing / U0,
        completion_ratio=completion / U0,
        energies=energies,
        gamma_curve=gamma_curve,
        gamma_min_samples=gamma_min_samples,
        gamma_max_samples=gamma_max_samples,
        **sizes,
    )
    plot(output, np.load(output / "observables.npz"))
    print(f"g={g:.8f}, crossing/tau={crossing / U0:.5f}")
    print(f"completion/tau={completion / U0:.5f}")


if __name__ == "__main__":
    main()
