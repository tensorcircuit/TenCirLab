"""
Reproduction of "Exponential Pontus-Mpemba acceleration from spin-selective
Anderson localization"
Link: https://arxiv.org/abs/2612.36939

Description:
Reproduce Figure 2 and Figure 4(a) and estimate the gain in Figure 3(a).
"""

import argparse

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig, eigh_tridiagonal
from scipy.optimize import brentq

from figures import plot
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.fermion import anderson_lyapunov, slater_distance_to_vacuum

jax.config.update("jax_enable_x64", True)

P_UP = 0.1
DISORDER = 4.0
KAPPA = 1.0
DRIVE = 9.0
EPSILON = 1e-4
ABSORBER = KAPPA / 2
LAMBDA = 4 * np.pi**2 * ABSORBER / (1 + ABSORBER**2)
U0 = np.log(1 / (2 * EPSILON)) / LAMBDA
LENGTHS = (8, 12, 16, 24, 32, 48, 64, 80, 96, 128)
SCALES = {
    "test": {
        "length": 8,
        "modes": 24,
        "sizes": (8, 16, 32),
        "draws": 3,
        "sites": 512,
        "points": 31,
    },
    "default": {
        "length": 32,
        "modes": 64,
        "sizes": LENGTHS,
        "draws": 8,
        "sites": 4096,
        "points": 121,
    },
    "paper": {
        "length": 32,
        "modes": 64,
        "sizes": LENGTHS,
        "draws": 32,
        "sites": 65_536,
        "points": 301,
    },
}
distances = jax.jit(jax.vmap(slater_distance_to_vacuum))


def clean_escape(modes):
    index = np.arange(1, modes + 1)
    overlap = (
        np.sinc((index[:, None] - index[None, :]) / 2)
        - np.sinc((index[:, None] + index[None, :]) / 2)
    ) / 2

    identity = np.eye(modes)

    def escape(u):
        if u <= 0:
            return 0.0
        decay = np.exp(-LAMBDA * u * index**2 / 2)
        return np.linalg.det(identity - decay[:, None] * overlap * decay) ** 2

    return escape


def limiting_curves(modes, times):
    escape = clean_escape(modes)
    g = escape(U0)

    def direct(u):
        return 1 - (1 - P_UP) * escape(u)

    def controlled(u):
        return 1 - P_UP * (escape(u) if u < U0 else g) - (1 - P_UP) * escape(u - U0)

    crossing = brentq(lambda u: controlled(u) - direct(u), U0, 2 * U0)
    completion = brentq(lambda u: controlled(u) - EPSILON, crossing, 3 * U0)
    curves = np.array([[direct(u), controlled(u), 1 - escape(u)] for u in U0 * times])
    return curves, crossing / U0, completion / U0


def orbit_propagator(potential):
    length = len(potential)
    hopping = np.diag(-np.ones(length - 1), 1)
    hamiltonian = hopping + hopping.T + np.diag(potential).astype(complex)
    hamiltonian[0, 0] -= 1j * ABSORBER
    energies, basis = eig(hamiltonian)
    # Boundary flux gives each loss rate directly from the normalized right mode.
    decay = ABSORBER * np.abs(basis[0]) ** 2
    poles = -1j * energies.real - decay
    inverse = np.linalg.inv(basis)

    def evolve(time, orbitals):
        return basis @ (np.exp(time * poles)[:, None] * (inverse @ orbitals))

    return evolve


def spin_sweep(orbitals, potential, duration, times):
    def rhs(time, flat):
        up, down = flat.reshape(orbitals.shape)
        u = time / duration
        angle = np.pi * u**2 * (3 - 2 * u)
        z, x = DRIVE * np.cos(angle), DRIVE * np.sin(angle)
        state = np.stack((up, down))
        result = -1j * np.stack(
            ((potential[:, None] + z) * up + x * down, x * up - z * down)
        )
        result[:, 1:] += 1j * state[:, :-1]
        result[:, :-1] += 1j * state[:, 1:]
        result[:, 0] -= ABSORBER * state[:, 0]
        return result.ravel()

    solution = solve_ivp(
        rhs,
        (0, duration),
        orbitals.ravel(),
        method="DOP853",
        t_eval=times,
        rtol=1e-10,
        atol=3e-13,
    )
    return solution.y.T.reshape((-1, *orbitals.shape))


def ensemble_distance(orbitals):
    # The columns contain both initial polarizations, with one Slater state per half.
    half = orbitals.shape[-1] // 2
    shape = (-1, orbitals.shape[-3] * orbitals.shape[-2], half)
    blocks = np.concatenate(
        (orbitals[..., :half].reshape(shape), orbitals[..., half:].reshape(shape))
    )
    values = np.asarray(distances(jnp.asarray(blocks))).reshape(2, -1)
    return np.array([P_UP, 1 - P_UP]) @ values


def finite_curves(potential, ratios):
    length = len(potential)
    duration = 2 * np.sqrt(length)
    hold = U0 * (length + 1) ** 3
    release = hold + 2 * duration
    times = release * ratios
    half = length // 2
    initial = np.zeros((2, length, length), dtype=complex)
    initial[0, half:, :half] = np.eye(half)
    initial[1, half:, half:] = np.eye(half)
    propagators = (orbit_propagator(potential), orbit_propagator(np.zeros(length)))

    def static(time, state):
        return np.stack(
            [evolve(time, block) for evolve, block in zip(propagators, state)]
        )

    direct = ensemble_distance(np.stack([static(time, initial) for time in times]))
    first_times = times[times < duration]
    hold_times = times[(times >= duration) & (times < hold + duration)] - duration
    second_times = times[(times >= hold + duration) & (times < release)] - (
        hold + duration
    )
    first = spin_sweep(initial, potential, duration, np.append(first_times, duration))
    held = static(hold, first[-1])
    second = spin_sweep(held, potential, duration, np.append(second_times, duration))
    controlled = [
        *first[:-1],
        *(static(time, first[-1]) for time in hold_times),
        *second[:-1],
        *(static(time - release, second[-1]) for time in times[times >= release]),
    ]
    return direct, ensemble_distance(np.stack(controlled))


@jax.jit
def log_boundary_weights(energies, potential, peaks, peak_amplitudes):
    # For unit left endpoint, the Jacobi recurrence determines the amplitude at
    # each mode's peak. Match its true amplitude there to recover the endpoint.
    def step(pair, onsite):
        left, center = pair
        right = (onsite - energies) * center - left
        return (center, right), center

    unit = jnp.ones_like(energies)
    _, sequence = jax.lax.scan(step, (jnp.zeros_like(unit), unit), potential)
    at_peak = sequence[peaks, jnp.arange(energies.size)]
    return 2 * (jnp.log(peak_amplitudes) - jnp.log(jnp.abs(at_peak)))


def direct_log_time(potential):
    energies, modes = eigh_tridiagonal(
        potential, -np.ones(len(potential) - 1), lapack_driver="stev"
    )
    peaks = np.argmax(np.abs(modes), axis=0)
    log_weights = np.asarray(
        log_boundary_weights(energies, potential, peaks, np.max(np.abs(modes), axis=0))
    )
    contribution = P_UP * np.sum(modes[len(potential) // 2 :] ** 2, axis=0)
    occupied = contribution > EPSILON
    log_times = np.log(np.log(contribution[occupied] / EPSILON))
    return np.max(log_times - np.log(KAPPA) - log_weights[occupied])


def gain_data(config, completion):
    sizes, logs, secondary = [], [], []
    for length in config["sizes"]:
        count = min(config["draws"], 8 if length >= 80 else 32)
        seeds = list(range(20000, 20000 + count))
        if length in (16, 32, 64):
            seeds += list(range(31000, 31000 + config["draws"]))
        for seed in seeds:
            potential = DISORDER * np.random.default_rng(seed).uniform(-1, 1, length)
            sizes.append(length)
            logs.append(
                direct_log_time(potential) - np.log(completion * (length + 1) ** 3)
            )
            secondary.append(seed >= 31000)
    return np.array(sizes), np.array(logs) / np.log(10), np.array(secondary)


def compute(config):
    times = np.linspace(0, 2.35, 240)
    markers = np.unique(np.append(np.arange(0, 2.35, 0.1), 1.0))
    curves, crossing, completion = limiting_curves(config["modes"], times)
    length = config["length"]
    potential = DISORDER * np.random.default_rng(20000).uniform(-1, 1, length)
    finite = finite_curves(potential, markers)
    clean = finite_curves(np.zeros(length), markers)
    sizes, gain, secondary = gain_data(config, U0 * completion)
    energies = np.linspace(0, 6, config["points"])
    eta = np.random.default_rng(313337).uniform(
        -1, 1, (config["sites"], config["draws"])
    )
    gamma = np.asarray(anderson_lyapunov(energies, eta, DISORDER)).mean(axis=0)
    return {
        "times": times,
        "markers": markers,
        "curves": curves,
        "finite": finite,
        "clean": clean,
        "length": length,
        "crossing": crossing,
        "completion": completion,
        "sizes": sizes,
        "gain": gain,
        "secondary": secondary,
        "energies": energies,
        "gamma": gamma,
        "limiting_end_time": 2 * gamma.min() / LAMBDA,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    output = output_directory(parser, __file__, args.out, scale=args.scale)
    output.mkdir(parents=True, exist_ok=True)
    data = compute(SCALES[args.scale])
    np.savez_compressed(output / "observables.npz", **data)
    plot(output, data)
    print(
        f"crossing/tau={data['crossing']:.5f}; completion/tau={data['completion']:.5f}"
    )


if __name__ == "__main__":
    main()
