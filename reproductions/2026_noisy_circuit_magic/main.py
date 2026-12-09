"""
Reproduction of "Nonstabilizerness and Error Resilience in Noisy Quantum Circuits"
Link: https://arxiv.org/abs/2506.18976

Description:
This script reproduces Figures 1(B,C), 2(A–C), 3(A–C) and 4 using TenCirLab components.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
import os
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from stim import Tableau  # pylint: disable=no-name-in-module
import tensorcircuit as tc

from figures import draw
from tencirlab.magic import RobustnessSolver
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.stabilizer_codes import (
    channel_paths,
    logical_pauli_sums,
    transversal_z_amplitudes,
)

SCALES = {
    "test": {
        "fidelity": {4: 12, 6: 12},
        "magic": {2: 12, 4: 12, 8: 2},
        "ad": {4: 8, 6: 8},
        "coherent": {4: 8, 6: 8},
        "points": 5,
        "angles": 6,
        "workers": 1,
    },
    "default": {
        "fidelity": {8: 1500, 10: 1000, 12: 1000},
        "magic": {4: 320, 6: 256, 8: 16},
        "ad": {6: 256, 8: 256, 10: 256, 12: 256},
        "coherent": {6: 256, 8: 256, 10: 256, 12: 256, 14: 256, 16: 256},
        "points": 21,
        "angles": 30,
        "workers": 4,
    },
}
SEED = 250618976
ALPHA = 1.3


@lru_cache(maxsize=1)
def cliffords():
    return tuple(Tableau.iter_all(1)), Tableau.from_named_gate("SQRT_XX")


def encoder(n, rng):
    local, entangler = cliffords()
    circuit = tc.StabilizerCircuit(n)
    for _ in range(2 * n):
        for site, choice in enumerate(rng.integers(24, size=n)):
            circuit.tableau_gate(site, tableau=local[choice])
        for a, b in rng.permutation(n).reshape(-1, 2):
            circuit.tableau_gate(int(a), int(b), tableau=entangler)
    return circuit


def kraus(p, alpha):
    rotation = tc.gates.rz_gate(theta=alpha).tensor
    damping = tc.channels.amplitudedampingchannel(p, 1.0)
    return jnp.stack([rotation @ gate.tensor for gate in damping[:2]])


def pauli_transfer(p, alpha):
    matrices = jnp.stack([g.tensor for g in tc.gates.pauli_gates])
    operators = kraus(p, alpha)
    mapped = jnp.einsum("mij,ajk,mlk->ail", operators, matrices, operators.conj())
    return jnp.einsum("bij,aji->ba", matrices, mapped).real / 2


@jax.jit
def transfers(p, alpha):
    matrix = jax.vmap(pauli_transfer, in_axes=(0, None))(p, alpha)
    return matrix[:, (3, 3, 1, 2), (0, 3, 1, 1)]


def annealed(p, n, alpha=0, rate=0.5):
    d, logical = 2.0**n, 2.0 ** int(n * rate)
    b = 2 - p + 2 * np.sqrt(1 - p) * np.cos(alpha)
    factor = (b / 2) ** n
    return (d - 1) * (1 + factor) / ((d - logical) * factor + d * logical - 1)


def boundary(rate):
    return 2 ** ((3 + rate) / 2) - 2 ** (1 + rate)


def finite_fidelity(n, count, p):
    k = n // 2
    rng = np.random.default_rng([SEED, n, 1])
    transfer = transfers(p, 0.0)
    values = []
    success = []
    for _ in range(count):
        paths = channel_paths(encoder(n, rng), k, diagonal=True)
        moments = np.asarray(logical_pauli_sums(paths, transfer, 1 << k))
        weight = moments[:, 0] / (1 << (n - k))
        numerator = moments.mean(axis=1) / (1 << (n - k))
        success.append(weight)
        estimates = np.divide(
            numerator, weight, out=np.full_like(weight, np.nan), where=weight > 1e-12
        )
        values.append(estimates)
    values, success = np.asarray(values), np.asarray(success)
    kept = np.sum(np.isfinite(values), axis=0)
    return (
        np.nanmean(values, axis=0),
        np.nanstd(values, axis=0, ddof=1) / np.sqrt(kept),
        np.nansum(values * success, axis=0) / success.sum(axis=0),
        kept,
    )


def configure():
    os.environ["JAX_PLATFORMS"] = "cpu"
    jax.config.update("jax_platforms", "cpu")
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    jax.config.update("jax_enable_x64", True)


def magic_chunk(task):
    n, indices, p = task
    k = n // 2
    solver = RobustnessSolver(k)
    transfer = jnp.concatenate([transfers(p, angle) for angle in (0.0, ALPHA)])
    values = np.full((len(indices), 2, len(p)), np.nan)
    for i, seed in enumerate(indices):
        rng = np.random.default_rng([SEED, n, 2, int(seed)])
        paths = channel_paths(encoder(n, rng), k)
        moments = np.asarray(logical_pauli_sums(paths, transfer, 4**k))
        for cut, sweep in enumerate(moments.reshape(2, len(p), -1)):
            solver.reset()
            for j, row in enumerate(sweep):
                if row[0] > 1e-12:
                    values[i, cut, j] = solver(row / row[0])
    return values


def finite_magic(n, count, p, workers):
    tasks = [(n, batch, p) for batch in np.array_split(np.arange(count), workers)]
    if workers == 1:
        values = magic_chunk(tasks[0])
    else:
        with ProcessPoolExecutor(
            workers, mp_context=get_context("spawn"), initializer=configure
        ) as pool:
            values = np.concatenate(list(pool.map(magic_chunk, tasks)))
    kept = np.sum(np.isfinite(values), axis=0)
    return (
        np.nanmean(values, axis=0),
        np.nanstd(values, axis=0, ddof=1) / np.sqrt(kept),
        kept,
    )


@jax.jit
def single_qubit_curves(p):
    def one(strength):
        out = []
        for state in ("H", "+", "0"):
            c = tc.DMCircuit(1)
            if state != "0":
                c.h(0)  # pylint: disable=no-member
            if state == "H":
                c.t(0)  # pylint: disable=no-member
            c.apply_general_kraus(list(kraus(strength, 0.0)), 0)
            bloch = jnp.stack([c.expectation_ps(**{a: [0]}).real for a in "xyz"])
            out.append(jnp.maximum(1, jnp.abs(bloch).sum()))
        return jnp.stack(out)

    return jax.vmap(one)(p).T


@jax.jit
@jax.vmap
def heralded_magic(p):
    """Condition on no damping jump, measure the system in X and correct the ancilla."""
    circuit = tc.Circuit(2)
    # TensorCircuit installs its gate methods dynamically.
    # pylint: disable=no-member
    circuit.h(0)
    circuit.cnot(0, 1)
    circuit.any(0, unitary=tc.channels.amplitudedampingchannel(p, 1.0)[0].tensor)
    circuit.h(0)
    branches = circuit.state().reshape(2, 2)
    corrected = jnp.stack((branches[0], tc.gates.pauli_gates[3].tensor @ branches[1]))
    probability = jnp.sum(jnp.abs(corrected) ** 2, axis=1)
    states = corrected / jnp.sqrt(probability[:, None])
    entropy = tc.quantum.stabilizer_renyi_entropy(states[0]) * jnp.log(2.0)
    return probability, states, entropy


def damped_distances(n, count, p):
    d = 1 << (n // 2)
    target = np.zeros((len(p), d**2))
    target[:, 0] = 1
    target[:, 1:d] = ((d * annealed(p, n) - 1) / (d - 1))[:, None]
    transfer = transfers(p, 0.0)
    rng = np.random.default_rng([SEED, n, 3])
    distance = []
    for _ in range(count):
        paths = channel_paths(encoder(n, rng), n // 2)
        b = np.asarray(logical_pauli_sums(paths, transfer, d**2))
        distance.append(np.linalg.norm(b / b[:, :1] - target, axis=1) / np.sqrt(d))
    distance = np.array(distance)
    return np.stack((distance.mean(axis=0), (distance**2).mean(axis=0)))


@jax.jit
def coherent_observables(amplitudes, fidelity):
    d = amplitudes.shape[1]
    weights = jnp.sum(jnp.abs(amplitudes) ** 2, axis=1)
    # At the Clifford endpoint a zero-probability syndrome has no logical state.
    valid = weights > 1e-15
    vectors = amplitudes / jnp.sqrt(jnp.where(valid, weights, 1))[:, None]
    other = (1 - fidelity) / (d - 1)
    purity = fidelity**2 + (d - 1) * other**2
    overlap = other + (fidelity - other) * jnp.abs(vectors[:, 0]) ** 2
    distance = jnp.sqrt(jnp.maximum(0, 1 + purity - 2 * overlap))
    entropy = jax.vmap(tc.quantum.stabilizer_renyi_entropy)(vectors) * jnp.log(2.0)
    return jnp.where(valid, jnp.stack((distance, entropy)), jnp.nan)


def coherent_traces(n, count, angles):
    rng = np.random.default_rng([SEED, n, 4])
    fidelity = annealed(0.0, n, angles)
    curves = []
    for _ in range(count):
        amplitudes = transversal_z_amplitudes(encoder(n, rng), n // 2, angles)
        curves.append(np.asarray(coherent_observables(amplitudes, fidelity)))
    return np.nanmean(curves, axis=0)


def simulate(scale):
    cfg = SCALES[scale]
    p = np.linspace(0, 1, cfg["points"])
    dense = np.linspace(0, 1, 201)
    rates = np.linspace(0, 1, 201)
    angle_p = np.linspace(0, boundary(0.5), 201)
    angle = np.arccos(
        np.clip((2**1.5 - 2 + angle_p) / (2 * np.sqrt(1 - angle_p)), -1, 1)
    )
    ns = np.array([*cfg["fidelity"], 20, 100])
    values = {
        "p": p,
        "dense": dense,
        "theory_n": ns,
        "theory": np.array([annealed(dense, n) for n in ns]),
        "rates": rates,
        "critical": boundary(rates),
        "phase_p": angle_p,
        "phase_alpha": angle,
        "local_p": np.linspace(0, 1, 40),
        "fidelity_n": np.array(list(cfg["fidelity"])),
        "magic_n": np.array(list(cfg["magic"])),
    }
    values["heralded_p"] = np.sort(
        np.append(np.linspace(0, 1, 200), 2 * (np.sqrt(2) - 1))
    )
    for key, result in zip(
        ("heralded_probability", "heralded_state", "heralded_sre"),
        heralded_magic(values["heralded_p"]),
    ):
        values[key] = np.asarray(result)
    values["local"] = np.asarray(single_qubit_curves(values["local_p"]))
    for n, count in cfg["fidelity"].items():
        start = perf_counter()
        for key, result in zip(
            ("fidelity", "fidelity_se", "weighted", "fidelity_kept"),
            finite_fidelity(n, count, p),
        ):
            values[f"{key}_{n}"] = result
        print(
            f"Fidelity N={n}, {count} encoders: {perf_counter()-start:.2f} s",
            flush=True,
        )
    values["ad_n"] = np.array(list(cfg["ad"]))
    values["coherent_n"] = np.array(list(cfg["coherent"]))
    values["angle_grid"] = np.linspace(0, np.pi / 2, cfg["angles"])
    for n, count in cfg["ad"].items():
        start = perf_counter()
        values[f"hs_ad_{n}"] = damped_distances(n, count, p[:-1])
        print(f"AD concentration N={n}: {perf_counter()-start:.2f} s", flush=True)
    for n, count in cfg["coherent"].items():
        start = perf_counter()
        values[f"coherent_{n}"] = coherent_traces(n, count, values["angle_grid"])
        print(f"Coherent checks N={n}: {perf_counter()-start:.2f} s", flush=True)
    for n, count in cfg["magic"].items():
        start = perf_counter()
        for key, result in zip(
            ("rom", "rom_se", "rom_kept"), finite_magic(n, count, p, cfg["workers"])
        ):
            values[f"{key}_{n}"] = result
        print(f"ROM N={n}, {count} encoders: {perf_counter()-start:.2f} s", flush=True)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    configure()
    values = simulate(args.scale)
    np.savez_compressed(out / "observables.npz", **values)
    draw(out, values)


if __name__ == "__main__":
    main()
