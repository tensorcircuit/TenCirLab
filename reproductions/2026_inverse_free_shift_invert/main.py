"""
Reproduction of "Inverse-free shift-invert imaginary-time evolution for
excited-state preparation"
Link: https://arxiv.org/abs/2612.07403

Description:
This script reproduces Figure 2 using TenCirLab components.
"""

import argparse
from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCOO
import numpy as np
from scipy.optimize import least_squares
import tencirpauli as tcp
import tensorcircuit as tc

from figures import plot
from tencirlab.commutator_circuits import (
    commutator_layers,
    compile_rotations,
    rotate_sector,
)
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.shift_invert import shift_invert_step
from tencirlab.spectral import euler_decay_steps, perturbative_basis_state

SCALES = {
    "test": {"fit": (6, 8), "samples": 12, "depth": 12, "draws": ((6, 2), (8, 2))},
    "default": {
        "fit": (8, 12),
        "samples": 150,
        "depth": 40,
        "draws": ((8, 10), (10, 10), (12, 10), (14, 3)),
    },
}
STEP_SIZES = (0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001)


def exchange_words(size):
    return [
        (0,) * site + (axis, axis) + (0,) * (size - site - 2)
        for site in range(size - 1)
        for axis in (1, 2, 3)
    ]


def heisenberg_sector(size):
    sector = tcp.U1Sector(size, size // 2)
    basis = sector.basis_words_packed()[:, 0]
    operator = tcp.PauliOperator.from_terms(
        size, [(word, 0.25) for word in exchange_words(size)]
    )
    exchange = operator.restrict_charge(sector, storage="eager").csr().to_scipy().real
    diagonal = jnp.asarray(exchange.diagonal())
    coords = exchange.tocoo()
    off = coords.row != coords.col
    rows, cols = jnp.asarray(coords.row[off]), jnp.asarray(coords.col[off])
    couplings = jnp.asarray(coords.data[off])
    hopping = BCOO((couplings, jnp.column_stack((rows, cols))), shape=exchange.shape)
    shifts = jnp.arange(size, dtype=basis.dtype)[::-1]
    spins = 0.5 - ((jnp.asarray(basis)[:, None] >> shifts) & 1)
    return sector, basis, spins, diagonal, hopping, rows, cols


def schedule(field, spin, depth):
    size = len(field)
    bonds = [(word, 0.25) for word in exchange_words(size)]
    z_words = ["I" * site + "Z" + "I" * (size - site - 1) for site in range(size)]
    hamiltonian = tcp.PauliOperator.from_terms(
        size, bonds + list(zip(z_words, field / 2))
    )
    parent = tcp.PauliOperator.from_strings(zip(z_words, -2 * spin))
    return commutator_layers(hamiltonian, parent, depth, 3)


def circuit_state(theta, start, partners, rates):
    initial = jax.nn.one_hot(start, partners.shape[-1], dtype=theta.dtype)
    return rotate_sector(initial, theta, partners, rates)


def tangent_fit(state, theta, bitstring, hopping, diagonal, sign):
    psi = state(theta, bitstring)
    tangents = jax.jacfwd(state)(theta, bitstring)
    shifted_state = hopping @ psi + diagonal * psi
    shifted_tangents = hopping @ tangents + diagonal[:, None] * tangents
    return (
        psi,
        shifted_state,
        shift_invert_step(psi, shifted_state, shifted_tangents, sign),
    )


def step_size_panel(size, depth):
    sector, basis, spins, exchange, hopping, _, _ = heisenberg_sector(size)
    # The companion numbers sites from the least significant bit.
    published_bits = "01101001" if size == 8 else "010101"
    start = int(np.searchsorted(basis, int(published_bits[::-1], 2)))
    field = np.random.default_rng(2).uniform(-4, 4, size)
    diagonal = exchange + spins @ field - 0.1
    layers = schedule(field, np.asarray(spins[start]), depth)
    theta = jnp.asarray(np.random.default_rng(5).normal(0, 0.4, len(layers)))
    partners, rates = compile_rotations(layers, sector, len(layers))
    state = partial(circuit_state, partners=partners, rates=rates)

    @jax.jit
    def fit(theta):
        return tangent_fit(state, theta, start, hopping, diagonal, 1.0)

    @jax.jit
    def shift(theta):
        psi = state(theta, start)
        return hopping @ psi + diagonal * psi

    @jax.jit
    def residual(angles, target, dt):
        shifted = shift(angles)
        amplitude = shifted @ target / (shifted @ shifted)
        return (amplitude * shifted - target) / dt

    derivative = jax.jit(jax.jacfwd(residual))
    psi, shifted, step = fit(theta)
    jax.block_until_ready(step)
    errors = []
    for dt in STEP_SIZES:
        target = shifted - dt * psi
        linear = theta + dt * step.velocity
        discrepancy = (1 - dt * step.multiplier) * shift(linear) - target
        nonlinear = least_squares(
            partial(residual, target=target, dt=dt),
            np.asarray(theta),
            jac=partial(derivative, target=target, dt=dt),
            gtol=1e-13,
            ftol=1e-13,
            xtol=1e-13,
        ).x
        errors.append(
            [
                abs(discrepancy @ discrepancy / dt**2 - step.residual),
                jnp.linalg.norm(nonlinear - linear) / jnp.linalg.norm(step.velocity),
            ]
        )
    return jnp.asarray(errors)


def descent_panel(size, count, max_depth, rng):
    sector, basis, spins, exchange, hopping, _, _ = heisenberg_sector(size)
    host_spins = np.asarray(spins)
    samples = []
    for _ in range(count):
        strength = rng.choice([2.0, 4.0, 8.0])
        seed = int(rng.integers(100))
        field = np.random.default_rng(seed).uniform(-strength, strength, size)
        start = int(rng.integers(len(basis)))
        layers = schedule(field, host_spins[start], max_depth)
        depth = int(rng.integers(1, len(layers) + 1))
        angles = np.zeros(max_depth)
        angles[:depth] = rng.normal(0, 0.6, depth)
        shift = rng.uniform(-1, 1)
        sign = rng.choice([1.0, -1.0])
        partners, rates = compile_rotations(layers[:depth], sector, max_depth)
        samples.append((angles, start, field, shift, sign, partners, rates))

    def compare(theta, start, field, shift, sign, partners, rates):
        circuit = partial(circuit_state, partners=partners, rates=rates)

        diagonal = exchange + spins @ field - shift
        _, _, step = tangent_fit(circuit, theta, start, hopping, diagonal, sign)

        def objective(params):
            psi = circuit(params, start)
            shifted = hopping @ psi + diagonal * psi
            return sign * (psi @ shifted) / (shifted @ shifted)

        dt = 1e-6
        displacement = dt * step.velocity
        measured = (
            objective(theta - displacement) - objective(theta + displacement)
        ) / (2 * dt)
        predicted = 2 * (step.frozen_residual - step.residual) / step.second_moment
        return jnp.array([predicted, measured])

    batch = jax.jit(jax.vmap(compare))
    batch_size = 6
    blocks = [
        tuple(map(np.stack, zip(*samples[i : i + batch_size])))
        for i in range(0, count, batch_size)
    ]
    batch(*blocks[0]).block_until_ready()
    start = perf_counter()
    result = [batch(*block).block_until_ready() for block in blocks]
    print(
        f"Descent circuits at L={size}: {(perf_counter() - start) / count:.4f} s each"
    )
    return jnp.concatenate(result)


def exact_flow_panel(size, seeds):
    _, _, spins, exchange, hopping, rows, cols = heisenberg_sector(size)
    dimension = len(exchange)

    @jax.jit
    def counts(field, off_diagonal):
        diagonal = exchange + spins @ field
        energies, vectors = jnp.linalg.eigh(off_diagonal + jnp.diag(diagonal))
        start = perturbative_basis_state(
            diagonal, rows, cols, hopping.data, target=0.0, resonance_limit=0.5
        )
        target = jnp.argmin(jnp.abs(energies))
        other = jnp.arange(dimension - 1)
        other += other >= target
        energy = energies[target]
        ratios = (vectors[start, other] / vectors[start, target]) ** 2
        folds = energies[other] ** 2 - energy**2
        inverted = -jnp.sign(energy) * (1 / energies[other] - 1 / energy)
        return jnp.array(
            [euler_decay_steps(rates, ratios, 1e-6)[0] for rates in (folds, inverted)]
        )

    off_diagonal = hopping.todense()
    fields = [
        np.random.default_rng(seed).uniform(-strength, strength, size)
        for strength in (2.0, 4.0, 6.0, 10.0)
        for seed in range(seeds)
    ]
    counts(fields[0], off_diagonal).block_until_ready()
    start = perf_counter()
    results = [counts(field, off_diagonal).block_until_ready() for field in fields]
    elapsed = (perf_counter() - start) / len(fields)
    print(f"Euler counts at L={size}, D={dimension}: {elapsed:.4f} s per draw")
    return dimension, jnp.stack(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", default="default", choices=SCALES)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    jax.config.update("jax_enable_x64", True)
    scale = SCALES[args.scale]
    fit = step_size_panel(*scale["fit"])
    rng = np.random.default_rng(2026)
    descent = jnp.concatenate(
        [
            descent_panel(n, scale["samples"], scale["depth"], rng)
            for n, _ in scale["draws"][:2]
        ]
    )
    dimensions, steps = zip(*(exact_flow_panel(*draw) for draw in scale["draws"]))
    percentiles = jnp.stack(
        [jnp.percentile(run, jnp.array([25, 50, 75]), axis=0) for run in steps]
    )
    results = {
        "dt": STEP_SIZES,
        "fit": fit,
        "descent": descent,
        "dimensions": dimensions,
        "percentiles": percentiles,
    }
    results.update({f"steps_{dim}": run for dim, run in zip(dimensions, steps)})
    np.savez_compressed(out / "figure2.npz", **results)
    plot(out / "figure2.png", results)


if __name__ == "__main__":
    main()
