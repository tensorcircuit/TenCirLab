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
import tensorcircuit as tc

from figures import plot
from tencirlab.reproduction_io import add_output_argument, output_directory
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


def heisenberg_sector(size):
    basis = tc.quantum.u1_inds(size, size // 2)
    chain = tc.templates.graphs.Line1D(size, pbc=False)
    exchange = tc.quantum.heisenberg_hamiltonian(
        chain, hxx=0.25, hyy=0.25, hzz=0.25, numpy=True
    ).real.tocsr()[basis][:, basis]
    diagonal = jnp.asarray(exchange.diagonal())
    coords = exchange.tocoo()
    off = coords.row != coords.col
    rows, cols = jnp.asarray(coords.row[off]), jnp.asarray(coords.col[off])
    couplings = jnp.asarray(coords.data[off])
    hopping = BCOO((couplings, jnp.column_stack((rows, cols))), shape=exchange.shape)
    spins = 0.5 - ((jnp.asarray(basis)[:, None] >> jnp.arange(size - 1, -1, -1)) & 1)
    return basis, spins, diagonal, hopping, rows, cols


def exchange_circuit(size, basis, bonds):
    def state(theta, bitstring):
        circuit = tc.Circuit(size, inputs=jax.nn.one_hot(bitstring, 2**size))
        gate = jnp.eye(4)
        for (left, right), angle in zip(bonds, theta):
            c, s = jnp.cos(angle), jnp.sin(angle)
            rotation = gate.at[1:3, 1:3].set(jnp.array([[c, -s], [s, c]]))
            circuit.apply_general_gate(tc.gates.any_gate(rotation), left, right)
        return circuit.state().real[basis]

    return state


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
    basis, spins, exchange, hopping, _, _ = heisenberg_sector(size)
    bitstring = 0b01101001 if size == 8 else 0b010101
    field = np.random.default_rng(2).uniform(-4, 4, size)
    diagonal = exchange + spins @ field - 0.1
    theta = jnp.asarray(np.random.default_rng(5).normal(0, 0.4, depth))
    occupied = [i for i in range(size) if bitstring & (1 << (size - 1 - i))]
    empty = sorted(set(range(size)) - set(occupied))
    # Distinct initial spin exchanges give independent directions at zero angles.
    bonds = [(left, right) for left in occupied for right in empty][:depth]
    state = exchange_circuit(size, basis, bonds)

    @jax.jit
    def fit(theta):
        return tangent_fit(state, theta, bitstring, hopping, diagonal, 1.0)

    @jax.jit
    def shift(theta):
        psi = state(theta, bitstring)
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
            np.asarray(linear),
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


def descent_panel(size, count, max_depth):
    basis, spins, exchange, hopping, _, _ = heisenberg_sector(size)
    bonds = [(i % (size - 1), 1 + i % (size - 1)) for i in range(max_depth)]
    state = exchange_circuit(size, basis, bonds)
    alternating = jnp.asarray(
        basis[(basis >> (size - 1)) != ((basis >> (size - 2)) & 1)]
    )
    key = jax.random.key(size)
    keys = jax.random.split(key, 7)
    draw_key, strength_key, start_key, depth_key, angle_key, shift_key, sign_key = keys
    fields = jnp.stack(
        [
            jnp.asarray(np.random.default_rng(seed).uniform(-1, 1, size))
            for seed in range(100)
        ]
    )
    draw = jax.random.randint(draw_key, (count,), 0, 100)
    strength = jax.random.choice(strength_key, jnp.array([2.0, 4.0, 8.0]), (count,))
    disorder = fields[draw] * strength[:, None]
    starts = jax.random.choice(start_key, alternating, shape=(count,))
    depths = jax.random.randint(depth_key, (count,), 1, max_depth + 1)
    angles = jax.random.normal(angle_key, (count, max_depth)) * 0.6
    shifts = jax.random.uniform(shift_key, (count,), minval=-1.0, maxval=1.0)
    signs = jnp.where(jax.random.bernoulli(sign_key, shape=(count,)), 1.0, -1.0)

    def compare(theta, bitstring, field, shift, sign, depth):
        active = jnp.arange(max_depth) < depth

        def circuit(params, start):
            return state(params * active, start)

        diagonal = exchange + spins @ field - shift
        _, _, step = tangent_fit(circuit, theta, bitstring, hopping, diagonal, sign)

        def objective(params):
            psi = circuit(params, bitstring)
            shifted = hopping @ psi + diagonal * psi
            return sign * (psi @ shifted) / (shifted @ shifted)

        dt = 1e-6
        displacement = dt * step.velocity
        measured = (
            objective(theta - displacement) - objective(theta + displacement)
        ) / (2 * dt)
        predicted = 2 * (step.frozen_residual - step.residual) / step.second_moment
        return jnp.array([predicted, measured])

    samples = (angles, starts, disorder, shifts, signs, depths)
    batch = jax.jit(jax.vmap(compare))
    batch_size = 6
    blocks = (
        tuple(a[i : i + batch_size] for a in samples)
        for i in range(0, count, batch_size)
    )
    return jnp.concatenate([batch(*block).block_until_ready() for block in blocks])


def exact_flow_panel(size, seeds):
    _, spins, exchange, hopping, rows, cols = heisenberg_sector(size)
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
    descent = jnp.concatenate(
        [
            descent_panel(n, scale["samples"], scale["depth"])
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
