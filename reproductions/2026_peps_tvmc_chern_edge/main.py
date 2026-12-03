"""
Reproduction of "Real-Time Dynamics in Two Dimensions with Tensor Network States
via Time-Dependent Variational Monte Carlo Method"
Link: https://arxiv.org/abs/2512.06768

Description:
This script reproduces the corner-quench density comparison of Figure 2(a,b)
on a reduced lattice using TenCirLab components.
"""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import tencirpauli as tcp
import tensorcircuit as tc

from tencirlab.fermion import slater_amplitude, slater_sample
from tencirlab.peps import BoundaryMPS, PEPS
from tencirlab import vmc

SCALES = {
    "test": {
        "shape": (2, 3),
        "preparation": ((2, 48, 2, 1e-3), (4, 64, 2, 1e-3), (4, 64, 2, 1e-4)),
        "frames": (0, 1),
        "counts": 64,
        "blocks": 4,
        "batches_per_block": 2,
        "measure_batch": 32,
        "train_batch": 16,
        "sample_batch": 16,
        "warm_sweeps": 2,
        "steps_per_chunk": 1,
    },
    "default": {
        "shape": (6, 6),
        "preparation": (
            (2, 2048, 100, 1e-3),
            (4, 4096, 100, 1e-3),
            (4, 10240, 60, 1e-4),
        ),
        "frames": (0, 10, 20, 40),
        "counts": 10240,
        "blocks": 32,
        "batches_per_block": 128,
        "measure_batch": 1024,
        "train_batch": 64,
        "sample_batch": 1024,
        "warm_sweeps": 8,
        "steps_per_chunk": 10,
    },
}


def hofstadter(rows, columns):
    matrix = np.zeros((rows * columns,) * 2, dtype=np.complex128)
    for y in range(rows):
        for x in range(columns):
            site = y * columns + x
            if x + 1 < columns:
                matrix[site, site + 1] = -1
            if y + 1 < rows:
                matrix[site, site + columns] = -np.exp(-2j * np.pi * x / 3)
    hopping = matrix + matrix.conj().T
    pinned = hopping.copy()
    corner = (rows - 1) * columns
    pinned[corner, corner] = -1
    return hopping, pinned


def occupation_operator(matrix):
    terms = [
        (((int(i), "create"), (int(j), "annihilate")), complex(matrix[i, j]))
        for i, j in zip(*matrix.nonzero())
    ]
    return vmc.pauli_local(
        tcp.FermionOperator.from_terms(len(matrix), terms).map_fermions()
    )


def reference(hopping, pinned, particles, time):
    _, orbitals = jnp.linalg.eigh(pinned)
    occupied, empty = orbitals[:, :particles], orbitals[:, particles:]
    zero = jnp.zeros_like(hopping)
    simulator = tc.FGSSimulator(
        len(hopping),
        alpha=jax.scipy.linalg.block_diag(empty, occupied.conj()),
    )
    simulator.evol_hamiltonian(time * jnp.block([[hopping, zero], [zero, -hopping.T]]))
    return simulator.alpha[len(hopping) :, len(hopping) - particles :].conj()


def optimize(
    method, theta, operator, particles, count, shift, dt, imaginary, key, scale
):
    boundary = isinstance(method, BoundaryMPS)
    peps = method.peps if boundary else method
    batch_size = min(count, scale["train_batch"])
    sample_batch_size = min(count, scale["sample_batch"])
    start_key, key = jax.random.split(key)
    order = jnp.argsort(jax.random.uniform(start_key, (count, peps.nsites)), axis=1)
    initial = (order < particles).astype(jnp.int32)
    sweep = vmc.exchange_sweep(method.amplitude, sample_batch_size)
    if boundary:
        sweep = partial(method.sweep, batch_size=sample_batch_size)
    equilibrate = jax.jit(
        lambda p, s, k: vmc.sample_sweeps(sweep, p, s, k, scale["warm_sweeps"])
    )
    states, _, key = equilibrate(theta, initial, key)
    velocity = vmc.tvmc_velocity(
        method.amplitude,
        operator,
        1,
        shift,
        imaginary,
        min(operator.flips.shape[0], 4 * min(particles, peps.nsites - particles)),
        batch_size,
        ratios=method.ratios if boundary else None,
        log_derivatives=method.scores if boundary else None,
        sweep=sweep,
    )
    chunk = scale["steps_per_chunk"]
    solver = vmc.euler_step if imaginary else vmc.rk4_step
    update = (
        jax.jit(
            lambda p, carry: vmc.integrate(
                solver, velocity, p, carry, dt, chunk, peps.normalize
            )
        )
        .lower(theta, (states, key))
        .compile()
    )
    return update, (theta, (states, key))


def advance(update, state, start, stop, chunk, label):
    began = perf_counter()
    for step in range(start, stop, chunk):
        theta, carry, info = update(*state)
        energy = float(info[-1, 0].block_until_ready())
        if not np.isfinite(energy):
            raise FloatingPointError(
                f"Nonfinite energy at {label}, step {step + chunk}"
            )
        state = (theta, carry)
        print(
            f"{label} {step + chunk}/{stop}  "
            f"E={energy:.8f}  {perf_counter() - began:.1f}s",
            flush=True,
        )
    return state


def measurement(amplitude, blocks, batches_per_block, batch_size):
    def block(theta, orbitals, key):
        def batch(total, batch_key):
            states = jax.vmap(slater_sample, (None, 0))(
                orbitals, jax.random.split(batch_key, batch_size)
            )
            trial = jax.vmap(amplitude, (None, 0))(theta, states)
            proposal = jax.vmap(slater_amplitude, (None, 0))(orbitals, states)
            return total + vmc.overlap_block(trial / proposal, states), None

        zero = jnp.zeros(4 + orbitals.shape[0], dtype=theta.dtype)
        return jax.lax.scan(batch, zero, jax.random.split(key, batches_per_block))[0]

    block = jax.jit(block)

    def measure(theta, orbitals, key):
        sums = [
            np.asarray(block(theta, orbitals, k)) for k in jax.random.split(key, blocks)
        ]
        return vmc.overlap_estimate(np.stack(sums))

    return measure


def simulate(scale, seed, chi=None):
    rows, columns = scale["shape"]
    hopping, pinned = hofstadter(rows, columns)
    particles = 2 * len(hopping) // 3
    plan = scale["preparation"]
    models = {d: PEPS(rows, columns, d) for d in sorted({p[0] for p in plan})}
    methods = {
        d: model if chi is None else BoundaryMPS(model, chi)
        for d, model in models.items()
    }
    peps = models[plan[0][0]]
    init_key, bond_key, train_key, evolve_key, measure_key = jax.random.split(
        jax.random.key(seed), 5
    )
    theta = peps.random_parameters(init_key)
    pinned_operator = occupation_operator(pinned)
    chunk = scale["steps_per_chunk"]
    train_keys = jax.random.split(train_key, len(plan))
    for (d, count, steps, shift), key in zip(plan, train_keys):
        model = models[d]
        if model is not peps:
            theta = model.normalize(
                model.embed(theta, peps) + 0.05 * model.random_parameters(bond_key)
            )
            peps = model
        update, state = optimize(
            methods[d],
            theta,
            pinned_operator,
            particles,
            count,
            shift,
            0.05,
            True,
            key,
            scale,
        )
        theta, _ = advance(update, state, 0, steps, chunk, f"prepare D={d}, N={count}")
    dt = 0.2
    update, state = optimize(
        methods[peps.bond_dim],
        theta,
        occupation_operator(hopping),
        particles,
        scale["counts"],
        1e-5,
        dt,
        False,
        evolve_key,
        scale,
    )
    times, exact, estimates = [], [], []
    measure = measurement(
        methods[peps.bond_dim].amplitude,
        scale["blocks"],
        scale["batches_per_block"],
        scale["measure_batch"],
    )
    keys = jax.random.split(measure_key, len(scale["frames"]))
    start = 0
    for stop, key in zip(scale["frames"], keys):
        state = advance(update, state, start, stop, chunk, "evolve")
        start = stop
        time = stop * dt
        orbitals = reference(hopping, pinned, particles, time)
        density = np.asarray(jnp.sum(jnp.abs(orbitals) ** 2, axis=1))
        estimate = measure(state[0], orbitals, key)
        rmse = np.sqrt(np.mean((estimate["observables"] - density) ** 2))
        print(
            f"t={time:g}  density RMSE={rmse:.6g}  "
            f"infidelity={estimate['infidelity']:.6g}",
            flush=True,
        )
        times.append(time)
        exact.append(density)
        estimates.append(estimate)
    background = np.sum(np.abs(np.linalg.eigh(hopping)[1][:, :particles]) ** 2, axis=1)
    return {
        "shape": scale["shape"],
        "seed": seed,
        "particles": particles,
        "times": times,
        "background": background,
        "exact_density": exact,
        "density": [e["observables"] for e in estimates],
        "density_stderr": [e["observables_error"] for e in estimates],
        "infidelity": [e["infidelity"] for e in estimates],
        "infidelity_stderr": [e["infidelity_error"] for e in estimates],
        "effective_samples": [e["effective_samples"] for e in estimates],
        "measurement_samples": scale["blocks"]
        * scale["batches_per_block"]
        * scale["measure_batch"],
    }


def plot(summary, output):
    rows, columns = summary["shape"]
    times = summary["times"]
    fig, axes = plt.subplots(
        2, len(times), figsize=(2 * len(times) + 1, 4), layout="constrained"
    )
    background = summary["background"]
    for row, field in zip(axes, ("exact_density", "density")):
        for ax, frame in zip(row, summary[field]):
            image = ax.imshow(
                (frame - background).reshape(rows, columns),
                origin="lower",
                cmap="magma",
                vmin=0,
                vmax=0.04,
                interpolation="nearest",
            )
            ax.set(xticks=[], yticks=[])
    for ax, time in zip(axes[0], times):
        ax.set_title(f"$t={time:g}$")
    axes[0, 0].set_ylabel("Exact (FGS)")
    axes[1, 0].set_ylabel("PEPS–tVMC")
    fig.colorbar(image, ax=axes, label="Density excess", extend="both")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--chi",
        type=int,
        help="boundary MPS bond dimension (default: exact contraction)",
    )
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    default_dir = "outputs" if args.scale == "default" else "test_output"
    if args.chi is not None:
        default_dir = f"{args.scale}_chi{args.chi}"
    out = args.out or Path(__file__).resolve().parent / default_dir
    out.mkdir(parents=True, exist_ok=True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    jax.config.update("jax_enable_x64", True)
    started = perf_counter()
    summary = simulate(SCALES[args.scale], args.seed, args.chi)
    if args.chi is not None:
        summary["boundary_dimension"] = args.chi
    np.savez_compressed(out / "summary.npz", **summary)
    plot(summary, out / "result.png")
    print(f"Total: {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
