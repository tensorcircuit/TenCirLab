"""
Reproduction of "Magnetically mediated hole pairing in fermionic ladders
of ultracold atoms"
Link: https://arxiv.org/abs/2203.10027

Description:
This script reproduces the mixed-dimensional theory in Figures 2(a) and 3(a).
"""

import argparse
from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from figures import plot_results
from tencirlab import thermal_mps
from tencirlab.mps_sampling import sample_mps_block
from tencirlab._reproduction_io import add_output_argument, output_directory

# Heights of the 2-, 3- and 4-hole bars in Extended Data Figure 4(a).
HOLE_WEIGHTS = np.array([91, 165, 70]) / 326
TEMPERATURE = (1.4, 1.2, 1.0, 0.9, 0.8, 0.7, 0.6, 0.55, 0.5)
SCALES = {
    "test": {
        "bond_dim": 9,
        "dt": 0.12,
        "temperatures": (1.2, 0.8, 0.6),
        "blocks": 8,
        "batches": 4,
        "batch_size": 512,
    },
    "default": {
        "bond_dim": 128,
        "dt": 0.025,
        "temperatures": TEMPERATURE,
        "blocks": 20,
        "batches": 50,
        "batch_size": 1000,
    },
}


def ladder_terms(rungs, hopping=(0.0, 0.7), exchange=(1.0, 0.047), mu=0.3):
    """Return rung-major bonds and local terms in the (hole, up, down) basis."""
    rung_bonds = [(i, i + 1) for i in range(0, 2 * rungs, 2)]
    leg_bonds = [(i, i + 2) for i in range(2 * rungs - 2)]
    bonds = rung_bonds + leg_bonds
    degree = np.bincount(np.ravel(bonds))
    eye = jnp.eye(3)
    occupied = jnp.diag(jnp.array([0.0, 1.0, 1.0]))
    n_left, n_right = jnp.kron(occupied, eye), jnp.kron(eye, occupied)
    sz = jnp.diag(jnp.array([0.0, 0.5, -0.5]))
    flip = jnp.outer(eye[1], eye[2])
    spin = jnp.kron(sz, sz) + (jnp.kron(flip, flip.T) + jnp.kron(flip.T, flip)) / 2
    spin -= jnp.kron(occupied, occupied) / 4
    hop = jnp.zeros((9, 9))
    for species in (1, 2):
        remove = jnp.outer(eye[0], eye[species])
        hop -= jnp.kron(remove, remove.T) + jnp.kron(remove.T, remove)
    terms = []
    for i, (a, b) in enumerate(bonds):
        kind = int(i >= len(rung_bonds))
        terms.append(
            hopping[kind] * hop
            + exchange[kind] * spin
            - mu * (n_left / degree[a] + n_right / degree[b])
        )
    return bonds, jnp.stack(terms)


def sector_sums(samples, fields):
    holes = samples == 0
    left, right = holes[:, ::2].sum(axis=1), holes[:, 1::2].sum(axis=1)
    sectors = ((left + right)[:, None] == jnp.arange(2, 5)) & (
        jnp.abs(left - right) <= 1
    )[:, None]
    return sectors.T.astype(jnp.float64) @ jnp.column_stack(
        (jnp.ones(len(samples)), *fields)
    )


def charge_sums(samples):
    a, b = (samples[:, ::2] == 0).astype(float), (samples[:, 1::2] == 0).astype(float)
    return sector_sums(
        samples, (a, b, (a[:, :, None] * b[:, None, :]).reshape(len(a), -1))
    )


def spin_sums(samples):
    a, b = samples[:, ::2], samples[:, 1::2]
    za = (a == 1).astype(float) - (a == 2)
    zb = (b == 1).astype(float) - (b == 2)
    return sector_sums(
        samples, ((a != 0) & (b != 0), za * (b != 0), zb * (a != 0), za * zb)
    )


@partial(jax.jit, static_argnames=("batches", "batch_size"))
def sample_block(tensors, key, batches, batch_size):
    """Compress two detector channels into per-sector counts and moments."""

    def draw(k):
        state_key, type_key, charge_key, spin_key = jax.random.split(k, 4)
        uniforms = jax.random.uniform(
            state_key, (len(tensors), batch_size), dtype=tensors[0].real.dtype
        ).T
        atoms = sample_mps_block(tensors, uniforms)[:, ::2]
        fidelity = jnp.where(
            jax.random.uniform(type_key, (batch_size, 1)) < 0.61, 0.987, 0.958
        )
        charge = jnp.where(
            jax.random.uniform(charge_key, atoms.shape) < fidelity, atoms, 0
        )
        spin = jnp.where(jax.random.uniform(spin_key, atoms.shape) < 0.958, atoms, 0)
        return charge_sums(charge), spin_sums(spin)

    return jax.tree.map(
        lambda x: x.sum(axis=0), jax.lax.map(draw, jax.random.split(key, batches))
    )


def observables(charge, spin):
    """Match each sector first, then apply density and occupied-rung normalizations."""
    rungs = (spin.shape[1] - 1) // 4
    charge_mean = (HOLE_WEIGHTS / charge[:, 0]) @ charge[:, 1:]
    a, b = charge_mean[: 2 * rungs].reshape(2, rungs)
    pairs = charge_mean[2 * rungs :].reshape(rungs, rungs)
    connected = pairs / np.outer(a, b) - 1
    distances = np.abs(np.arange(rungs)[:, None] - np.arange(rungs))
    spatial = [connected[distances == d].mean() for d in range(rungs)]
    occ, za, zb, zz = ((HOLE_WEIGHTS / spin[:, 0]) @ spin[:, 1:]).reshape(4, rungs)
    strength = -np.mean(zz / occ - za * zb / occ**2)
    return np.array([*spatial, strength])


def simulate(scale):
    cfg = SCALES[scale]
    chi, dt, temperatures = cfg["bond_dim"], cfg["dt"], cfg["temperatures"]
    blocks, batches, batch_size = cfg["blocks"], cfg["batches"], cfg["batch_size"]
    bonds, terms = ladder_terms(7)
    advance = thermal_mps.thermal_step(bonds, terms, jnp.array([0, 1, 1]), chi)
    state = thermal_mps.infinite_temperature(14, 3, chi)
    key = jax.random.key(220310027)
    completed = 0
    means, errors, accepted = [], [], []
    for i, temperature in enumerate(temperatures):
        start = perf_counter()
        target = 0.5 / temperature
        steps = int(np.floor(target / dt + 1e-12))
        for _ in range(steps - completed):
            state = advance(state, dt)
        completed = steps
        remainder = target - completed * dt
        measured = advance(state, remainder) if remainder > 1e-12 else state
        jax.block_until_ready(measured)
        cool_time = perf_counter() - start
        results = [
            jax.device_get(sample_block(measured, k, batches, batch_size))
            for k in jax.random.split(jax.random.fold_in(key, i), blocks)
        ]
        charge, spin = (np.stack(group) for group in zip(*results))
        means.append(observables(charge.sum(axis=0), spin.sum(axis=0)))
        estimates = [observables(c, s) for c, s in results]
        errors.append(np.std(estimates, axis=0, ddof=1) / np.sqrt(blocks))
        accepted.append([charge[:, :, 0].sum(), spin[:, :, 0].sum()])
        print(
            f"T={temperature:g}  rung={means[-1][0]:.5f}  spin={means[-1][-1]:.5f}  "
            f"cool={cool_time:.2f}s sample={perf_counter()-start-cool_time:.2f}s",
            flush=True,
        )
    means, errors = np.stack(means), np.stack(errors)
    return {
        "temperature": temperatures,
        "spatial": means[:, :-1],
        "spatial_error": errors[:, :-1],
        "spin": means[:, -1],
        "spin_error": errors[:, -1],
        "accepted": np.array(accepted, dtype=int),
        "hole_weights": HOLE_WEIGHTS,
        "bond_dimension": chi,
        "time_step": dt,
        "shots": blocks * batches * batch_size,
        "blocks": blocks,
        "seed": 220310027,
        "chemical_potential": 0.3,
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
    data = simulate(args.scale)
    np.savez_compressed(out / "summary.npz", **data)
    plot_results(data, out)


if __name__ == "__main__":
    main()
