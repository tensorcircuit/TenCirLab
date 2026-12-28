"""
Reproduction of "Quantum Complexity and Chaos in Many-Qudit Doped Clifford Circuits"
Link: https://arxiv.org/abs/2506.02127

Description:
This script reproduces Figures 1 and 2 and tests the qutrit antiflatness
identities in Eqs. (39) and (46) using TenCirLab components.
"""

import argparse
from functools import partial
import time

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

import figures
from tencirlab import brickwork_mps
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.qudit_clifford import (
    qudit_magic_t,
    qutrit_stabilizer_purities,
    sample_two_qudit_cliffords,
    third_moment_overlaps,
)
from tencirlab.random_circuits import brickwork_layer
from tencirlab.scaling import bootstrap_resample, spline_collapse

tc.set_backend("jax")
tc.set_dtype("complex128")
jax.config.update("jax_enable_x64", True)

SCALES = {
    "test": {"chains": {6: 64}, "samples": {2: 512}, "steps": 5, "replicas": 64},
    "default": {
        "chains": {6: 64, 10: 96, 18: 128},
        "samples": {2: 8192, 6: 128},
        "steps": 12,
        "replicas": 256,
    },
}


def reference_gate(d):
    """T3 = Z^(1/3) differs from the cubic convention by a diagonal Clifford."""
    if d == 3:
        phase = jnp.exp(2j * jnp.pi / 3)
        return qudit_magic_t(3).at[2, 2].multiply(phase)
    return qudit_magic_t(d, coeff=pow(6, -1, d))


def global_purity(d, sites, count, mu):
    """Eq. (20) written in inverse dimension to retain float64 range."""
    inv = float(d) ** (-sites)
    beta = (d - 2) * (6 / d - 2 * mu)
    decay = (mu - beta * inv - inv**2) / (1 - inv**2)
    return (3 * inv + (1 - inv) * decay**count) / (1 + 2 * inv)


def relative_otoc(d, sites, count):
    """Eq. (50) for d=3 and the authors' two eigenvalues for d=5."""
    size = float(d) ** sites
    square = size**2
    if d == 3:
        minus = ((2 / 3) * (square - size) - 1) / (square - 1)
        plus = ((2 / 3) * (square + size) - 1) / (square - 1)
        correction = (square + size - 6) * minus**count
        correction += (square - size - 6) * plus**count
        return 1 + square / (2 * (square + 4)) * correction
    # Factor the odd part before subtracting nearly degenerate powers.
    mid = (2 * square - 5) / (5 * (square - 1))
    split = 6 * size / (2 * square - 5)
    angle = count * jnp.arctanh(split)
    common = mid**count * jnp.exp(count / 2 * jnp.log1p(-(split**2)))
    odd = (square - 10) * jnp.sinh(angle) - 3 * size * jnp.cosh(angle)
    return 1 + size * common * odd / 12


@jax.jit
def collapse_point(grid, density, sizes, d):
    """Fit the crossover from the finite-size curves, holding the exponent at one."""
    residual = sizes[:, None] * (density - jnp.log(d))

    def loss(point):
        return spline_collapse(sizes[:, None] * (grid - point), residual)

    def search(candidates):
        costs = jax.vmap(loss)(candidates)
        return candidates[jnp.argmin(costs)]

    coarse = search(jnp.linspace(1.0, 3.0, 101))
    return search(coarse + jnp.linspace(-0.02, 0.02, 201))


def global_curves(values):
    sizes = jnp.array([4, 8, 16, 32, 64])
    q = jnp.arange(3100) / 1000
    values.update(sizes=sizes, grid=q)
    overlaps = {
        d: third_moment_overlaps(jnp.diag(reference_gate(d))) for d in (3, 5, 11)
    }
    for d, (_, dressed) in overlaps.items():
        mu = jnp.min(jnp.diag(dressed).real)
        counts = sizes[:, None] * q
        density = (
            -jnp.log(global_purity(d, sizes[:, None], counts, mu)) / sizes[:, None]
        )
        values[f"mu{d}"] = mu
        values[f"density{d}"] = density
        values[f"qc{d}"] = jnp.log(d) / -jnp.log(mu)
        values[f"fit{d}"] = collapse_point(q[::10], density[1:, ::10], sizes[1:], d)
    for d in (3, 5):
        for n in (8, 12, 16, 20, 24):
            q = jnp.arange(2 / n, 10, 0.01)
            values[f"otoc{d}_{n}"] = jnp.stack([q, relative_otoc(d, n, n * q)])
    gram, dressed = overlaps[3]
    return gram, dressed.real


@partial(jax.jit, static_argnames=("sites", "bond", "steps", "staircase"))
def local_magic(gram, dressed, sites, bond, steps, staircase=False):
    """Twirl the incoming T pair, matching the published transfer matrices."""

    def transfer(overlap):
        vertex = jnp.einsum("ax,ay->axy", overlap, overlap)
        return jnp.linalg.solve(gram**2, vertex.reshape(len(gram), -1)).reshape(
            vertex.shape
        )

    gates = jnp.stack([transfer(gram), transfer(dressed)])
    # The first random Clifford layer prepares independent twirled pairs.
    labels = jnp.arange(len(gram))
    empty = jnp.zeros((bond, len(gram), bond), dtype=gram.dtype)
    weights = jnp.linalg.solve(gram**2, jnp.ones(len(gram)))
    first = empty.at[0, labels, labels].set(weights)
    second = empty.at[labels, labels, 0].set(1)
    initial = [first, second] * (sites // 2)
    initial[0] = first[:1]
    initial[-1] = second[:, :, :1]
    bonds = jnp.arange(sites - 1)
    back = -jnp.ones_like(bonds) if staircase else bonds % 2 - 1

    # The first six labels are permutations. The next is the Omega_3 defect.
    boundary = (gram[6][None, :, None],) * sites

    def layer(state, step):
        if staircase:
            forward = (bonds == step % (sites - 1)).astype(bonds.dtype)
        else:
            # For the plotted sizes N = 4k + 2 the central bond is even.
            forward = jnp.where(bonds == sites // 2 - 1, 1, -(bonds % 2))
        state = brickwork_mps.apply_copy_sweep(state, gates, forward)
        purity = brickwork_mps.mps_overlap(boundary, state)
        state = brickwork_mps.apply_copy_sweep(state, gates, back, reverse=True)
        return state, -jnp.log(purity)

    return jax.lax.scan(layer, tuple(initial), jnp.arange(steps))[1]


def replica_curves(values, pair, chains):
    values["chains"] = np.array(list(chains))
    values["bonds"] = np.array(list(chains.values()))
    for n, bond in chains.items():
        layers = jnp.arange(1, 5 * n, 2)
        values[f"layers{n}"] = layers
        values[f"exact{n}"] = -jnp.log(global_purity(3, n, layers, values["mu3"]))
        values[f"brick{n}"] = local_magic(*pair, n, bond, layers.size)
    n = max(chains)
    ticks = jnp.arange(2, 5 * n, 2)
    values["stairs"] = ticks
    values["stair"] = local_magic(*pair, n, chains[n], ticks.size, staircase=True)


def antiflatness(sites, z3, z4):
    """Clifford-orbit averages, with an equal bipartition in Eq. (46)."""
    size = 3**sites
    factor = (1 + z3 - 2 * z4) / ((size + 1) * (size + 3))
    return 2 * factor, (size - 1) * factor


def trajectory(key, sites, steps):
    """Independent physical circuits with the same ordering as the replica network."""
    per_layer = sites // 2
    first_key, rest_key = jax.random.split(key)
    first = sample_two_qudit_cliffords(first_key, 3, (per_layer,))
    zero = jnp.zeros(3**sites, dtype=first.dtype).at[0].set(1)
    state = brickwork_layer(zero, first, 0)
    gates = sample_two_qudit_cliffords(rest_key, 3, (steps, sites - 1))
    middle = per_layer - 1
    t_gate = reference_gate(3)

    def step(psi, layer):
        circuit = tc.QuditCircuit(sites, dim=3, inputs=psi)
        circuit.any(middle, unitary=t_gate)
        circuit.any(middle + 1, unitary=t_gate)
        psi = brickwork_layer(circuit.state(), layer[:per_layer], 0)
        psi = brickwork_layer(psi, layer[per_layer:], 1)
        moments = qutrit_stabilizer_purities(psi.reshape((3,) * sites))
        # Direct measurements are orbit averages only for the full two-site twirl.
        p = jnp.abs(psi) ** 2
        flatness = (p**3).sum() - (p @ p) ** 2
        entanglement = tc.quantum.entanglement_anti_flatness(
            psi, subsystem_to_keep=range(per_layer), dim=3
        )
        return psi, jnp.concatenate([moments, jnp.stack([flatness, entanglement])])

    return jax.lax.scan(step, state, gates)[1]


@partial(jax.jit, static_argnames=("sites", "shots", "steps", "batch", "replicas"))
def sampled_moments(key, sites, shots, steps, batch, replicas):
    stream, boot = jax.random.split(key)
    trajectories = jax.lax.map(
        lambda k: trajectory(k, sites, steps),
        jax.random.split(stream, shots),
        batch_size=batch,
    )
    draws = jax.random.randint(boot, (replicas, 1, 1, shots), 0, shots)
    resampled = bootstrap_resample(jnp.moveaxis(trajectories, 0, -1), draws)

    def observables(samples):
        z3, z4, direct_f, direct_a = jnp.moveaxis(samples, -1, 0)
        flat, ent = antiflatness(sites, z3, z4)
        return jnp.stack(
            [z3, z4, flat, ent, direct_f, direct_a, direct_f - flat, direct_a - ent]
        )

    return observables(trajectories.mean(axis=0)), observables(resampled).std(
        axis=1, ddof=1
    )


def physical_curves(values, samples, steps, replicas):
    counts = 2 * jnp.arange(1, steps + 1)
    values.update(counts=counts, physical=np.array(list(samples)), replicas=replicas)
    for n, shots in samples.items():
        key = jax.random.key(2025 + n)
        avg, err = sampled_moments(key, n, shots, steps, 128 if n == 2 else 2, replicas)
        values[f"shots{n}"] = shots
        values[f"mean{n}"], values[f"error{n}"] = avg, err
        z3 = global_purity(3, n, counts, values["mu3"])
        # The four-replica transfer mixes Omega_4 with Omega_{3,1} at finite D.
        size = 3**n
        decay4 = (5 * size**2 - 12 * size - 9) / (9 * (size**2 - 1))
        z4 = (3 + 4 * z3 + (size - 1) * decay4**counts) / (size + 6)
        values[f"global{n}"] = jnp.stack([z3, z4, *antiflatness(n, z3, z4)])
        haar = 3 / (size + 2)
        values[f"haar{n}"] = jnp.array(antiflatness(n, haar, haar))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    settings = SCALES[args.scale]
    values = {}
    start = time.perf_counter()
    pair = global_curves(values)
    jax.block_until_ready(values)
    print(f"Global results and collapse {time.perf_counter()-start:.1f} s", flush=True)
    start = time.perf_counter()
    replica_curves(values, pair, settings["chains"])
    jax.block_until_ready(values)
    print(f"Replica MPS {time.perf_counter()-start:.1f} s", flush=True)
    start = time.perf_counter()
    physical_curves(
        values, settings["samples"], settings["steps"], settings["replicas"]
    )
    data = jax.device_get(values)
    print(f"Physical trajectories {time.perf_counter()-start:.1f} s", flush=True)
    np.savez_compressed(out / "observables.npz", **data)
    figures.plot(data, out)


if __name__ == "__main__":
    main()
