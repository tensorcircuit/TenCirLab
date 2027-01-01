"""
Reproduction of "Classical simulation of long-time quench dynamics in two dimensions"
Link: https://arxiv.org/abs/2612.46167

Description:
This script reproduces the ASOC series of Fig. 2(a,b) using TenCirLab components.
"""

import argparse
import math
import tempfile
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from figures import plot_figure
from tencirlab import brickwork_mps, folded_mpo, rtm
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.mps_archive import MPSArchive

DT = 0.04
FIELD = 3.04438
SCALES = {
    "test": {"size": 3, "bonds": (4, 8), "steps": (2, 4)},
    "default": {
        "size": 11,
        "bonds": (256,),
        "steps": (4, 6, 8, 10, 12, 16, 24, 32, 48, 64, 76, 88, 100, 112, 124),
    },
}


def lattice(size):
    """Return the column-snake site order and the Fig. S3(a,b) bond grouping."""
    order = tuple(
        (x, y)
        for x in range(size)
        for y in (range(size) if x % 2 == 0 else reversed(range(size)))
    )
    indices = {s: i for i, s in enumerate(order)}
    groups = [[] for _ in range((size + 1) // 2)]
    for i, (x, y) in enumerate(order):
        if x + 1 < size:
            j = indices[x + 1, y]
            groups[min(y, size - 1 - y)].append(tuple(sorted((i, j))))
        if y + 1 < size:
            j = indices[x, y + 1]
            groups[0 if x in (0, size - 1) else -1].append(tuple(sorted((i, j))))
    return order, tuple(tuple(group) for group in groups)


def circuit(size):
    order, groups = lattice(size)
    engine = tc.pauliprop.PauliPropagationEngine(2, 2)
    zz = tc.gates.rzz_gate(theta=-2 * DT).tensor.reshape(4, 4)
    x = tc.gates.rx_gate(theta=-FIELD * DT).tensor
    transfer = engine.get_ptm_2q(zz).T
    field = engine.get_ptm_1q(x).T
    layers = [
        folded_mpo.commuting_layer(len(order), edges, transfer, rank=4)
        for edges in groups
    ]
    layers[0] = tuple(jnp.einsum("loar,ai->loir", site, field) for site in layers[0])
    layers[-1] = tuple(jnp.einsum("oa,lair->loir", field, site) for site in layers[-1])
    center = order.index((size // 2, size // 2))
    plus = jnp.tile(jnp.array([1, 1, 0, 0]) / jnp.sqrt(2.0), (len(order), 1))
    probe = jnp.zeros_like(plus).at[:, 0].set(1).at[center, :2].set(jnp.array([0, 1]))
    return (
        tuple(layers),
        brickwork_mps.product_mps(plus, 1),
        brickwork_mps.product_mps(probe, 1),
    )


def magnetization(size, bond, steps, sectors=2, directory=None):
    layers, bottom, top = circuit(size)
    layers = [rtm.split_sectors(layer, sectors) for layer in layers]
    adjoints = [tuple(w.swapaxes(1, 2).swapaxes(4, 5) for w in x) for x in layers]
    bottom, top = (rtm.split_sectors(x, sectors, bond) for x in (bottom, top))
    n_layers, key = len(layers), jax.random.key(0)
    log_top = size**2 * math.log(2) / 2

    def evolve(current, archive, cut, k, forward):
        source, source_log = current
        guide, guide_log = archive[cut]
        archive.prefetch(cut + 1 if forward else cut - 1)
        operator = (layers if forward else adjoints)[k % n_layers]
        output, log_norm, overlap = rtm.apply_guided(
            source,
            operator,
            guide,
            bond,
            jax.random.fold_in(key, k),
            reverse=k % 2 == 1,
        )
        return (output, source_log + log_norm), overlap * jnp.exp(
            source_log + guide_log
        )

    # Each half-sweep overwrites the previous guide once that cut has been used.
    cuts = MPSArchive(np.float32, directory)
    cuts.append(bottom, 0.0)
    tail = None
    values, halves, spreads = [1.0], [0], [0.0]
    for target, step in enumerate(steps):
        start = perf_counter()
        old, depth = len(cuts) - 1, n_layers * step
        current = cuts[-1]
        for k in range(old, depth):
            if old:
                current, _ = evolve(current, tail, k - old, k, True)
            else:
                output, log_norm = rtm.apply_sdc(
                    current[0],
                    layers[k % n_layers],
                    bond,
                    jax.random.fold_in(key, k),
                )
                current = output, current[1] + log_norm
            cuts.append(*current)
        extended = perf_counter()

        previous_mean = math.inf
        for sweep in range(2, 13, 2):
            current = top, log_top
            for k in reversed(range(depth)):
                current, _ = evolve(current, cuts, k, k, False)
                cuts[k] = current
            cuts[depth] = top, log_top

            if target + 1 < len(steps):
                tail = cuts.tail(depth + 1 - n_layers * (steps[target + 1] - step))
            current = bottom, 0.0
            first, first_log = cuts[0]
            overlaps = [rtm.overlap(first, bottom) * math.exp(first_log)]
            cuts[0] = current
            for k in range(depth):
                current, value = evolve(current, cuts, k + 1, k, True)
                overlaps.append(value)
                cuts[k + 1] = current
            overlaps = np.asarray(jnp.stack(overlaps))
            cut_mean = float(np.mean(overlaps))
            if sweep >= 4 and abs(cut_mean - previous_mean) < 1e-3:
                break
            previous_mean = cut_mean

        final = float(rtm.overlap(top, current[0]) * jnp.exp(log_top + current[1]))
        half_sweep = (perf_counter() - extended) / sweep
        values.append(final)
        halves.append(sweep)
        spreads.append(float(np.ptp(overlaps)))
        print(
            f"L={size} chi={bond} Jt={step * DT:.2f} X={final:.8f} "
            f"half-sweeps={sweep} cut range={spreads[-1]:.2e} "
            f"extension={extended - start:.2f} s, half-sweep={half_sweep:.2f} s",
            flush=True,
        )
    return np.asarray(values), np.asarray(halves), np.asarray(spreads)


def configure():
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    parser.add_argument(
        "--archive-dir",
        help="keep the guide cuts in files here instead of a temporary directory",
    )
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    configure()
    scale = SCALES[args.scale]
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        values, halves, spreads = map(
            np.stack,
            zip(
                *(
                    magnetization(
                        scale["size"],
                        b,
                        scale["steps"],
                        directory=args.archive_dir or scratch,
                    )
                    for b in scale["bonds"]
                )
            ),
        )
    np.savez_compressed(
        out / "magnetization.npz",
        size=scale["size"],
        bond=scale["bonds"],
        time=DT * np.r_[0, scale["steps"]],
        magnetization=values,
        half_sweeps=halves,
        cut_spread=spreads,
    )
    plot_figure(out, Path(__file__).resolve().parent / "reference")


if __name__ == "__main__":
    main()
