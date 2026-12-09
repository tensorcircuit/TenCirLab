"""
Reproduction of "Measurement-Driven Quantum Advantages in Shallow Circuits"
Link: https://arxiv.org/abs/2505.04705

Description:
This script reproduces Figures 2(a,b) and 3(b) using TenCirLab components.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from time import perf_counter

import jax
import numpy as np
import tensorcircuit as tc

import figures
from tencirlab.iqp import (
    effective_cx,
    gf2_rank,
    iqp_collision,
    parity_masks,
    routed_phase_terms,
    z_architectures,
)
from tencirlab._reproduction_io import add_output_argument, output_directory

SEED = 250504705
SCALES = {
    "test": {
        "side": 5,
        "trials": 2,
        "reroutes": 6,
        "md_sizes": {5: 4, 8: 4},
        "control_sizes": {6: 4, 9: 4},
    },
    "default": {
        "side": 41,
        "trials": 8,
        "reroutes": 2000,
        "md_sizes": dict.fromkeys((5, 8, 13, 18, 25), 1000),
        "control_sizes": dict.fromkeys((6, 9, 12, 16, 20, 25), 1000),
    },
}
MODELS = ("MD IQP", "Z + CNOT", "Z + CZ + SWAP")


@lru_cache(maxsize=None)
def geometry(side):
    grid = np.arange(side * side).reshape(side, side)
    a, b = grid[:-1, :-1].ravel(), grid[:-1, 1:].ravel()
    c, d = grid[1:, :-1].ravel(), grid[1:, 1:].ravel()
    sources = np.stack((np.r_[a, b], np.r_[d, c], np.r_[b, a], np.r_[c, d]))
    if side % 2:
        # Seed the endpoint class illustrated in Fig. 2(a). Reroutes preserve it.
        columns = grid[1:, 1:][:, ::-1].T.copy()
        columns[1::2] = columns[1::2, ::-1]
        snake = np.concatenate((grid[0], columns.ravel(), grid[1:, 0]))
    else:
        snake = grid.copy()
        snake[1::2] = snake[1::2, ::-1]
    neighbors = [
        [
            u * side + v
            for u, v in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
            if 0 <= u < side and 0 <= v < side
        ]
        for i, j in np.ndindex(side, side)
    ]
    return sources, snake.ravel(), neighbors


def hamiltonian_path(side, rng, reroutes):
    """Algorithm 2. Swap two opposite directed edges to split, then rejoin."""
    (p, q, b, c), snake, _ = geometry(side)
    even = side % 2 == 0
    # The last snake site is the lower-left auxiliary on an even square.
    order = snake[:-1].copy() if even else snake.copy()
    nxt = np.full(side * side, -1)
    nxt[order[:-1]] = order[1:]
    positions = np.full(side * side, -1)
    positions[order] = np.arange(len(order))

    def flippable():
        return ((nxt[p] == b) & (nxt[q] == c)) | ((nxt[p] == c) & (nxt[q] == b))

    for _ in range(reroutes):
        candidates = np.flatnonzero(flippable())
        if candidates.size == 0:
            break
        first = candidates[rng.integers(len(candidates))]
        u, v = p[first], q[first]
        lo, hi = sorted((positions[u], positions[v]))
        inside = (positions > lo) & (positions <= hi)
        nxt[u], nxt[v] = nxt[v], nxt[u]
        joins = np.flatnonzero(flippable() & (inside[p] != inside[q]))
        second = joins[rng.integers(len(joins))]
        a, d = p[second], q[second]
        nxt[a], nxt[d] = nxt[d], nxt[a]
        if first != second:
            site = order[0]
            for k in range(order.size):
                order[k] = site
                positions[site] = k
                site = nxt[site]
    coords = np.array(np.unravel_index(order, (side, side)))
    # An even board admits reflection through the missing corner and path reversal.
    if rng.integers(2):
        coords = side - 1 - coords[::-1] if even else coords[::-1]
    if rng.integers(2):
        coords = coords[:, ::-1] if even else side - 1 - coords
    # Sample all eight square symmetries for an intact board.
    if not even and rng.integers(2):
        coords[1] = side - 1 - coords[1]
    return np.ravel_multi_index(coords, (side, side))


def physical_round(path, side, rng):
    """Four disjoint local CX layers of Algorithm 1 with r1=r2=1.

    Even path sites are systems, odd sites are fresh auxiliaries. For the
    extra matchings, choose uniformly from eligible unused grid neighbours in
    path order. The extra copy may reuse its forced path edge (j >= i).
    """
    systems, auxiliaries = path[::2], path[1::2]
    n = len(systems)
    _, _, neighbors = geometry(side)
    system_sites = {site: i for i, site in enumerate(sorted(systems))}
    order = [system_sites[site] for site in systems]
    anc_pos = {site: j for j, site in enumerate(auxiliaries)}
    sys_pos = {site: k for k, site in enumerate(systems)}
    copy = [(order[i], n + i) for i in range(n - 1)]
    write = [(n + i, order[i + 1]) for i in range(n - 1)]
    extra_copy, extra_write = [], []
    used_anc, used_sys = set(), set()
    for i, site in enumerate(systems):
        choices = [
            anc_pos[t]
            for t in neighbors[site]
            if t in anc_pos and anc_pos[t] >= i and anc_pos[t] not in used_anc
        ]
        if choices:
            j = choices[rng.integers(len(choices))]
            extra_copy.append((order[i], n + j))
            used_anc.add(j)
    for j in sorted(used_anc):
        choices = [
            sys_pos[t]
            for t in neighbors[auxiliaries[j]]
            if t in sys_pos and sys_pos[t] > j + 1 and sys_pos[t] not in used_sys
        ]
        if choices:
            k = choices[rng.integers(len(choices))]
            extra_write.append((n + j, order[k]))
            used_sys.add(k)
    return order, (copy, write, extra_copy, extra_write)


def staircase(side, paths, rng, reroutes):
    gates = []
    for _ in range(paths):
        path = hamiltonian_path(side, rng, reroutes)
        for direction in (path, path[::-1]):
            order, layers = physical_round(direction, side, rng)
            gates.extend(effective_cx(order, layers, len(order) - 1)[0])
    return gates


@lru_cache(maxsize=None)
def local_edges(n):
    """Compact row-major n-site subgraph of a square nearest-neighbour grid."""
    width = int(np.ceil(np.sqrt(n)))
    return [
        (i, j)
        for i in range(n)
        for j in (i + 1, i + width)
        if j < n and (j == i + width or i // width == j // width)
    ]


def matching(n, rng):
    edges = local_edges(n)
    used = set()
    pairs = []
    for k in rng.permutation(len(edges)):
        a, b = edges[k]
        if a not in used and b not in used:
            used.update((a, b))
            pairs.append((a, b) if rng.integers(2) else (b, a))
    return pairs


def local_cx(n, depth, rng):
    return [gate for _ in range(depth) for gate in matching(n, rng)]


def local_diagonal_gates(n, rng, depth=32, routed=False):
    """A square-grid IQP control, optionally allowing SWAPs to mix logical bonds."""
    width = int(np.ceil(np.sqrt(n)))
    colors = [[] for _ in range(4)]
    for a, b in local_edges(n):
        row, col = divmod(a, width)
        colors[col % 2 if b == a + 1 else 2 + row % 2].append((a, b))
    operations = []
    for epoch in range(3):
        operations.extend(("z", a, a, rng.uniform(0, 2 * np.pi)) for a in range(n))
        if epoch < 2:
            for layer in range(depth // 2):
                # CP, SWAP, CP, SWAP restores the sites before changing bond color.
                color = ((epoch * (depth // 2) + layer) // 4) % 4
                pairs = matching(n, rng) if routed else colors[color]
                for a, b in pairs:
                    if layer % 2:
                        operations.append(("swap", a, b, 0.0))
                    else:
                        operations.append(("cp", a, b, rng.uniform(0, 2 * np.pi)))
    return operations


def collision_terms(n, model, rep, reroutes, control_depth, routed=False):
    """Build the effective Z polynomial on the final system register, Eq. (1)."""
    rng = np.random.default_rng([SEED, 3, n, model, rep])
    if model == 2:
        masks, angles = routed_phase_terms(
            n, local_diagonal_gates(n, rng, control_depth, routed)
        )
    else:
        if model == 0:
            side = int(np.ceil(np.sqrt(2 * n - 1)))
            blocks = [staircase(side, 2, rng, reroutes) for _ in range(2)]
        else:
            blocks = [local_cx(n, control_depth // 2, rng) for _ in range(2)]
        masks = np.concatenate([parity_masks(a) for a in z_architectures(n, blocks)])
        angles = rng.uniform(0, 2 * np.pi, len(masks))
    # A fixed shape keeps varying matching lengths from recompiling.
    cp_layers = 2 * ((control_depth // 2 + 1) // 2)
    capacity = 3 * n + cp_layers * (n // 2) * 3
    return np.pad(masks, (0, capacity - len(masks))), np.pad(
        angles, (0, capacity - len(angles))
    )


def mp_distance(eigenvalues):
    """Kolmogorov distance to the aspect-one Marchenko-Pastur distribution."""
    w = np.sort(eigenvalues)
    angle = np.arcsin(np.sqrt(np.clip(w, 0, 4)) / 2)
    cdf = (2 * angle + np.sin(2 * angle)) / np.pi
    grid_cdf = np.arange(1, len(w) + 1) / len(w)
    return float(max(np.max(grid_cdf - cdf), np.max(cdf - grid_cdf + 1 / len(w))))


def diagnostics(architecture, rng):
    n = len(architecture)
    signs = 2.0 * architecture - 1
    spectrum = np.linalg.eigvalsh(signs @ signs.T / n)
    k = min(32, n // 2)
    ranks = []
    for _ in range(64):
        sample = architecture[np.ix_(rng.choice(n, k, False), rng.choice(n, k, False))]
        ranks.append(gf2_rank(sample))
    i = rng.integers(n, size=256)
    j = (i + rng.integers(1, n, size=256)) % n
    return spectrum, {
        "mp_ks": mp_distance(spectrum),
        "largest_eigenvalue": float(spectrum[-1]),
        "fraction_above_four": float(np.mean(spectrum > 4)),
        "row_weight": float(architecture.sum(axis=1).mean() / n),
        "row_weight_sd": float(architecture.sum(axis=1).std() / np.sqrt(n / 4)),
        "column_weight_sd": float(architecture.sum(axis=0).std() / np.sqrt(n / 4)),
        "row_distance": float(np.mean(architecture[i] != architecture[j])),
        "column_distance": float(np.mean(architecture[:, i] != architecture[:, j])),
        "submatrix_order": k,
        "near_full_rank_fraction": float(np.mean(np.array(ranks) >= k - 2)),
    }


def spectra(side, trials, reroutes):
    n = (side * side + 1) // 2
    values, rows = [], []
    for model in range(2):
        repeated = []
        for rep in range(trials):
            rng = np.random.default_rng([SEED, 2, side, model, rep])
            gates = (
                staircase(side, 4, rng, reroutes)
                if model == 0
                else local_cx(n, 32, rng)
            )
            matrix = z_architectures(n, [gates])[0]
            eig, row = diagnostics(matrix, rng)
            repeated.append(eig)
            rows.append(
                {"model": MODELS[model], "sample": rep, "system_qubits": n, **row}
            )
        values.append(np.asarray(repeated))
    return values, rows


def collision_cell(n, model, first, stop, reroutes, control_depth=32, routed=False):
    for rep in range(first, stop):
        masks, angles = collision_terms(n, model, rep, reroutes, control_depth, routed)
        norm, chi = np.asarray(iqp_collision(n, masks, angles))
        ratio = chi * (2**n + 1) / 2
        yield {
            "n": n,
            "model": MODELS[model],
            "sample": rep,
            "norm": norm,
            "chi": chi,
            "ratio": ratio,
            "absolute_deviation": abs(ratio - 1),
        }


def setup():
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")


def collision_batch(task):
    return list(collision_cell(*task))


def collisions(sizes, reroutes, workers, control_depth, routed):
    tasks = [
        (n, model, first, min(first + 16, trials), reroutes, control_depth, routed)
        for model in range(len(MODELS))
        for n, trials in sizes[int(model != 0)].items()
        for first in range(0, trials, 16)
    ]
    if workers == 1:
        return [row for task in tasks for row in collision_batch(task)]
    with ProcessPoolExecutor(
        workers, mp_context=get_context("spawn"), initializer=setup
    ) as pool:
        return [row for batch in pool.map(collision_batch, tasks) for row in batch]


def table(rows):
    """Store named numeric and Unicode columns without pickling Python objects."""
    names = list(rows[0])
    columns = [[row[k] for row in rows] for k in names]
    return np.rec.fromarrays(columns, names=names)


def save_results(out, path, values, diag, records):
    np.savez_compressed(
        out / "samples.npz",
        path=path,
        md_spectra=values[0],
        cnot_spectra=values[1],
        architecture=table(diag),
        collisions=table(records),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    parser.add_argument(
        "--control-depth",
        type=int,
        choices=(16, 32),
        default=32,
        help="Total native two-qubit layers for the two local controls.",
    )
    parser.add_argument(
        "--routed-control",
        action="store_true",
        help="Resample the local matching at each CZ and SWAP layer.",
    )
    parser.add_argument(
        "--circuits-per-size",
        type=int,
        help="Use the same independent circuit count at every size.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="Independent batches (default: six, or one in test).",
    )
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    workers = (
        args.workers if args.workers is not None else (1 if args.scale == "test" else 6)
    )
    setup()
    scale = SCALES[args.scale]
    md_sizes, control_sizes = scale["md_sizes"], scale["control_sizes"]
    if (
        args.control_depth != 32
        or args.circuits_per_size is not None
        or args.routed_control
    ) and args.out is None:
        parser.error("select --out for a custom depth or circuit count")
    if args.circuits_per_size is not None:
        md_sizes = dict.fromkeys(md_sizes, args.circuits_per_size)
        control_sizes = dict.fromkeys(control_sizes, args.circuits_per_size)
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    path = hamiltonian_path(5, np.random.default_rng([SEED, 1]), scale["reroutes"])
    values, diag = spectra(scale["side"], scale["trials"], scale["reroutes"])
    print(
        f"Architecture diagnostics complete for {scale['side']} x {scale['side']}.",
        flush=True,
    )
    records = collisions(
        (md_sizes, control_sizes),
        scale["reroutes"],
        workers,
        args.control_depth,
        args.routed_control,
    )

    save_results(out, path, values, diag, records)
    figures.architecture(out / "result.png", path, values)
    figures.collision(out / "figure3b.png", records)
    print(f"Completed {args.scale} in {perf_counter()-start:.1f} s")


if __name__ == "__main__":
    main()
