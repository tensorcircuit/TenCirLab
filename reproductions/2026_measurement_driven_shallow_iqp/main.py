"""
Reproduction of "Measurement-Driven Quantum Advantages in Shallow Circuits"
Link: https://arxiv.org/abs/2505.04705

Description:
This script reproduces Figures 2(a,b) and 3(b) using TenCirLab components.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from scipy.stats import binom, ks_2samp

import figures
import grid_paths as grid
from iqp_models import SEED, collision_terms, local_cx
from tencirlab.iqp import iqp_probabilities, z_architectures
from tencirlab.reproduction_io import add_output_argument, output_directory

HERE = Path(__file__).resolve().parent
SCALES = {
    "test": (5, 2, 6, ({5: 4, 8: 4}, {6: 4, 9: 4})),
    "default": (
        41,
        8,
        2000,
        (
            dict.fromkeys((5, 8, 13, 18, 25), 1000),
            dict.fromkeys((6, 9, 12, 16, 20, 25), 1000),
        ),
    ),
}
MODELS = ("MD IQP", "Z + CNOT", "Z + CZ + SWAP")


def mp_distance(eigenvalues):
    """Kolmogorov distance to the aspect-one Marchenko-Pastur distribution."""
    w = np.sort(eigenvalues)
    angle = np.arcsin(np.sqrt(np.clip(w, 0, 4)) / 2)
    cdf = (2 * angle + np.sin(2 * angle)) / np.pi
    grid_cdf = np.arange(1, len(w) + 1) / len(w)
    return float(max(np.max(grid_cdf - cdf), np.max(cdf - grid_cdf + 1 / len(w))))


def gf2_rank(matrix):
    pivots = {}
    for row in np.packbits(matrix, axis=1, bitorder="little"):
        value = int.from_bytes(row.tobytes(), "little")
        while value:
            leading = value.bit_length() - 1
            if leading not in pivots:
                pivots[leading] = value
                break
            value ^= pivots[leading]
    return len(pivots)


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
                grid.staircase(side, 4, rng, reroutes)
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


def spectrum_comparison(spectra_values, published):
    edges = np.array(
        [float(p["left"]) for p in published] + [float(published[-1]["right"])]
    )
    columns = {}
    for model, values in zip(("md", "local"), spectra_values):
        histogram = np.histogram(values, bins=edges)[0]
        columns[model] = histogram / (histogram.sum() * np.diff(edges))
    comparisons = [
        {
            "left": edges[i],
            "right": edges[i + 1],
            "md_density": columns["md"][i],
            "local_density": columns["local"][i],
            "paper_md_density": float(z["md_density"]),
            "paper_local_density": float(z["local_density"]),
        }
        for i, z in enumerate(published)
    ]
    return edges, comparisons


@jax.jit
def collision_observables(probability):
    return jnp.stack((jnp.sum(probability), jnp.vdot(probability, probability)))


def collision_cell(n, model, first, stop, reroutes, control_depth=32, routed=False):
    for rep in range(first, stop):
        masks, angles = collision_terms(n, model, rep, reroutes, control_depth, routed)
        p = iqp_probabilities(n, masks, angles)
        norm, chi = np.asarray(collision_observables(p))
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


def summarize(rows, reference):
    """Paper median intervals and KS p-values assume independent visible markers."""
    groups = []
    for n in sorted({z["n"] for z in rows}):
        for name in MODELS:
            data = [z for z in rows if z["n"] == n and z["model"] == name]
            if not data:
                continue
            values = np.array([z["ratio"] for z in data])
            rng = np.random.default_rng([SEED, 4, n, MODELS.index(name)])
            boot = values[rng.integers(len(values), size=(4000, len(values)))].mean(
                axis=1
            )
            low, high = np.quantile(boot, [0.025, 0.975])
            deviation = np.abs(values - 1)
            visible = deviation[(deviation >= 3e-4) & (deviation <= 30)]
            published = np.sort(
                reference["deviation"][
                    (reference["n"] == n) & (reference["model"] == name)
                ]
            )
            paper_q = np.quantile(published, [0.25, 0.5, 0.75])
            k = int(binom.ppf(0.025, len(published), 0.5))
            quartiles = np.full(3, np.nan)
            median_interval = (np.nan, np.nan)
            distance = pvalue = np.nan
            if visible.size:
                quartiles = np.quantile(visible, [0.25, 0.5, 0.75])
                draws = rng.choice(visible, size=(4000, visible.size))
                median_interval = np.quantile(np.median(draws, axis=1), [0.025, 0.975])
                distance, pvalue = ks_2samp(visible, published)
            groups.append(
                {
                    "n": n,
                    "model": name,
                    "circuits": len(values),
                    "mean_ratio": values.mean(),
                    "mean_low95": low,
                    "mean_high95": high,
                    "median_absolute_deviation": np.median(deviation),
                    "visible_circuits": len(visible),
                    "visible_q25": quartiles[0],
                    "visible_median": quartiles[1],
                    "visible_q75": quartiles[2],
                    "visible_median_low95": median_interval[0],
                    "visible_median_high95": median_interval[1],
                    "paper_visible_count": len(published),
                    "paper_visible_q25": paper_q[0],
                    "paper_visible_median": paper_q[1],
                    "paper_visible_q75": paper_q[2],
                    "paper_median_low95": published[k - 1],
                    "paper_median_high95": published[-k],
                    "visible_ks": distance,
                    "visible_ks_p": pvalue,
                    "max_norm_error": max(abs(z["norm"] - 1) for z in data),
                }
            )
    return groups


def save_results(out, path, values, diag, records, reference, binned):
    np.savez_compressed(
        out / "samples.npz",
        path=path,
        md_spectra=values[0],
        cnot_spectra=values[1],
        architecture=table(diag),
        spectrum_bins=table(binned),
        collisions=table(records),
        collision_summary=table(summarize(records, reference)),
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
    side, trials, reroutes, sizes = SCALES[args.scale]
    if (
        args.control_depth != 32
        or args.circuits_per_size is not None
        or args.routed_control
    ) and args.out is None:
        parser.error("select --out for a custom depth or circuit count")
    if args.circuits_per_size is not None:
        sizes = tuple(dict.fromkeys(group, args.circuits_per_size) for group in sizes)
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    path = grid.hamiltonian_path(5, np.random.default_rng([SEED, 1]), reroutes)
    values, diag = spectra(side, trials, reroutes)
    with np.load(HERE / "reference" / "paper.npz", allow_pickle=False) as paper:
        reference = paper["markers"]
        edges, binned = spectrum_comparison(values, paper["spectrum_bins"])
    print(f"Architecture diagnostics complete for {side} x {side}.", flush=True)
    records = collisions(
        sizes, reroutes, workers, args.control_depth, args.routed_control
    )

    save_results(out, path, values, diag, records, reference, binned)
    figures.architecture(out / "result.png", path, values, edges)
    figures.collision(out / "figure3b.png", records)
    print(f"Completed {args.scale} in {perf_counter()-start:.1f} s")


if __name__ == "__main__":
    main()
