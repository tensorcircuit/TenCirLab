"""
Reproduction of
"Ensemble Phase Transitions in Measurement-Unitary Hybrid Quantum Circuits"
Link: https://arxiv.org/abs/2611.17322

Description:
This script reproduces Figures 2–4 using TenCirLab components.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
from multiprocessing import get_context
from statistics import NormalDist
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, xlogy  # pylint: disable=no-name-in-module
from scipy.stats import chi2
import tensorcircuit as tc

import figures
from tencirlab.measurement_instruments import (
    conditional_fourth_moments,
    fourth_moment_bounds,
    measurement_routes,
)
from tencirlab.monitored_circuits import (
    clifford_probe_axis,
    evolve,
    two_qubit_cliffords,
)
from tencirlab.projected_ensembles import projected_moment
from tencirlab.random_circuits import haar_gates
from tencirlab._reproduction_io import add_output_argument, output_directory

SEED = 261117322
CLIFFORD_RATES = (
    0.0,
    0.08,
    0.12,
    0.14,
    0.15,
    0.155,
    0.16,
    0.162,
    0.166,
    0.17,
    0.18,
    0.20,
    0.24,
    0.30,
    0.40,
)
HAAR_RATES = (
    0.02,
    0.04,
    0.08,
    0.10,
    0.12,
    0.14,
    0.16,
    0.18,
    0.20,
    0.24,
    0.30,
    0.40,
    0.50,
)
SIZE_RATES = (0.02, 0.10, 0.20, 0.30)
OTHER_HAAR_RATES = tuple(r for r in HAAR_RATES if r not in SIZE_RATES)
LOW_SIZE_RATES = (0.02, 0.10, 0.20)
FIELDS = (
    "n",
    "r",
    "observable",
    "circuits",
    "histories_per_circuit",
    "value",
    "sem",
    "lower95",
    "upper95",
    "sampled_histories",
    "exact_circuits",
    "dual",
    "radial",
)
SCALES = {
    "test": {
        "clifford_sizes": {6: 4, 8: 4},
        "clifford_rates": (0.0, 0.14, 0.15, 0.16, 0.17, 0.18, 0.4),
        "clifford_boost": {},
        "fit_windows": (),
        "te_2a_sizes": (4, 6),
        "te_2b_sizes": (4, 6),
        "te": {n: ((4, 8, (0.0, 0.02, 0.1, 0.16, 0.2, 0.3, 1.0)),) for n in (4, 6)},
        "pe": {n: (4, (0.02, 0.1, 0.16, 0.2, 0.3)) for n in (4, 6)},
        "bootstrap_repeats": 128,
        "workers": 1,
    },
    "cpu": {
        "clifford_sizes": {32: 192, 64: 144, 128: 96, 256: 48, 512: 24},
        "clifford_rates": CLIFFORD_RATES,
        "clifford_boost": {256: 128, 512: 96},
        "fit_windows": ((32, (0.15, 0.17)), (64, (0.15, 0.17)), (32, (0.14, 0.18))),
        "te_2a_sizes": (8, 10, 12, 14),
        "te_2b_sizes": (8, 10, 12, 14),
        "te": {
            8: ((16, 128, (0.0, *HAAR_RATES)),),
            10: ((16, 128, (0.0, *HAAR_RATES)),),
            12: ((16, 256, (0.0, *HAAR_RATES)),),
            14: ((16, 128, SIZE_RATES),),
        },
        "pe": {
            12: (128, HAAR_RATES),
            14: (128, HAAR_RATES),
            16: (32, HAAR_RATES),
            18: (24, SIZE_RATES),
        },
        "bootstrap_repeats": 4000,
        "workers": 8,
    },
}
SCALES["default"] = {
    **SCALES["cpu"],
    "te_2b_sizes": tuple(range(12, 21)),
    "te": {
        8: ((16, 128, (0.0, *HAAR_RATES)),),
        10: ((16, 128, (0.0, *HAAR_RATES)),),
        12: (
            (16, 256, (0.0, *OTHER_HAAR_RATES)),
            (64, 32, LOW_SIZE_RATES),
            (12, 1024, (0.30,)),
        ),
        **{n: ((64, 32, LOW_SIZE_RATES), (12, 1024, (0.30,))) for n in range(13, 21)},
    },
}
SCALES["paper"] = SCALES["default"]


def setup():
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    jax.config.update("jax_enable_x64", True)


def make_row(n, rate, obs, circuits, hpc, value, lo, hi, **extra):
    return {
        "n": int(n),
        "r": float(rate),
        "observable": obs,
        "circuits": int(circuits),
        "histories_per_circuit": int(hpc),
        "value": float(value),
        "lower95": float(lo),
        "upper95": float(hi),
        **extra,
    }


def clifford_circuit(n, rate, index, early=True):
    rng = np.random.default_rng([SEED, 3, n, round(1000 * rate), index])
    gates = two_qubit_cliffords()
    draws = rng.integers(len(gates), size=(3 * n, n // 2))
    measured = rng.random((2 * n, n)) < rate
    circuit = tc.StabilizerCircuit(n + 1)
    circuit.h(0)  # pylint: disable=no-member
    circuit.cnot(0, 1)  # pylint: disable=no-member
    return clifford_probe_axis(circuit, draws, measured, gates, early)


def clifford_distances(q):
    """Exact distances from the pooled Clifford probe moment (Appendix A)."""
    q = np.asarray(q)
    return (
        q / 2,
        (1 - q) / 2,
        np.maximum(0.1 + 5 * q / 16, 11 * q / 16),
        11 * (1 - q) / 16,
    )


def clifford_block(job):
    n, rate, start, stop = job
    return (
        n,
        rate,
        np.bincount(
            [clifford_circuit(n, rate, i) for i in range(start, stop)], minlength=4
        ),
    )


def run_clifford(cfg, workers):
    counts = defaultdict(lambda: np.zeros(4, dtype=int))
    jobs = []
    for n, base_count in cfg["clifford_sizes"].items():
        for rate in cfg["clifford_rates"]:
            if rate == 0:
                total = 1
            elif 0.14 <= rate <= 0.18 and n in cfg["clifford_boost"]:
                total = cfg["clifford_boost"][n]
            else:
                total = base_count
            jobs.extend((n, rate, i, min(i + 8, total)) for i in range(0, total, 8))
    if workers == 1:
        for job in jobs:
            n, rate, hist = clifford_block(job)
            counts[n, rate] += hist
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn")
        ) as pool:
            for n, rate, hist in pool.map(clifford_block, jobs, chunksize=1):
                counts[n, rate] += hist
    return counts


def wilson(success, n):
    z = NormalDist().inv_cdf(0.975)
    q = success / n
    den = 1 + z * z / n
    center = (q + z * z / (2 * n)) / den
    width = z * np.sqrt(q * (1 - q) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - width), min(1.0, center + width)


def clifford_fit(counts, min_size, window):
    """Binomial finite-size scaling fit for the Clifford purification transition."""
    ns, rs, mixed, totals = np.array(
        [
            (n, r, h[0], h.sum())
            for (n, r), h in counts.items()
            if n >= min_size and window[0] <= r <= window[1]
        ]
    ).T
    logn = np.log(ns / 64)

    def model(par):
        shift, log_slope, rc, log_nu = par
        nu = np.exp(log_nu)
        slope = np.exp(log_slope + logn / nu)
        offset = (rs - rc) * slope
        return (
            shift - offset,
            np.array([np.ones_like(rs), -offset, slope, offset * logn / nu]).T,
        )

    def objective(par):
        z, jac = model(par)
        return np.sum(totals * np.logaddexp(0, z) - mixed * z), jac.T @ (
            totals * expit(z) - mixed
        )

    fit = minimize(
        objective,
        [0, np.log(80), np.median(rs), 0.0],
        jac=True,
        method="L-BFGS-B",
        bounds=[(-8, 8), (0, 8), (0.10, 0.22), (np.log(0.4), np.log(4.0))],
        options={"ftol": 1e-13, "gtol": 1e-7},
    )
    assert fit.success, fit.message
    z, jac = model(fit.x)
    p = expit(z)
    errors = np.sqrt(
        np.diag(np.linalg.inv(jac.T @ ((totals * p * (1 - p))[:, None] * jac)))
    )
    saturated = -np.sum(
        xlogy(mixed, mixed / totals) + xlogy(totals - mixed, 1 - mixed / totals)
    )
    deviance = 2 * (fit.fun - saturated)
    dof = len(rs) - len(fit.x)
    rc, lognu = fit.x[2:]
    return {
        "minimum_n": min_size,
        "r_window": list(window),
        "rc": float(rc),
        "nu": float(np.exp(lognu)),
        "q_at_rc": float(expit(fit.x[0])),
        "rc_95": [float(rc - 1.96 * errors[2]), float(rc + 1.96 * errors[2])],
        "nu_95": np.exp([lognu - 1.96 * errors[3], lognu + 1.96 * errors[3]]).tolist(),
        "deviance": float(deviance),
        "dof": int(dof),
        "goodness_of_fit_p": float(chi2.sf(deviance, dof)),
    }


def summarize_clifford(counts, fit_windows):
    rows = []
    for (n, rate), hist in sorted(counts.items()):
        total = int(hist.sum())
        q = hist[0] / total
        lo, hi = wilson(hist[0], total) if rate else (1.0, 1.0)
        rows.append(make_row(n, rate, "q", total, 1, q, lo, hi))
        for name, val, l_val, h_val in zip(
            ("h3", "i3", "h4", "i4"),
            clifford_distances(q),
            clifford_distances(lo),
            clifford_distances(hi),
        ):
            rows.append(
                make_row(
                    n, rate, name, total, 1, val, min(l_val, h_val), max(l_val, h_val)
                )
            )
    details = {}
    if fit_windows:
        pole_counts = sum(hist for (_, r), hist in counts.items() if r >= 0.3)
        details["clifford_high_rate_counts_mixed_xyz"] = pole_counts.tolist()
        details["clifford_scaling_fits"] = [
            clifford_fit(counts, min_n, window) for min_n, window in fit_windows
        ]
    return rows, details


def haar_inputs(n, rate, index, stream):
    tag = round(1000 * rate)
    key = jax.random.fold_in(jax.random.key(SEED), stream)
    for part in (n, tag, index):
        key = jax.random.fold_in(key, part)
    gates = haar_gates(key, (3 * n, n // 2), jnp.complex128)
    mask_key, history_key = np.random.SeedSequence([SEED, stream, n, tag, index]).spawn(
        2
    )
    sites = np.random.default_rng(mask_key).random((2 * n, n)) < rate
    masks = (sites @ (1 << np.arange(n - 1, -1, -1))).astype(np.int32)
    return gates, masks, np.random.default_rng(history_key)


@lru_cache(maxsize=None)
def kernels(n):
    initial = (
        jnp.zeros((2, 1 << n), dtype=jnp.complex128)
        .at[0, 0]
        .set(2**-0.5)
        .at[1, 1 << (n - 1)]
        .set(2**-0.5)
    )

    @jax.jit
    def prepare(gates):
        return evolve(initial, gates)

    @jax.jit
    def history(state, gates, masks, uniforms):
        return evolve(state, gates, masks, uniforms, n % 2)

    @jax.jit
    def pe_distance(state, gates, masks, uniforms):
        delta = (
            projected_moment(history(state, gates, masks, uniforms), 4) - jnp.eye(5) / 5
        )
        return jnp.sum(jnp.abs(jnp.linalg.eigvalsh(delta))) / 2

    return prepare, pe_distance, history


def te_circuit(n, rate, index, histories, batch_size):
    gates, masks, rng = haar_inputs(n, rate, index, 2)
    if not np.any(masks):
        zero = jnp.zeros((1, 31), dtype=jnp.float64)
        bounds = jax.device_get(fourth_moment_bounds(zero, zero, exact=True))
        return 0, 1, bounds
    state = kernels(n)[0](gates[:n])
    routes = measurement_routes(n, masks)
    batch = min(batch_size, max(1, histories // 2))
    direct, conditional, weights = [], [], []
    for first in range(0, histories, batch):
        count = min(batch, histories - first)
        uniforms = rng.random((len(masks), (n + 4) // 5, count))
        d, c = conditional_fourth_moments(state, gates[n:], routes, uniforms, n % 2)
        direct.append(d)
        conditional.append(c)
        weights.append(count)
    bounds = jax.device_get(
        fourth_moment_bounds(
            jnp.stack(direct),
            jnp.stack(conditional),
            weights=jnp.asarray(weights, dtype=jnp.float64),
        )
    )
    return histories, 0, bounds


def pe_circuit(n, rate, index):
    prepare, pe_distance, _ = kernels(n)
    gates, masks, rng = haar_inputs(n, rate, index, 4)
    return float(pe_distance(prepare(gates[:n]), gates[n:], masks, rng.random(2 * n)))


def bootstrap_bounds(triples, rng, repeats):
    mean = triples.mean(axis=0)
    if len(triples) == 1:
        return (*mean, 0.0, mean[1], mean[0])
    boot = triples[rng.integers(0, len(triples), size=(repeats, len(triples)))].mean(
        axis=1
    )
    tail = 0.05 / 3
    lo = max(
        0.0, float(np.quantile(boot[:, 1], tail)), float(np.quantile(boot[:, 2], tail))
    )
    hi = max(0.0, float(np.quantile(boot[:, 0], 1 - tail)))
    return *mean, float(boot[:, 0].std(ddof=1)), lo, hi


def run_haar_te(grid, batch_size, repeats):
    rows, triples_by_key = [], {}
    for n, specs in grid.items():
        t0 = perf_counter()
        rate_count = 0
        for circuits, histories, rates in specs:
            rate_count += len(rates)
            for rate in rates:
                count = 1 if rate == 0 else circuits
                per_circuit = 1 if rate == 0 else histories
                results = [
                    te_circuit(n, rate, i, per_circuit, batch_size)
                    for i in range(count)
                ]
                sampled = sum(u for u, _, _ in results)
                exact = sum(e for _, e, _ in results)
                for key, obs in (("haar", "te_h"), ("identity", "te_i")):
                    triples = np.array([bounds[key] for _, _, bounds in results])
                    triples_by_key[(n, rate, obs)] = triples
                    rng = np.random.default_rng([SEED, 76, n, round(1000 * rate)])
                    val, dual, radial, se, lo, hi = bootstrap_bounds(
                        triples, rng, repeats
                    )
                    rows.append(
                        make_row(
                            n,
                            rate,
                            obs,
                            count,
                            per_circuit,
                            val,
                            lo,
                            hi,
                            sem=se,
                            sampled_histories=sampled,
                            exact_circuits=exact,
                            dual=dual,
                            radial=radial,
                        )
                    )
        print(f"te N={n} ({rate_count} rates): {perf_counter() - t0:.1f} s", flush=True)
    return rows, triples_by_key


def run_haar_pe(grid):
    rows = []
    for n, (circuits, rates) in grid.items():
        t0 = perf_counter()
        for rate in rates:
            vals = np.array([pe_circuit(n, rate, i) for i in range(circuits)])
            avg = float(vals.mean())
            se = float(vals.std(ddof=1) / np.sqrt(circuits)) if circuits > 1 else 0.0
            rows.append(
                make_row(
                    n,
                    rate,
                    "pe_h",
                    circuits,
                    1,
                    avg,
                    avg - 1.96 * se,
                    avg + 1.96 * se,
                    sem=se,
                )
            )
        print(f"pe N={n} ({len(rates)} rates): {perf_counter() - t0:.1f} s", flush=True)
    return rows


def fit_size_slopes(rows, triples_by_key, sizes, repeats, rates=SIZE_RATES):
    slopes = []
    size_set = set(sizes)
    for rate in rates:
        obs = "te_i" if rate < 0.168 else "te_h"
        pts = sorted(
            (r["n"], r["value"])
            for r in rows
            if r["observable"] == obs
            and r["r"] == rate
            and r["n"] in size_set
            and r["value"] > 0
        )
        if len(pts) < 2:
            continue
        ns = np.array([p[0] for p in pts], dtype=float)
        vals = np.array([p[1] for p in pts], dtype=float)
        slope, intercept = np.polyfit(ns, np.log(vals), 1)
        rng = np.random.default_rng([SEED, 88, round(1000 * rate)])
        boot_vals = np.empty((repeats, len(pts)))
        for col, n in enumerate(ns.astype(int)):
            samples = triples_by_key[(n, rate, obs)][:, 0]
            draws = rng.integers(len(samples), size=(repeats, len(samples)))
            boot_vals[:, col] = samples[draws].mean(axis=1)
        centered_n = ns - ns.mean()
        valid = boot_vals[np.all(boot_vals > 0, axis=1)]
        boot_slopes = -np.mean(np.log(valid) * centered_n, axis=1) / np.mean(
            centered_n**2
        )
        lo, hi = (
            np.quantile(boot_slopes, [0.025, 0.975])
            if len(boot_slopes) >= 2
            else (-slope, -slope)
        )
        slopes.append(
            {
                "r": float(rate),
                "observable": obs,
                "sizes": [int(n) for n in ns],
                "log_intercept": float(intercept),
                "slope": float(-slope),
                "slope_se": (
                    float(boot_slopes.std(ddof=1)) if len(boot_slopes) >= 2 else 0.0
                ),
                "slope_low95": float(lo),
                "slope_high95": float(hi),
            }
        )
    return slopes


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scale",
        choices=SCALES,
        default="default",
        help="The default uses the full published grid. Use cpu for a reduced run.",
    )
    add_output_argument(parser)
    parser.add_argument(
        "--workers", type=int, help="Number of independent Clifford workers."
    )
    parser.add_argument(
        "--batch", type=int, default=16, help="Born histories per JAX batch."
    )
    args = parser.parse_args(argv)
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    return args, out


def main():
    args, out = parse_args()
    out.mkdir(parents=True, exist_ok=True)
    cfg = SCALES[args.scale]
    setup()

    elapsed = {}
    t_total = perf_counter()
    t0 = perf_counter()
    counts = run_clifford(cfg, args.workers or cfg["workers"])
    elapsed["clifford"] = perf_counter() - t0
    print(f"Clifford scan complete in {elapsed['clifford']:.1f} s", flush=True)

    clifford_rows, summary = summarize_clifford(counts, cfg["fit_windows"])
    t0 = perf_counter()
    te_rows, te_triples = run_haar_te(cfg["te"], args.batch, cfg["bootstrap_repeats"])
    elapsed["haar_te"] = perf_counter() - t0
    t0 = perf_counter()
    pe_rows = run_haar_pe(cfg["pe"])
    elapsed["haar_pe"] = perf_counter() - t0
    elapsed["total"] = perf_counter() - t_total

    rows = [*te_rows, *pe_rows, *clifford_rows]
    slopes = fit_size_slopes(
        te_rows, te_triples, cfg["te_2b_sizes"], cfg["bootstrap_repeats"]
    )
    summary.update(
        {
            "scale": args.scale,
            "seed": SEED,
            "te_size_slopes": slopes,
            "elapsed_seconds": elapsed,
        }
    )
    with (out / "estimates.csv").open("w", newline="") as dest:
        writer = csv.DictWriter(
            dest, fieldnames=FIELDS, restval="", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    figures.plot(
        out,
        rows,
        slopes,
        sorted(cfg["te_2a_sizes"]),
        sorted(cfg["te_2b_sizes"]),
        sorted(cfg["clifford_sizes"]),
        sorted(cfg["pe"]),
    )


if __name__ == "__main__":
    main()
