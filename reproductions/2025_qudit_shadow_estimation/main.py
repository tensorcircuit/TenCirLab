"""
Reproduction of "Qudit Shadow Estimation Based on the Clifford Group and the Power
of a Single Magic Gate"
Link: https://arxiv.org/abs/2410.13572

Description:
This script reproduces Figures 1, 3, 4, 5, and 6 using TenCirLab components.
"""

import argparse
from functools import partial
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

import figures
from tencirlab import brickwork_mps, qudit_shadows as qs
from tencirlab._reproduction_io import add_output_argument, output_directory

jax.config.update("jax_enable_x64", True)
tc.set_backend("jax")
tc.set_dtype("complex128")

ALL_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19]

SCALES = {
    "test": {
        "f1_ns": [1, 2, 3, 5, 10, 25, 50],
        "f3_sizes": (6, 12),
        "f3_corr": 8000,
        "f3_grid": (1000, 5, 10, 1000),  # step, n_steps, runs, block
        "f4_primes": [2, 3, 5, 7],
        "f4_cfg": (20, 500, 4, 10, 2000),  # n, step, n_steps, runs, block
        "f5_primes": [3, 5, 7],
        "f5_m": 24,
        "f6_primes": [3, 5],
        "f6_ps": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        "f6_cfg": (20, 1000, 12, 2000),  # n, shots, runs, block
    },
    "default": {
        "f1_ns": [1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 35, 40, 45, 50],
        "f3_sizes": (10, 50),
        "f3_corr": 100000,
        "f3_grid": (10000, 10, 100, 5000),
        "f4_primes": ALL_PRIMES,
        "f4_cfg": (100, 1000, 10, 100, 4096),
        "f5_primes": [3, 5, 7, 11, 13, 17],
        "f5_m": 2000,
        "f6_primes": [3, 5, 7],
        "f6_ps": [round(0.1 * i, 1) for i in range(11)],
        "f6_cfg": (100, 5000, 100, 8192),
    },
}


def aklt_bond_and_mps(n_sites: int):
    """Build spin-1 Sz, AKLT bond projector Eq. (14), and pure |+x, +y> open MPS."""
    inv_r2 = 1.0 / np.sqrt(2.0)
    sx = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.complex128) * inv_r2
    sy = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], dtype=np.complex128) * inv_r2
    sz = np.diag([1.0, 0.0, -1.0]).astype(np.complex128)
    sd = np.kron(sx, sx) + np.kron(sy, sy) + np.kron(sz, sz)
    h_bond = 0.5 * (sd + (sd @ sd) / 3.0 + (2.0 / 3.0) * np.eye(9))

    sp = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    sm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    sig_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    a2, a1 = np.sqrt(2.0 / 3.0), -np.sqrt(1.0 / 3.0)
    bulk = np.stack([a2 * sp, a1 * sig_z, -a2 * sm], axis=1)
    left = np.array([[1.0, 1.0]], dtype=np.complex128) * inv_r2
    right = np.array([[1.0], [1.0j]], dtype=np.complex128) * inv_r2
    raw = [jnp.asarray(np.einsum("al,ldr->adr", left, bulk))]
    raw.extend(jnp.asarray(bulk) for _ in range(n_sites - 2))
    raw.append(jnp.asarray(np.einsum("ldr,rb->ldb", bulk, right)))
    rc = tc.MPSCircuit(n_sites, dim=3, tensors=raw, center_position=None).get_tensors()
    return sz, h_bond, rc


def run_figure1(cfg):
    ns = cfg["f1_ns"]
    out = {
        "fig1_primes": np.asarray(ALL_PRIMES, dtype=np.int32),
        "fig1_ns": np.asarray(ns, dtype=np.int32),
    }
    for k in (0, 1, 2):
        out[f"fig1_sn_k{k}"] = np.array(
            [
                [
                    qs.stabilizer_projector_shadow_norm(d, n, k) if k <= n else np.nan
                    for n in ns
                ]
                for d in ALL_PRIMES
            ]
        )
    return out


@partial(jax.jit, static_argnames=("n_runs", "shots_per_step", "n_steps", "block_size"))
def _estimate_nn_energy_runs(
    padded_rc_mps,
    mub_unitaries,
    bond_table,
    key,
    n_runs,
    shots_per_step,
    n_steps,
    block_size,
):
    """Stream cumulative nearest-neighbor AKLT energy shadow estimates."""
    bond_real = jnp.real(bond_table)
    blocks_per_step = shots_per_step // block_size
    counts = shots_per_step * jnp.arange(1, n_steps + 1, dtype=jnp.float64)

    def run_one(run_key):
        def step_fn(cum_sum, s_key):
            def blk_fn(acc, b_key):
                bases, out = qs.sample_local_mub_mps(
                    padded_rc_mps,
                    mub_unitaries,
                    b_key,
                    shots=block_size,
                    block_size=block_size,
                )
                vals = bond_real[bases[:, :-1], out[:, :-1], bases[:, 1:], out[:, 1:]]
                return acc + jnp.sum(vals), None

            delta, _ = jax.lax.scan(
                blk_fn, jnp.float64(0.0), jax.random.split(s_key, blocks_per_step)
            )
            new_sum = cum_sum + delta
            return new_sum, new_sum

        _, cum_sums = jax.lax.scan(
            step_fn, jnp.float64(0.0), jax.random.split(run_key, n_steps)
        )
        return cum_sums / counts

    return jax.lax.map(run_one, jax.random.split(key, n_runs))


def run_figure3(cfg, key):
    n_sm, n_lg = cfg["f3_sizes"]
    step, n_steps, runs, blk = cfg["f3_grid"]
    sz, h_bond, rc_sm = aklt_bond_and_mps(n_sm)
    _, _, rc_lg = aklt_bond_and_mps(n_lg)
    mubs = qs.qudit_mub_unitaries(3)
    sz_tbl = np.real(np.asarray(qs.local_shadow_lookup_1site(jnp.asarray(sz), mubs)))
    bond_tbl = qs.local_shadow_lookup_2site(jnp.asarray(h_bond), mubs)

    mps_c = tc.MPSCircuit(n_sm, dim=3, tensors=tuple(rc_sm), center_position=0)
    h_gate = tc.gates.Gate(jnp.asarray(h_bond).reshape(3, 3, 3, 3))
    sz_gate = tc.gates.Gate(jnp.asarray(sz))
    exact_e = sum(
        float(np.real(mps_c.expectation((h_gate, [j, j + 1])))) for j in range(n_sm - 1)
    )
    sites = np.arange(1, n_sm, dtype=np.int32)
    corr_mps = np.array(
        [
            float(np.real(mps_c.expectation((sz_gate, [0]), (sz_gate, [int(i)]))))
            for i in sites
        ]
    )
    corr_true = (4.0 / 3.0) * ((-3.0) ** (-sites.astype(np.float64)))

    k_corr, k_es, k_el = jax.random.split(key, 3)
    pad_sm = brickwork_mps.pad_mps(rc_sm, 2)
    pad_lg = brickwork_mps.pad_mps(rc_lg, 2)
    n_corr = cfg["f3_corr"]
    bases, outcomes = qs.sample_local_mub_mps(
        pad_sm, mubs, k_corr, shots=n_corr, block_size=min(10000, n_corr)
    )
    bases.block_until_ready()
    sz_vals = sz_tbl[np.asarray(bases), np.asarray(outcomes)]
    prods = sz_vals[:, 0:1] * sz_vals[:, 1:]

    e_sm = _estimate_nn_energy_runs(
        pad_sm, mubs, bond_tbl, k_es, runs, step, n_steps, blk
    )
    e_sm.block_until_ready()
    e_lg = _estimate_nn_energy_runs(
        pad_lg, mubs, bond_tbl, k_el, runs, step, n_steps, blk
    )
    e_lg.block_until_ready()
    return {
        "fig3_n_small": np.int32(n_sm),
        "fig3_n_large": np.int32(n_lg),
        "fig3_sites": sites,
        "fig3_corr_true": corr_true,
        "fig3_corr_mps": corr_mps,
        "fig3_corr_est": np.mean(prods, axis=0),
        "fig3_corr_se": np.std(prods, axis=0, ddof=1) / np.sqrt(n_corr),
        "fig3_exact_energy_small": np.float64(exact_e),
        "fig3_energy_ns": (step * np.arange(1, n_steps + 1)).astype(np.int64),
        "fig3_mse_small": np.mean(np.asarray(e_sm) ** 2, axis=0),
        "fig3_mse_large": np.mean(np.asarray(e_lg) ** 2, axis=0),
    }


def run_figure4(cfg, key):
    primes = cfg["f4_primes"]
    n, step, n_steps, runs, blk = cfg["f4_cfg"]
    total = runs * step * n_steps
    counts = step * np.arange(1, n_steps + 1, dtype=np.float64)
    inv_mse = np.zeros((2, 3, len(primes), n_steps), dtype=np.float64)
    mean_f = np.zeros((2, 3, len(primes)), dtype=np.float64)
    keys = iter(jax.random.split(key, 6 * len(primes)))
    for t1 in (0, 1):
        for k in (0, 1, 2):
            for i, d in enumerate(primes):
                est = qs.sample_global_fidelity_shots(
                    d, n, k, t1, 0.0, next(keys), total, block_size=blk
                )
                est.block_until_ready()
                arr = np.asarray(est).reshape(runs, n_steps, step)
                cum = np.cumsum(np.sum(arr, axis=2), axis=1) / counts[None, :]
                inv_mse[t1, k, i] = 1.0 / np.mean((cum - 1.0) ** 2, axis=0)
                mean_f[t1, k, i] = float(np.mean(cum[:, -1]))
    return {
        "fig4_primes": np.asarray(primes, dtype=np.int32),
        "fig4_n": np.int32(n),
        "fig4_sample_grid": counts.astype(np.int64),
        "fig4_inv_mse": inv_mse,
        "fig4_mean_f": mean_f,
    }


def run_figure5(cfg, rng):
    primes, m = cfg["f5_primes"], cfg["f5_m"]
    dense_sn = np.zeros((len(primes), 3, m))
    diag_sn = np.zeros((len(primes), 3, m))
    diag_g_sn = np.zeros((len(primes), 3, m))
    dense_op2 = np.zeros((len(primes), m))
    diag_op2 = np.zeros((len(primes), m))
    for i, d in enumerate(primes):
        dim = d * d
        plan = qs.prepare_shadow_norm_plan(d, 2)
        khats = jnp.asarray(
            [qs.clifford_orbit_kappa_hat(d, 2, n_magic=k)[1] for k in (0, 1, 2)]
        )
        # (a) GUE traceless Hermitian two-qudit ops, ||O||_2 = 1 (chunked for low RSS)
        for s0 in range(0, m, 200):
            s1 = min(s0 + 200, m)
            a = rng.standard_normal((s1 - s0, dim, dim)) + 1j * rng.standard_normal(
                (s1 - s0, dim, dim)
            )
            h = a + np.swapaxes(a.conj(), -1, -2)
            h -= (np.trace(h, axis1=-2, axis2=-1).real / dim)[:, None, None] * np.eye(
                dim
            )
            h /= np.linalg.norm(h, axis=(-2, -1), keepdims=True)
            dense_op2[i, s0:s1] = np.max(np.abs(np.linalg.eigvalsh(h)), axis=-1) ** 2
            res = qs.shadow_norm_dense_batch(jnp.asarray(h), khats, plan)
            dense_sn[i, :, s0:s1] = np.asarray(res.block_until_ready())

        # (b) Random nontrivial diagonal projectors (rank ~ Unif{1..D-1}) + Gaussian ref
        proj = np.zeros((m, dim))
        for row, rk in enumerate(rng.integers(1, dim, size=m)):
            proj[row, rng.choice(dim, int(rk), replace=False)] = 1.0
        proj -= proj.mean(axis=1, keepdims=True)
        proj /= np.linalg.norm(proj, axis=1, keepdims=True)
        diag_op2[i] = np.max(np.abs(proj), axis=1) ** 2
        rp = qs.shadow_norm_diagonal_batch(
            jnp.asarray(proj, dtype=jnp.complex128), khats, plan
        )
        rp.block_until_ready()
        diag_sn[i] = np.asarray(rp)

        gd = rng.standard_normal((m, dim))
        gd = (gd - gd.mean(axis=1, keepdims=True)) / np.linalg.norm(
            gd - gd.mean(axis=1, keepdims=True), axis=1, keepdims=True
        )
        rg = qs.shadow_norm_diagonal_batch(
            jnp.asarray(gd, dtype=jnp.complex128), khats, plan
        )
        rg.block_until_ready()
        diag_g_sn[i] = np.asarray(rg)
    return {
        "fig5_primes": np.asarray(primes, dtype=np.int32),
        "fig5_dense": dense_sn,
        "fig5_diag": diag_sn,
        "fig5_diag_gauss": diag_g_sn,
        "fig5_dense_op2": dense_op2,
        "fig5_diag_op2": diag_op2,
    }


def run_figure6(cfg, key):
    primes, ps = cfg["f6_primes"], cfg["f6_ps"]
    n, shots, runs, blk = cfg["f6_cfg"]
    mean_f = np.zeros((len(primes), 3, len(ps)))
    sd_f = np.zeros((len(primes), 3, len(ps)))
    keys = iter(jax.random.split(key, 3 * len(primes) * len(ps)))
    for i, d in enumerate(primes):
        for k in (0, 1, 2):
            for j, p_val in enumerate(ps):
                est = qs.sample_global_fidelity_shots(
                    d, n, k, 0, p_val, next(keys), runs * shots, block_size=blk
                )
                est.block_until_ready()
                rmeans = np.mean(np.asarray(est).reshape(runs, shots), axis=1)
                mean_f[i, k, j] = float(np.mean(rmeans))
                sd_f[i, k, j] = float(np.std(rmeans, ddof=1))
    return {
        "fig6_primes": np.asarray(primes, dtype=np.int32),
        "fig6_n": np.int32(n),
        "fig6_ps": np.asarray(ps, dtype=np.float64),
        "fig6_shots": np.int32(shots),
        "fig6_runs": np.int32(runs),
        "fig6_mean_f": mean_f,
        "fig6_sd_f": sd_f,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=sorted(SCALES), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out_dir = output_directory(parser, __file__, args.out, scale=args.scale)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = SCALES[args.scale]

    t_all = time.perf_counter()
    rng = np.random.default_rng(20250425)
    k3, k4, k6 = jax.random.split(jax.random.PRNGKey(20250425), 3)
    runners = [
        ("figure1", lambda: run_figure1(cfg)),
        ("figure3", lambda: run_figure3(cfg, k3)),
        ("figure4", lambda: run_figure4(cfg, k4)),
        ("figure5", lambda: run_figure5(cfg, rng)),
        ("figure6", lambda: run_figure6(cfg, k6)),
    ]
    data, timings = {"scale": np.array(args.scale)}, {}
    for name, fn in runners:
        t0 = time.perf_counter()
        data.update(fn())
        timings[f"{name}_s"] = round(time.perf_counter() - t0, 3)
        print(f"[{args.scale}] {name} done in {timings[f'{name}_s']:.2f} s", flush=True)
    np.savez_compressed(out_dir / "observables.npz", **data)

    t0 = time.perf_counter()
    for name, plot_fn in (
        ("figure1.png", figures.plot_figure1),
        ("figure3.png", figures.plot_figure3),
        ("figure4.png", figures.plot_figure4),
        ("figure5.png", figures.plot_figure5),
        ("figure6.png", figures.plot_figure6),
    ):
        plot_fn(out_dir / name, data)
    timings["plot_s"] = round(time.perf_counter() - t0, 3)
    timings["total_s"] = round(time.perf_counter() - t_all, 3)

    summary = {
        "scale": args.scale,
        "timings": timings,
        "fig1_n50_k0": {
            str(d): round(float(data["fig1_sn_k0"][i, -1]), 6)
            for i, d in enumerate(ALL_PRIMES)
        },
        "fig1_n50_k1": {
            str(d): round(float(data["fig1_sn_k1"][i, -1]), 6)
            for i, d in enumerate(ALL_PRIMES)
        },
        "fig3_exact_energy_small": float(data["fig3_exact_energy_small"]),
        "fig3_mse_last": [
            float(data["fig3_mse_small"][-1]),
            float(data["fig3_mse_large"][-1]),
        ],
        "fig5_dense_k0_median": {
            str(int(d)): round(float(np.median(data["fig5_dense"][i, 0])), 4)
            for i, d in enumerate(cfg["f5_primes"])
        },
        "fig5_diag_k0_max": {
            str(int(d)): round(float(np.max(data["fig5_diag"][i, 0])), 4)
            for i, d in enumerate(cfg["f5_primes"])
        },
        "fig5_diag_gauss_k0_max": {
            str(int(d)): round(float(np.max(data["fig5_diag_gauss"][i, 0])), 4)
            for i, d in enumerate(cfg["f5_primes"])
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
