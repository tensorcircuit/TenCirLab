"""Independent verification of PRL 134, 160801 (2025) outputs."""

import argparse

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab import qudit_shadows as qs
from tencirlab._reproduction_io import add_output_argument, output_directory

jax.config.update("jax_enable_x64", True)
tc.set_backend("jax")
tc.set_dtype("complex128")


def aklt_exact_energy_variance(n_sites: int) -> float:
    """Exact single-shot 4-MUB shadow variance Var(H_hat) on the open AKLT state."""
    inv_r2 = 1.0 / np.sqrt(2.0)
    sx = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.complex128) * inv_r2
    sy = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], dtype=np.complex128) * inv_r2
    sz = np.diag([1.0, 0.0, -1.0]).astype(np.complex128)
    sd = np.kron(sx, sx) + np.kron(sy, sy) + np.kron(sz, sz)
    h_bond = 0.5 * (sd + (sd @ sd) / 3.0 + (2.0 / 3.0) * np.eye(9))
    mubs = np.asarray(qs.qudit_mub_unitaries(3))
    kets = np.conj(mubs)
    projs = np.einsum("bxi,bxj->bxij", kets, np.conj(kets))
    f_tbl = np.asarray(
        qs.local_shadow_lookup_2site(jnp.asarray(h_bond), jnp.asarray(mubs))
    ).real
    m2 = np.einsum("axby,axij,bykl->ikjl", f_tbl**2, projs, projs) / 16.0
    m3 = (
        np.einsum("axby,bycz,axij,bykl,czmn->ikmjln", f_tbl, f_tbl, projs, projs, projs)
        / 64.0
    )
    a2, a1 = np.sqrt(2.0 / 3.0), -np.sqrt(1.0 / 3.0)
    sp = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    sm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    bulk = np.stack([a2 * sp, a1 * np.diag([1.0, -1.0]), -a2 * sm], axis=1)
    left = np.array([1.0, 1.0], dtype=np.complex128) * inv_r2
    right = np.array([1.0, 1.0j], dtype=np.complex128) * inv_r2
    e_id = np.einsum("lsr,msq->lmrq", bulk, bulk.conj()).reshape(4, 4)
    b2 = np.einsum("lsr,rtq->lstq", bulk, bulk)
    b3 = np.einsum("lsr,rtu,uvq->lstvq", bulk, bulk, bulk)
    e_m2 = np.einsum("abcd,labr,mcdq->lmrq", m2, b2, b2.conj()).reshape(4, 4)
    e_m3 = np.einsum("abcdef,labcr,mdefq->lmrq", m3, b3, b3.conj()).reshape(4, 4)
    lvecs = [np.outer(left, left.conj()).reshape(4)]
    for _ in range(n_sites):
        lvecs.append(lvecs[-1] @ e_id)
    rvecs = [None] * (n_sites + 1)
    rvecs[n_sites] = np.outer(right, right.conj()).reshape(4)
    for j in range(n_sites - 1, -1, -1):
        rvecs[j] = e_id @ rvecs[j + 1]
    norm = float((lvecs[0] @ rvecs[0]).real)
    # Non-adjacent pairs vanish because h_i |psi> = 0 on every AKLT bond.
    diag = sum(float((lvecs[i] @ e_m2 @ rvecs[i + 2]).real) for i in range(n_sites - 1))
    adj = sum(float((lvecs[i] @ e_m3 @ rvecs[i + 3]).real) for i in range(n_sites - 2))
    return (diag + 2.0 * adj) / norm


def theorem4_gamma(d: int, k: int) -> float:
    """Upper bound factor gamma_tilde_{d, k} from Theorem 4, Eq. (13)."""
    if d % 3 != 1:
        return 3.0 + (2.0 ** (k + 1)) * (d - 2.0) / (float(d) ** k)
    return 3.0 + (9.0 / 8.0) * (4.0**k) / (float(d) ** (k - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    data_dir = output_directory(parser, __file__, args.out)
    with np.load(data_dir / "observables.npz", allow_pickle=False) as archive:
        data = dict(archive)
    is_default = str(data["scale"]) == "default"

    # 1. Figure 1: Theorem 3 Eq. (11) for k=0 and Theorem 4 upper bound for k=1
    primes1 = [int(d) for d in data["fig1_primes"]]
    ns1 = [int(n) for n in data["fig1_ns"]]
    for i, d in enumerate(primes1):
        for j, n in enumerate(ns1):
            d_inv = 0.0 if n * np.log(d) > 700.0 else float(d) ** (-n)
            norm2_sq = 1.0 - d_inv
            if d == 2:
                expected = ((1.0 + d_inv) / (1.0 + 2.0 * d_inv)) * (
                    norm2_sq + 2.0 * norm2_sq * norm2_sq
                )
            else:
                expected = (
                    norm2_sq
                    * ((1.0 + d_inv) / (1.0 + d * d_inv))
                    * (2.0 * d - 1.0 - d * d_inv)
                )
            np.testing.assert_allclose(data["fig1_sn_k0"][i, j], expected, rtol=1e-12)
            if d >= 3:
                assert (
                    data["fig1_sn_k1"][i, j] <= theorem4_gamma(d, 1) * norm2_sq + 1e-12
                )
                assert data["fig1_sn_k1"][i, j] < data["fig1_sn_k0"][i, j]
            if n < 2:
                assert np.isnan(data["fig1_sn_k2"][i, j])
            elif d >= 3:
                assert (
                    data["fig1_sn_k2"][i, j] <= theorem4_gamma(d, 2) * norm2_sq + 1e-12
                )
    # Paper Fig. 1(lower) ordering: d = 7 is the largest odd prime curve at n = 50
    if 7 in primes1 and 19 in primes1:
        assert (
            data["fig1_sn_k1"][primes1.index(7), -1]
            > data["fig1_sn_k1"][primes1.index(19), -1]
        )

    # 2. Figure 3: Exact AKLT energy == 0, exact correlations, and shadow z-scores
    assert abs(float(data["fig3_exact_energy_small"])) < 1e-13
    np.testing.assert_allclose(
        data["fig3_corr_mps"], data["fig3_corr_true"], atol=1e-13
    )
    z_scores = (
        np.abs(data["fig3_corr_est"] - data["fig3_corr_true"]) / data["fig3_corr_se"]
    )
    assert float(np.max(z_scores)) < 4.5
    assert float(data["fig3_mse_large"][-1]) < float(data["fig3_mse_large"][0])
    assert float(data["fig3_mse_small"][-1]) < float(data["fig3_mse_small"][0])
    assert float(data["fig3_mse_small"][-1]) < float(data["fig3_mse_large"][-1])
    if is_default:
        ns3 = np.asarray(data["fig3_energy_ns"], dtype=np.float64)
        var_sm = aklt_exact_energy_variance(int(data["fig3_n_small"]))
        var_lg = aklt_exact_energy_variance(int(data["fig3_n_large"]))
        print(f"Exact Eq. (14) AKLT Var(H): n_small={var_sm:.4f}, n_large={var_lg:.4f}")
        np.testing.assert_allclose(data["fig3_mse_small"], var_sm / ns3, rtol=0.45)
        np.testing.assert_allclose(data["fig3_mse_large"], var_lg / ns3, rtol=0.45)

    # 3. Figure 4: Unbiased fidelity and inverse-MSE slopes vs exact 1 / Var (t1=0, 1)
    primes4 = [int(d) for d in data["fig4_primes"]]
    n4 = int(data["fig4_n"])
    n_grid4 = np.asarray(data["fig4_sample_grid"], dtype=np.float64)
    inv_mse = np.asarray(data["fig4_inv_mse"], dtype=np.float64)
    mean_f4 = np.asarray(data["fig4_mean_f"], dtype=np.float64)
    tol_f = 0.03 if is_default else 0.15
    assert float(np.max(np.abs(mean_f4 - 1.0))) < tol_f
    for t1 in (0, 1):
        for k in (0, 1, 2):
            for pidx, d in enumerate(primes4):
                true_var = qs.global_fidelity_variance(
                    d, n4, n_magic=k, n_state_magic=t1
                )
                emp_slope = float(
                    np.dot(n_grid4, inv_mse[t1, k, pidx]) / np.dot(n_grid4, n_grid4)
                )
                rtol_s = 0.45 if is_default else 1.5
                np.testing.assert_allclose(emp_slope, 1.0 / true_var, rtol=rtol_s)

    # 4. Figure 5: Exact Theorem 2 (Eqs. 8, 9) and Theorem 4 (Eq. 12) bounds
    primes5 = [int(d) for d in data["fig5_primes"]]
    for pidx, d in enumerate(primes5):
        dim = d * d
        dense_op2 = data["fig5_dense_op2"][pidx]
        diag_op2 = data["fig5_diag_op2"][pidx]
        # Lower bound ||O||_sh^2 >= (D + 1) / D * ||O||_2^2 for 2-design traceless O
        lb = (dim + 1.0) / dim - 1e-11
        assert np.all(data["fig5_dense"][pidx] >= lb)
        assert np.all(data["fig5_diag"][pidx] >= lb)
        assert np.all(
            data["fig5_dense"][pidx, 0] <= (2 * d - 3) + 2 * dense_op2 + 1e-11
        )
        assert np.all(data["fig5_diag"][pidx, 0] <= (d - 1) + d * diag_op2 + 1e-11)
        for k in (1, 2):
            g_bound = theorem4_gamma(d, k) + 1e-11
            assert np.all(data["fig5_dense"][pidx, k] <= g_bound)
            assert np.all(data["fig5_diag"][pidx, k] <= g_bound)

    # 5. Figure 6: Depolarized GHZ fidelity unbiasedness and magic variance reduction
    primes6 = [int(d) for d in data["fig6_primes"]]
    ps6 = np.asarray(data["fig6_ps"], dtype=np.float64)
    n6 = int(data["fig6_n"])
    shots6 = int(data["fig6_shots"])
    for pidx, d in enumerate(primes6):
        d_inv = 0.0 if n6 * np.log(d) > 700.0 else float(d) ** (-n6)
        true_f = 1.0 - ps6 + ps6 * d_inv
        max_f_err = float(np.max(np.abs(data["fig6_mean_f"][pidx] - true_f[None, :])))
        assert max_f_err < (0.04 if is_default else 0.12)
        # Adding 2 T gates reduces mean low-noise SD and matches exact Var(rho_p)/N
        if is_default:
            low_mask = ps6 <= 0.5 + 1e-9
            assert float(np.mean(data["fig6_sd_f"][pidx, 2, low_mask])) < float(
                np.mean(data["fig6_sd_f"][pidx, 0, low_mask])
            )
            for k in (0, 1, 2):
                true_var = np.array(
                    [
                        qs.global_fidelity_variance(d, n6, n_magic=k, depol_p=float(p))
                        for p in ps6
                    ]
                )
                np.testing.assert_allclose(
                    data["fig6_sd_f"][pidx, k], np.sqrt(true_var / shots6), rtol=0.35
                )

    for fname in (
        "figure1.png",
        "figure3.png",
        "figure4.png",
        "figure5.png",
        "figure6.png",
    ):
        fpath = data_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 10_000
    print(f"Verified all checks for scale={str(data['scale'])!r} in {data_dir}")


if __name__ == "__main__":
    main()
