"""
Qudit classical shadow estimation, third-moment commutants, and magic-boosted samplers.

``tencirlab.qudit_clifford`` supplies the magic gates, stabilizer MUBs and
stochastic Lagrangian basis used here. The gates, MUBs, local-shadow tables,
``symplectic_intersection_probs``, rank-1 shadow norms, depolarized fidelity variances,
and ``sample_global_fidelity_shots`` support all prime local dimensions ``d >= 2``.
The basis, ``clifford_orbit_kappa_hat``, ``prepare_shadow_norm_plan``,
``shadow_norm_dense_batch`` and ``shadow_norm_diagonal_batch`` require odd primes
``d >= 3``. Numerical solves and tensor kernels run in JAX (enable x64 at entry
points). NumPy handles the exact integer ``F_d`` setup.
"""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab import qudit_clifford
from tencirlab._sampling import index_from_weights


def _fourier(d: int) -> jax.Array:
    return tc.quditgates.h_matrix_func(d)


def local_shadow_lookup_1site(
    operator: jax.Array, mub_unitaries: jax.Array
) -> jax.Array:
    """Return ``(d + 1, d)`` single-site local-Clifford shadow estimator table."""
    d = mub_unitaries.shape[-1]
    psis = jnp.conj(mub_unitaries)
    exp_val = jnp.einsum("bxi,ij,bxj->bx", jnp.conj(psis), operator, psis)
    return (d + 1.0) * exp_val - jnp.trace(operator)


def local_shadow_lookup_2site(
    operator: jax.Array, mub_unitaries: jax.Array
) -> jax.Array:
    """Return ``(d + 1, d, d + 1, d)`` two-site local-Clifford shadow table."""
    d = mub_unitaries.shape[-1]
    eye = jnp.eye(d, dtype=mub_unitaries.dtype)
    psis = jnp.conj(mub_unitaries)
    snaps = (d + 1.0) * jnp.einsum("bxi,bxj->bxij", psis, jnp.conj(psis)) - eye
    return jnp.einsum(
        "ikjl,abji,cdlk->abcd", operator.reshape(d, d, d, d), snaps, snaps
    )


def _nullspace_rows_mod(mat: np.ndarray, d: int) -> np.ndarray:
    """Return RREF basis of left-nullspace ``{c : c @ mat = 0 mod d}``."""
    rref = qudit_clifford.rref_mod(mat.T, d)
    rows, cols = rref.shape
    piv_cols = [int(np.flatnonzero(rref[i])[0]) for i in range(rows)]
    piv_set = set(piv_cols)
    basis = []
    for fc in (c for c in range(cols) if c not in piv_set):
        vec = np.zeros(cols, dtype=np.int64)
        vec[fc] = 1
        for i, pc in enumerate(piv_cols):
            vec[pc] = (-rref[i, fc]) % d
        basis.append(vec)
    if not basis:
        return np.zeros((0, cols), dtype=np.int64)
    return qudit_clifford.rref_mod(np.asarray(basis, dtype=np.int64), d)


def _magic_state_lagrangian_traces(
    basis: np.ndarray, d: int, magic_coeff: int = 1
) -> jax.Array:
    """Return JAX float64 traces ``Tr(r(T) |T^dag><T^dag|^{otimes 3})`` (odd ``d``)."""
    grid = np.arange(d, dtype=np.int64)
    c3 = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(-1, 3)
    vecs = jnp.asarray(np.einsum("rc,mck->mrk", c3, basis) % d, dtype=jnp.int32)
    psi_t = jnp.diag(qudit_clifford.qudit_magic_t(d, magic_coeff)).conj() / jnp.sqrt(
        float(d)
    )
    ax = psi_t[vecs[:, :, 0]] * psi_t[vecs[:, :, 1]] * psi_t[vecs[:, :, 2]]
    ay = psi_t[vecs[:, :, 3]] * psi_t[vecs[:, :, 4]] * psi_t[vecs[:, :, 5]]
    return jnp.sum(jnp.conj(ax) * ay, axis=1).real


def clifford_orbit_kappa_hat(
    d: int, n: int, n_magic: int = 0, magic_coeff: int = 1
) -> tuple[np.ndarray, jax.Array]:
    """
    Normalized third-moment coefficients ``kappa_hat`` for ``Cl(n, d) + k T``.

    Requires odd prime ``d >= 3``, ``n >= 1``, and ``0 <= n_magic <= n`` (with JAX
    x64 enabled at the entry point). Keeps ``F_d`` basis and Gram exponents in NumPy
    and solves the floating-point minimum-norm system in JAX.
    """
    basis = qudit_clifford.stochastic_lagrangian_basis(d)
    m = basis.shape[0]
    g_exp = np.zeros((m, m), dtype=np.int64)
    for i in range(m):
        for j in range(i, m):
            rk = qudit_clifford.rref_mod(np.vstack([basis[i], basis[j]]), d).shape[0]
            g_exp[i, j] = g_exp[j, i] = 6 - rk

    tr_t = _magic_state_lagrangian_traces(basis, d, magic_coeff=magic_coeff)
    log_d = jnp.log(jnp.float64(d))
    exps = jnp.asarray(n * (g_exp - 3), dtype=jnp.float64)
    g_scaled = jnp.where(exps == 0, 1.0, jnp.exp(jnp.clip(exps * log_d, -745.0, 0.0)))
    # At n = 1 the 2(d + 1) operators r(T) span a (2d + 1)-dim commutant (exact 1D
    # nullspace, next singular value >= 8/9), so solve via minimum-norm lstsq in JAX.
    alpha_s = jnp.linalg.lstsq(g_scaled, tr_t**n_magic, rcond=1e-12)[0]
    d_inv = jnp.where(n * log_d > 700.0, 0.0, jnp.exp(-n * log_d))
    return basis, (1.0 + d_inv) * (1.0 + 2.0 * d_inv) * alpha_s


def stabilizer_projector_shadow_norm(
    d: int, n: int, n_magic: int = 0, magic_coeff: int = 1
) -> float:
    """
    Exact ``||O_0||_sh^2`` of a rank-1 stabilizer projector under ``Cl(n, d) + k T``.

    Supports any prime ``d >= 2``, ``n >= 1``, and ``0 <= n_magic <= n``.
    """
    log_d = np.log(float(d))
    d_inv = 0.0 if n * log_d > 700.0 else float(np.exp(-n * log_d))
    norm2_sq = 1.0 - d_inv
    if d == 2:
        return ((1.0 + d_inv) / (1.0 + 2.0 * d_inv)) * (
            norm2_sq + 2.0 * norm2_sq * norm2_sq
        )
    if n_magic == 0:
        pref = (1.0 + d_inv) / (1.0 + float(d) * d_inv)
        return norm2_sq * pref * (2.0 * d - 1.0 - float(d) * d_inv)
    _, khat = clifford_orbit_kappa_hat(d, n, n_magic=n_magic, magic_coeff=magic_coeff)
    t3 = ((1.0 + d_inv) / (1.0 + 2.0 * d_inv)) * float(jnp.sum(khat))
    return t3 - 4.0 * (1.0 + d_inv) + (1.0 + d_inv) ** 2


def global_fidelity_variance(
    d: int,
    n: int,
    n_magic: int = 0,
    n_state_magic: int = 0,
    depol_p: float = 0.0,
    magic_coeff: int = 1,
) -> float:
    """
    Exact single-shot variance of global shadow fidelity on a depolarized target.

    For any prime ``d >= 2``, ``0 <= n_magic <= n``, and ``0 <= n_state_magic <= n``
    for ``|Psi>`` equal up to Clifford to ``(T|+>)^{otimes t1} |0>^{otimes(n-t1)}``.
    """
    log_d = np.log(float(d))
    d_inv = 0.0 if n * log_d > 700.0 else float(np.exp(-n * log_d))
    if d == 2:
        sn = stabilizer_projector_shadow_norm(2, n, n_magic=n_magic)
        var_pure = sn - (1.0 - d_inv) ** 2
    else:
        basis, khat = clifford_orbit_kappa_hat(
            d, n, n_magic=n_magic, magic_coeff=magic_coeff
        )
        if n_state_magic == 0:
            moment = float(jnp.sum(khat))
        else:
            tr_t = _magic_state_lagrangian_traces(basis, d, magic_coeff=magic_coeff)
            moment = float(jnp.dot(khat, tr_t**n_state_magic))
        var_pure = ((1.0 + d_inv) / (1.0 + 2.0 * d_inv)) * moment - 4.0
    var_mix = 1.0 - d_inv * d_inv
    return (
        (1.0 - depol_p) * var_pure
        + depol_p * var_mix
        + depol_p * (1.0 - depol_p) * (1.0 - d_inv) ** 2
    )


def _lift_site_index(site_map: np.ndarray, d: int, n: int) -> np.ndarray:
    """Lift a single-site ``(d, d, 2)`` coordinate map to flattened ``n``-site index."""
    r1, c1 = site_map[:, :, 0], site_map[:, :, 1]
    uf = np.stack(np.meshgrid(*([np.arange(d)] * n), indexing="ij"), axis=-1).reshape(
        -1, n
    )
    dim = d**n
    out_r = np.zeros((dim, dim), dtype=np.int32)
    out_c = np.zeros((dim, dim), dtype=np.int32)
    for s in range(n):
        stride = d ** (n - 1 - s)
        out_r += stride * r1[uf[:, s][:, None], uf[:, s][None, :]]
        out_c += stride * c1[uf[:, s][:, None], uf[:, s][None, :]]
    return (out_r * dim + out_c).reshape(-1)


def prepare_shadow_norm_plan(d: int, n: int) -> dict[str, Any]:
    """
    Precompute ``Sigma_{3,3}(d)`` contraction maps for odd prime ``d >= 3`` and
    traceless Hermitian operators: ``(d - 1) / 2`` ``B <-> C``-paired GEMMs,
    ``(d + 1) / 2`` conjugate-paired prime-DFT convolutions, and diagonal tables.
    """
    basis = qudit_clifford.stochastic_lagrangian_basis(d)
    key_to_idx = {basis[i].tobytes(): i for i in range(basis.shape[0])}
    grid = np.arange(d, dtype=np.int64)
    uu, vv = np.meshgrid(grid, grid, indexing="ij")
    c3 = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(-1, 3)

    swap23_idx = -1
    gemm_pairs, gemm_i2, gemm_i3, gemm_inv1 = [], [], [], []
    fft_pairs, fft_i2, fft_i3, fft_inv1 = [], [], [], []
    seen_gemm: set[int] = set()
    seen_fft: set[int] = set()
    diag_sq, diag_cv, diag_u, diag_a = [], [], [], []

    for idx, bmat in enumerate(basis):
        vecs = (c3 @ bmat) % d
        vm = vecs[(vecs[:, 1] == vecs[:, 4]) & (vecs[:, 2] == vecs[:, 5])][:, :3]
        if len(vm) == d:
            diag_sq.append(idx)
        elif len(vm) == d * d and not (
            np.all(vm[:, 1] == vm[:, 2])
            or np.all(vm[:, 0] == vm[:, 1])
            or np.all(vm[:, 0] == vm[:, 2])
        ):
            pv, qv = next(
                (pp, qq)
                for pp in range(1, d)
                for qq in range(1, d)
                if np.all((pp * vm[:, 0] + qq * vm[:, 1] - vm[:, 2]) % d == 0)
            )
            diag_cv.append(idx)
            diag_u.append(((grid * pow((-qv) % d, -1, d)) % d).astype(np.int32))
            diag_a.append(((grid * pv) % d).astype(np.int32))

        k1 = _nullspace_rows_mod(bmat[:, [0, 3]], d)
        k2 = _nullspace_rows_mod(bmat[:, [4, 1]], d)
        k3 = _nullspace_rows_mod(bmat[:, [5, 2]], d)
        if (len(k1), len(k2), len(k3)) == (2, 1, 1):
            swap23_idx = idx
            continue
        if (len(k1), len(k2), len(k3)) != (1, 1, 1):
            continue

        e_t, e_v, e_u = k1[0], k2[0], k3[0]
        if qudit_clifford.rref_mod(np.vstack([e_u, e_v, e_t]), d).shape[0] == 3:
            if idx in seen_gemm:
                continue
            # For Hermitian O, B <-> C swap [0,2,1,3,5,4] leaves R_T(O) identical
            j_idx = key_to_idx[
                qudit_clifford.rref_mod(bmat[:, [0, 2, 1, 3, 5, 4]], d).tobytes()
            ]
            seen_gemm.update((idx, j_idx))
            gemm_pairs.append((idx, j_idx))
            vu, vv_b, vt = (e_u @ bmat) % d, (e_v @ bmat) % d, (e_t @ bmat) % d
            m2 = (uu[:, :, None] * vu[[4, 1]] + vv[:, :, None] * vt[[4, 1]]) % d
            m3 = (uu[:, :, None] * vt[[5, 2]] + vv[:, :, None] * vv_b[[5, 2]]) % d
            m1 = (uu[:, :, None] * vu[[0, 3]] + vv[:, :, None] * vv_b[[0, 3]]) % d
            gemm_i2.append(_lift_site_index(m2, d, n))
            gemm_i3.append(_lift_site_index(m3, d, n))
            gemm_inv1.append(np.argsort(_lift_site_index(m1, d, n)).astype(np.int32))
        else:
            if idx in seen_fft:
                continue
            # [3,5,4,0,2,1] maps R_T(O) -> R_T(O)^dag (2 fixed points + (d-3)/2 pairs)
            j_idx = key_to_idx[
                qudit_clifford.rref_mod(bmat[:, [3, 5, 4, 0, 2, 1]], d).tobytes()
            ]
            seen_fft.update((idx, j_idx))
            fft_pairs.append((idx, j_idx))
            rel = _nullspace_rows_mod(np.vstack([e_u, e_v, e_t]), d)[0]
            eu_s, ev_s = (rel[0] * e_u) % d, (-rel[1] * e_v) % d
            e_s = next(
                vec
                for vec in np.eye(3, dtype=np.int64)
                if qudit_clifford.rref_mod(np.vstack([eu_s, ev_s, vec]), d).shape[0]
                == 3
            )
            vs, vu, vv_b = (e_s @ bmat) % d, (eu_s @ bmat) % d, (ev_s @ bmat) % d
            m2 = (uu[:, :, None] * vs[[4, 1]] + vv[:, :, None] * vu[[4, 1]]) % d
            m3 = (uu[:, :, None] * vs[[5, 2]] + vv[:, :, None] * vv_b[[5, 2]]) % d
            m1 = (uu[:, :, None] * vs[[0, 3]] + vv[:, :, None] * vu[[0, 3]]) % d
            fft_i2.append(_lift_site_index(m2, d, n))
            fft_i3.append(_lift_site_index(m3, d, n))
            fft_inv1.append(np.argsort(_lift_site_index(m1, d, n)).astype(np.int32))

    empty_cv = jnp.zeros((0, d), dtype=jnp.int32)
    return {
        "d": d,
        "n": n,
        "dim": d**n,
        "swap23_idx": swap23_idx,
        "gemm_pairs": np.asarray(gemm_pairs, dtype=np.int32),
        "gemm_i2": jnp.asarray(np.stack(gemm_i2, axis=0)),
        "gemm_i3": jnp.asarray(np.stack(gemm_i3, axis=0)),
        "gemm_inv1": jnp.asarray(np.stack(gemm_inv1, axis=0)),
        "fft_pairs": np.asarray(fft_pairs, dtype=np.int32),
        "fft_i2": jnp.asarray(np.stack(fft_i2, axis=0)),
        "fft_i3": jnp.asarray(np.stack(fft_i3, axis=0)),
        "fft_inv1": jnp.asarray(np.stack(fft_inv1, axis=0)),
        "diag_sq_indices": np.asarray(diag_sq, dtype=np.int32),
        "diag_conv_indices": np.asarray(diag_cv, dtype=np.int32),
        "diag_conv_u": jnp.asarray(np.stack(diag_u)) if diag_u else empty_cv,
        "diag_conv_a": jnp.asarray(np.stack(diag_a)) if diag_a else empty_cv,
    }


@partial(jax.jit, static_argnames=("d", "n"))
def _shadow_norm_dense_one(op, weights, indices, dft, d: int, n: int):
    swap_w, g_w, f_w1, f_w2 = weights
    gi2, gi3, ginv1, fi2, fi3, finv1 = indices
    dim = d**n
    fft_shape = (dim,) + (d,) * n
    op_flat = op.reshape(-1)
    norm2_sq = jnp.sum(op.real * op.real + op.imag * op.imag)
    q_init = (swap_w * norm2_sq)[:, None, None] * jnp.eye(dim, dtype=op.dtype)[None]
    idft = jnp.conj(dft)

    def dft_nd(arr, mat):
        for ax in range(1, n + 1):
            arr = jnp.moveaxis(jnp.tensordot(arr, mat, axes=([ax], [1])), -1, ax)
        return arr

    def gemm_body(q_acc, inp):
        i2, i3, inv1, wg = inp
        prod = op_flat[i2].reshape(dim, dim) @ op_flat[i3].reshape(dim, dim)
        rt = prod.reshape(-1)[inv1].reshape(dim, dim)
        return q_acc + wg[:, None, None] * rt, None

    q_mid, _ = jax.lax.scan(gemm_body, q_init, (gi2, gi3, ginv1, g_w))

    def fft_body(q_acc, inp):
        i2, i3, inv1, w1, w2 = inp
        fa = dft_nd(op_flat[i2].reshape(fft_shape), dft)
        fb = dft_nd(op_flat[i3].reshape(fft_shape), dft)
        rt = ((dim**0.5) * dft_nd(fa * fb, idft).reshape(-1)[inv1]).reshape(dim, dim)
        return q_acc + w1[:, None, None] * rt + w2[:, None, None] * rt.T.conj(), None

    q_all, _ = jax.lax.scan(fft_body, q_mid, (fi2, fi3, finv1, f_w1, f_w2))
    q_herm = 0.5 * (q_all + jnp.swapaxes(jnp.conj(q_all), -1, -2))
    return ((dim + 1.0) / (dim + 2.0)) * jax.vmap(jnp.linalg.eigvalsh)(q_herm)[:, -1]


@partial(jax.jit, static_argnames=("d", "n"))
def _shadow_norm_dense_batch_jit(operators, weights, indices, dft, d: int, n: int):
    return jax.lax.map(
        lambda op: _shadow_norm_dense_one(op, weights, indices, dft, d, n), operators
    ).T.astype(jnp.float64)


def shadow_norm_dense_batch(
    operators: jax.Array, kappa_hats: jax.Array, plan: dict[str, Any]
) -> jax.Array:
    """Exact ``||O_0||_sh^2`` for ``(batch, D, D)`` Hermitian ops (odd prime ``d``)."""
    g, f = plan["gemm_pairs"], plan["fft_pairs"]
    kh = jnp.asarray(kappa_hats, dtype=jnp.float64)
    gw = kh[:, g[:, 0]].T + jnp.asarray(g[:, 0] != g[:, 1])[:, None] * kh[:, g[:, 1]].T
    fw2 = jnp.asarray(f[:, 0] != f[:, 1])[:, None] * kh[:, f[:, 1]].T
    weights = (kh[:, plan["swap23_idx"]], gw, kh[:, f[:, 0]].T, fw2)
    indices = tuple(
        plan[k]
        for k in ("gemm_i2", "gemm_i3", "gemm_inv1", "fft_i2", "fft_i3", "fft_inv1")
    )
    operators = jnp.asarray(operators)
    dtype = jnp.result_type(operators.dtype, jnp.complex64)
    operators = operators.astype(dtype)
    dft = _fourier(plan["d"]).astype(dtype)
    return _shadow_norm_dense_batch_jit(
        operators, weights, indices, dft, plan["d"], plan["n"]
    )


@partial(jax.jit, static_argnames=("d", "n"))
def _shadow_norm_diag_jit(c_batch, w_id, w_sq, w_conv, conv_u, conv_a, d: int, n: int):
    batch = c_batch.shape[0]
    dim = d**n
    c_sq = c_batch.real * c_batch.real + c_batch.imag * c_batch.imag
    norm2_sq = jnp.sum(c_sq, axis=1, keepdims=True)
    q_diag = w_id[:, None, None] * norm2_sq[None] + w_sq[:, None, None] * c_sq[None]
    if conv_u.shape[0] > 0:
        axes = tuple(range(1, n + 1))
        c_nd = c_batch.reshape((batch,) + (d,) * n)
        fft_cc = jnp.fft.fftn(jnp.conj(c_nd), axes=axes)

        def body(acc, inp):
            iu, ia, wc = inp
            fa = c_nd
            for ax in axes:
                fa = jnp.take(fa, iu, axis=ax)
            cv = jnp.fft.ifftn(jnp.fft.fftn(fa, axes=axes) * fft_cc, axes=axes).real
            for ax in axes:
                cv = jnp.take(cv, ia, axis=ax)
            return acc + wc[:, None, None] * cv.reshape(batch, dim)[None], None

        q_diag, _ = jax.lax.scan(body, q_diag, (conv_u, conv_a, w_conv))
    return ((dim + 1.0) / (dim + 2.0)) * jnp.max(q_diag, axis=-1)


def shadow_norm_diagonal_batch(
    diags: jax.Array, kappa_hats: jax.Array, plan: dict[str, Any]
) -> jax.Array:
    """Exact ``||O_0||_sh^2`` for ``(batch, D)`` diagonals (odd prime ``d >= 3``)."""
    kh = jnp.asarray(kappa_hats, dtype=jnp.float64)
    w_id = kh[:, plan["swap23_idx"]]
    w_sq = jnp.sum(kh[:, plan["diag_sq_indices"]], axis=1)
    w_cv = kh[:, plan["diag_conv_indices"]].T
    return _shadow_norm_diag_jit(
        diags,
        w_id,
        w_sq,
        w_cv,
        plan["diag_conv_u"],
        plan["diag_conv_a"],
        plan["d"],
        plan["n"],
    )


def symplectic_intersection_probs(
    n: int, n_meas: int, d: int, n_state_magic: int = 0
) -> np.ndarray:
    """Exact ``F_d^{2n}`` isotropic intersection DP (``n_state_magic in {0, 1}``)."""
    log_d = np.log(float(d))

    def pow_neg(exp: int) -> float:
        return 0.0 if exp * log_d > 700.0 else float(np.exp(-exp * log_d))

    if n_state_magic == 0:
        p = np.zeros(n_meas + 1, dtype=np.float64)
        p[0] = 1.0
        for j in range(n_meas):
            r = pow_neg(n - j)
            ph = r / (1.0 + r)
            pn = np.zeros(n_meas + 1, dtype=np.float64)
            pn[: j + 1] += p[: j + 1] * (1.0 - ph)
            pn[1 : j + 2] += p[: j + 1] * ph
            p = pn
        return p

    p = np.zeros((n_meas + 1, 2), dtype=np.float64)
    p[0, 0] = 1.0
    for j in range(n_meas):
        pn = np.zeros((n_meas + 1, 2), dtype=np.float64)
        denom = 1.0 - pow_neg(2 * (n - j))
        for s in (0, 1):
            e0, e1 = n - 1 + s, n + 1 - s
            pq = max(0.0, (pow_neg(2 * n - j - e0) - pow_neg(2 * (n - j))) / denom)
            ps = max(0.0, (pow_neg(2 * n - j - e1) - pow_neg(2 * n - j - e0)) / denom)
            pn[1 : j + 2, s] += p[: j + 1, s] * pq
            if s == 0:
                pn[: j + 1, 1] += p[: j + 1, 0] * ps
            pn[: j + 1, s] += p[: j + 1, s] * (1.0 - pq - ps)
        p = pn
    return p


def _single_qudit_clifford_states(
    d: int, seed_vec: jax.Array, stabilizer_only: bool = False
) -> jax.Array:
    """Enumerate uniform single-qudit Clifford orbit up to diagonal left ``Z^q``."""
    if stabilizer_only:
        return jnp.conj(qudit_clifford.qudit_mub_unitaries(d)).reshape(d * (d + 1), d)
    fourier = np.asarray(_fourier(d))
    seed = np.asarray(seed_vec, dtype=np.complex128)
    grid = np.arange(d, dtype=np.int64)
    if d == 2:
        p_diags = np.array([[1.0, 1.0], [1.0, 1j]], dtype=np.complex128)
    else:
        inv2 = pow(2, -1, d)
        p_diags = np.exp(
            2j * np.pi * ((inv2 * grid[:, None] * grid[None, :] ** 2) % d) / d
        )
    states = []
    for a in range(1, d):
        perm = (grid * pow(a, -1, d)) % d
        sa_v = seed[perm]
        for t in range(d):
            states.append(p_diags[t] * sa_v)
        for s in range(d):
            sfps = (fourier @ (p_diags[s] * seed))[perm]
            for t in range(d):
                states.append(p_diags[t] * sfps)
    sl_st = np.stack(states, axis=0)
    return jnp.asarray(
        np.concatenate([np.roll(sl_st, p, axis=1) for p in range(d)], axis=0)
    )


def _sample_p1(probs_tbl: jax.Array, key: jax.Array, bs: int, unif: bool) -> jax.Array:
    n_st, d = probs_tbl.shape
    ks, ko = jax.random.split(key)
    rows = probs_tbl[jax.random.randint(ks, (bs,), 0, n_st)]
    if unif:
        x = jax.random.randint(ko, (bs,), 0, d)
    else:
        x = index_from_weights(rows, jax.random.uniform(ko, (bs,), dtype=jnp.float64))
    return float(d) * rows[jnp.arange(bs), x]


def _sample_p2(
    d: int, orbit: jax.Array, ft_mat: jax.Array, p_tbl: jax.Array, key, bs: int, unif
) -> jax.Array:
    """Sample ``d^2 p_2(x_1, x_2)`` via the 4-stratum stabilizer-isometry cover."""
    k1, k2, k3, k4, k5, k6, k7 = jax.random.split(key, 7)
    psi = orbit[jax.random.randint(k1, (bs,), 0, orbit.shape[0])]
    lid = jax.random.randint(k2, (bs,), 0, d**3 + d**2 + d + 1)
    s_eig = jax.random.randint(k3, (bs,), 0, d)
    z1 = jax.random.randint(k4, (bs,), 0, d)
    t_ph = jax.random.randint(k5, (bs,), 0, d)
    x1_s = jax.random.randint(k6, (bs,), 0, d)

    g = jnp.arange(d, dtype=jnp.int32)
    ag, bg = g[None, :, None], g[None, None, :]
    w_tbl = jnp.exp(2j * jnp.pi * jnp.arange(d, dtype=jnp.float64) / float(d))
    bi = jnp.arange(bs)[:, None, None]
    inv_rd = 1.0 / jnp.sqrt(float(d))

    ph1 = (
        w_tbl[(z1[:, None, None] * ag * bg + s_eig[:, None, None] * bg) % d]
        * p_tbl[t_ph][:, None, :]
    )
    phi1 = psi[bi, (ag - x1_s[:, None, None] * bg) % d] * ph1 * inv_rd
    ph2 = (
        w_tbl[(z1[:, None, None] * ag * bg + s_eig[:, None, None] * ag) % d]
        * p_tbl[t_ph][:, :, None]
    )
    phi2 = psi[:, None, :] * ph2 * inv_rd
    phi3 = psi[:, :, None] * (
        bg == ((s_eig[:, None, None] - z1[:, None, None] * ag) % d)
    )
    phi4 = psi[:, None, :] * (ag == s_eig[:, None, None])

    c1, c2, c3 = d**3, d**3 + d**2, d**3 + d**2 + d
    phi = jnp.where(
        (lid < c1)[:, None, None],
        phi1,
        jnp.where(
            (lid < c2)[:, None, None],
            phi2,
            jnp.where((lid < c3)[:, None, None], phi3, phi4),
        ),
    )
    amp = jnp.einsum("ia,kab,jb->kij", ft_mat, phi, ft_mat)
    probs = (amp.real * amp.real + amp.imag * amp.imag).reshape(bs, d * d)
    if unif:
        oi = jax.random.randint(k7, (bs,), 0, d * d)
    else:
        oi = index_from_weights(probs, jax.random.uniform(k7, (bs,), dtype=jnp.float64))
    return float(d * d) * probs[jnp.arange(bs), oi]


@partial(jax.jit, static_argnames=("spec",))
def _sample_global_blocks(key, depol_p, scale_d, q_tbls, orb_tbls, spec):
    q_cdf, q_pow, q_inv, s_vals = q_tbls
    ft_mat, p_tbl, stab_1q, probs_stab, orb_t_1q, probs_t = orb_tbls
    d, n_magic, n_state_magic, use_depol, n_blocks, bs = spec

    def draw_pk(k_in, s_sel, unif: bool):
        ka, kb, kc = jax.random.split(k_in, 3)
        if n_state_magic == 0:
            if n_magic == 0:
                return jnp.ones((bs,), dtype=jnp.float64)
            if n_magic == 1:
                return _sample_p1(probs_stab, ka, bs, unif)
            return _sample_p2(d, stab_1q, ft_mat, p_tbl, ka, bs, unif)
        pg = _sample_p1(probs_stab, kc, bs, unif)
        if n_magic == 0:
            return pg
        if n_magic == 1:
            return jnp.where(
                s_sel == 0,
                _sample_p1(probs_t, kb, bs, unif),
                pg * _sample_p1(probs_stab, ka, bs, unif),
            )
        return jnp.where(
            s_sel == 0,
            _sample_p2(d, orb_t_1q, ft_mat, p_tbl, kb, bs, unif),
            pg * _sample_p2(d, stab_1q, ft_mat, p_tbl, ka, bs, unif),
        )

    def one_block(subkey):
        k_br, k_q, k_hit, k_sig, k_mix = jax.random.split(subkey, 5)
        u_q = jax.random.uniform(k_q, (bs, 1), dtype=jnp.float64)
        idx = jnp.sum(u_q >= q_cdf[None, :-1], axis=-1)
        dq, s_sel = q_pow[idx], s_vals[idx]
        sig_est = scale_d * dq * draw_pk(k_sig, s_sel, False) - 1.0
        if not use_depol:
            return sig_est
        is_mix = jax.random.uniform(k_br, (bs,), dtype=jnp.float64) < depol_p
        hit = jax.random.uniform(k_hit, (bs,), dtype=jnp.float64) < q_inv[idx]
        mix_est = jnp.where(hit, scale_d * dq * draw_pk(k_mix, s_sel, True) - 1.0, -1.0)
        return jnp.where(is_mix, mix_est, sig_est)

    return jax.lax.map(one_block, jax.random.split(key, n_blocks)).reshape(-1)


def sample_global_fidelity_shots(
    d: int,
    n: int,
    n_magic: int,
    n_state_magic: int,
    depol_p: float,
    key: jax.Array,
    total_shots: int,
    magic_coeff: int = 1,
    block_size: int = 8192,
) -> jax.Array:
    """
    Domain: prime ``d >= 2``, ``n_magic in {0, 1, 2}`` (``n >= n_magic``),
    ``n_state_magic in {0, 1}``, ``depol_p in [0, 1]``. Target ``|Psi><Psi|`` and input
    ``depol_p * I/D + (1 - depol_p) * |Psi><Psi|``, for stabilizer ``|Psi>`` such as
    ``|GHZ(n, d)>`` (``n_state_magic=0``) or single-site-``T`` ``T_1 |GHZ(n, d)>``
    (``n_state_magic=1``). Other magic counts are unsupported.
    """
    log_d = np.log(float(d))
    scale_d = 1.0 + (0.0 if n * log_d > 700.0 else float(np.exp(-n * log_d)))
    ft_mat = _fourier(d) @ qudit_clifford.qudit_magic_t(d, coeff=magic_coeff)
    e0 = jnp.zeros(d, dtype=jnp.complex128).at[0].set(1.0)
    stab_1q = _single_qudit_clifford_states(d, e0, stabilizer_only=True)
    probs_stab = jnp.abs(stab_1q @ ft_mat.T) ** 2

    if d == 2:
        p_tbl = jnp.array([[1.0, 1.0], [1.0, 1j]], dtype=jnp.complex128)
    else:
        g_np = np.arange(d, dtype=np.int64)
        exp = (pow(2, -1, d) * g_np[:, None] * g_np[None, :] * (g_np[None, :] - 1)) % d
        p_tbl = jnp.asarray(np.exp(2j * np.pi * exp / d), dtype=jnp.complex128)

    if n_state_magic == 0:
        pq = symplectic_intersection_probs(n, n - n_magic, d, 0)
        keep = np.flatnonzero(pq > 0.0)
        q_idx = keep
        s_vals = jnp.zeros(len(keep), dtype=jnp.int32)
        q_cdf = jnp.asarray(np.cumsum(pq[keep] / pq[keep].sum()), dtype=jnp.float64)
        orb_t_1q, probs_t = stab_1q, probs_stab
    else:
        flat_p = symplectic_intersection_probs(n, n - n_magic, d, 1).reshape(-1)
        keep = np.flatnonzero(flat_p > 0.0)
        q_idx, s_vals = keep // 2, jnp.asarray(keep % 2, dtype=jnp.int32)
        q_cdf = jnp.asarray(
            np.cumsum(flat_p[keep] / flat_p[keep].sum()), dtype=jnp.float64
        )
        psi_t = qudit_clifford.qudit_magic_t(d, coeff=magic_coeff) @ (
            jnp.ones(d, dtype=jnp.complex128) / jnp.sqrt(float(d))
        )
        orb_t_1q = _single_qudit_clifford_states(d, psi_t, stabilizer_only=False)
        probs_t = jnp.abs(orb_t_1q @ ft_mat.T) ** 2

    q_tbls = (
        q_cdf,
        jnp.asarray(float(d) ** q_idx, dtype=jnp.float64),
        jnp.asarray(float(d) ** (-q_idx), dtype=jnp.float64),
        s_vals,
    )
    orb_tbls = (ft_mat, p_tbl, stab_1q, probs_stab, orb_t_1q, probs_t)
    n_blocks = (total_shots + block_size - 1) // block_size
    spec = (d, n_magic, n_state_magic, depol_p > 0.0, n_blocks, block_size)
    out = _sample_global_blocks(
        key, jnp.float64(depol_p), jnp.float64(scale_d), q_tbls, orb_tbls, spec=spec
    )
    return out[:total_shots]
