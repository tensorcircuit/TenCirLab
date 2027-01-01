"""Independent spin-exchange checks and comparisons to Tables I, III and IV."""

import argparse
from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

from figures import TRI_ED, TRI_PEPS, KAGOME
from main import cutoff_errors, heisenberg_start, kagome, operator, optimize, square
from tencirlab import vmc
from tencirlab.peps import PEPS, BoundaryMPS
from tencirlab._reproduction_io import add_output_argument, output_directory


def direct_exchange(n, bonds):
    """Build Sz Sz and opposite-spin exchanges without Pauli matrices."""
    basis = np.array([sum(1 << i for i in c) for c in combinations(range(n), n // 2)])
    address = np.zeros(1 << n, int)
    address[basis] = np.arange(basis.size)
    i, j = np.array(bonds).T
    opposite = ((basis[:, None] >> i) ^ (basis[:, None] >> j)) & 1
    x, y = np.nonzero(opposite)
    k = address[basis[x] ^ (1 << i[y]) ^ (1 << j[y])]
    h = csr_matrix((np.full(len(x), 0.5), (x, k)), shape=(len(basis),) * 2)
    h.setdiag(0.25 * len(bonds) - 0.5 * opposite.sum(1))
    return h


def ground(h, n):
    init = np.random.default_rng(321).normal(size=h.shape[0])
    return (
        eigsh(h, k=1, which="SA", v0=init, tol=1e-12, return_eigenvectors=False)[0] / n
    )


def frustrated(v):
    first = direct_exchange(16, square(4, [(1, 0), (0, 1), (1, 1)]))
    second = direct_exchange(16, square(4, [(1, -1), (2, 1), (1, 2)]))
    exact = np.array([ground(first + a * second, 16) for a in v["j2"]])
    kg = ground(direct_exchange(12, kagome()), 12)
    np.testing.assert_allclose(exact, TRI_ED, atol=6e-8, rtol=0)
    np.testing.assert_allclose(kg, KAGOME[-1], atol=6e-11, rtol=0)
    diff = v["triangle"] - exact
    kag_diff = v["kagome"] - kg
    assert np.isfinite(diff).all() and np.isfinite(kag_diff).all()
    assert np.min(diff) > -1e-11 and np.min(kag_diff) > -1e-11
    print("Triangle excess per site over independent ED", diff)
    print("Kagome excess per site over independent ED", kag_diff)
    if v["tri_bond"] == 8:
        np.testing.assert_allclose(v["triangle"], TRI_PEPS, atol=2.5e-6, rtol=0)
        assert np.max(diff) < 5e-8
        assert kag_diff[0] < 0.002
        assert abs(kag_diff[1]) < 1e-9


def scores_check():
    peps = PEPS(3, 3, 2, fermionic=False)
    boundary = BoundaryMPS(peps, 4)
    p = peps.random_parameters(jax.random.key(56))
    state = jnp.arange(9) % 2
    exact = vmc.scores(peps.amplitude, p, state)
    estimate = boundary.scores(p, state)
    np.testing.assert_allclose(estimate, exact, rtol=1e-8, atol=1e-8)
    print("Maximum score difference on 3 x 3", np.max(np.abs(exact - estimate)))


def energy_check(v):
    length = int(v["length"])
    model = PEPS(length, length, 2, fermionic=False)
    h = vmc.pauli_local(operator(model.nsites, square(length)))
    b = BoundaryMPS(model, int(v["chi"]))

    def compare(theta, state):
        direct = vmc.local_energy(model.amplitude, theta, state, h)
        band = vmc.local_energy(b.amplitude, theta, state, h, ratios=b.ratios)
        amp_rel = jnp.abs(b.amplitude(theta, state) / model.amplitude(theta, state) - 1)
        return (band - direct).real / model.nsites, amp_rel

    delta, amp_rel = jax.jit(jax.vmap(compare, (None, 0)))(
        jnp.asarray(v["theta"]), jnp.asarray(v["checks"])
    )
    print("Boundary minus exact local energies per site", np.array(delta))
    print("Boundary vs exact amplitude rel error", np.array(amp_rel))
    assert np.max(np.abs(delta)) < 1e-4
    assert np.max(np.abs(amp_rel)) < 1e-2


def statistics(v):
    data = v["series"]
    assert np.all(np.isfinite(data)) and np.isfinite(v["history"]).all()
    assert np.all(v["checks"].sum(-1) == int(v["length"]) ** 2 // 2)
    chain_means = data.mean(1)
    means = chain_means.mean(1)
    sem = chain_means.std(1, ddof=1) / np.sqrt(chain_means.shape[1])
    print("Random and sequential E, M^2", means, "chain SEM", sem)
    if v["length"] == 8:
        assert np.max(np.abs(means[:, 0] + 0.619019)) < 0.02
        assert np.max(np.abs(means[:, 1] - 0.13503)) < 0.05
        assert abs(means[0, 0] - means[1, 0]) < 0.003
        assert v["history"][:10].mean() > v["history"][-20:].mean()
        print(
            "Mean over first 10, last 20 steps",
            v["history"][:10].mean(),
            v["history"][-20:].mean(),
        )


def published_fit():
    """Cross-check only. The whole-lattice columns are from Liu et al. Table IV."""
    size = np.array([8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32])
    energy = [
        -0.619019,
        -0.628600,
        -0.635143,
        -0.639882,
        -0.643489,
        -0.646259,
        -0.648531,
        -0.650387,
        -0.651938,
        -0.654391,
        -0.656251,
    ]
    order = [
        0.13503,
        0.11910,
        0.10974,
        0.10364,
        0.10065,
        0.09830,
        0.09621,
        0.09578,
        0.0948,
        0.094,
        0.094,
    ]
    e, m2 = np.polyfit(1 / size, np.column_stack([energy, order]), 2)[-1]
    print("Table IV data only, extrapolated E, M^2, M", e, m2, np.sqrt(m2))
    assert abs(e + 0.66940) < 2e-5 and abs(m2 - 0.0924) < 0.0011


def cutoff_check(v):
    eps = v["epsilon"]
    print("Median amplitude errors by cutoff", np.median(eps, axis=1))
    assert np.isfinite(eps).all()
    assert np.median(eps[-1]) < np.median(eps[0])
    # Also verify the scalable boundary-MPS reference denominator path.
    length = int(v["length"])
    ref_chi = int(v["cutoffs"][-1]) if length == 8 else 4
    scaled = cutoff_errors(length, v["theta"], v["cutoffs"][:2], reference_chi=ref_chi)[
        "epsilon"
    ]
    np.testing.assert_allclose(scaled, eps[:2], rtol=1e-4, atol=1e-6)
    if length == 8:
        assert np.max(eps[-1]) < 1e-6


def untied_step_check():
    """Exercise independent-tensor sign-gradient update with O(P) energy_gradient."""
    model = PEPS(3, 3, 2, fermionic=False)
    h = vmc.pauli_local(operator(model.nsites, square(3)))
    boundary = BoundaryMPS(model, 3)
    states = jnp.tile(jnp.arange(9, dtype=jnp.int32) % 2, (4, 1))

    def run(real):
        return optimize(
            model,
            boundary,
            h,
            states,
            jax.random.key(19),
            [1, 0, 0, 0],
            1,
            tied=False,
            chunk=2,
            real=real,
        )

    theta, samples, _, hist = run(True)
    complex_theta, reference, _, energies = run(False)
    initial = heisenberg_start(model)
    update = theta - initial
    assert np.isfinite(update).all() and np.any(update)
    np.testing.assert_allclose(update, complex_theta - initial, atol=1e-10, rtol=1e-10)
    assert theta.shape == (model.nparams,) and np.isfinite(hist).all()
    np.testing.assert_array_equal(samples, reference)
    np.testing.assert_allclose(hist, energies, atol=1e-10, rtol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    out = output_directory(parser, __file__, parser.parse_args().out)
    jax.config.update("jax_enable_x64", True)
    with np.load(out / "observables.npz") as v:
        cutoff_check(v)
        statistics(v)
        frustrated(v)
        published_fit()
        scores_check()
        energy_check(v)
        untied_step_check()


if __name__ == "__main__":
    main()
