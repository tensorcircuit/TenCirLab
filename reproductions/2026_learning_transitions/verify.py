"""Verify the Gaussian transfer, Bayes/Born identity and output curves."""

from argparse import ArgumentParser
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from main import bootstrap_curves, collapse
from tencirlab.ising import ising_boundary_correlation, stripe_edges
from tencirlab._reproduction_io import add_output_argument, output_directory

REFERENCE = Path(__file__).resolve().parent / "reference" / "author_observables.npz"


def quantum_check():
    horizontal, vertical = stripe_edges(2)
    edges = np.concatenate((horizontal.reshape(-1, 2), vertical.reshape(-1, 2)))
    split = horizontal.size // 2
    nodes = 4
    beta, gamma = 0.38, 0.61
    masks = 1 << np.arange(len(edges))
    records = 2 * ((np.arange(1 << len(edges))[:, None] & masks) != 0) - 1
    prior_gate = jnp.diag(jnp.exp(beta * jnp.array([1.0, -1.0, -1.0, 1.0]) / 2))

    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        prior = tc.Circuit(nodes + 1)
        for site in range(nodes):
            prior.h(site)  # pylint: disable=no-member
        for left, right in edges:
            prior.apply_general_gate(
                tc.gates.any_gate(prior_gate), int(left), int(right)
            )
        initial = prior.state()
        initial /= jnp.linalg.norm(initial)

        @jax.jit
        def branch(record):
            circuit = tc.Circuit(nodes + 1, inputs=initial)
            for k, (left, right) in enumerate(edges):
                diagonal = jnp.sqrt(
                    (1 + gamma * record[k] * jnp.array([1.0, -1.0, -1.0, 1.0])) / 2
                )
                kraus = tc.gates.any_gate(jnp.diag(diagonal))
                circuit.apply_general_gate(kraus, int(left), int(right))
            circuit.cnot(nodes - 2, nodes)  # pylint: disable=no-member
            circuit.cnot(nodes - 1, nodes)  # pylint: disable=no-member
            return jnp.sum(jnp.abs(circuit.state().reshape(-1, 2)) ** 2, axis=0)

        probabilities = jax.vmap(branch)(records)
    coupling = beta + jnp.arctanh(gamma) * records
    correlation = jax.vmap(ising_boundary_correlation)(
        coupling[:, :split].reshape(-1, *horizontal.shape[:-1]),
        coupling[:, split:].reshape(-1, *vertical.shape[:-1]),
    )
    born = probabilities.sum(axis=1)
    signed = probabilities @ jnp.array([1.0, -1.0])
    np.testing.assert_allclose(born.sum(), 1.0, atol=2e-12, rtol=0)
    np.testing.assert_allclose(signed / born, correlation, atol=2e-12, rtol=0)
    clean = ising_boundary_correlation(
        jnp.full(horizontal.shape[:-1], beta), jnp.full(vertical.shape[:-1], beta)
    )
    np.testing.assert_allclose(born @ correlation, clean, atol=2e-12, rtol=0)
    print(f"Born/Bayes check passed for all {len(records)} measurement records.")


def reference_fgs(horizontal, vertical):
    """Native dense FGS evolution for a small, signed validation case."""
    n = horizontal.shape[1] + 1
    eye = jnp.eye(n)
    order = jnp.arange(n)
    antisymmetry = jnp.sign(order - order[:, None])
    left = jnp.concatenate((jnp.ones(1), jnp.tanh(horizontal[0])))
    initial = antisymmetry * left[:, None] * left
    hadamard = jnp.block([[eye, eye], [eye, -eye]]) / jnp.sqrt(2.0)
    i = jnp.arange(1, n - 1)
    solver = tc.FGSSimulator(n, alpha=jnp.concatenate((eye, initial)))
    for col, vertical_row in enumerate(vertical):
        majorana = jnp.zeros((2 * n, 2 * n)).at[n + i, i + 1].set(-2 * vertical_row)
        solver.evol_ihamiltonian(hadamard @ (majorana + majorana.T) @ hadamard)
        if col < len(vertical) - 1:
            tanh = jnp.concatenate((jnp.ones(1), jnp.tanh(horizontal[col + 1])))
            log = jnp.log(jnp.abs(tanh))
            solver.evol_ihamiltonian(jnp.diag(jnp.concatenate((-log, log))))
            sign = jnp.tile(jnp.sign(tanh), 2)
            solver = tc.FGSSimulator(n, alpha=solver.get_alpha() * sign[:, None])
    u, v = solver.get_bogoliubov_uv()
    pairing = jnp.linalg.solve(u.T, v.T).T
    right = jnp.tanh(horizontal[-1])
    matrix = antisymmetry[1:, 1:] * right[:, None] * right
    overlap = eye[1:, 1:] + pairing[1:, 1:] @ matrix.T
    return right @ jnp.linalg.solve(overlap, pairing[0, 1:])


def gaussian_check():
    horizontal = jnp.array(
        [
            [0.35, -0.4, 0.6, 1.1],
            [-0.12, -0.8, 0.43, 0.46],
            [0.88, -0.92, 0.33, -0.73],
            [1.02, -0.51, 0.14, 0.7],
        ]
    )
    vertical = jnp.array([[-0.3, 0.54, 0.12], [0.71, 0.21, -0.3], [0.63, -0.13, 1.14]])
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        reference = reference_fgs(horizontal, vertical)
    accelerated = ising_boundary_correlation(horizontal, vertical)
    np.testing.assert_allclose(accelerated, reference, atol=2e-12, rtol=0)
    beta_c = np.log1p(np.sqrt(2.0)) / 2
    horiz_c, vert_c = stripe_edges(8)
    clean_c = ising_boundary_correlation(
        jnp.full(horiz_c.shape[:-1], beta_c), jnp.full(vert_c.shape[:-1], beta_c)
    )
    np.testing.assert_allclose(clean_c, np.sqrt(2) - 1, atol=1e-12, rtol=0)
    print("Signed fast transfer agrees with the native TCNG FGS evolution.")


def physics_checks(data):
    for target in ("critical", "thermal", "nishimori"):
        assert len(data[f"{target}_sizes"]) >= 2
        assert np.all(np.isfinite(data[f"{target}_fit"]))
        assert np.all(np.isfinite(data[f"{target}_fit_error"]))
        assert np.all(np.isfinite(data[f"{target}_fit_window"]))
        for size in data[f"{target}_sizes"]:
            value = data[f"{target}_{size}_value"]
            assert np.all(np.isfinite(value))
            entropy, signed, square, absolute = value.T
            assert np.all((0 <= entropy) & (entropy <= 1.0 + 1e-13))
            assert np.all(abs(signed) <= absolute + 1e-13)
            assert np.all(square <= absolute + 1e-13)
    for size in data["critical_sizes"]:
        value = data[f"critical_{size}_value"]
        uncertainty = data[f"critical_{size}_sem"][:, 1]
        assert np.all(abs(value[:, 1] - (np.sqrt(2) - 1)) < 6 * uncertainty + 0.004)


def paper_checks(data, paper):
    for target in ("critical", "thermal", "nishimori"):
        residuals = []
        wide_residuals = []
        for size in data[f"{target}_sizes"]:
            key = f"{target}_{size}"
            x = data[f"{key}_x"]
            px = paper[f"{key}_x"]
            common = (x >= px.min()) & (x <= px.max())
            author = np.interp(x[common], px, paper[f"{key}_entropy"])
            rms = np.sqrt(np.mean((data[f"{key}_value"][common, 0] - author) ** 2))
            residuals.append(rms)
            if target == "critical":
                distance = np.min(abs(x[:, None] - px), axis=0)
                assert np.max(distance) < 1e-12
            if target == "thermal":
                wide_x = paper[f"{key}_wide_x"]
                full_grid = np.concatenate((px, wide_x))
                distance = np.min(abs(x[:, None] - full_grid), axis=0)
                assert np.max(distance) < 1e-12
                model = np.interp(wide_x, x, data[f"{key}_value"][:, 0])
                wide_residuals.append(
                    np.sqrt(np.mean((model - paper[f"{key}_wide_entropy"]) ** 2))
                )
        print(f"{target} RMS vs Zenodo: {np.array(residuals).round(5)}")
        assert max(residuals) < 0.035
        if wide_residuals:
            print(
                f"thermal broad scan RMS vs Zenodo: {np.array(wide_residuals).round(5)}"
            )
            assert max(wide_residuals) < 0.035
    assert 0.55 < data["critical_fit"][0] < 0.65
    assert 0.98 < data["thermal_fit"][0] < 1.02
    assert 0.76 < data["nishimori_fit"][0] < 0.81


def collapse_check():
    """Recover a known polynomial collapse and the original chain-resampling order."""
    field = np.linspace(0.54, 0.66, 11)
    critical, nu, eta = 0.60, 2.2, 0.075
    rows = {}
    for size in (8, 16, 32):
        relative = size / 8
        x = (field / critical - 1) * relative ** (1 / nu)
        curve = (0.35 - 0.9 * x + 0.4 * x**2) / relative ** (eta / nu)
        chains = curve[:, None] + 0.001 * (np.arange(8) - 3.5)
        rows[size] = (field, chains[:, :, None])
    fit, _ = collapse(rows, "critical", degree=2, repeats=0)
    np.testing.assert_allclose(fit, [critical, nu, eta], rtol=0, atol=1e-8)

    groups = [np.arange(15.0).reshape(3, 5), np.arange(6.0).reshape(2, 3)]
    for independent in (False, True):
        rng = np.random.default_rng(681)
        expected = []
        for _ in range(4):
            sample = []
            for group in groups:
                width = group.shape[1]
                shape = group.shape if independent else (1, width)
                indices = rng.integers(width, size=shape)
                sample.extend(np.take_along_axis(group, indices, axis=1).mean(axis=1))
            expected.append(sample)
        actual = bootstrap_curves(
            groups,
            4,
            independent=independent,
            rng=np.random.default_rng(681),
            block_size=2,
        )
        np.testing.assert_allclose(actual, expected, atol=1e-14)


def main():
    parser = ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    jax.config.update("jax_enable_x64", True)
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        gaussian_check()
        quantum_check()
        collapse_check()
    with np.load(out / "observables.npz", allow_pickle=False) as data:
        physics_checks(data)
        if np.any(np.asarray(data["critical_sizes"]) == 128):
            with np.load(REFERENCE, allow_pickle=False) as paper:
                paper_checks(data, paper)
    print("Learning-transition checks passed.")


if __name__ == "__main__":
    main()
