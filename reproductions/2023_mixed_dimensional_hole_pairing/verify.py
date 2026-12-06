"""Independent small-ladder Gibbs reference and checks of the archived curves."""

import argparse
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm
import tensorcircuit as tc

from ladder import (
    HOLE_WEIGHTS,
    charge_sums,
    ladder_terms,
    observables,
    reference,
    spin_sums,
)
from tencirlab import thermal_mps
from tencirlab.reproduction_io import add_output_argument, output_directory


def fock_hamiltonian(hopping, exchange):
    """Occupation-basis construction on a 2 × 2 ladder with explicit parity strings."""
    basis = list(product(range(3), repeat=4))
    index = {s: i for i, s in enumerate(basis)}
    matrix = np.zeros((81, 81))
    for i, state in enumerate(basis):
        matrix[i, i] -= 0.3 * sum(site != 0 for site in state)
        for a, b, kind in ((0, 1, 0), (2, 3, 0), (0, 2, 1), (1, 3, 1)):
            sa, sb = state[a], state[b]
            if sa == sb:
                continue
            swapped = list(state)
            swapped[a], swapped[b] = sb, sa
            j = index[tuple(swapped)]
            if sa and sb:
                matrix[i, i] -= exchange[kind] / 2
                matrix[j, i] += exchange[kind] / 2
            else:
                occupied_between = sum(x != 0 for x in state[a + 1 : b])
                matrix[j, i] -= hopping[kind] * (-1) ** occupied_between
    return matrix


def verify_ladder(hopping, exchange):
    h = fock_hamiltonian(hopping, exchange)
    exact = expm(-0.25 * h)
    exact /= np.linalg.norm(exact)
    bonds, terms = ladder_terms(2, hopping, exchange)
    step = thermal_mps.thermal_step(bonds, terms, jnp.array([0, 1, 1]), 81)
    errors = []
    for dt in (0.05, 0.025):
        state = thermal_mps.infinite_temperature(4, 3, 81)
        for _ in range(round(0.25 / dt)):
            state = step(state, dt)
        mps = tc.MPSCircuit(8, dim=3, tensors=state, center_position=0)
        amp = np.asarray(mps.wavefunction()).reshape((3,) * 8)
        amp = amp.transpose(0, 2, 4, 6, 1, 3, 5, 7).reshape(81, 81)
        errors.append(np.max(np.abs(amp - exact)))
    assert errors[1] < 0.27 * errors[0]
    np.testing.assert_allclose(amp, exact, atol=1.5e-5, rtol=0)
    uniforms = jax.random.uniform(jax.random.key(17), (8, 65536)).T
    draws = np.asarray(
        jax.lax.map(lambda row: mps.sample(status=row), uniforms, batch_size=1024)
    )[:, ::2]
    observed = np.bincount(draws @ np.array([27, 9, 3, 1]), minlength=81) / len(draws)
    probability = np.sum(exact**2, axis=1)
    bounds = 6 * np.sqrt(probability * (1 - probability) / len(draws)) + 1 / len(draws)
    np.testing.assert_array_less(np.abs(observed - probability), bounds)
    print(
        f"2 × 2 ladder {hopping}: max amplitude errors {errors[0]:.3g}, {errors[1]:.3g}"
    )


def verify_estimators():
    rows = np.array(list(product(range(3), repeat=6)))
    rows = np.repeat(rows, 1 + (rows[:, 0] == 1) + 2 * (rows[:, 3] == 2), axis=0)
    h = rows == 0
    count = h.sum(axis=1)
    mask = np.abs(h[:, ::2].sum(axis=1) - h[:, 1::2].sum(axis=1)) <= 1
    weights = np.zeros(len(rows))
    for n, p in zip((2, 3, 4), HOLE_WEIGHTS):
        selected = mask & (count == n)
        weights[selected] = p / selected.sum()
    corr = [[] for _ in range(3)]
    strength = []
    for i in range(3):
        for j in range(3):
            a, b = h[:, 2 * i], h[:, 2 * j + 1]
            corr[abs(i - j)].append(
                (weights @ (a & b)) / ((weights @ a) * (weights @ b)) - 1
            )
        a, b = rows[:, 2 * i], rows[:, 2 * i + 1]
        occupied = (a != 0) & (b != 0)
        w = weights[occupied] / weights[occupied].sum()
        za, zb = 3 - 2 * a[occupied], 3 - 2 * b[occupied]
        strength.append(-((w @ (za * zb)) - (w @ za) * (w @ zb)))
    expected = [np.mean(values) for values in [*corr, strength]]
    np.testing.assert_allclose(
        observables(np.asarray(charge_sums(rows)), np.asarray(spin_sums(rows))),
        expected,
        atol=1e-12,
    )


def verify_archive(directory):
    with np.load(directory / "summary.npz") as archive:
        data = {k: np.asarray(archive[k]) for k in archive.files}
        i = np.flatnonzero(data["temperature"] == 0.8).item()
        diff = data["spatial"][i] - reference("figure2_theory")["g2"]
        rmse = np.sqrt(np.mean(diff**2))
        assert rmse < 0.012
        assert np.all(np.diff(data["spatial"][:, 0]) > 0) and np.all(
            np.diff(data["spin"]) > 0
        )
        readings = reference("figure3_theory_readings")
        assert (
            data["spin"][0]
            <= readings["spin"].min()
            <= readings["spin"].max()
            <= data["spin"][-1]
        )
        measured = np.interp(readings["spin"], data["spin"], data["spatial"][:, 0])
        np.testing.assert_allclose(measured, readings["rung"], rtol=0, atol=0.03)
        old = reference("tcng_temperature")
        np.testing.assert_allclose(data["temperature"], old["temperature"])
        for y, err, field in (
            (data["spatial"][:, 0], data["spatial_error"][:, 0], "rung"),
            (data["spin"], data["spin_error"], "spin"),
        ):
            np.testing.assert_array_less(
                np.abs(y - old[field]),
                4.5 * np.hypot(err, old[field + "_sem"]) + 0.0015,
            )
        largest = np.max(np.abs(measured - readings["rung"]))
        print(
            f"Fig. 2(a) RMSE {rmse:.5f}, Fig. 3(a) maximum absolute difference "
            f"{largest:.5f} across {len(readings)} readings"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    verify_ladder((0.0, 0.7), (1.0, 0.047))
    verify_ladder((3.57, 0.9), (1.0, 0.06))
    verify_estimators()
    verify_archive(out)
