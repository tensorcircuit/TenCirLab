"""Independent statevector check and published-curve comparisons for Fig. 2."""

import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from main import DT, FIELD, configure, magnetization
from tencirlab._reproduction_io import add_output_argument, output_directory

REFERENCE = Path(__file__).resolve().parent / "reference"


def exact(size, steps):
    n = size**2
    basis = jnp.arange(2**n, dtype=jnp.int32)
    z = 1 - 2 * ((basis[:, None] >> jnp.arange(n)) & 1)
    spin = z.reshape(-1, size, size)
    energy = (spin[:, :, 1:] * spin[:, :, :-1]).sum(axis=(1, 2)) + (
        spin[:, 1:, :] * spin[:, :-1, :]
    ).sum(axis=(1, 2))
    center = size // 2 * (size + 1)
    flip = basis ^ (1 << center)
    angle = FIELD * DT / 2

    def field(state):
        def rotate(site, vector):
            return (
                jnp.cos(angle) * vector
                + 1j * jnp.sin(angle) * vector[basis ^ (1 << site)]
            )

        return jax.lax.fori_loop(0, n, rotate, state)

    def run(initial, phase):
        def step(state, _):
            state = field(phase * field(state))
            return state, jnp.vdot(state, state[flip]).real

        return jax.lax.scan(step, initial, None, length=max(steps))[1]

    initial = jnp.full((2**n,), 2.0 ** (-n / 2), dtype=jnp.complex128)
    curve = jax.jit(run)(initial, jnp.exp(1j * DT * energy))
    return np.r_[1.0, np.asarray(curve)[np.asarray(steps) - 1]]


def _reference(path, series):
    with path.open(newline="") as stream:
        return {
            round(float(row["Jt"]) / DT): float(row["value"])
            for row in csv.DictReader(stream)
            if row["series"] == series
        }


def _compare(run, path, series):
    refs = _reference(path, series)
    indices = [
        (i, round(t / DT))
        for i, t in enumerate(run["time"])
        if t > 0 and round(t / DT) in refs
    ]
    index, step = zip(*indices)
    errors = run["magnetization"][:, index] - np.asarray([refs[i] for i in step])
    for bond, err in zip(run["bond"], errors):
        print(
            f"{series}, chi={bond}, {len(index)} common times: "
            f"max error {np.max(np.abs(err)):.3g}, RMS {np.sqrt(np.mean(err**2)):.3g}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    configure()
    steps = (4, 8, 12)
    expected = exact(3, steps)
    for sectors in (1, 2):
        # Bond 256 is exact on nine sites, so both layouts must agree.
        value, _, _ = magnetization(3, 256, steps, sectors)
        print(f"3 × 3 exact, {sectors} sectors: {np.abs(value - expected)}")
        np.testing.assert_allclose(value, expected, atol=1e-6, rtol=0)
    expected = exact(4, steps)
    value, halves, spread = magnetization(4, 32, steps)
    errors = np.abs(np.asarray(value) - expected)
    print(f"4 × 4 exact: {expected}, absolute errors: {errors}")
    np.testing.assert_allclose(value, expected, atol=2e-3, rtol=0)
    assert np.all(halves[1:] >= 4)
    assert np.max(spread) < 2e-3
    value, _, _ = magnetization(6, 16, steps)
    exact_s3 = _reference(REFERENCE / "tfim6x6_exact.csv", "tf6_exact")
    expected_s3 = np.asarray([exact_s3[s] for s in (0, *steps)])
    print(f"6 × 6 Fig. S3(c) exact absolute errors: {np.abs(value - expected_s3)}")
    np.testing.assert_allclose(value, expected_s3, atol=4e-3, rtol=0)

    if (out / "magnetization.npz").exists():
        with np.load(out / "magnetization.npz") as run:
            if int(run["size"]) == 11:
                _compare(run, REFERENCE / "asoc_11x11.csv", "1024")


if __name__ == "__main__":
    main()
