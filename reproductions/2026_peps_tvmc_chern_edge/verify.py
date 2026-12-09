"""Validate saved densities against an independent exact quench calculation."""

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from tencirlab._reproduction_io import add_output_argument, output_directory


def exact_densities(rows, columns, particles, times):
    adjacency = np.eye(columns, k=1) + np.eye(columns, k=-1)
    phase = np.diag(np.exp(-2j * np.pi / 3 * np.arange(columns)))
    vertical = np.kron(np.eye(rows, k=1), phase)
    hopping = -np.kron(np.eye(rows), adjacency) - vertical - vertical.conj().T
    pinned = hopping.copy()
    pinned[-columns, -columns] -= 1
    ground = np.linalg.eigh(hopping)[1][:, :particles]
    initial = np.linalg.eigh(pinned)[1][:, :particles]
    background = (np.abs(ground) ** 2).sum(axis=1)
    frames = [
        (np.abs(expm(-1j * time * hopping) @ initial) ** 2).sum(axis=1)
        for time in times
    ]
    return background, frames


def report(output, upstream):
    with np.load(output) as archive:
        data = dict(archive.items())
    check_summary(data, upstream)


def check_summary(data, upstream):
    rows, columns = data["shape"]
    particles = data["particles"]
    background, exact = exact_densities(rows, columns, particles, data["times"])
    np.testing.assert_allclose(data["background"], background, atol=2e-12)
    np.testing.assert_allclose(data["exact_density"], exact, atol=2e-12)
    np.testing.assert_allclose(data["density"].sum(axis=1), particles, atol=2e-11)
    density = data["density"]
    stderr = data["density_stderr"]
    assert np.all((0 <= density) & (density <= 1))
    assert np.all(np.isfinite(stderr) & (stderr > 0))
    assert np.all(np.isfinite(data["infidelity"]))
    assert np.all(data["effective_samples"] > 1)
    assert np.all(data["effective_samples"] <= data["measurement_samples"])

    if upstream:
        with np.load(upstream) as archived:
            for name in ("times", "background", "exact_density"):
                np.testing.assert_allclose(data[name], archived[name], atol=2e-12)
            delta = np.sqrt(np.mean((density - archived["density"]) ** 2, axis=1))
            print("PEPS density RMSE versus upstream:", delta)

    error = data["density"] - data["exact_density"]
    rmse = np.sqrt(np.mean(error**2, axis=1))
    maximum = np.max(np.abs(error), axis=1)
    print("PEPS density RMSE versus exact:", rmse)
    print("Maximum site error:", maximum)
    print("Infidelity:", data["infidelity"])
    print(
        "Effective sample fraction:",
        data["effective_samples"] / data["measurement_samples"],
    )
    if (rows, columns) == (6, 6):
        np.testing.assert_array_equal(data["times"], [0, 2, 4, 8])
        np.testing.assert_array_equal(
            np.argmax(density - background, axis=1),
            np.argmax(np.asarray(exact) - background, axis=1),
        )
        print("Frames reaching or exceeding the upstream RMSE target of 0.001:")
        print(data["times"][rmse >= 0.001])
        # The final frame has a separate regression bound documented in the README.
        np.testing.assert_array_less(rmse, [0.001, 0.001, 0.001, 0.0015])
        np.testing.assert_array_less(maximum, 0.003)
        np.testing.assert_array_less(
            data["infidelity"] + 3 * data["infidelity_stderr"], 0.003
        )
        assert np.all(data["effective_samples"] > data["measurement_samples"] / 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    parser.add_argument("--output", type=Path, help="Path to a specific summary file.")
    parser.add_argument("--upstream", type=Path)
    args = parser.parse_args()
    directory = output_directory(parser, __file__, args.out)
    report(args.output or directory / "summary.npz", args.upstream)


if __name__ == "__main__":
    main()
