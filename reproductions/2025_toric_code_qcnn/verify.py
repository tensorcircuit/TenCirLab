"""Validate exact checks and compare the sampled QCNN curves with the paper."""

import argparse
from pathlib import Path

import numpy as np

from tencirlab._reproduction_io import add_output_argument, output_directory

REFERENCE = Path(__file__).resolve().parent / "reference" / "paper_readings.npz"


def noise_check(data, label):
    rate, mean, error = (data[f"{label}_{key}"] for key in ("rate", "mean", "error"))
    exact = (1 - 2 * rate) ** 4
    np.testing.assert_array_equal(mean[0], 1)
    assert np.all(np.abs(mean[:, 0] - exact) <= 5 * error[:, 0] + 0.004)
    if mean.shape[1] == 7:
        np.testing.assert_allclose(mean[:, 0], exact, atol=0.002, rtol=0)
    assert mean[-1, -1] < mean[-1, 0]
    return mean.shape[1]


def critical_rows(data, label):
    field = data[f"{label}_field"]
    indices = np.flatnonzero(field == 1)
    assert indices.size == 2 and indices[1] == indices[0] + 1
    assert np.count_nonzero(np.diff(field) == 0) == 1 and np.all(np.diff(field) >= 0)
    e = data[f"{label}_energy"][indices]
    np.testing.assert_allclose(e[0], e[1], atol=1e-12, rtol=0)
    return indices


def readout_checks(data):
    for label in ("y_unpaired", "y_paired"):
        critical_rows(data, label)
    paper_scale = noise_check(data, "pauli_z") == noise_check(data, "pauli_y") == 7
    for prefix in ("z", "y_unpaired", "y_paired"):
        values = data[f"{prefix}_mean"]
        energies = data[f"{prefix}_energy"]
        assert np.all(np.isfinite(values)) and np.all(np.abs(values) <= 1)
        np.testing.assert_equal(values.shape[0], len(energies))
        # The all-zero toric input always provides an energy bound of -1 per check.
        assert np.max(energies) < -0.99
        if paper_scale:
            assert values[0, -1] > values[-1, -1] + 0.20
    return paper_scale


def report_residual(
    data, source, label, coordinate, *, key=None, mask=slice(None), shared_only=False
):
    values = data[f"{label}_mean"][mask]
    x = data[f"{label}_{coordinate}"][mask]
    residuals = []
    counts = []
    for depth, trace in enumerate(values.T):
        ref = source[f"{key or label}_{depth}"]
        if shared_only:
            sample, reference = np.nonzero(np.abs(x[:, None] - ref[:, 0]) < 5e-5)
            diff = trace[sample] - ref[reference, 1]
        else:
            diff = trace - np.interp(x, ref[:, 0], ref[:, 1])
        residuals.append(np.sqrt(np.mean(diff**2)))
        counts.append(diff.size)
    formatted = np.array2string(np.asarray(residuals), precision=5)
    comparison = "shared-grid" if shared_only else "interpolated-reference"
    print(f"{key or label} {comparison} RMS by depth: {formatted}, points {counts}")
    return residuals


def threshold(data, label, published):
    p, values = (data[f"{label}_{key}"] for key in ("rate", "mean"))
    delta = values[:, -1] - values[:, 3]
    indices = np.flatnonzero(
        (delta[:-1] > 0)
        & (delta[1:] <= 0)
        & (values[:-1, 3] > 0.55)
        & (values[:-1, 3] < 0.97)
    )
    roots = p[indices] - delta[indices] * np.diff(p)[indices] / np.diff(delta)[indices]
    assert roots.size == 1, f"{label} has ambiguous depth-3/6 crossings {roots}"
    crossing = roots[0]
    assert abs(crossing - published) < 0.0025
    print(f"{label} depth-3/6 crossing {100*crossing:.3f}%, paper {100*published:.2f}%")


def compare(data, source):
    for label, published in (("pauli_z", 0.0228), ("pauli_y", 0.0348)):
        residual = report_residual(data, source, label, "rate")
        assert residual[0] < 0.01 and max(residual[1:]) < 0.10
        threshold(data, label, published)
    field = data["z_field"]
    report_residual(data, source, "z", "field", shared_only=True)
    near = (0.29 <= field) & (field <= 0.37)
    report_residual(
        data, source, "z", "field", key="z_inset", mask=near, shared_only=True
    )
    report_residual(data, source, "z", "field", key="z_inset", mask=near)
    slopes = np.min(np.gradient(data["z_mean"], field, axis=0)[near], axis=0)
    assert np.all(np.diff(slopes) < 0)
    curvature = np.gradient(np.gradient(data["z_energy"], field), field)
    peak = field[near][np.argmin(curvature[near])]
    print(f"Z-field curvature peak at {peak:.3f}. Steepest slopes {slopes.round(2)}.")
    unpaired = compare_y(data, source, "y_unpaired")
    paired = compare_y(data, source, "y_paired")
    assert unpaired[-1] < unpaired[0] and paired[-1] > paired[0] + 0.10


def compare_y(data, source, label):
    fields = data[f"{label}_field"]
    mean = data[f"{label}_mean"]
    critical = critical_rows(data, label)
    # Compare corresponding curve vertices to keep both h_Y=1 limits.
    refs = np.stack([source[f"{label}_{i}"] for i in range(mean.shape[1])], axis=1)
    np.testing.assert_allclose(
        refs[:, :, 0], np.broadcast_to(fields[:, None], mean.shape), atol=5e-5, rtol=0
    )
    diff = mean - refs[:, :, 1]
    rms = np.sqrt(np.mean(diff**2, axis=0))
    print(f"{label} RMS by depth: {rms.round(5)}")
    print(f"{label} h_Y=1 topological and polarized: {mean[critical].round(5)}")
    print(f"{label} h_Y=1 paper: {refs[critical, :, 1].round(5)}")
    assert np.max(rms) < 0.05
    assert np.max(np.abs(diff[critical])) < 0.09
    assert mean[critical[0], -1] - mean[critical[1], -1] > 0.45
    assert np.max(np.abs(mean[critical[1] :, 1:])) < 0.15
    return mean[fields == 0.9][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    with np.load(out / "observables.npz", allow_pickle=False) as data:
        if readout_checks(data):
            with np.load(REFERENCE, allow_pickle=False) as source:
                compare(data, source)
    print("Toric QCNN checks passed.")


if __name__ == "__main__":
    main()
