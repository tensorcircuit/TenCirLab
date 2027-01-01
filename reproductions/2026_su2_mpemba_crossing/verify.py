"""Compare the SU(2) crossing and single-circuit quantiles with published values."""

import argparse
from pathlib import Path

import numpy as np

from tencirlab._reproduction_io import add_output_argument, output_directory

REFERENCE = Path(__file__).with_name("reference")


def read_reference(filename, columns):
    return np.loadtxt(REFERENCE / filename, delimiter=",", skiprows=1, usecols=columns)


def verify(out):
    with np.load(out / "asymmetry.npz") as data:
        layers, averaged, coarse, quantiles, single = (
            data[name]
            for name in ("depths", "averaged", "coarse", "quantiles", "single")
        )

    crossing = averaged[1] - averaged[0]
    assert np.all(crossing[:2] > 0)
    assert np.all(crossing[2:] < 0)
    np.testing.assert_allclose(single[:, :, 1::2], single[:, :, :-1:2], atol=2e-5)

    if layers[-1] != 12:
        return

    table = read_reference("table_s2.csv", (1, 2)).T
    figure = read_reference("figure_s1.csv", (2, 3, 4, 5)).reshape(2, len(layers), 4)
    np.testing.assert_allclose(averaged[:, : table.shape[1]], table, atol=0.006, rtol=0)
    np.testing.assert_allclose(averaged, figure[:, :, 0], atol=0.006, rtol=0)
    np.testing.assert_allclose(averaged, coarse, atol=0.008, rtol=0)

    published = figure[:, :, 1:].transpose(2, 0, 1)
    target_rank = np.array([0.1, 0.5, 0.9])[:, None, None]
    lower_rank = (single[None] < published[:, :, None] - 2e-5).mean(axis=2)
    upper_rank = (single[None] <= published[:, :, None] + 2e-5).mean(axis=2)
    rank_error = np.maximum(lower_rank - target_rank, target_rank - upper_rank).max()
    assert rank_error < 0.16

    figure_error = abs(averaged - figure[:, :, 0]).max()
    table_error = abs(averaged[:, : table.shape[1]] - table).max()
    sampling_shift = abs(averaged - coarse).max()
    print(f"Largest ensemble discrepancy vs Fig. S1: {figure_error:.5f}")
    print(f"Largest ensemble discrepancy vs Table S2: {table_error:.5f}")
    print(f"Largest ensemble change from 262,144 histories: {sampling_shift:.5f}")
    print(
        f"Largest plotted quantile difference: {abs(quantiles - published).max():.5f}"
    )
    print(f"Largest published quantile rank discrepancy: {rank_error:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_output_argument(parser)
    args = parser.parse_args()
    verify(output_directory(parser, __file__, args.out))
