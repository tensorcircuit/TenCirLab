"""Check the numerical claims plotted in Figure 2."""

import argparse
from pathlib import Path

import numpy as np
import tensorcircuit as tc

from main import heisenberg_sector
from tencirlab._reproduction_io import add_output_argument


def check_sector():
    size = 6
    expected = np.array([i for i in range(1 << size) if i.bit_count() == size // 2])
    bits = (expected[:, None] >> np.arange(size - 1, -1, -1)) & 1
    sz = 0.5 - bits
    matrix = np.diag(np.sum(sz[:, :-1] * sz[:, 1:], axis=1))
    for site in range(size - 1):
        rows = np.flatnonzero(bits[:, site] != bits[:, site + 1])
        partners = expected[rows] ^ (3 << (size - 2 - site))
        matrix[rows, np.searchsorted(expected, partners)] = 0.5
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        _, basis, spins, diagonal, hopping, _, _ = heisenberg_sector(size)
        np.testing.assert_array_equal(basis, expected)
        np.testing.assert_array_equal(spins, sz)
        np.testing.assert_allclose(np.diag(diagonal) + hopping.todense(), matrix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    check_sector()
    data_dir = args.out or Path(__file__).resolve().parent / "outputs"
    with np.load(data_dir / "figure2.npz", allow_pickle=False) as archive:
        data = dict(archive)
    steps = data["dt"][-5:]
    fit = data["fit"][-5:]
    np.testing.assert_allclose(
        np.polyfit(np.log(steps), np.log(fit), 1)[0], [1, 2], atol=0.12
    )
    predicted, measured = data["descent"].T
    assert np.all(predicted > 0)
    np.testing.assert_allclose(measured, predicted, rtol=3e-6, atol=1e-9)
    quantiles = data["percentiles"]
    folded, shift_invert = quantiles[:, 1].T
    assert np.all(np.diff(folded) > 0)
    assert np.all(folded > 20 * shift_invert)
    for index, dimension in enumerate(data["dimensions"]):
        counts = data[f"steps_{dimension}"]
        np.testing.assert_allclose(
            quantiles[index], np.percentile(counts, [25, 50, 75], axis=0)
        )
    if data["dimensions"][-1] == 3432:
        assert predicted.min() < 1e-4
        # Rounded values reported in the discussion of Fig. 2(c).
        np.testing.assert_allclose(folded[[0, -1]], [1.1e4, 1.5e8], rtol=0.04)
        assert np.all((shift_invert >= 5) & (shift_invert <= 10))


if __name__ == "__main__":
    main()
