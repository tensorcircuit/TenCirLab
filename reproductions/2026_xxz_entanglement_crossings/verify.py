"""Compare the scanned exponents with Table S1 and check parity protection."""

import argparse

import numpy as np

from tencirlab._reproduction_io import add_output_argument, output_directory


def verify(data):
    """Check the predicted opening orders and the published 10-spin slopes."""
    exponents = data["exponents"]
    expected = np.array(
        [
            [1.00, 1.99, 2.97],
            [np.nan, 1.00, np.nan],
            [np.nan, np.nan, 1.00],
            [2.00, 1.00, 1.00],
        ]
    )
    if data["length"] == 10:
        counts = np.bincount(data["events"][:, 2].astype(int), minlength=4)[1:]
        np.testing.assert_array_equal(counts, [179, 65, 5])
        np.testing.assert_allclose(exponents, expected, atol=0.12, rtol=0)
    else:
        rows = [0, 0, 1, 3]
        columns = [0, 1, 1, 0]
        np.testing.assert_allclose(
            exponents[rows, columns], expected[rows, columns], atol=0.12, rtol=0
        )

    odd = data["events"][:, 2] % 2 == 1
    parity_gaps = data["gaps"][1][:, odd]
    assert np.all(np.median(parity_gaps, axis=1) < 1e-9)
    assert np.median(data["gaps"][0, 0, odd]) > 1e-7


def main():
    """Verify stored or freshly computed results."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    with np.load(out / "observables.npz") as data:
        verify(data)


if __name__ == "__main__":
    main()
