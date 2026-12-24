"""Compare both panels with the published maximizing k and peak magic."""

import argparse
from pathlib import Path

import numpy as np

from tencirlab._reproduction_io import add_output_argument, output_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    source = Path(__file__).resolve().parent / "reference" / "figure5.csv"
    sizes, optimal_k, peak_per_qubit = np.loadtxt(
        source, delimiter=",", skiprows=1, unpack=True
    )
    with np.load(out / "figure5.npz") as data:
        np.testing.assert_array_equal(data["sizes"], sizes)
        peaks = data["peak_entropy"]
    np.testing.assert_array_equal(np.nanargmax(peaks, axis=1) + 2, optimal_k)
    observed = np.nanmax(peaks, axis=1) / sizes
    np.testing.assert_allclose(observed, peak_per_qubit, atol=4e-4, rtol=0)
    print(f"All {len(sizes)} maximizing k match.")
    max_error = np.max(np.abs(observed - peak_per_qubit))
    print(f"Maximum digitized curve error: {max_error:.2g}")


if __name__ == "__main__":
    main()
