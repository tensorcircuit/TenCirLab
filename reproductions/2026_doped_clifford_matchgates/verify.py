"""Check the first-layer ensemble and the fixed-parity bound."""

import argparse

import numpy as np

from tencirlab._reproduction_io import add_output_argument, output_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    with np.load(out / "figure3.npz", allow_pickle=False) as archive:
        data = dict(archive)
    n = int(data["beta_size"])
    samples = int(data["samples"])
    rates = n ** (-data["betas"])
    deficit = data["deficit_beta"]
    # Each first-layer gate keeps both parities, or only their product.
    # The latter outcome has probability 2(1-q)/3; independent bonds give
    # a binomial distribution for the first-layer participation entropy.
    p = 2 * (1 - rates) / 3
    expected = n - (n // 2) * p
    sigma = np.sqrt((n // 2) * p * (1 - p) / samples)
    assert data["times_beta"][0] == 1
    np.testing.assert_array_equal(data["density_beta"][:, 0], 0)
    np.testing.assert_array_less(np.abs(deficit[:, 0] - expected), 6 * sigma)
    assert np.all((deficit >= 1) & (deficit <= n))
    assert np.all((data["density_beta"] >= 0) & (data["density_beta"] <= 1))
    print("First-layer ensemble and fixed-parity checks passed.")


if __name__ == "__main__":
    main()
