"""Check the counted trials and the exact control-string pairing probability."""

import argparse
from pathlib import Path

import numpy as np

from tencirlab._reproduction_io import add_output_argument


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = args.out or Path(__file__).resolve().parent / "outputs"
    with np.load(out / "probabilities.npz", allow_pickle=False) as archive:
        data = dict(archive)
    strings, trials = int(data["strings"]), int(data["trials"])
    for metric in ("g_weight", "c_weight", "g_length", "c_length"):
        counts = data[metric]
        branches = counts[:, :3].sum(axis=1)
        np.testing.assert_array_equal(branches % 2, 0)
        np.testing.assert_array_equal(
            (branches // 2 + counts[:, 3]).sum(), strings * trials
        )
    # At maximum control length every factor is Z, and the gate flips
    # four occupations, leaving their parity unchanged.
    np.testing.assert_array_equal(data["c_length"][-1, :3], 0)
    hits, total = data["pairing"].T

    np.testing.assert_array_equal(total.sum(), strings * trials)
    np.testing.assert_array_equal(hits[0], total[0])
    sampled = total > 0
    expected = np.exp2(-np.flatnonzero(sampled))
    observed = hits[sampled] / total[sampled]
    # The same reference occupations are shared, so bound error using the
    # number of independent strings. The per-string mean is in [0, 1].
    n = total[sampled] / trials
    error = 5 * np.sqrt(expected * (1 - expected) / n) + 10 / n
    np.testing.assert_array_less(np.abs(observed - expected), error)


if __name__ == "__main__":
    main()
