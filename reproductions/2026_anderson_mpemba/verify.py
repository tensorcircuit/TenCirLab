"""Independent checks for the clean limiting escape curve."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "outputs"
    )
    args = parser.parse_args()
    data = np.load(args.out / "observables.npz")
    assert np.all(np.diff(data["clean"]) <= 1e-10)
    assert np.all((data["disordered_direct"] >= 0) & (data["disordered_direct"] <= 1))
    assert data["crossing_ratio"] > 1
    assert data["completion_ratio"] > data["crossing_ratio"]


if __name__ == "__main__":
    main()
