"""
Check a trained Born machine by enumerating all 4x4 images, and the saved NLL curve
against the values the authors published for Figure 3.
"""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from main import bars_and_stripes, train
from tencirlab import born_machine
from tencirlab._reproduction_io import add_output_argument, output_directory


def dense_state(tensors):
    """Contract the MPS into all 2^16 amplitudes, first site most significant."""
    psi = np.ones((1, 1))
    for tensor in tensors:
        psi = np.tensordot(psi, np.asarray(tensor), axes=1).reshape(-1, tensor.shape[2])
    return psi[:, 0]


def check_exact():
    data = bars_and_stripes()
    index = data @ (1 << np.arange(15, -1, -1))
    for bond in (4, 32):
        tensors, history = train(jax.random.key(bond), data, bond, 40)
        probability = dense_state(tensors) ** 2
        np.testing.assert_allclose(probability.sum(), 1, rtol=1e-10)
        np.testing.assert_allclose(
            born_machine.log_probability(tensors, data), np.log(probability[index])
        )
        np.testing.assert_allclose(-np.log(probability[index]).mean(), history[-1])
    # Rank 16 suffices for the exact answer; the slack avoids local optima at rank 16.
    assert history[-1] - np.log(len(data)) < 0.01


def check_published(directory):
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    if metrics["samples"] != 1000:
        return
    path = Path(__file__).resolve().parent / "reference" / "figure3.csv"
    published = dict(np.loadtxt(path, delimiter=",", skiprows=1))
    for record in metrics["records"]:
        np.testing.assert_allclose(record["nll"], published[record["bond"]], rtol=0.015)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    check_exact()
    check_published(output_directory(parser, __file__, args.out))
    print("Verified the exact 4x4 model and the saved NLL curve")


if __name__ == "__main__":
    main()
