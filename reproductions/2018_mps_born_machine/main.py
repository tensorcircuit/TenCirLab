"""
Reproduction of "Unsupervised Generative Modeling Using Matrix Product States"
Link: https://arxiv.org/abs/1709.01662

Description:
This script reproduces Figure 3 using TenCirLab components.
"""

import argparse
import hashlib
import io
import json
import math
import time
import urllib.request

import jax
import jax.numpy as jnp
import numpy as np

from figures import plot_capacity
from tencirlab import born_machine, mps_sampling
from tencirlab._reproduction_io import add_output_argument, output_directory

# The authors' 1000 binarized training images (MIT license), pinned by commit and hash.
IMAGES_URL = (
    "https://raw.githubusercontent.com/congzlwag/UnsupGenModbyMPS/"
    "2fe52f2f400c57cb4abccd91e38f0e924bed9bfd/MNIST/capacity/mnist28_127.5.npz"
)
IMAGES_SHA256 = "36ca2e7c56e723b24a71b778a29c980c19c747e9c12492ab8dcf9e715dca48c3"

PAPER_BONDS = (10, 20, 30, 40, 50, 70, 100, 150, 200, 300, 400, 500, 750, 1000, 1300)
SCALES = {
    "test": {
        "dataset": "bars-and-stripes",
        "bonds": (2, 4, 8, 16),
        "sampled_bonds": (2, 16),
        "max_loops": 40,
    },
    "default": {
        "dataset": "mnist",
        "bonds": PAPER_BONDS[:8],
        "sampled_bonds": (20, 100),
        "max_loops": 200,
    },
    "paper": {
        "dataset": "mnist",
        "bonds": PAPER_BONDS,
        "sampled_bonds": (20, 100, 750),
        "max_loops": 200,
    },
}
# The schedule of the authors' script for this figure.
INITIAL_BOND = 2
INITIAL_RATE = 5e-3
RATE_DECAY = 0.2
TOLERANCE = 2e-3
SHOTS = 16


def bars_and_stripes(side=4):
    """All distinct images whose rows, or whose columns, are uniform."""
    patterns = (np.arange(2**side)[:, None] >> np.arange(side)) & 1
    stripes = np.repeat(patterns, side, axis=1)
    bars = np.tile(patterns, (1, side))
    return np.unique(np.concatenate([stripes, bars]), axis=0)


def mnist_images():
    with urllib.request.urlopen(IMAGES_URL) as response:
        content = response.read()
    assert hashlib.sha256(content).hexdigest() == IMAGES_SHA256
    with np.load(io.BytesIO(content), allow_pickle=False) as archive:
        return archive["data"]


def train(key, data, max_bond, max_loops):
    """Sweep until a loop improves the NLL by at most the tolerance."""
    tensors = born_machine.random_mps(key, data.shape[1], INITIAL_BOND)
    state = born_machine.pad(tensors, max_bond)
    rate, history = INITIAL_RATE, [math.inf]
    for _ in range(max_loops):
        state, nll = born_machine.train_loop(state, data, rate)
        history.append(float(nll))
        if history[-1] > history[-2]:
            rate *= RATE_DECAY
        elif history[-1] >= history[-2] - TOLERANCE:
            break
    return born_machine.unpad(state), history[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    jax.config.update("jax_enable_x64", True)
    scale = SCALES[args.scale]
    data = mnist_images() if scale["dataset"] == "mnist" else bars_and_stripes()

    records, samples = [], {}
    for bond in scale["bonds"]:
        train_key, sample_key = jax.random.split(jax.random.key(bond))
        start = time.perf_counter()
        tensors, history = train(train_key, data, bond, scale["max_loops"])
        seconds = time.perf_counter() - start
        records.append({"bond": bond, "nll": history[-1], "history": history})
        print(f"D={bond}: NLL {history[-1]:.3f}, {len(history)} loops, {seconds:.0f} s")
        if bond in scale["sampled_bonds"]:
            # The only basis is the computational one. This sampler scans the sites.
            _, drawn = mps_sampling.sample_mps_local_bases(
                tensors, jnp.eye(2)[None], sample_key, SHOTS, block_size=SHOTS
            )
            samples[f"D{bond}"] = np.asarray(drawn)
        del tensors  # Free this MPS before the next, larger one is trained.

    out.mkdir(parents=True, exist_ok=True)
    metrics = {"scale": args.scale, "samples": len(data), "records": records}
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=1) + "\n", encoding="utf-8"
    )
    np.savez_compressed(out / "samples.npz", **samples)
    plot_capacity(records, samples, len(data), out)


if __name__ == "__main__":
    main()
