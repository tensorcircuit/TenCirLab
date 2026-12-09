"""Check the saved W-state measurements and fits using independent NumPy formulas."""

import argparse
import json

import numpy as np
from scipy.special import logsumexp

from tencirlab._reproduction_io import add_output_argument, output_directory


def log_weight(parameters, visible):
    n = visible.shape[-1]
    params = parameters.astype(np.float64)
    bias, hidden, weights = params[:n], params[n : 2 * n], params[2 * n :]
    return visible @ bias + np.logaddexp(
        0, visible @ weights.reshape(n, n) + hidden
    ).sum(-1)


def log_partition(parameters, n):
    width = min(12, n)
    size = 2**width
    shifts = np.arange(n - 1, -1, -1, dtype=np.uint32)
    indices = np.arange(size, dtype=np.uint32)
    totals = []
    for start in range(0, 2**n, size):
        visible = (((start + indices[:, None]) >> shifts) & 1).astype(np.float64)
        totals.append(logsumexp(log_weight(parameters, visible)))
    return logsumexp(totals)


def phase_difference(angles):
    return np.angle(np.exp(1j * (angles - angles[0])))


def check_overlap(weights, relative, expected):
    overlap = abs(
        np.dot(np.sqrt(weights), np.broadcast_to(np.exp(1j * relative), weights.shape))
    ) / np.sqrt(len(weights))
    np.testing.assert_allclose(overlap, expected, atol=2e-5)


def phase_moments(rotated, target, amplitude, phase, normalizer):
    """Recover each edge's cosine/sine and evaluate the learned rotated likelihood."""
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    matrices = np.stack((np.kron(h, h), np.kron(h, h @ np.diag([1, -1j]))))
    pair_bits = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    angles, total_nll = [], 0.0
    for site, delta in enumerate(np.diff(target)):
        moments = []
        for basis in range(2):
            rows, counts = np.unique(
                rotated[2 * site + basis], axis=0, return_counts=True
            )
            pair = rows[:, site : site + 2].astype(int)
            spectators = rows.sum(axis=1) - pair.sum(axis=1)
            assert np.all(spectators <= 1)
            select = spectators == 0
            n_pair = counts[select].sum()
            parity = 1 - 2 * (pair.sum(axis=1) % 2)
            moment = np.dot(counts[select], parity[select]) / n_pair
            expected = (np.cos(delta), np.sin(delta))[basis]
            assert abs(moment - expected) * np.sqrt(n_pair) < 6
            moments.append(moment)

            configurations = np.tile(rows[:, None, :], (1, 4, 1))
            configurations[:, :, site : site + 2] = pair_bits
            vector = np.exp(
                0.5
                * (
                    log_weight(amplitude, configurations)
                    - normalizer
                    + 1j * log_weight(phase, configurations)
                )
            )
            rotated_vector = np.einsum(
                "ij,ij->i", matrices[basis, 2 * pair[:, 0] + pair[:, 1]], vector
            )
            total_nll -= np.dot(counts, 2 * np.log(abs(rotated_vector)))
        angles.append(np.arctan2(moments[1], moments[0]))
    return phase_difference(np.r_[0, np.cumsum(angles)]), total_nll / np.prod(
        rotated.shape[:2]
    )


def verify_seed(record, data, n):
    singletons = np.eye(n)
    for name in ("train_z", "held_out", "positive_z"):
        np.testing.assert_array_equal(data[name].sum(axis=-1), 1)
    for index, positive in enumerate(record["positive"]):
        population = np.asarray(positive["populations"])
        check_overlap(population, 0, positive["overlap"])
        if index == len(record["positive"]) - 1:
            params = data["amplitudes"][index]
            exact = np.exp(log_weight(params, singletons) - log_partition(params, n))
            np.testing.assert_allclose(population, exact, atol=4e-6)

    row = record["phased"]
    target = np.array(row["target_phase"])
    amplitude, phase = data["amplitudes"][-1], data["phase"]
    normalizer = log_partition(amplitude, n)
    population = np.exp(log_weight(amplitude, singletons) - normalizer)
    learned = phase_difference(0.5 * log_weight(phase, singletons))
    direct, nll = phase_moments(data["rotated"], target, amplitude, phase, normalizer)
    np.testing.assert_allclose(population, row["populations"], atol=4e-6)
    np.testing.assert_allclose(learned, row["learned_phase"], atol=2e-5)
    np.testing.assert_allclose(direct, row["direct_phase"], atol=2e-5)
    np.testing.assert_allclose(nll, row["rotated_nll_final"], atol=2e-5)
    held_out_nll = normalizer - log_weight(amplitude, data["held_out"]).mean()
    np.testing.assert_allclose(held_out_nll, row["held_out_nll"], atol=2e-5)
    for label, estimate in (("z_only", 0), ("direct", direct), ("trained", learned)):
        check_overlap(population, estimate - target, row[f"{label}_overlap"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    directory = output_directory(parser, __file__, args.out)
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    n = metrics["protocol"]["n"]
    with np.load(directory / "raw_data.npz", allow_pickle=False) as archive:
        for seed, record in enumerate(metrics["records"]):
            data = {name: archive[name][seed] for name in archive.files}
            for name in ("train_z", "held_out", "positive_z", "rotated"):
                data[name] = np.unpackbits(data[name], count=n, axis=-1)
            verify_seed(record, data, n)
    print(f"Verified {len(metrics['records'])} seeds at {n} qubits")


if __name__ == "__main__":
    main()
