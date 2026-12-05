"""
Reproduction of "Neural-network quantum state tomography"
Link: https://arxiv.org/abs/1703.05334

Description:
This script reproduces the 20-qubit W-state panels of Figure 1 using TenCirLab
components.
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from figures import plot_results
from tencirlab import mps_sampling, rbm, tomography

SCALES = {
    "test": {
        "n": 8,
        "shots": (50, 200, 800),
        "phase_shots": 512,
        "seeds": (0,),
        "window": 200,
        "max_windows": 15,
        "amplitude_steps": 3000,
        "phase_steps": 5,
        "batch": 64,
    },
    "default": {
        "n": 20,
        "shots": (50, 1000, 5000, 10000, 15000, 20000),
        "phase_shots": 6400,
        "seeds": (0, 1, 2),
        "window": 2000,
        "max_windows": 30,
        "amplitude_steps": 150000,
        "phase_steps": 48,
        "batch": 128,
    },
}
RATES = (1.0, 0.3, 0.09)
FISHER_SHIFT = 0.01
TRUST_RADIUS = 0.20


def w_tensors(phases):
    """Right-canonical W-state MPS with phases on the single excitations."""
    tensors = []
    for site, phase in enumerate(phases):
        remaining = len(phases) - site
        emit = jnp.exp(1j * phase) / np.sqrt(remaining)
        wait = np.sqrt(1 - 1 / remaining)
        tensor = jnp.array([[[wait, 0], [0, emit]], [[0, 1], [0, 0]]])
        left = slice(1) if site == 0 else slice(None)
        right = slice(1, None) if remaining == 1 else slice(None)
        tensors.append(tensor[left, :, right])
    return tuple(tensors)


def measure_phased(phases, key, shots):
    """Measure Z and adjacent XX/XY. Return the independent held-out Z shots too."""
    tensors = w_tensors(phases)
    h = tc.gates.h().tensor  # pylint: disable=no-member
    sd = tc.gates.sd().tensor  # pylint: disable=no-member
    h_y = h @ sd
    keys = iter(jax.random.split(key, 2 * len(tensors)))
    train_z = mps_sampling.sample_mps(tensors, next(keys), shots)
    held_out = mps_sampling.sample_mps(tensors, next(keys), shots)
    rotated = []
    for i in range(len(tensors) - 1):
        for second in (h, h_y):
            observed = list(tensors)
            observed[i] = jnp.einsum("ab,lbr->lar", h, tensors[i])
            observed[i + 1] = jnp.einsum("ab,lbr->lar", second, tensors[i + 1])
            samples = mps_sampling.sample_mps(tuple(observed), next(keys), shots)
            rotated.append(np.asarray(samples))
    return train_z, held_out, np.stack(rotated), (jnp.kron(h, h), jnp.kron(h, h_y))


def new_models(key, n):
    """Match the upstream bias and weight initializations for the two RBMs."""
    amplitude_key, hidden_key, phase_key = jax.random.split(key, 3)
    zeros = jnp.zeros(n, dtype=jnp.float32)
    amplitude = rbm.RBM(
        zeros, zeros, 0.1 * jax.random.normal(amplitude_key, (n, n), dtype=zeros.dtype)
    )
    phase = rbm.RBM(
        zeros,
        0.1 * jax.random.normal(hidden_key, (n,), dtype=zeros.dtype),
        0.1 * jax.random.normal(phase_key, (n, n), dtype=zeros.dtype),
    )
    return amplitude, phase


def fit_positive(model, samples, key, window, max_windows, batch):
    """Apply the upstream positive-W schedule using training reconstruction NLL."""
    level = stale = 0
    first = reference = None
    for k in range(1, max_windows + 1):
        model, key, nll = rbm.fit_cd(model, samples, key, RATES[level], window, batch)
        nll = float(nll)
        if first is None:
            first = nll
        if reference is None:
            if nll < 0.25 * first:
                reference = nll
        elif nll < 0.75 * reference:
            reference, stale = nll, 0
        else:
            stale += 1
            if stale == 2:
                if level == len(RATES) - 1:
                    return model, k * window, "plateau"
                level += 1
                reference, stale = nll, 0
    return model, max_windows * window, "cap"


def phase_observations(rotated, rotations):
    """Group outcomes and recover adjacent phases from W-sector parities."""
    configurations, coefficients, counts, differences = [], [], [], []
    for site in range(len(rotated) // 2):
        moments = []
        for rows, rotation in zip(rotated[2 * site : 2 * site + 2], rotations):
            bits, multiplicities = np.unique(rows, return_counts=True, axis=0)
            terms, elements = tomography.local_basis_terms(
                jnp.asarray(bits), (site, site + 1), rotation
            )
            configurations.append(terms)
            coefficients.append(elements)
            counts.append(multiplicities)
            pair = bits[:, site : site + 2].sum(axis=1)
            on_pair = bits.sum(axis=1) == pair
            parity = 1 - 2 * (pair[on_pair] % 2).astype(np.int32)
            moments.append(np.average(parity, weights=multiplicities[on_pair]))
        differences.append(np.arctan2(moments[1], moments[0]))
    angles = jnp.array(np.r_[0, np.cumsum(differences)], dtype=jnp.float32)
    return (
        jnp.concatenate(configurations),
        jnp.concatenate(coefficients),
        jnp.asarray(np.concatenate(counts)),
        angles,
    )


def relative_phase(angles):
    return np.angle(np.exp(1j * (np.asarray(angles) - angles[0])))


def overlap(populations, phase_difference):
    return float(
        abs(np.sum(np.sqrt(populations) * np.exp(1j * phase_difference)))
        / np.sqrt(len(populations))
    )


def sampled_frequencies(population, key, draws=20000):
    """
    Histogram of draws from the fitted RBM, coarse-grained to the singleton states
    and one outcome outside the single-excitation sector.
    """
    n = len(population)
    outcomes = np.r_[population, max(0.0, 1 - population.sum())]
    index = jax.random.choice(key, n + 1, (draws,), p=jnp.asarray(outcomes))
    return np.asarray(jnp.bincount(index, length=n + 1)[:n]) / draws


def positive_results(initial, observed, key, singletons, scale):
    records, captures = [], []
    for shots in scale["shots"]:
        fit_key = jax.random.fold_in(key, shots)
        model, updates, reason = fit_positive(
            initial,
            observed[:shots],
            fit_key,
            scale["window"],
            scale["max_windows"],
            scale["batch"],
        )
        population = np.asarray(
            jnp.exp(rbm.log_weight(model, singletons) - rbm.log_partition(model))
        )
        records.append(
            {
                "shots": shots,
                "updates": updates,
                "stop": reason,
                "overlap": overlap(population, 0),
                "populations": population.tolist(),
                "frequencies": sampled_frequencies(
                    population, jax.random.fold_in(fit_key, 1)
                ).tolist(),
            }
        )
        captures.append(model)
    return records, captures


def phased_results(
    amplitude, phase, rotated, rotations, held_out, target, singletons, steps
):
    terms, coefficients, counts, direct = phase_observations(rotated, rotations)
    weights = rbm.log_weight(amplitude, terms)
    offset = rbm.log_weight(phase, singletons)
    phase = phase._replace(visible_bias=2 * direct - (offset - offset[0]))
    trained = tomography.fit_rotated_phase(
        rbm.log_weight,
        phase,
        terms,
        coefficients,
        weights,
        counts,
        steps,
        FISHER_SHIFT,
        TRUST_RADIUS,
    )
    log_z = rbm.log_partition(amplitude)
    population = np.asarray(jnp.exp(rbm.log_weight(amplitude, singletons) - log_z))
    predicted = relative_phase(0.5 * rbm.log_weight(trained, singletons))
    target = relative_phase(target)

    def rotated_nll(model):
        log_p = (
            tomography.rotated_log_weight(
                coefficients, weights, rbm.log_weight(model, terms)
            )
            - log_z
        )
        return float(-jnp.average(log_p, weights=counts))

    return (
        {
            "z_only_overlap": overlap(population, -target),
            "direct_overlap": overlap(population, relative_phase(direct) - target),
            "trained_overlap": overlap(population, predicted - target),
            "target_phase": target.tolist(),
            "learned_phase": predicted.tolist(),
            "direct_phase": relative_phase(direct).tolist(),
            "populations": population.tolist(),
            "held_out_nll": float(log_z - rbm.log_weight(amplitude, held_out).mean()),
            "rotated_nll_initial": rotated_nll(phase),
            "rotated_nll_final": rotated_nll(trained),
        },
        trained,
    )


def run_seed(seed, scale):
    n, shots = scale["n"], scale["phase_shots"]
    keys = jax.random.split(jax.random.key(seed), 6)
    singletons = jnp.eye(n, dtype=jnp.float32)
    target = jax.random.uniform(
        keys[0], (n,), minval=-jnp.pi, maxval=jnp.pi, dtype=jnp.float32
    )
    observed = mps_sampling.sample_mps(
        w_tensors(jnp.zeros_like(target)), keys[1], max(scale["shots"])
    )
    train_z, held_out, rotated, rotations = measure_phased(target, keys[2], shots)
    initial, phase = new_models(keys[3], n)
    positive, models = positive_results(initial, observed, keys[4], singletons, scale)
    amplitude, _, _ = rbm.fit_cd(
        initial, train_z, keys[5], 1.0, scale["amplitude_steps"], scale["batch"]
    )
    phased, trained = phased_results(
        amplitude,
        phase,
        rotated,
        rotations,
        held_out,
        target,
        singletons,
        scale["phase_steps"],
    )
    archive = {
        "positive_z": np.packbits(np.asarray(observed), axis=-1),
        "train_z": np.packbits(np.asarray(train_z), axis=-1),
        "held_out": np.packbits(np.asarray(held_out), axis=-1),
        "rotated": np.packbits(rotated, axis=-1),
        "amplitudes": np.stack([flatten(model) for model in [*models, amplitude]]),
        "phase": flatten(trained),
    }
    return {"seed": seed, "positive": positive, "phased": phased}, archive


def flatten(model):
    return np.concatenate([np.asarray(part).ravel() for part in model])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    tc.set_backend("jax")
    tc.set_dtype("complex64")
    scale = SCALES[args.scale]
    out = args.out or Path(__file__).resolve().parent / (
        "outputs" if args.scale == "default" else f"outputs-{args.scale}"
    )
    records, archives = zip(*(run_seed(seed, scale) for seed in scale["seeds"]))
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(
        json.dumps({"protocol": scale, "records": records}, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    data = {
        name: np.stack([archive[name] for archive in archives]) for name in archives[0]
    }
    np.savez_compressed(out / "raw_data.npz", **data)
    plot_results(records, scale, out)


if __name__ == "__main__":
    main()
