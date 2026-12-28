"""
Reproduction of "Quantum Mpemba Effect in Random Circuits"
Link: https://arxiv.org/abs/2405.14514

Description:
Reproduce Figures 1, 3, S2 and S3 with replica MPS and independent physical circuits.
"""

import argparse
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from scipy.optimize import curve_fit

from figures import plot
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.brickwork_mps import brickwork_string_overlaps
from tencirlab.entanglement import sector_renyi_entropies
from tencirlab.random_circuits import (
    charge_haar_gates,
    charge_haar_twirl,
    brickwork_layer,
)
from tencirlab.scaling import bootstrap_resample

ANGLES = (0.6, 0.8, 1.2)
TF = (0.4, *ANGLES)
OP_SPIN = (0.2, 0.4, 0.6, 0.8)
OP_COLOR = (0.05, 0.1, 0.15, *OP_SPIN)
# N, number of cuts for the two crossing pairs, number of time samples.
CHAINS = ((256, 18, 23, 200), (512, 30, 27, 405), (1024, 30, 0, 405))
SCALES = {
    "test": {
        "chains": ((32, 3, 3, 54),),
        "bond": 12,
        "subsystem": 3,
        "operator_sites": 12,
        "sites": (4, 4, 4),
        "draws": (8, 8, 8),
        "batch": (8, 8, 8),
        "control_sites": 4,
    },
    "default": {
        "chains": CHAINS,
        "bond": 16,
        "subsystem": 16,
        "operator_sites": 80,
        "sites": (20, 12, 8),
        "batch": (8, 1, 32),
        "control_sites": 6,
        "draws": (2048, 562, 1024),
    },
    "paper": {
        "chains": CHAINS,
        "bond": 16,
        "subsystem": 16,
        "operator_sites": 80,
        "sites": (20, 12, 8),
        "batch": (8, 1, 32),
        "control_sites": 6,
        "draws": (10000, 1000, 10000),
    },
}


def replica(n, q, theta, width, count, bond, *, alternating=False, operator=False):
    """Contract the exact two-copy Haar projector at fixed MPS bond dimension."""
    gate, identity, swap = map(np.asarray, charge_haar_twirl(q))
    p = np.array([np.cos(theta / 2) ** 2, np.sin(theta / 2) ** 2])
    a = np.outer(p, p).ravel()
    # A product of charge weights commutes with the Haar projector. Balance the
    # tilted product against the trace bra before truncating the MPS.
    weights = np.ones(4) if alternating else np.sqrt(a)
    pair = np.stack([a, a[::-1] if alternating else a]) / weights
    overlaps = np.vstack((identity, swap))
    initial = np.tile(pair, (1, 2)) @ np.linalg.pinv(overlaps.T)
    background = weights @ identity
    if operator:
        probes = weights[1] * swap[1:2] / q
    else:
        # The discrete Fourier average picks exactly zero spin difference.
        k = 2 * np.pi * np.arange(width + 1) / (width + 1)
        probes = (np.exp(1j * k[:, None] * np.array([0, 1, -1, 0])) * weights) @ swap
    values = brickwork_string_overlaps(
        np.tile(initial, (n // 2, 1)),
        gate,
        background,
        probes,
        start=n // 2 - 1 if operator else 0,
        width=width,
        steps=count - 1,
        bond_dim=bond,
        first_parity=1,
    )
    if operator:
        return np.asarray(values[:, 0, 0])
    values = np.asarray(values).real
    return np.log(values[:, :, 0] / values.mean(axis=2))


def crossing(x, y):
    """Zero-based left endpoint of the first sign-changing interval."""
    return np.argmax(x >= y, axis=0) - 1


def spin_dynamics(cfg):
    data = {}
    cut = cfg["subsystem"]
    for n, ab, bc, count in cfg["chains"]:
        width = max(ab, bc)

        def trace(theta, width=width, count=count, n=n):
            return replica(n, 1, theta, width, count, cfg["bond"])

        first, second = trace(0.4), trace(0.6)
        data[f"cross{n}_0406"] = crossing(first[:, :ab], second[:, :ab])
        if bc:
            third = trace(0.8, bc, min(count, 256))
            data[f"cross{n}_0608"] = crossing(second[: len(third), :bc], third)
            if n == 512 or len(cfg["chains"]) == 1:
                length = min(255, count)
                fourth = trace(1.2, cut, length)
                data["tf"] = np.stack(
                    [
                        curve[:length, cut - 1]
                        for curve in (first, second, third, fourth)
                    ]
                )
    return data


def operator_dynamics(cfg):
    small = cfg["operator_sites"] < 80
    data = {}
    for q, angles in enumerate((OP_SPIN, OP_COLOR), 1):
        curves = []
        # Larger tilts push the color correlator below 1e-10 at late times.
        bonds = (20,) * 4 if q == 1 else (24, 24, 24, 24, 36, 36, 48)
        count = 46 if q == 1 else 15
        for theta, bond in zip(angles, bonds):
            curves.append(
                replica(
                    cfg["operator_sites"],
                    q,
                    theta,
                    1,
                    6 if small else count,
                    8 if small else bond,
                    operator=True,
                )
            )
        data[f"op{q}"] = np.array(curves)
    return data


def supplemental(cfg):
    small = cfg["operator_sites"] < 80

    def series(n, q, width, count, angles, af, bond):
        return np.stack(
            [
                replica(
                    16 if small else n,
                    q,
                    theta,
                    width,
                    7 if small else count,
                    8 if small else bond,
                    alternating=af,
                )[:, -1]
                for theta in angles
            ]
        )

    return {
        "color_bulk": series(128, 2, 4 if small else 8, 26, ANGLES, False, cfg["bond"]),
        "large_taf": series(256, 1, 2, 19, TF, True, 32),
    }


def decay(t, rate, theta):
    return theta**2 / 4 * np.exp(-rate * np.sqrt(t))


def fits(data):
    for pair in ("0406", "0608"):
        sizes = [
            int(k[5:-5]) for k in data if k.startswith("cross") and k.endswith(pair)
        ]
        y = data[f"cross{max(sizes)}_{pair}"]
        data["fit" + pair] = np.polyfit(np.arange(1, len(y) + 1), y, 2)
    rates = []
    for angle, y in zip(OP_SPIN, data["op1"]):
        t = np.arange(1, len(y) + 1)
        start = 35 if len(t) > 35 else 1
        rate = curve_fit(
            partial(decay, theta=angle), t[start:], y[start:], p0=[angle**2]
        )[0]
        rates.append(rate[0])
    data["rate"] = np.array(rates)


def tilted(n, colors, theta, alternating):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    product = np.array([1.0])
    for i in range(n):
        spin = [-s, c] if alternating and i % 2 else [c, s]
        product = np.kron(product, np.outer(spin, np.eye(colors)[0]).ravel())
    return product


def purities(states, mask):
    x = states.reshape(len(states), len(mask), -1)
    rho = x @ x.conj().swapaxes(-1, -2)
    squares = rho.real**2 + rho.imag**2
    return jnp.stack((squares.sum((1, 2)), (squares * mask).sum((1, 2))))


def spin_mask(colors, cut):
    charges = np.array([0])
    for _ in range(cut):
        charges = (charges[:, None] + np.arange(2 * colors) // colors).ravel()
    return jnp.array(charges[:, None] == charges[None, :])


def evolve_qubits(states, pair):
    # On the ring the shifted layer contains (N-1, 0).
    shifted = states.reshape(len(states), 2, -1).transpose(0, 2, 1)
    shifted = brickwork_layer(shifted.reshape(states.shape), pair[0], 0, batched=True)
    state = shifted.reshape(len(states), -1, 2).transpose(0, 2, 1)
    return brickwork_layer(state.reshape(states.shape), pair[1], 0, batched=True)


def evolve_colors(states, pair):
    states = brickwork_layer(states, pair[0], 1, batched=True)
    return brickwork_layer(states, pair[1], 0, batched=True)


@partial(jax.jit, static_argnames=("n", "colors", "steps", "batch"))
def sample(keys, initial, mask, n, colors, steps, batch):
    def trial(key):
        gates = charge_haar_gates(key, (steps, 2, n // 2), initial.dtype, colors=colors)

        def step(states, pair):
            if colors == 1:
                states = evolve_qubits(states, pair)
            else:
                states = evolve_colors(states, pair)
            return states, purities(states, mask)

        return jax.lax.scan(step, initial, gates)[1]

    return jax.lax.map(trial, keys, batch_size=batch)


def sample_problem(n, q, cut, af, steps, batch, draws):
    initial = jnp.asarray(
        np.stack([tilted(n, q, th, af) for th in ANGLES]), dtype=tc.dtypestr
    )
    mask = spin_mask(q, cut)
    keys = jax.vmap(
        lambda i: jax.random.fold_in(jax.random.key(2405 + n + int(af)), i)
    )(jnp.arange(draws, dtype=jnp.uint32))
    return keys, initial, mask, n, q, steps, batch


def conserving_gate(circuit, i, j, gate):
    """Two diagonal gates and iSWAP implement a Haar U(2) block and both phases."""
    a, b, c = gate[1, 1], gate[1, 2], gate[2, 1]
    before = -1j * jnp.exp(1j * (jnp.angle(b) - jnp.angle(a)))
    after = jnp.stack([gate[0, 0], a / abs(a), -1j * c / abs(c), gate[3, 3]])
    circuit.diagonal(i, j, diag=jnp.stack([1, 1, before, 1]))
    circuit.iswap(i, j, theta=2 * jnp.arctan2(abs(b), abs(a)) / jnp.pi)
    circuit.diagonal(i, j, diag=after)


@jax.jit
def sector_control(initial, pair):
    """Reassemble all charge sectors coherently after one ring period."""
    n = 2 * pair.shape[1]
    bases = [jnp.asarray(tc.quantum.u1_inds(n, k)) for k in range(n + 1)]
    sectors = []
    for k, indices in enumerate(bases):
        circuit = tc.U1Circuit(n, k=k, inputs=initial[indices])
        for start, gates in zip((1, 0), pair):
            for j, gate in enumerate(gates):
                i = start + 2 * j
                conserving_gate(circuit, i, (i + 1) % n, gate)
        sectors.append(circuit.to_dense())
    vectors = jnp.stack(sectors)
    weights = jnp.sum(abs(vectors) ** 2, axis=1)
    basis = bases[n // 2]
    conditional = vectors[n // 2, basis] / jnp.sqrt(weights[n // 2])
    entropy = sector_renyi_entropies(
        conditional[:, None], basis, n, [tuple(range(n // 2))], batch_size=None
    )
    return jnp.sum(vectors, axis=0), weights, entropy[0, 0]


def calibration(n):
    pair = charge_haar_gates(jax.random.key(14514), (2, n // 2), jnp.complex128)
    initial = jnp.array(tilted(n, 1, 0.8, True), dtype=jnp.complex128)
    state, weights, entropy = sector_control(initial, pair)
    return {
        "sector_state": state,
        "sector_weights": weights,
        "sector_entropy": entropy,
        "gates": pair,
        "initial": initial,
        "dense": evolve_qubits(initial[None], pair)[0],
    }


@jax.jit
def summarize(samples, key):
    p, d = samples.astype(jnp.float64).transpose(2, 3, 1, 0)
    moments = jnp.stack([jnp.log(p / d), p, d])

    def asymmetry(means):
        return jnp.stack([means[0], jnp.log(means[1] / means[2])])

    def resample(indices):
        return asymmetry(bootstrap_resample(moments, indices))

    n = p.shape[-1]
    indices = jax.random.randint(key, (256, n), 0, n)
    draws = jax.lax.map(resample, indices, batch_size=4)
    return asymmetry(moments.mean(-1)), draws.std(0, ddof=1)


def panels(cfg):
    # The test circuits share a half-chain cut so both color panels reuse one JIT.
    specs = (("taf", 1, 3, True), ("color_tf", 2, 3, False), ("color_taf", 2, 2, True))
    for (name, q, cut, af), n in zip(specs, cfg["sites"]):
        yield name, n, q, min(cut, n // 2), af


def physical_samples(cfg):
    data = {}
    with tc.runtime_dtype("complex64"):
        for (name, n, q, cut, af), batch, count in zip(
            panels(cfg), cfg["batch"], cfg["draws"]
        ):
            args = sample_problem(n, q, cut, af, 11, batch, count)
            data[name + "_samples"] = np.asarray(sample(*args))
    return data


def finish(data, cfg, out):
    for name, n, q, cut, af in panels(cfg):
        avg, err = summarize(
            jnp.asarray(data[name + "_samples"]), jax.random.key(900 + n)
        )
        initial = jnp.asarray(np.stack([tilted(cut, q, theta, af) for theta in ANGLES]))
        p, d = purities(initial, spin_mask(q, cut))
        first = np.broadcast_to(np.log(p / d), (2, len(ANGLES)))
        data[name] = np.concatenate([first[..., None], avg], axis=-1)
        data[name + "_error"] = np.pad(err, ((0, 0), (0, 0), (1, 0)))
    fits(data)
    data["sites"] = np.array(cfg["sites"])
    data["cut"] = cfg["subsystem"]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "observables.npz", **data)
    plot(data, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    cfg = SCALES[args.scale]
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    # The long chains use many small SVDs. Reserve the accelerator for state vectors.
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        data = calibration(cfg["control_sites"])
        data.update(spin_dynamics(cfg))
        data.update(operator_dynamics(cfg))
        data.update(supplemental(cfg))
    data.update(physical_samples(cfg))
    with jax.default_device(cpu):
        finish(data, cfg, out)


if __name__ == "__main__":
    main()
