"""
Reproduction of "Simulating Quantum Circuits with Arbitrary Local Noise
Using Pauli Propagation"
Link: https://arxiv.org/abs/2501.13101

Description:
This script reproduces Figures 3, 4 and 6 using TenCirLab components.
"""

import argparse
from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tencirpauli as tp
import tensorcircuit as tc

from figures import plot
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.pauli_propagation import (
    TWO_SITE_CODES,
    local_transfer,
    sample_damping,
    two_site_transfers,
)

SCALES = {
    "test": {"square": 16_384, "chain": 8_192, "batch": 4096},
    "default": {"square": 4_000_000, "chain": 1_000_000, "batch": 10_000},
}
RATES = (0.0, 0.01, 0.02, 0.03, 0.05, 0.1)
CHAIN_RATES = (0.0, 0.05, 0.1, 0.2)
CUTS = (0, 5, 10, 15, 20, 25)


def noise(kind, rate):
    circuit = tp.PropagationCircuit(1)
    if kind == "amplitude":
        circuit.amplitudedamping(0, gamma=rate, p=1.0)
    else:
        # Phase-flip probability p corresponds to coherence sqrt(1-gamma)=1-2p.
        circuit.phasedamping(0, gamma=4 * rate * (1 - rate))
    return local_transfer(circuit)


def rotation_moments():
    """At pi/4 each squared rotation transfer equals its full-period average."""
    identity = jnp.eye(2)
    unitaries = []
    for gate in (tc.gates.rx_gate, tc.gates.rz_gate):
        u = gate(theta=jnp.pi / 4).tensor
        unitaries.extend([jnp.kron(u, identity), jnp.kron(identity, u)])
    unitaries.append(tc.gates.rzz_gate(theta=jnp.pi / 4).tensor.reshape(4, 4))
    packed = two_site_transfers()(jnp.stack(unitaries))
    order = jnp.argsort(jnp.array(TWO_SITE_CODES))
    transfers = packed[:, order][:, :, order] ** 2
    return jnp.linalg.multi_dot(list(transfers[::-1]))


def neighbor(bits, sites, width, stride, reverse=False):
    """Cyclic shift by one along each row or column of the packed lattice."""
    start = sum(1 << i for i in range(sites) if i // stride % width == 0)
    span = stride * (width - 1)
    first = jnp.uint64(start)
    full = jnp.uint64((1 << sites) - 1)
    if reverse:
        last = first << jnp.uint64(span)
        return ((bits & last) >> jnp.uint64(span)) | (
            (bits & (full ^ last)) << jnp.uint64(stride)
        )
    return ((bits & first) << jnp.uint64(span)) | (
        (bits & (full ^ first)) >> jnp.uint64(stride)
    )


def rotations(key, x, z, width, dimensions):
    """Uniform independent angles give fair sine/cosine branches on anticommutation."""
    words = jax.random.bits(key, (2 + dimensions, *x.shape), dtype=jnp.uint64)
    x ^= words[0] & z
    z ^= words[1] & x
    for axis in range(dimensions):
        shift = partial(
            neighbor, sites=width**dimensions, width=width, stride=width**axis
        )
        edges = (x ^ shift(x)) & words[axis + 2]
        z ^= edges ^ shift(edges, reverse=True)
    return x, z


def path_block(key, transfer, readout, cuts, width, dimensions, depth, batch):
    """Supplemental Theorem A1 with the last noisy block averaged exactly."""
    center = sum((width // 2) * width**axis for axis in range(dimensions))
    zero = jnp.zeros(batch, dtype=jnp.uint64)
    start = (
        zero,
        zero + jnp.uint64(1 << center),
        jnp.zeros(batch, jnp.int32),
        jnp.ones(batch),
    )

    def layer(carry, rng):
        x, z, weight, mass = carry
        weight += jax.lax.population_count(x | z).astype(jnp.int32)
        channel_key, unitary_key = jax.random.split(rng)
        # Average the entire last block for this depth. The sampled Z mask
        # is only needed to continue to the next depth.
        diagonal = mass
        for prob, mask in zip(readout[1:], (x & ~z, x & z, z & ~x)):
            diagonal *= prob ** jax.lax.population_count(mask)
        z, contraction = sample_damping(channel_key, x, z, transfer)
        mass *= contraction
        values = jnp.stack((mass, diagonal))
        discarded = (weight[:, None] > cuts).astype(mass.dtype)
        moments = jnp.stack((values @ discarded, values**2 @ discarded))
        x, z = rotations(unitary_key, x, z, width, dimensions)
        return (x, z, weight, mass), moments

    return jax.lax.scan(layer, start, jax.random.split(key, depth))[1]


@partial(jax.jit, static_argnames=("width", "dimensions", "depth", "batch", "blocks"))
def estimate(key, transfer, moments, cuts, width, dimensions, depth, batch, blocks):
    # RZ and RZZ preserve diagonality. The two-site I/Z projection therefore
    # factorizes, and its I-spectator marginal gives one site's readout law.
    readout = moments[jnp.array([0, 3, 12, 15]), :4].sum(0) @ (transfer**2)

    def accumulate(total, rng):
        return (
            total
            + path_block(rng, transfer, readout, cuts, width, dimensions, depth, batch),
            None,
        )

    init = jnp.zeros((depth, 2, 2, cuts.size))
    total, _ = jax.lax.scan(accumulate, init, jax.random.split(key, blocks))
    count = batch * blocks
    mean, second = (total / count).swapaxes(0, 1)
    sem = jnp.sqrt(jnp.maximum(second - mean**2, 0) / (count - 1))
    return jnp.stack((mean, sem))


def simulate(square, chain, batch):
    key = jax.random.key(13101)
    unitary = rotation_moments()
    errors = []
    bounds = []
    cuts = jnp.array(CUTS)
    for kind in ("amplitude", "phase"):
        curves = []
        theory = []
        start = perf_counter()
        for rate in RATES:
            key, draw = jax.random.split(key)
            transfer = noise(kind, rate)
            result = estimate(
                draw, transfer, unitary, cuts, 6, 2, 4, batch, square // batch
            )
            curves.append(np.asarray(result[:, -1]))
            base = (
                1 - rate + rate**2
                if kind == "amplitude"
                else (1 + (1 - 2 * rate) ** 2) / 2
            )
            theory.append(base ** np.array(CUTS))
        errors.append(np.stack(curves, axis=2))
        bounds.append(theory)
        print(f"{kind} damping {perf_counter()-start:.2f} s", flush=True)

    start = perf_counter()
    moments = []
    for rate in CHAIN_RATES:
        key, draw = jax.random.split(key)
        result = estimate(
            draw,
            noise("amplitude", rate),
            unitary,
            jnp.array([0]),
            60,
            1,
            30,
            batch,
            chain // batch,
        )
        moments.append(np.asarray(result[:, :, 1, 0]))
    print(f"Chain {perf_counter()-start:.2f} s", flush=True)
    errors, errors_sem = np.stack(errors, axis=1)
    second, second_sem = np.stack(moments, axis=1)
    return {
        "cuts": np.array(CUTS),
        "rates": np.array(RATES),
        "errors": errors,
        "errors_sem": errors_sem,
        "bounds": np.array(bounds),
        "chain_rates": np.array(CHAIN_RATES),
        "chain": second,
        "chain_sem": second_sem,
        "centered": second - np.square(CHAIN_RATES)[:, None],
        "square_paths": square,
        "chain_paths": chain,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    jax.config.update("jax_enable_x64", True)
    values = simulate(**SCALES[args.scale])
    np.savez_compressed(out / "observables.npz", **values)
    plot(out, values)


if __name__ == "__main__":
    main()
