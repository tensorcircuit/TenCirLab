"""
Reproduction of "Removing Nodal and Support-Mismatch Pathologies in
Variational Monte Carlo via Blurred Sampling"
Link: https://arxiv.org/abs/2603.18148

Description:
This script reproduces Figure 5(a,b) using TenCirLab components.
"""

import argparse
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tencirpauli as tcp
import tensorcircuit as tc
from figures import plot

from tencirlab import nqs, rbm, vmc
from tencirlab._reproduction_io import add_output_argument, output_directory

SCALES = {
    "test": ((256, 80), (512, 120)),
    "default": ((8192, 2000), (16384, 6000)),
}
BONDS = jnp.array([(0, 1), (2, 3), (0, 2), (1, 3)])
DT = 0.001


def heisenberg(couplings):
    terms = []
    for (i, j), coupling in zip(np.asarray(BONDS), couplings):
        for axis in (1, 2, 3):
            codes = [0] * 4
            codes[i] = codes[j] = axis
            # Marshall gauge Z_0 Z_3 flips X/Y on every bond.
            terms.append((codes, coupling / 4 if axis == 3 else -coupling / 4))
    return tcp.PauliOperator.from_terms(4, terms)


def spin_amplitude(theta, state):
    return theta[state[0]]


def rbm_amplitude(theta, state):
    model = rbm.RBM(jnp.zeros(4, theta.dtype), theta[-1:], theta[:4, None])
    return rbm.spin_amplitude(model, 1 - 2 * state)


def sample(amplitude, theta, states, key, proposals):
    size = states.shape[1]
    rows = jnp.arange(states.shape[0])

    def draw(current, rng):
        rng, draw_key = jax.random.split(rng)
        u = jax.random.uniform(draw_key, (len(current), 2), dtype=theta.real.dtype)
        if size == 1:
            proposal = current ^ (u[:, :1] < 0.5)
        else:
            endpoints = BONDS[(u[:, 0] * len(BONDS)).astype(jnp.int32)]
            i, j = endpoints.T
            proposal = current.at[rows, i].set(current[rows, j])
            proposal = proposal.at[rows, j].set(current[rows, i])
        return proposal, jnp.log(u[:, 1]), rng

    def log_weight(configurations):
        return 2 * jnp.log(
            jnp.abs(jax.vmap(amplitude, (None, 0))(theta, configurations))
        )

    states, _, key = vmc.metropolis_walk(log_weight, draw, states, key, proposals)
    return states, key


def counted_batch(states):
    # The two small sectors have respectively two and six admissible strings.
    size = states.shape[1]
    shifts = jnp.arange(size - 1, -1, -1)
    labels = (states << shifts).sum(axis=1)
    histogram = jnp.bincount(labels, length=2**size)
    present = jnp.nonzero(histogram, size=2 if size == 1 else 6, fill_value=labels[0])[
        0
    ]
    counts = jnp.where(
        jnp.arange(present.size) < jnp.count_nonzero(histogram), histogram[present], 0
    )
    return (present[:, None] >> shifts) & 1, counts


def draw_moments(amplitude, operator, theta, carry, q, real_coordinates):
    states, key = sample(amplitude, theta, *carry, 4)
    key, blur_key = jax.random.split(key)
    measured = states
    if q:
        u = jax.random.uniform(blur_key, (len(states), 2), dtype=theta.real.dtype)
        measured = jax.vmap(lambda x, r: nqs.hamiltonian_blur(operator, x, r, q))(
            states, u
        )
    configurations, counts = counted_batch(measured)
    a, d, h, density = jax.vmap(
        lambda x: nqs.hamiltonian_values(amplitude, theta, x, operator, q)
    )(configurations)
    if real_coordinates:
        d = jnp.concatenate((d, 1j * d), axis=1)
    moments = (
        nqs.blurred_moments(a, d, h, density, counts)
        if q
        else nqs.born_moments(a, d, h, counts)
    )
    return moments, counts, (states, key)


def square_initial_state():
    operator = vmc.pauli_local(heisenberg((1, 1, 1, 1)))
    key, initial_key = jax.random.split(jax.random.key(1500))
    theta = 0.001 * jax.random.normal(initial_key, (5,), dtype=jnp.complex128)
    states = jnp.tile(jnp.array([0, 1, 0, 1]), (1024, 1))

    @jax.jit
    def prepare(theta, states, key):
        def step(loop):
            params, carry, _, iteration = loop
            moments, _, carry = draw_moments(
                rbm_amplitude, operator, params, carry, 0.0, False
            )
            next_params = params - 0.01 * vmc.shifted_solve(
                moments.metric, moments.force, 1e-4
            )
            return next_params, carry, moments.energy.real, iteration + 1

        states, key = sample(rbm_amplitude, theta, states, key, 128)
        return jax.lax.while_loop(
            lambda loop: (loop[3] < 1000) & (jnp.abs(loop[2] + 2) > 0.001),
            step,
            (theta, (states, key), jnp.inf, 0),
        )

    theta, _, _, updates = prepare(theta, states, key)
    return theta, updates


def integrator(size):
    if size == 4:
        return vmc.explicit_rk(jnp.array([[0, 0], [1, 0.0]]), jnp.array([0.5, 0.5]))
    tableau = jnp.array(
        [
            [0, 0, 0, 0, 0, 0],
            [1 / 5, 0, 0, 0, 0, 0],
            [3 / 40, 9 / 40, 0, 0, 0, 0],
            [44 / 45, -56 / 15, 32 / 9, 0, 0, 0],
            [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729, 0, 0],
            [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656, 0],
        ]
    )
    weights = jnp.array([35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84])
    return vmc.explicit_rk(tableau, weights)


def evolution(amplitude, h, example_state, chains, steps, q, seed):
    operator = vmc.pauli_local(h)
    step = integrator(h.nqubits)

    def velocity(theta, carry):
        moments, counts, carry = draw_moments(
            amplitude, operator, theta, carry, q, True
        )
        # The author driver uses the sum instead of the mean as the SNR signal.
        direction = nqs.schmitt_velocity(moments, counts, 2 / counts.sum())
        weights = moments.weights
        ess = (counts @ weights) ** 2 / (counts.sum() * (counts @ weights**2))
        return direction[: theta.size] + 1j * direction[theta.size :], carry, ess

    @jax.jit
    def run(theta, key):
        def advance(carry, _):
            current, sampler = carry
            current, sampler, ess = step(velocity, current, sampler, DT)
            return (current, sampler), (current, ess)

        sampler = sample(
            amplitude, theta, jnp.tile(example_state, (chains, 1)), key, 128
        )
        _, (parameters, ess) = jax.lax.scan(
            advance, (theta, sampler), None, length=steps
        )
        return jnp.concatenate((theta[None], parameters)), jnp.concatenate(
            (jnp.ones(1), ess)
        )

    return run, jax.random.key(seed)


def normalized_states(amplitude, parameters, basis):
    evaluate = jax.vmap(jax.vmap(amplitude, (None, 0)), (0, None))
    states = evaluate(parameters, basis)
    return states / jnp.linalg.norm(states, axis=1, keepdims=True)


def expectation(states, observable):
    return jnp.sum(states.conj() * (states @ observable.T), axis=1).real


def benchmarks():
    one_spin = tcp.PauliOperator.from_terms(1, [("Y", 1)])
    z = tcp.PauliOperator.from_terms(1, [("Z", 1)])
    yield (
        spin_amplitude,
        one_spin,
        one_spin.dense(),
        z.dense(),
        jnp.array([[0], [1]]),
        jnp.ones(2, dtype=jnp.complex128),
        jnp.array([0]),
        100,
    )
    square = heisenberg((-1, -1, 1, 1))
    bond = heisenberg((1, 0, 0, 0))
    sector = tcp.U1Sector(4, 2)
    matrix = square.restrict_charge(sector).dense()
    observable = bond.restrict_charge(sector).dense()
    theta, updates = square_initial_state()
    print(f"Square initial state: {int(updates)} SR updates", flush=True)
    yield (
        rbm_amplitude,
        square,
        matrix,
        observable,
        jnp.asarray(sector.basis_states(), dtype=int),
        theta,
        jnp.array([0, 1, 0, 1]),
        1500,
    )


def run_panel(benchmark, chains, steps):
    amplitude, h, matrix, observable, basis, theta, initial, seed = benchmark
    times = DT * jnp.arange(steps + 1)
    psi0 = normalized_states(amplitude, theta[None], basis)[0]
    config = tc.matrixfunc.KrylovConfig(max_dim=psi0.size, reorthogonalization="full")
    exact_states = tc.timeevol.krylov_evol(
        jnp.asarray(matrix), psi0, times, config=config
    )
    exact = expectation(exact_states, observable)
    result = {"times": times, "exact": exact, "initial": psi0}
    for label, q in (("standard", 0.0), ("blurred", 0.5)):
        run, key = evolution(amplitude, h, initial, chains, steps, q, seed)
        jax.block_until_ready(run(theta, key))
        start = perf_counter()
        parameters, ess = jax.block_until_ready(run(theta, key))
        seconds = perf_counter() - start
        states = normalized_states(amplitude, parameters, basis)
        result[label + "_parameters"] = parameters
        result[label] = expectation(states, observable)
        result[label + "_ess"] = ess
        result[label + "_infidelity"] = (
            1 - jnp.abs(jnp.sum(exact_states.conj() * states, axis=1)) ** 2
        )
        error = float(jnp.max(jnp.abs(result[label] - exact)))
        print(
            f"{h.nqubits} spin(s), {label}: {seconds:.2f} s warm, "
            f"max error {error:.6g}",
            flush=True,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", default="default", choices=SCALES)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")

    results = {}
    for benchmark, (chains, steps) in zip(benchmarks(), SCALES[args.scale]):
        sites = benchmark[1].nqubits
        results.update(
            {
                f"{sites}_{k}": np.asarray(v)
                for k, v in run_panel(benchmark, chains, steps).items()
            }
        )
    np.savez_compressed(out / "results.npz", **results)
    plot(results, out / "result.png")


if __name__ == "__main__":
    main()
