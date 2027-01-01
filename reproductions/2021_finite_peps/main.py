"""
Reproduction of "Accurate simulation for finite projected entangled pair states in
two dimensions"
Link: https://arxiv.org/abs/1908.09359

Description:
Test sampling and optimization (Figs. 1 and 2), the frustrated clusters
of Table III and the cutoff in Fig. 11(a) with TenCirLab.
"""

import argparse
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import opt_einsum as oe
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
import tencirpauli as tp

from figures import plot
from tencirlab import vmc
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.peps import PEPS, BoundaryMPS
from tencirlab.simple_update import square_peps

SCALES = {
    "test": {
        "length": 4,
        "chi": 2,
        "batch": 4,
        "iterations": [3, 4, 3, 2],
        "burn": 3,
        "rounds": 4,
    },
    "default": {
        "length": 8,
        "chi": 3,
        "batch": 32,
        "iterations": [25, 65, 60, 20],
        "burn": 8,
        "rounds": 320,
    },
}


def square(length, offsets=((1, 0), (0, 1))):
    return [
        (x + length * y, x + dx + length * (y + dy))
        for y in range(length)
        for x in range(length)
        for dx, dy in offsets
        if 0 <= x + dx < length and 0 <= y + dy < length
    ]


def operator(n, bonds):
    terms = []
    for i, j in bonds:
        for axis in "XYZ":
            word = ["I"] * n
            word[i] = word[j] = axis
            terms.append(("".join(word), 0.25))
    return tp.PauliOperator.from_strings(terms)


def kagome():
    """Up and down triangles of a periodic two-by-two array of unit cells."""

    def a(x, y):
        return 3 * (2 * (y % 2) + x % 2)

    bonds = []
    for x in range(2):
        for y in range(2):
            i = a(x, y)
            for j, k in [(i + 1, i + 2), (a(x - 1, y) + 1, a(x, y - 1) + 2)]:
                bonds.extend([(i, j), (j, k), (k, i)])
    return bonds


def sector_matrix(sector, bonds):
    h = operator(sector.nqubits, bonds).restrict_charge(sector).csr()
    return csr_matrix((h.data.real, h.indices, h.indptr), shape=h.shape)


def cluster_state(n, d, basis):
    """Contract all physical legs open on the two small graphs of Fig. 7."""
    legs = [[i] for i in range(n)]
    for label, (i, j) in enumerate(kagome() if n == 12 else square(4), n):
        legs[i].append(label)
        legs[j].append(label)
    eq = ",".join("".join(map(oe.get_symbol, row)) for row in legs)
    eq += "->" + "".join(map(oe.get_symbol, range(n)))
    shapes = [(2,) + (d,) * (len(row) - 1) for row in legs]
    path, _ = oe.contract_path(eq, *shapes, shapes=True, optimize="dp")
    splits = np.cumsum([np.prod(shape) for shape in shapes])

    def wave(p):
        tensors = [
            v.reshape(shape) for v, shape in zip(jnp.split(p, splits[:-1]), shapes)
        ]
        state = jnp.einsum(eq, *tensors, optimize=path)
        state = state + jnp.flip(state)
        if n == 16:
            state = state + state.transpose(
                np.arange(16).reshape(4, 4).T.ravel().tolist()
            )
            state = state + state.transpose(tuple(range(15, -1, -1)))
        return state.ravel()[basis]

    return wave, shapes


def solve_cluster(n, d, couplings, steps, seed):
    sector = tp.U1Sector(n, n // 2)
    basis = sector.basis_states() @ (1 << np.arange(n - 1, -1, -1))
    wave, shapes = cluster_state(n, d, basis)
    h1 = sector_matrix(
        sector, kagome() if n == 12 else square(4, [(1, 0), (0, 1), (1, 1)])
    )
    h2 = sector_matrix(sector, square(4, [(1, -1), (2, 1), (1, 2)])) if n == 16 else h1

    @jax.jit
    def forward(p):
        return jax.vjp(wave, p)

    @jax.jit
    def backward(pull, v):
        return pull(v)[0]

    def objective(p, h):
        state, pull = forward(p)
        v = np.asarray(state)
        hv = h @ v
        norm = v @ v
        energy = v @ hv / norm
        gradient = backward(pull, 2 * (hv - energy * v) / norm)
        return energy, np.asarray(gradient)

    params = np.random.default_rng(seed).normal(size=sum(np.prod(x) for x in shapes))
    results = []
    for i, j2 in enumerate(couplings):
        start = perf_counter()
        result = minimize(
            objective,
            params,
            args=(h1 + j2 * h2,),
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": steps if i == 0 else steps // 2,
                "ftol": 1e-14,
                "gtol": 1e-10,
            },
        )
        params = result.x
        results.append(result.fun / n)
        print(
            f"N={n} D={d} J2={j2:.2f} E={results[-1]:.12f} "
            f"iterations={result.nit} time={perf_counter()-start:.2f}s",
            flush=True,
        )
    return np.array(results)


def clusters(d, steps, bonds, k_steps):
    j2 = np.arange(8) * 0.02
    triangle = solve_cluster(16, d, j2, steps, 90)
    kag = np.array([solve_cluster(12, k, [0.0], k_steps, 90)[0] for k in bonds])
    return {
        "j2": j2,
        "triangle": triangle,
        "kagome": kag,
        "tri_bond": d,
        "kag_bonds": np.asarray(bonds),
    }


def coefficients(peps):
    """Tie equivalent legs by coordination and orientation, with Marshall sign."""
    labels, signs = [], []
    for i, site in enumerate(peps.coordinates):
        sub = sum(divmod(i, peps.columns)) % 2
        missing = sum(n == 1 for n in peps.shapes[i][1:])
        for spin, left, right, down, up in site:
            k = left + right + down + up
            label = 5 if k == 2 and (left * right + down * up) else k
            labels.append(label + 6 * missing)
            signs.append((-1) ** (spin * sub + (spin + sub) * k))
    return jnp.array(labels), jnp.array(signs)


def heisenberg_start(model):
    """Imaginary-time simple updates of an x-polarized Néel product state."""
    parity = jnp.indices((model.rows, model.columns)).sum(axis=0) % 2
    spinors = jnp.stack([jnp.ones_like(parity), 1 - 2 * parity], axis=-1) / jnp.sqrt(
        2.0
    )
    step = jnp.array([0.2, 0.1, 0.05, 0.025])
    unit = jnp.eye(4).reshape(2, 2, 2, 2)
    gates = unit - jnp.tanh(step / 2)[:, None, None, None, None] * unit.swapaxes(0, 1)
    sites = square_peps(spinors, gates, model.bond_dim, batch_size=8)
    return sites.ravel()[model.padded_indices]


def optimize(
    model,
    boundary,
    h,
    states,
    key,
    iterations,
    burn,
    *,
    tied=True,
    chunk=None,
    real=False,
):
    """Initialize by SR or simple update, then apply Eq. (10)."""
    batch = states.shape[0]
    chunk = chunk or max(1, batch // 2)
    if tied:
        idx, sign = coefficients(model)
        w = jnp.tile(jnp.array([1.0, 0.40, 0.09, 0.04, 0.01, 0.09]), 3)
    else:
        idx = sign = None
        w = heisenberg_start(model)

    def unpack(x):
        params = x[idx] * sign if tied else x
        return params if real else params.astype(complex)

    def sample(params, c):
        diagonal, elements, flips = vmc.connected(h, c)
        o, ratios = boundary.estimators(params, c, flips)
        score = jnp.zeros_like(w).at[idx].add(sign * o.real) if tied else o.real
        return score, (diagonal + elements @ ratios).real

    def sweep(params, s, k):
        return boundary.sweep(params, s, k, chunk)

    @jax.jit
    def initialize(w, s, k):
        params = unpack(w)
        s, _, k = vmc.sample_sweeps(sweep, params, s, k, burn)
        if tied:
            o, e = jax.vmap(sample, (None, 0))(params, s)
            w = w - 0.055 * vmc.sr_solve(o, e, 0.25)
            w = (w.reshape(3, 6) / w[::6, None]).ravel()
        return w, s, k

    def step(carry, rate):
        w, s, k = carry
        params = unpack(w)
        s, _, k = sweep(params, s, k)
        force, mean, _ = vmc.energy_gradient(lambda c: sample(params, c), s, chunk)
        k, r = jax.random.split(k)
        w = w - rate * jax.random.uniform(r, w.shape) * jnp.sign(force)
        return (w, s, k), mean / model.nsites

    rates = np.repeat([0.005, 0.002, 0.001, 0.0005], iterations)
    (weights, states, key), history = jax.lax.scan(
        step, initialize(w, states, key), rates
    )
    return (weights[idx] * sign if tied else weights), states, key, np.array(history)


def sampler(model, boundary, h, batch, rounds):
    random = vmc.exchange_sweep(
        boundary.amplitude, batch, bonds=jnp.asarray(square(model.rows))
    )

    def sequential(theta, states, key):
        return boundary.sweep(theta, states, key, batch)

    @jax.jit
    def chains(theta, states, key):
        def run(sweep, key):
            def step(carry, _):
                states, key = carry
                states, accept, key = sweep(theta, states, key)
                return (states, key), (states, accept)

            return jax.lax.scan(step, (states, key), None, rounds)[1]

        k1, k2 = jax.random.split(key)
        return run(random, k1), run(sequential, k2)

    @jax.jit
    def evaluate(theta, states, key):
        n = model.nsites
        parity = jnp.asarray(
            (-1) ** (np.indices((model.rows, model.columns)).sum(0).ravel())
        )

        def measure(state, key):
            energy = vmc.local_energy(
                boundary.amplitude, theta, state, h, ratios=boundary.ratios
            )
            # All diagonal pairs and a uniform estimator of the transverse ones.
            u = jax.random.uniform(key, (16, n))
            i = jnp.argmax(jnp.where(state == 1, u, -1.0), axis=1)
            j = jnp.argmax(jnp.where(state == 0, u, -1.0), axis=1)

            def exchange(a, b):
                return boundary.amplitude(theta, state.at[a].set(0).at[b].set(1))

            ratios = jax.vmap(exchange)(i, j) / boundary.amplitude(theta, state)
            staggered = (parity @ (1 - 2 * state)) ** 2 / (4 * n * n) + 0.5 / n
            order = staggered + 0.25 * jnp.mean(parity[i] * parity[j] * ratios.real)
            return jnp.array([energy.real / n, order])

        return jax.lax.map(
            lambda pair: measure(*pair),
            (states, jax.random.split(key, len(states))),
            batch_size=batch,
        )

    return chains, evaluate


def heisenberg(length, chi, batch, iterations, burn, rounds):
    t0 = perf_counter()
    n = length**2
    model = PEPS(length, length, 2, fermionic=False)
    h = vmc.pauli_local(operator(n, square(length)))
    boundary = BoundaryMPS(model, chi)
    streams = jax.random.split(jax.random.key(126), batch)
    states = jax.vmap(
        lambda k: (jax.random.permutation(k, n) < n // 2).astype(jnp.int32)
    )(streams)
    theta, states, key, history = optimize(
        model, boundary, h, states, jax.random.key(44), iterations, burn
    )
    print("training", history[:4], history[-4:], perf_counter() - t0, flush=True)
    k1, k2, k3 = jax.random.split(key, 3)
    warmup = jax.jit(
        lambda p, s, k: vmc.exchange_metropolis(
            boundary.amplitude, p, s, k, 3 * n, batch
        )
    )
    states, _, _ = warmup(theta, states, k1)
    chains, evaluate = sampler(model, boundary, h, batch, rounds)
    (r, ra), (s, sa) = jax.block_until_ready(chains(theta, states, k2))
    print("sampling", ra.mean(), sa.mean(), perf_counter() - t0, flush=True)
    series = np.array(evaluate(theta, jnp.stack([r, s]).reshape(-1, n), k3)).reshape(
        (2, rounds, batch, 2)
    )
    print("mean", series.mean((1, 2)), perf_counter() - t0, flush=True)
    return {
        "history": history,
        "series": series,
        "accept": np.array([ra, sa]),
        "theta": np.asarray(theta),
        "checks": np.asarray(r[-1, :4]),
        "length": length,
        "chi": chi,
        "stages": np.array(iterations),
    }


def cutoff_errors(length, theta, cutoffs, bond_dim=2, reference_chi=None):
    """Appendix D. Four independently drawn configurations at half filling."""
    model = PEPS(length, length, bond_dim, fermionic=False)
    rng = np.random.default_rng(275)
    sample = np.array(
        [rng.permutation(length**2) < length**2 // 2 for _ in range(4)], np.int32
    )

    def amplitudes(fn):
        return np.asarray(
            jax.jit(lambda p, s: jax.lax.map(lambda c: fn(p, c), s))(
                jnp.asarray(theta), jnp.asarray(sample)
            )
        )

    reference = amplitudes(
        model.amplitude
        if reference_chi is None
        else BoundaryMPS(model, reference_chi).amplitude
    )
    errors = []
    for chi in cutoffs:
        current = amplitudes(BoundaryMPS(model, chi).amplitude)
        errors.append(np.abs((current - reference) / reference))
    return {"cutoffs": np.asarray(cutoffs), "epsilon": np.asarray(errors)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_enable_x64", True)
    values = heisenberg(**SCALES[args.scale])
    if args.scale == "test":
        values.update(clusters(2, 6, [2, 3], 5))
    else:
        values.update(clusters(8, 180, [2, 3], 1350))
    cutoffs = [1, 2] if args.scale == "test" else [1, 2, 3, 4, 5, 6, 7, 8]
    values.update(cutoff_errors(values["length"], values["theta"], cutoffs))
    np.savez_compressed(out / "observables.npz", **values)
    plot(values, out)


if __name__ == "__main__":
    main()
