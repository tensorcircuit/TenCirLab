"""Compare published markers, exact two-qubit dynamics and early Ising steps."""

import argparse
from collections import defaultdict
from math import comb
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import tencirpauli as tp
import tensorcircuit as tc

from main import CHAIN_RATES, CUTS, RATES, SCALES, estimate, noise, rotation_moments
from tencirlab._reproduction_io import add_output_argument, output_directory


def density_check(kind):
    """Compare fixed angles and mixed-state evolution before angle averaging."""
    dm = tc.DMCircuit(2)
    circuit = tp.PropagationCircuit(2)
    for c in (dm, circuit):
        for t in (0.41, -0.77, 1.24):
            c.rzz(0, 1, theta=t)
            for i in range(2):
                c.rz(i, theta=t - 0.4 * i)
                c.rx(i, theta=0.5 * t + 0.45 * i)
                if kind == "amplitude":
                    c.amplitudedamping(i, gamma=0.2, p=1.0)
                else:
                    c.phasedamping(i, gamma=0.64)
    value = circuit.expectation(tp.PauliOperator.from_strings([("IZ", 1)]))
    exact = dm.expectation_ps(z=[1])
    print(kind, "DMCircuit absolute error", float(abs(value - exact)))
    np.testing.assert_allclose(value, exact, rtol=0, atol=1e-10)


def path_check(kind, rotations):
    """Resolve all 16 Paulis and all seven cumulative weights after three layers."""
    if kind == "amplitude":
        channel = np.diag([1, np.sqrt(0.8), np.sqrt(0.8), 0.8])
        channel[0, 3] = 0.2
    else:
        channel = np.diag([1, 0.6, 0.6, 1])
    transition = np.asarray(rotations) @ (np.kron(channel, channel) ** 2)
    codes = np.arange(16)
    weight = (codes // 4 > 0).astype(int) + (codes % 4 > 0)
    state = np.zeros((16, 7))
    state[3, 0] = 1
    for _ in range(3):
        state = transition @ np.stack(
            [np.roll(row, w) for row, w in zip(state, weight)]
        )
    cuts = jnp.arange(7)
    expected = np.stack([state.sum(0), state[[0, 3, 12, 15]].sum(0)])
    expected = expected @ (np.arange(7)[:, None] > np.arange(7))
    # On a two-site ring the second ZZ bond repeats an idempotent average.
    sampled = estimate(
        jax.random.key(315), noise(kind, 0.2), rotations, cuts, 2, 1, 3, 4096, 32
    )
    mean, sem = np.asarray(sampled)[:, -1]
    err = np.abs(mean - expected)
    print(kind, "largest two-site path error", err.max())
    assert np.all(err < 6 * sem + 1e-10)


def neighborhoods():
    """Index the six-by-six torus in shells around the central spin."""

    def neighbors(site):
        x, y = divmod(site, 6)
        return {
            ((x + i) % 6) * 6 + (y + j) % 6
            for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1))
        }

    sites = [14]
    for _ in range(3):
        shell = set().union(*(neighbors(i) for i in sites))
        sites.extend(sorted(shell.difference(sites)))
    masks = np.arange(1 << 13)
    area = np.zeros_like(masks)
    for bit, site in enumerate(sites[:13]):
        region = sum(1 << sites.index(j) for j in neighbors(site) | {site})
        area |= ((masks >> bit) & 1) * region
    return area


def subsets(mask):
    part = np.array([0])
    while mask:
        part = np.concatenate([part, part | (mask & -mask)])
        mask &= mask - 1
    return part


def middle_paths(x2, fixed, area):
    """Enumerate Z2 and X3 jointly. Each random Z2 bit permits three outcomes."""
    region = int(area[x2])
    z2, toggles = np.array([fixed]), np.array([0])
    for bit in range(13):
        flag = 1 << bit
        if region & flag:
            z2 = np.concatenate([z2, z2 | flag, z2 | flag])
            toggles = np.concatenate([toggles, toggles, toggles | flag])
    count = np.bitwise_count
    prob = 0.5 ** (region.bit_count() + count(z2))
    for flips in subsets(fixed):
        x3 = x2 ^ toggles ^ flips
        # X3 sites must be Y for diagonal readout. Z3 outside the neighborhood
        # is fixed. The remaining neighbors contribute a binomial weight.
        t = count(x3)
        minimum = t + count(z2 & ~area[x3])
        free = count(area[x3]) - t
        cost = count(x2 | z2) + minimum
        yield t, cost, free, prob, prob * 0.5 ** (t + minimum)


def exact_phase():
    """Deterministic four-block check, summing equivalent paths by light cone."""
    area = neighborhoods()
    prefixes = defaultdict(lambda: defaultdict(float))
    for x1 in (0, 1):
        for z1 in (range(32) if x1 else [1]):
            prob = 0.5 ** (1 + 5 * x1 + z1.bit_count())
            for x2 in x1 ^ subsets(z1):
                fixed = z1 & ~int(area[x2])
                power = x1 + int(x2).bit_count()
                cost = 1 + (x1 | z1).bit_count()
                prefixes[x2, fixed][power, cost] += prob

    # Axes count transverse factors, cumulative weight and free Z3 bits.
    # The four incoming supports cover at most 1, 5, 13 and 23 sites.
    shape = (20, 43, 24)
    hist = np.zeros((2, *shape))
    for (x2, fixed), group in prefixes.items():
        block = np.zeros_like(hist)
        for t, cost, free, mass, diagonal in middle_paths(x2, fixed, area):
            index = np.ravel_multi_index((t, cost, free), shape)
            for row, weights in zip(block, (mass, diagonal)):
                row += np.bincount(index, weights, minlength=row.size).reshape(shape)
        for (power, cost), prob in group.items():
            hist += prob * np.roll(block, (power, cost), axis=(1, 2))

    coeff = np.zeros(hist.shape[:-1])
    for n in range(shape[-1]):
        for b in range(n + 1):
            scale = comb(n, b) * 0.5**n * np.array([1, 0.5**b])
            coeff += np.roll(hist[..., n], b, axis=2) * scale[:, None, None]
    damping = (1 - 2 * np.array(RATES)[:, None]) ** (2 * np.arange(shape[0]))
    tail = np.arange(shape[1])[:, None] > CUTS
    return np.einsum("ijk,rj,kl->irl", coeff, damping, tail)


def ising_layers(rate):
    """Heisenberg order on the open 11 x 11 lattice, with XX coupling one."""
    channel, field, *bonds = [tp.PropagationCircuit(121) for _ in range(6)]
    for site in range(121):
        row, col = divmod(site, 11)
        channel.amplitudedamping(site, gamma=rate, p=1.0)
        field.rz(site, -0.04 * 3.004438)
        if col < 10:
            bonds[col % 2].rxx(site, site + 1, -0.08)
        if row < 10:
            bonds[2 + row % 2].rxx(site, site + 11, -0.08)
    return [channel, field, *bonds, field]


def ising_check(ref):
    """Figure 5 diagnostic only. The cumulative cutoff 40 cannot bind this early."""
    for i, rate in enumerate((0.2, 0.1, 0.05)):
        layers = ising_layers(rate)
        terms = [("I" * 60 + "Z" + "I" * 60, 1)]
        op = tp.PauliOperator.from_strings(terms)
        # TenCirPauli 0.5 caches propagation by input object identity.
        inputs = []
        rows = [(1.0, 1.0, 1)]
        for _ in range(3):
            for layer in layers:
                inputs.append(op)
                evolved = layer.propagate_operator(op)
                terms = [
                    (s, v) for s, v in evolved.to_dict().items() if abs(v) >= 2.0**-23
                ]
                op = tp.PauliOperator.from_strings(terms)
            value = sum(v.real for s, v in terms if "X" not in s and "Y" not in s)
            rows.append((value, np.linalg.norm([v for _, v in terms]), len(terms)))
        z, norm, count = np.asarray(rows).T
        delta = abs(count / ref["strings"][i] - 1)
        print(
            "Figure 5",
            rate,
            "Z",
            z,
            "norm",
            norm,
            "strings",
            count,
            "max count deviation",
            delta.max(),
        )
        np.testing.assert_allclose(z, ref["ising"][i], atol=2e-5)
        np.testing.assert_allclose(norm, ref["norm"][i], atol=5e-5)
        assert count[1] == 113 and delta.max() < 0.10


def compare(data, ref):
    np.testing.assert_array_equal(data["cuts"], CUTS)
    np.testing.assert_array_equal(data["rates"], RATES)
    np.testing.assert_array_equal(data["chain_rates"], CHAIN_RATES)
    default = data["square_paths"] == SCALES["default"]["square"]
    scale = SCALES["default" if default else "test"]
    assert data["square_paths"] == scale["square"]
    assert data["chain_paths"] == scale["chain"]
    errors = data["errors"]
    assert np.all(errors >= 0) and np.all(np.diff(errors, axis=-1) <= 1e-12)
    assert np.all(errors[:, 1] <= errors[:, 0] + 1e-12)
    assert np.all(errors[:, 0] <= data["bounds"] + 1e-12)
    if default:
        exact = exact_phase()
        print("Deterministic Figure 4(b), p=0.02, k=15", exact[1, 2, 3])
        assert np.all(abs(errors[1] - exact) < 6 * data["errors_sem"][1] + 1e-12)
    limits = (0.001, 0.00035, 0.0025, 0.0006)
    for j, (name, n) in enumerate(zip(("3a", "3b", "4a", "4b"), (36, 20, 36, 21))):
        index = divmod(j, 2)
        markers = ref["errors"][index]
        mask = np.isfinite(markers)
        assert mask.sum() == n
        diff = errors[index][mask] - markers[mask]
        rms = np.sqrt(np.mean(diff**2))
        relative = abs(diff / markers[mask])
        print(
            name,
            n,
            "RMS",
            rms,
            "median/max relative",
            np.median(relative),
            relative.max(),
        )
        assert rms < (limits[j] if default else 0.005)
        assert relative.max() < (0.20 if default else 0.45)
        assert np.median(relative) < (0.02 if default else 0.08)
    rms = np.sqrt(np.mean((data["chain"] - ref["chain"]) ** 2, axis=1))
    print("Figure 6 per-curve RMS", rms)
    assert np.all(rms < (0.00065 if default else 0.004))
    np.testing.assert_allclose(
        data["centered"], data["chain"] - np.square(CHAIN_RATES)[:, None]
    )
    assert data["centered"][-1, -1] > 0.015


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    out = output_directory(parser, __file__, parser.parse_args().out)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    jax.config.update("jax_enable_x64", True)
    ref = np.load(Path(__file__).resolve().parent / "reference" / "readings.npz")
    compare(np.load(out / "observables.npz"), ref)
    rotations = rotation_moments()
    for kind in ("amplitude", "phase"):
        density_check(kind)
        path_check(kind, rotations)
    ising_check(ref)


if __name__ == "__main__":
    main()
