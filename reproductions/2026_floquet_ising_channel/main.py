"""
Reproduction of "Topology in the Floquet Quantum Ising Channel"
Link: https://arxiv.org/abs/2612.25422

Description:
This script reproduces Figures 2 and 3 using TenCirLab components.
"""

import argparse
from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

import figures
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.floquet import autocorrelation, majorana_rotation_layer

jax.config.update("jax_enable_x64", True)

SCALES = {
    "test": {"sites": 24, "grid": 81, "loop": 201},
    "default": {"sites": 100, "grid": 401, "loop": 1001},
}
ANGLES = np.pi * np.array([[0.3, 0.1], [0.1, 0.3], [0.8, 0.43], [0.5, 0.8]])


def edge_modes(z, xx, rz, rx):
    """Return eigenvalue, cell decay factor, and charge for each left edge root."""
    a = rx * (1 - rx * jnp.cos(xx))
    b = jnp.cos(z) * (1 - rx**2)
    c = rx - jnp.cos(xx)
    discriminant = b**2 + 4 * a * c
    root = jnp.sqrt(discriminant.astype(jnp.complex128))
    kappa = (b[..., None] + root[..., None] * jnp.array([1, -1])) / (2 * a[..., None])

    # Use kappa * delta and kappa * beta to mask the zero root before dividing.
    z, xx = z[..., None], xx[..., None]
    numerator = (1 - rx * kappa * jnp.cos(z)) / jnp.sin(z)
    kappa_delta = jnp.sin(xx) * numerator / (1 - rx * jnp.cos(xx))
    valid = (jnp.abs(kappa_delta) < jnp.abs(kappa)) & (discriminant[..., None] > 0)
    denominator = jnp.where(valid, kappa, 1)
    delta = kappa_delta / denominator
    beta = numerator / (rx * denominator)

    # Transform the geometric wavefunction with the half Ising layer. The
    # squared tail amplitudes sum to 1/(1-|delta|^2), so rescale the metric.
    cosine, sine = jnp.cos(xx / 2), jnp.sin(xx / 2)
    even = beta * cosine - delta * sine
    odd = beta * sine + delta * cosine
    metric = 1 - jnp.abs(delta) ** 2 + rx * (jnp.abs(odd) ** 2 - jnp.abs(even) ** 2)
    return rz * rx * kappa, delta, jnp.where(valid, jnp.sign(metric), 0)


@jax.jit
def phase_diagram(grid):
    z, xx = grid[None, :], grid[:, None]
    winding = ((xx > z).astype(jnp.int32) + 2 * (xx > jnp.pi - z)).astype(jnp.int32)
    _, _, charges = edge_modes(z, xx, 0.9, 0.12)
    accidental = (winding == 0) & (jnp.count_nonzero(charges, axis=-1) == 2)
    return winding, accidental


@jax.jit
def circle_diagnostics(phi):
    z = jnp.pi * 0.5 + jnp.pi * 0.45 * jnp.cos(phi)
    xx = jnp.pi * 0.5 + jnp.pi * 0.45 * jnp.sin(phi)
    eigenvalues, _, charges = edge_modes(z, xx, 0.9, 0.12)
    positive = eigenvalues.real > 0
    negative = eigenvalues.real < 0
    in_gap = jnp.stack((positive, negative), axis=-1)
    signed = charges[..., None] * in_gap
    count = jnp.count_nonzero(signed, axis=1)
    charge = jnp.sum(signed, axis=1)
    # The extrema of the bulk Bloch eigenphases occur at k=0 and k=pi.
    gaps = 2 * jnp.stack((jnp.abs(z - xx), jnp.abs(jnp.pi - z - xx)), axis=-1)
    return z, xx, gaps, count, charge


@partial(jax.jit, static_argnames=("sites",))
def finite_chain(angles, sites):
    zx_pairs = jnp.arange(2 * sites).reshape(-1, 2)
    xx_pairs = jnp.arange(1, 2 * sites - 1).reshape(-1, 2)
    identity = jnp.eye(2 * sites)

    def panel(point):
        z, xx = point
        layer = majorana_rotation_layer(identity, xx_pairs, xx, 0.9)
        sigma = majorana_rotation_layer(layer, zx_pairs, z, 0.91)
        correlations = autocorrelation(sigma, jnp.array([0, sites - 1]), 40)
        return correlations, jnp.linalg.eigvals(sigma)

    correlations, spectra = jax.vmap(panel)(angles)
    eigenvalues, delta, charges = edge_modes(*angles.T, 0.91, 0.9)
    times = jnp.arange(41)
    prediction = (1 - jnp.abs(delta[..., None]) ** 2) * (
        jnp.abs(eigenvalues[..., None]) ** times
    )
    envelope = jnp.max(jnp.where(charges[..., None] != 0, prediction, 0), axis=1)
    return correlations, spectra, envelope


def run(scale, out):
    parameters = SCALES[scale]
    out.mkdir(parents=True, exist_ok=True)
    size = parameters["grid"]
    grid = jnp.pi * (jnp.arange(size) + 0.5) / size
    phi = jnp.pi * jnp.linspace(-1, 1, parameters["loop"])
    angles = jnp.asarray(ANGLES)
    for warmup in (True, False):
        start = perf_counter()
        phase = phase_diagram(grid)
        circle = circle_diagnostics(phi)
        finite = finite_chain(angles, parameters["sites"])
        jax.block_until_ready((phase, circle, finite))
        label = "Warm-up" if warmup else "Numerical run"
        print(f"{label}: {perf_counter() - start:.3f} s")

    winding, accidental = map(np.asarray, phase)
    z, xx, gaps, counts, charges = map(np.asarray, circle)
    correlations, spectra, envelope = map(np.asarray, finite)
    np.savez_compressed(
        out / "samples.npz",
        grid=np.asarray(grid),
        winding=winding,
        accidental=accidental,
        phi=np.asarray(phi),
        loop_points=np.stack((z, xx), axis=-1),
        gaps=gaps,
        counts=counts,
        charges=charges,
        correlations=correlations,
        spectra=spectra,
        envelope=envelope,
    )
    figures.bulk_boundary(
        out / "figure2.png", grid, winding, accidental, phi, gaps, counts, charges
    )
    figures.edge_autocorrelation(out / "figure3.png", correlations, spectra, envelope)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="default", choices=SCALES)
    add_output_argument(parser)
    args = parser.parse_args()
    run(args.scale, output_directory(parser, __file__, args.out, scale=args.scale))


if __name__ == "__main__":
    main()
