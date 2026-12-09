"""Check the effective Hamiltonians, simulation archives and published data."""

import argparse
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
import tensorcircuit as tc

from figures import figure2
from main import (  # pylint: disable=no-name-in-module
    connectivity,
    detection,
    fragment_states,
)
from tencirlab._reproduction_io import add_output_argument, output_directory

REFERENCE = Path(__file__).resolve().parent / "reference" / "zhao_data.npz"


def local_matrix(sites, center, projectors, spin):
    factors = [np.eye(2)] * sites
    factors[center] = spin
    for site, number in projectors.items():
        factors[site] = np.diag([1 - number, number])
    matrix = np.eye(1)
    for factor in factors:
        matrix = np.kron(matrix, factor)
    return matrix


def check_effective_model():
    sites = 6
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    qp_reference = np.zeros((1 << sites, 1 << sites), dtype=complex)
    one_neighbor = np.zeros_like(qp_reference)
    for center in range(sites):
        vacant = {j: 0 for j in (center - 1, center + 1) if 0 <= j < sites}
        far = [j for j in (center - 2, center + 2) if 0 <= j < sites]
        if len(far) == 2:
            qp_reference += local_matrix(
                sites, center, vacant | dict.fromkeys(far, 1), x
            )
        for facilitator in far:
            projected = vacant | {j: int(j == facilitator) for j in far}
            one_neighbor += local_matrix(sites, center, projected, y)
    graph = connectivity(sites)
    np.testing.assert_allclose(graph.qp.toarray(), qp_reference / 2, atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        graph.krt.toarray(),
        (-qp_reference + 1.2 * one_neighbor) / 2,
        atol=1e-14,
        rtol=0,
    )


def check_fragments():
    graph = connectivity(13)
    zero = np.flatnonzero(graph.nearest_pairs == 0)
    e1, sector = graph.rotating_energy, graph.sector
    np.testing.assert_array_equal(np.bincount(sector[zero]), [127, 420, 63])
    row, col = graph.qp.nonzero()
    np.testing.assert_array_equal(e1[row], e1[col])
    row, col = graph.krt[zero][:, zero].nonzero()
    np.testing.assert_array_equal(sector[zero[row]], sector[zero[col]])
    assert np.any(e1[zero[row]] != e1[zero[col]])
    scar = [0, 4, 8, 12]
    assert fragment_states(graph.scar_labels, scar, 13).size == 13
    assert fragment_states(graph.thermal_labels, scar, 13).size == 127
    assert fragment_states(graph.thermal_labels, [1, 7, 11], 13).size == 63
    left, right = np.array([1, 7, 11]), np.array([2, 8, 12])
    separation = np.abs(left[:, None] - left)
    np.testing.assert_array_equal(separation, np.abs(right[:, None] - right))
    assert graph.occupation.shape == (8192, 13)


def trace_stats(name, clock, result, paper_t, paper, *, rms_limit=None):
    pred = np.interp(paper_t, clock, result)
    err = np.abs(pred - paper)
    rms = np.sqrt(np.mean(err**2))
    print(f"{name}: RMS {rms:.5f}, max {err.max():.5f}")
    if rms_limit is not None:
        assert rms < rms_limit, f"{name}: {rms:.5f} >= {rms_limit}"


def compare_site_traces(name, clock, density, paper_t, paper):
    detected_density = detection(density)
    differences = np.stack(
        [
            np.interp(paper_t, clock, detected) - measured
            for detected, measured in zip(detected_density.T, paper.T)
        ]
    )
    error = np.sqrt(np.mean(differences**2))
    print(f"{name} site-resolved density versus experiment: RMS {error:.5f}")
    return error


def participation(probability):
    """Effective number of product states after conditioning on the projected basis."""
    total = probability.sum(axis=1)
    return total**2 / (probability**2).sum(axis=1)


def check_mixed_scar(data):
    """Build the reachable 24-site graph directly with the five-site projector."""
    density, clock = data["appendix_mixed"], data["appendix_t"]
    sites = density.shape[1]
    left = {24: 13, 20: 9}[sites]
    excited = [*range(0, left, 4), *range(left + 2, sites, 4)]
    seed = sum(1 << j for j in excited)
    adjacency, pending = {}, [seed]
    while pending:
        state = pending.pop()
        if state in adjacency:
            continue
        allowed = []
        for j in range(2, sites - 2):
            near = (1 << (j - 1)) | (1 << (j + 1))
            far = (1 << (j - 2)) | (1 << (j + 2))
            if not state & near and (state & far) == far:
                allowed.append(state ^ (1 << j))
        adjacency[state] = allowed
        pending.extend(flip for flip in allowed if flip not in adjacency)
    states = np.array(sorted(adjacency))
    hamiltonian = np.zeros((states.size, states.size))
    for row, state in enumerate(states):
        hamiltonian[row, np.searchsorted(states, adjacency[state])] = 1
    energy, vectors = np.linalg.eigh(hamiltonian)
    origin = vectors[np.searchsorted(states, seed)]
    psi = (np.exp(-1j * np.pi * clock[:, None] * energy) * origin) @ vectors.T
    occupation = ((states[:, None] >> np.arange(sites)) & 1) != 0
    exact = abs(psi) ** 2 @ occupation
    np.testing.assert_allclose(density, exact, atol=2e-7, rtol=0)
    print(
        f"8(b) direct graph ED: {states.size} states, max error "
        f"{np.max(np.abs(density - exact)):.3g}"
    )


def compare_appendix(data, reference):
    assert data["appendix_large"].shape[1] == 45
    assert data["scar_energy"].size == 610
    np.testing.assert_allclose(
        data["scar_energy"], reference["fig8_all_energy"], atol=1e-10, rtol=0
    )
    for name, panel in (("large", "a"), ("mixed", "b")):
        calculated = 2 * data[f"appendix_{name}"] - 1
        trace = np.stack(
            [
                np.interp(reference[f"fig8_{name}_t"], data["appendix_t"], site)
                for site in calculated.T
            ],
            axis=1,
        )
        error = np.sqrt(np.mean((trace - reference[f"fig8_{name}_z"]) ** 2))
        assert error < 0.003
        print(f"8({panel}) site-resolved Z vs Zenodo: RMS {error:.7f}")
    tower = data["scar_tower"]
    assert len(np.unique(tower)) == 14
    for key, col, tolerance in (
        ("energy", "scar_energy", 1e-10),
        ("weight", "scar_weight", 1e-10),
        ("entropy", "scar_alternating_entropy", 1e-6),
    ):
        computed = data[col][tower]
        published = reference[f"fig8_{key}"]
        np.testing.assert_allclose(computed, published, atol=tolerance, rtol=0)
        residual = computed - published
        error = np.sqrt(np.mean(residual**2))
        print(f"8(c) scar {key} vs Zenodo: RMS {error:.3g}")
    spacing = np.diff(data["scar_energy"][tower])
    print(
        f"8(c) scar spacing {spacing.mean():.4f} +/- {spacing.std():.4f}, "
        f"total overlap {data['scar_weight'][tower].sum():.4f}"
    )


def compare_spectra(data, reference):
    np.testing.assert_allclose(
        data["z4_imbalance"][0], reference["z4_author_signal"][0], atol=1e-12, rtol=0
    )
    for key, clock, rms_limit, power_limit in (
        ("z4", "t", 0.09, 0.14),
        ("z6", "t_z6", 0.20, 0.06),
    ):
        frequency, power = data[f"{key}_frequency"], data[f"{key}_power"]
        author_f = reference[f"{key}_author_frequency"]
        author_p = reference[f"{key}_author_power"]
        experiment_f = reference[f"{key}_frequency"]
        experiment_p = reference[f"{key}_power"]
        np.testing.assert_allclose(frequency, author_f, atol=1e-12, rtol=0)
        np.testing.assert_allclose(power.sum(), 1.0, atol=1e-12, rtol=0)
        model_peak, author_peak = np.argmax(power), np.argmax(author_p)
        assert model_peak == author_peak
        assert abs(power[model_peak] - author_p[author_peak]) < power_limit
        experiment_peak = np.argmax(experiment_p)
        print(
            f"{key} peak (omega/Omega, power): "
            f"TCNG ({frequency[model_peak]:.5f}, {power[model_peak]:.5f}), "
            f"authors ({author_f[author_peak]:.5f}, {author_p[author_peak]:.5f}), "
            f"experiment ({experiment_f[experiment_peak]:.5f}, "
            f"{experiment_p[experiment_peak]:.5f})"
        )
        signal = data[f"{key}_imbalance"]
        time = reference[f"{key}_author_time"]
        source = reference[f"{key}_author_signal"]
        assert signal[0] * source[0] > 0
        trace_stats(
            f"2(e) {key} imbalance vs authors' simulation",
            data[clock],
            signal,
            time,
            source,
            rms_limit=rms_limit,
        )


def check_spectrum_inset(data, reference):
    fig = figure2(data, reference)
    inset = fig.axes[0].child_axes[0]
    lines = {line.get_label(): line for line in inset.get_lines()}
    ground = 1 - detection(data["z6"])
    for label, key, offset in (("$P_B$", "z6_pb", 1), ("$P_C$", "z6_pc", 2)):
        expected = ground[:, offset::3].mean(axis=1)
        np.testing.assert_allclose(data[key], expected, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(lines[label].get_xdata(), data["t_z6"])
        np.testing.assert_array_equal(lines[label].get_ydata(), data[key])
    assert len(inset.containers) == (0 if reference is None else 2)
    plt.close(fig)


def compare(data, reference):
    np.testing.assert_array_equal(data["ensemble_counts"], [17, 9])
    np.testing.assert_allclose(data["thermal"], [-0.019, 0.52, 0.53], atol=0.01, rtol=0)
    print("Microcanonical M, even Pg, odd Pg", data["thermal"])
    compare_spectra(data, reference)
    for key, clock_key, active, m_limit, entropy_limits in (
        ("scar", "t", slice(2, -2, 2), 0.22, (0.0005, 0.0005)),
        ("krt", "t_entropy", slice(None, None, 2), 0.06, (0.002, 0.010)),
    ):
        clock = data[clock_key]
        np.testing.assert_allclose(
            data[f"{key}_m"][0], reference[f"{key}_theory_m"][0], atol=1e-8, rtol=0
        )
        trace_stats(
            f"4(b) {key} M vs experiment",
            clock,
            data[f"{key}_m"],
            reference[f"{key}_t"],
            reference[f"{key}_m"],
        )
        trace_stats(
            f"4(b) {key} M vs authors' simulation",
            clock,
            data[f"{key}_m"],
            reference[f"{key}_theory_t"],
            reference[f"{key}_theory_m"],
            rms_limit=m_limit,
        )
        trace_stats(
            f"4(b) {key} P_B vs experiment",
            clock,
            data[f"{key}_p"],
            reference[f"{key}_t"],
            reference[f"{key}_p"],
        )
        entropy = data[f"{key}_entropy"]
        for i, subarray in enumerate((active, slice(1, None, 2))):
            trace_stats(
                f"4(d) {key} entropy {i+1}",
                clock,
                entropy[:, subarray].mean(axis=1),
                reference[f"{key}_entropy_t"],
                reference[f"{key}_entropy_model"][i],
                rms_limit=entropy_limits[i],
            )
        paper_clock = reference[f"{key}_t"]
        readings = paper_clock >= 0.8 * paper_clock[-1]
        effective_states = np.interp(
            paper_clock[readings], clock, participation(data[f"{key}_micro"])
        )
        source_states = participation(reference[f"{key}_micro"][readings])
        print(
            f"4(c) {key} late participation: model {effective_states.mean():.3f},",
            f"experiment {source_states.mean():.3f}",
        )
        if key == "krt":
            native = clock >= 0.8 * clock[-1]
            np.testing.assert_allclose(
                entropy[native, ::2].mean(), np.log(2), atol=0.09, rtol=0
            )
    late_measured = reference["opposite_t"] >= 2.7
    measured_density = reference["opposite_density"]
    np.testing.assert_allclose(
        reference["opposite_mean"],
        1 - measured_density[:, late_measured].mean(axis=1),
        atol=1e-12,
        rtol=0,
    )
    tail = data["t"] >= 2.7
    ground = data["opposite_ground"][:, tail].mean(axis=1)
    for name, active, value, source, rms_limit in zip(
        ("even", "odd"),
        (slice(1, None, 2), slice(None, None, 2)),
        ground,
        reference["opposite_mean"],
        (0.07, 0.08),
    ):
        inactive = value[
            np.setdiff1d(np.arange(value.size), np.arange(value.size)[active])
        ]
        contrast = inactive.mean() - value[active].mean()
        assert contrast > 0.2
        rms = np.sqrt(np.mean((value - source) ** 2))
        assert rms < rms_limit
        print(
            f"5 {name}: active Pg {value[active].mean():.4f}, "
            f"frozen Pg {inactive.mean():.4f}",
            f"and RMSE versus experiment {rms:.4f}",
        )
    for i, (panel, rms_limit) in enumerate(zip("ab", (0.10, 0.12))):
        density = data["opposite_density"][i]
        measured = measured_density[i]
        np.testing.assert_array_equal(
            np.flatnonzero(measured[0] > 0.5), np.flatnonzero(density[0] > 0.5)
        )
        rms = compare_site_traces(
            f"5({panel})",
            data["t"],
            density,
            reference["opposite_t"],
            measured,
        )
        assert rms < rms_limit, f"5({panel}): {rms:.5f} >= {rms_limit}"
    compare_appendix(data, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    check_effective_model()
    check_fragments()
    with np.load(out / "observables.npz", allow_pickle=False) as archive:
        data = dict(archive.items())
    assert all(np.all(np.isfinite(values)) for values in data.values())
    assert np.max(data["norm_error"]) < 5e-5
    assert np.max(data["appendix_norm_error"]) < 1e-6
    check_mixed_scar(data)
    for key in ("scar_micro", "krt_micro"):
        total = np.sum(data[key], axis=-1)
        assert np.all((total > 0.6) & (total < 1.00005))
    if data["paper_scale"]:
        with np.load(REFERENCE, allow_pickle=False) as source:
            compare(data, source)
            check_spectrum_inset(data, source)
    else:
        check_spectrum_inset(data, None)
    print("Effective Hamiltonians, fragment topology and dynamics verified.")


if __name__ == "__main__":
    main()
