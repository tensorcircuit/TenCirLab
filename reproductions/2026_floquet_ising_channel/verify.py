"""Cross-check semi-infinite predictions against bulk invariants and finite spectra."""

import argparse

import numpy as np

from tencirlab._reproduction_io import add_output_argument, output_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    with np.load(out / "samples.npz", allow_pickle=False) as archive:
        data = dict(archive)
    theta_z, theta_xx = data["loop_points"].T
    bulk = np.stack((theta_xx > theta_z, theta_xx + theta_z > np.pi), axis=-1)
    gapped = data["gaps"] > 1e-10
    counts, charges = data["counts"], data["charges"]
    np.testing.assert_array_equal(charges[gapped], bulk[gapped])
    assert np.any((counts == 2) & gapped & ~bulk, axis=0).all()

    # The isolated edge eigenvalues obtained by finite-chain diagonalization
    # have the real signs and decay moduli predicted by the semi-infinite roots.
    spectra = data["spectra"]
    radius = 0.91 * 0.9
    signs = []
    for spectrum in spectra:
        edges = spectrum[
            (np.abs(spectrum) > radius + 1e-3) & (abs(spectrum.imag) < 1e-5)
        ]
        signs.append(tuple(np.unique(np.sign(edges.real))))
    assert signs == [(), (1,), (-1,), (-1, 1)]
    envelope = data["envelope"][1:]
    ratio = envelope[:, 1] / envelope[:, 0]
    moduli = np.max(np.abs(spectra[1:]), axis=1)
    np.testing.assert_allclose(ratio, moduli, atol=2e-6, rtol=0)
    print(f"Edge decay factors: {moduli}. Charges match at all gapped points.")


if __name__ == "__main__":
    main()
