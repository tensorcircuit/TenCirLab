"""Compare all seven curves with the vector paths in the published panel."""

from pathlib import Path

import numpy as np


def main():
    folder = Path(__file__).resolve().parent
    reference = np.loadtxt(
        folder / "reference" / "figure10a.csv", delimiter=",", skiprows=1
    )
    with np.load(folder / "outputs" / "figure10.npz") as data:
        keys = np.column_stack((data["size"], data["kappa"]))
        np.testing.assert_allclose(keys, reference[:, :2], rtol=0, atol=1e-9)
        for field in ("magic", "stderr", "cost"):
            np.testing.assert_array_equal(np.isfinite(data[field]), True)
        residual = data["magic"] - reference[:, 2]
        tolerance = 0.01 + 4 * data["stderr"]
        np.testing.assert_allclose(residual / tolerance, 0, rtol=0, atol=1)
        row, col = divmod(int(np.argmin(data["cost"])), np.size(data["critical"]))
        critical = np.take(data["critical"], col)
        exponent = np.take(data["exponent"], row)
    rms = np.sqrt(np.mean(residual**2))
    print(f"Figure 10(a): RMS error {rms:.4f} nats over {len(residual)} points")
    print(f"Figure 10(b): kappa_c={critical:.4f}, nu={exponent:.4f}")


if __name__ == "__main__":
    main()
