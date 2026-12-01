"""Installation smoke test; superseded once components have their own tests."""

import tensorcircuit as tc

import tencirlab


def test_nightly_tensorcircuit():
    assert tencirlab.__name__ == "tencirlab"
    assert "dev" in tc.__version__
