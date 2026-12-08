"""
Selection of the reproductions affected by a change in scripts/run_reproductions.py.
"""

from run_reproductions import reproduction_dirs, select


def names(changed):
    return {folder.name for folder in select(changed)}


def test_component_change_selects_importers():
    selected = names(["tencirlab/vmc.py"])
    assert {
        "2026_peps_tvmc_chern_edge",
        "2018_neural_quantum_tomography",
        "2022_rainbow_scars",
    } <= selected
    assert "2026_measurement_driven_shallow_iqp" not in selected


def test_tests_only_and_shared_changes():
    assert not names(["tests/test_vmc.py", "docs/vision.md"])
    assert len(select(["tencirlab/__init__.py"])) == len(reproduction_dirs())


def test_deleted_module_selects_all():
    assert len(select(["tencirlab/vmc/removed.py"])) == len(reproduction_dirs())
