"""
Import-direction, component, and local-path checks in scripts/check_meta.py.
"""

from check_meta import home_path_lines, import_errors, is_component, tencirlab_imports


def test_import_errors(tmp_path):
    package = tmp_path / "tencirlab"
    a = tmp_path / "reproductions" / "2020_a"
    b = tmp_path / "reproductions" / "2021_b"
    for folder in (package, a, b):
        folder.mkdir(parents=True)
    (package / "x.py").write_text('"""Mentions 2020_a in prose."""\nimport main\n')
    (a / "main.py").write_text('import figures\nimport helper\nPATH = "../2021_b"\n')
    (a / "figures.py").write_text("")
    # An output name that only starts with another folder's name is fine.
    (b / "main.py").write_text('OUT = "2020_a_comparison.npz"\n')
    (b / "helper.py").write_text("")
    assert import_errors(package, [a, b]) == [
        "tencirlab/x.py: imports main",
        "reproductions/2020_a/main.py: imports helper",
        "reproductions/2020_a/main.py: refers to 2021_b",
    ]


def test_home_path_lines():
    # Split so that this file does not trip the check itself.
    data = b"https://example.org/home/a\nsee /" b"Users/a/b\nfile:///" b"home/u\n"
    assert home_path_lines(data) == [2, 3]


def test_tencirlab_imports_subpackages(tmp_path, monkeypatch):
    monkeypatch.setattr("check_meta.ROOT", tmp_path)
    package = tmp_path / "tencirlab"
    (package / "vmc").mkdir(parents=True)
    for name in ("__init__.py", "peps.py", "vmc/__init__.py"):
        (package / name).write_text("")
    samplers = package / "vmc" / "samplers.py"
    samplers.write_text("from ..peps import PEPS\nfrom . import local_energy\n")
    main = tmp_path / "reproductions" / "2020_a" / "main.py"
    main.parent.mkdir(parents=True)
    main.write_text(
        "import tencirlab.vmc.samplers as s\n"
        "from tencirlab import peps\n"
        "from tencirlab.vmc import sample\n"
        "from figures import plot\n"
    )
    assert tencirlab_imports(main) == {
        "tencirlab.vmc.samplers",
        "tencirlab.peps",
        "tencirlab.vmc",
    }
    assert tencirlab_imports(samplers) == {"tencirlab.peps", "tencirlab.vmc"}


def test_is_component():
    assert is_component("tencirlab.peps")
    assert is_component("tencirlab.vmc.samplers")
    assert not is_component("tencirlab._reproduction_io")
    assert not is_component("tencirlab.vmc._layout")
