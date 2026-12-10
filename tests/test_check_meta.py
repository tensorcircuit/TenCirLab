"""
Import-direction, component, local-path, and file-size checks in
scripts/check_meta.py.
"""

from check_meta import (
    MAX_FILE_BYTES,
    counted_code_lines,
    home_path_lines,
    import_errors,
    is_component,
    large_files,
    tencirlab_imports,
)
from component_reuse import reuse_report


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


def test_large_files(tmp_path):
    for name in ("outputs", "reference/raw"):
        (tmp_path / name).mkdir(parents=True)
    sizes = {
        "outputs/result.npz": MAX_FILE_BYTES + 1,
        "outputs/figure.png": MAX_FILE_BYTES,
        "reference/raw/archive.zip": MAX_FILE_BYTES + 1,
        "reference/paper.csv": 10,
    }
    for name, size in sizes.items():
        with open(tmp_path / name, "wb") as f:
            f.truncate(size)
    assert large_files(tmp_path) == [
        tmp_path / "outputs/result.npz",
        tmp_path / "reference/raw/archive.zip",
    ]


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


def test_reuse_report(tmp_path):
    package = tmp_path / "tencirlab"
    package.mkdir()
    modules = {}
    for name, source in {
        "shared": "def direct():\n    return 1\ndef via():\n    return 2\n"
        "def exclusive():\n    return 3\ndef unused():\n    return 4\n",
        "_internal": "from .shared import via\ndef invoke():\n    return via()\n",
        "wrapper": "from ._internal import invoke as nested\n"
        "def call():\n    return nested()\n",
        "facade": "from .shared import direct as exported\n"
        "from . import _internal as sub\n",
    }.items():
        path = package / f"{name}.py"
        path.write_text(source)
        modules[f"tencirlab.{name}"] = path
    a, b = (tmp_path / name for name in ("paper_a", "paper_b"))
    a.mkdir()
    b.mkdir()
    (a / "main.py").write_text(
        "from tencirlab.facade import exported\nimport tencirlab.wrapper as w\n"
        "from tencirlab.shared import exclusive, unused\n"
        "exported()\nw.call()\nw.call()\nexclusive()\n"
    )
    (b / "main.py").write_text(
        "import tencirlab.facade as f\nf.exported()\nf.sub.invoke()\n"
    )
    (b / "verify.py").write_text(
        "from tencirlab.shared import exclusive\nexclusive()\n"
    )
    result = reuse_report([a, b], modules, counted_code_lines)
    # The sole consumer owns the three-line wrapper module and two lines of shared.py.
    shared = ["tencirlab.shared.direct"], ["tencirlab.shared.via"]
    assert result == {a: (*shared, 5), b: (*shared, 0)}
