"""
Import-direction and local-path checks in scripts/check_meta.py.
"""

from check_meta import home_path_lines, import_errors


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
