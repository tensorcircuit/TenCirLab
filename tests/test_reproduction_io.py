"""Check the output paths shared by reproduction commands."""

from argparse import ArgumentParser

import pytest

from tencirlab._reproduction_io import add_output_argument, output_directory


@pytest.mark.parametrize(
    ("scale", "dirname"),
    [("default", "outputs"), ("test", "test_output"), ("paper", "paper_output")],
)
def test_output_defaults(tmp_path, scale, dirname):
    parser = ArgumentParser()
    add_output_argument(parser)
    args = parser.parse_args([])
    script = tmp_path / "main.py"
    assert (
        output_directory(parser, str(script), args.out, scale=scale)
        == (tmp_path / dirname).resolve()
    )


def test_out_override(tmp_path, monkeypatch):
    parser = ArgumentParser()
    add_output_argument(parser)
    args = parser.parse_args(["--out", "run"])
    monkeypatch.chdir(tmp_path)
    for scale in ("default", "test"):
        assert (
            output_directory(
                parser,
                str(tmp_path / "reproduction" / "main.py"),
                args.out,
                scale=scale,
            )
            == (tmp_path / "run").resolve()
        )


@pytest.mark.parametrize(
    "target", ["outputs", "outputs/subdir", "alias", "Outputs", "Outputs/subdir"]
)
def test_test_scale_rejects_published_output(tmp_path, target, capsys):
    published = tmp_path / "outputs"
    published.mkdir()
    if target.startswith("Outputs") and not (tmp_path / "Outputs").exists():
        pytest.skip("requires a case-insensitive filesystem")
    (tmp_path / "alias").symlink_to(published, target_is_directory=True)
    parser = ArgumentParser()
    add_output_argument(parser)
    args = parser.parse_args(["--out", str(tmp_path / target)])
    with pytest.raises(SystemExit) as error:
        output_directory(parser, str(tmp_path / "main.py"), args.out, scale="test")
    assert error.value.code == 2
    assert "outside outputs/" in capsys.readouterr().err
