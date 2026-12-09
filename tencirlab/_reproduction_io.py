"""Output directory conventions for reproduction command-line scripts."""

from argparse import ArgumentParser
from pathlib import Path


def add_output_argument(parser: ArgumentParser) -> None:
    """Add the shared directory override to a reproduction command."""
    parser.add_argument("--out", type=Path, metavar="DIR", help="Output directory.")


def _inside_published(directory: Path, published: Path) -> bool:
    published = published.resolve()
    if directory.is_relative_to(published):
        return True
    # The filesystem may consider two spellings of an existing path identical.
    return published.exists() and any(
        parent.exists() and parent.samefile(published)
        for parent in (directory, *directory.parents)
    )


def output_directory(
    parser: ArgumentParser,
    script: str,
    out: Path | None,
    *,
    scale: str = "default",
    default_name: str | None = None,
) -> Path:
    """
    Resolve the output directory, using the script's folder for the default.

    An explicit --out is relative to the working directory. Only the default
    scale may use the published outputs directory or any directory inside it.
    """
    folder = Path(script).resolve().parent
    published = folder / "outputs"
    if default_name is None:
        default_name = "outputs" if scale == "default" else f"{scale}_output"
    directory = (out if out is not None else folder / default_name).resolve()
    if scale != "default" and _inside_published(directory, published):
        parser.error(f"--scale {scale} requires an output directory outside outputs/")
    return directory
