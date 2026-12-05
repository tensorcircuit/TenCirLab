"""
Check every reproductions/*/meta.yaml against taxonomy.yaml, the code, and the
size budget in docs/architecture.md. Prints the counted and plotting lines per
reproduction.
"""

import ast
import io
import subprocess
import sys
import tokenize
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
REPRO = ROOT / "reproductions"
REQUIRED = [
    "title",
    "arxiv_id",
    "url",
    "year",
    "authors",
    "tags",
    "features",
    "components",
    "status",
    "scales",
    "card_title",
    "summary",
    "setup",
    "description",
    "paper_scale",
    "outputs",
    "contributors",
]
STATUS = {"reproduced", "partial", "qualitative"}
SIZE_LIMIT = 400
MAX_OUTPUT_BYTES = 2 * 1024 * 1024


def reproduction_dirs():
    return sorted(p.parent for p in REPRO.glob("*/main.py"))


def is_plotting(path):
    return path.name == "figures.py" or path.name.endswith("_figures.py")


def tencirlab_imports(path):
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)
            if node.module == "tencirlab":
                found.update(f"tencirlab.{a.name}" for a in node.names)
    return {m for m in found if m.startswith("tencirlab.")}


def counted_lines(path):
    """Lines holding code, excluding blank lines, comments, and docstrings."""
    source = path.read_text()
    docstring_lines = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                docstring_lines.update(range(body[0].lineno, body[0].end_lineno + 1))
    code_lines = set()
    skip = {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENDMARKER,
    }
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type not in skip:
            code_lines.update(range(tok.start[0], tok.end[0] + 1))
    return len(code_lines - docstring_lines)


def tracked_files(folder):
    out = subprocess.run(
        ["git", "ls-files", "--", str(folder)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {ROOT / line for line in out.splitlines()}


def check(folder, taxonomy):
    errors = []
    meta_path = folder / "meta.yaml"
    if not meta_path.exists():
        return ["missing meta.yaml"]
    meta = yaml.safe_load(meta_path.read_text())
    errors += [f"missing key {k!r}" for k in REQUIRED if k not in meta]
    if errors:
        return errors

    if not 2 <= len(meta["tags"]) <= 4:
        errors.append("tags must have 2-4 entries")
    for kind in ("tags", "features"):
        errors += [
            f"unknown {kind} key {k!r}" for k in meta[kind] if k not in taxonomy[kind]
        ]
    if meta["status"] not in STATUS:
        errors.append(f"status must be one of {sorted(STATUS)}")
    if len(meta["card_title"]) > 60:
        errors.append("card_title longer than 60 characters")
    if len(meta["summary"]) > 140:
        errors.append("summary longer than 140 characters")
    if "default" not in meta["scales"] or "test" not in meta["scales"]:
        errors.append("scales must declare test and default")

    py_files = sorted(p for p in folder.rglob("*.py") if p.name != "verify.py")
    plot_files = [p for p in py_files if is_plotting(p)]
    code_files = [p for p in py_files if not is_plotting(p)]
    imported = set().union(*(tencirlab_imports(p) for p in folder.rglob("*.py")))
    if set(meta["components"]) != imported:
        errors.append(
            f"components {sorted(meta['components'])} do not match imports "
            f"{sorted(imported)}"
        )

    tracked = tracked_files(folder)
    declared = {folder / o["path"] for o in meta["outputs"]}
    present = {p for p in (folder / "outputs").rglob("*") if p.is_file()}
    errors += [
        f"output {p.relative_to(folder)} not declared" for p in present - declared
    ]
    errors += [f"output {p.relative_to(folder)} missing" for p in declared - present]
    errors += [
        f"output {p.relative_to(folder)} not tracked by git"
        for p in declared & present
        if p not in tracked
    ]
    errors += [
        f"output {p.relative_to(folder)} larger than 2 MB"
        for p in present
        if p.stat().st_size > MAX_OUTPUT_BYTES
    ]

    lines = sum(counted_lines(p) for p in code_files)
    plot_lines = sum(counted_lines(p) for p in plot_files)
    print(f"{folder.name}: {lines} counted lines, {plot_lines} plotting lines")
    if lines > SIZE_LIMIT and not meta.get("budget_note"):
        errors.append(f"{lines} counted lines above {SIZE_LIMIT} without budget_note")
    return errors


def main():
    taxonomy = yaml.safe_load((REPRO / "taxonomy.yaml").read_text())
    failed = False
    folders = reproduction_dirs()
    for folder in folders:
        for error in check(folder, taxonomy):
            print(f"{folder.name}: {error}")
            failed = True
    print(f"checked {len(folders)} reproductions")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
