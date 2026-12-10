"""
Check every reproductions/*/meta.yaml against taxonomy.yaml, the code, the
folder contents, the per-file size limit, and the size budget in
docs/architecture.md; check that imports only go downward and that no tracked
file holds a local home-directory path. Prints the counted, plotting, and
verification lines per reproduction.
"""

import ast
import io
import re
import subprocess
import sys
import tokenize
from pathlib import Path

import yaml
from component_reuse import import_bindings, reuse_report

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
MAX_FILE_BYTES = 2 * 1024 * 1024
MODULES = {"main.py", "figures.py", "verify.py"}
FILES = MODULES | {"meta.yaml", "README.md"}
# A path under a home directory, but not a path segment inside a URL.
HOME_PATH = re.compile(rb"(?<![\w.-])/(?:Users|home)/")
# Files that predate the folder rules in docs/architecture.md. These paths
# also remain available in cold runs. Entries are only ever removed.
TEMPORARY_EXEMPTIONS = {}


def reproduction_dirs():
    return sorted(
        {p.parent for name in ("main.py", "meta.yaml") for p in REPRO.glob(f"*/{name}")}
    )


def is_plotting(path):
    return path.name == "figures.py"


def module_name(rel):
    """Dotted name of a module path relative to the root."""
    parts = Path(rel).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def package_modules():
    """Source file of every module and subpackage below tencirlab, by dotted name."""
    paths = (ROOT / "tencirlab").rglob("*.py")
    modules = {module_name(p.relative_to(ROOT)): p for p in paths}
    del modules["tencirlab"]
    return dict(sorted(modules.items()))


def is_component(name):
    """Whether a tencirlab module is a component rather than internal tooling."""
    return not any(part.startswith("_") for part in name.split("."))


def tencirlab_imports(path):
    """
    tencirlab modules a file under the root imports, by dotted name. `from a
    import b` names a.b when that is a module and a otherwise. Relative imports
    are resolved against the file's package.
    """
    modules = package_modules()
    package = ".".join(path.relative_to(ROOT).parent.parts)
    found = {
        name if name in modules else module
        for _, _, name, module in import_bindings(ast.parse(path.read_text()), package)
    }
    return {m for m in found if m.startswith("tencirlab.")}


def import_errors(package, folders):
    """
    Imports that do not go downward: the package reaching a reproduction, or a
    reproduction reaching another. Folder names start with a digit, so the
    routes are the reproductions package, a module name defined only in
    another folder, and a string with another folder's name as a path or
    dotted-module component. Docstrings and other bare string statements are
    prose and not checked.
    """
    modules = {f: {p.stem for p in f.rglob("*.py")} for f in folders}
    errors = []
    for own in [package, *folders]:
        others = [f for f in folders if f != own]
        foreign = {"reproductions"}.union(*(modules[f] for f in others))
        foreign -= modules.get(own, set())
        for path in sorted(own.rglob("*.py")):
            nodes = list(ast.walk(ast.parse(path.read_text())))
            prose = {id(n.value) for n in nodes if isinstance(n, ast.Expr)}
            names, parts = set(), set()
            for node in nodes:
                if isinstance(node, ast.Import):
                    names.update(a.name.split(".")[0] for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    names.add(node.module.split(".")[0])
                elif isinstance(node, ast.Constant) and id(node) not in prose:
                    parts.update(re.split(r"[/\\.]", str(node.value)))
            rel = path.relative_to(package.parent)
            errors += [f"{rel}: imports {name}" for name in sorted(names & foreign)]
            errors += [f"{rel}: refers to {f.name}" for f in others if f.name in parts]
    return errors


def home_path_lines(data):
    return [data.count(b"\n", 0, m.start()) + 1 for m in HOME_PATH.finditer(data)]


def home_path_errors():
    errors = []
    for path in sorted(tracked_files(ROOT)):
        errors += [
            f"{path.relative_to(ROOT)}:{line}: local home-directory path"
            for line in home_path_lines(path.read_bytes())
        ]
    return errors


def counted_code_lines(path):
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
    return code_lines - docstring_lines


def counted_lines(path):
    return len(counted_code_lines(path))


def large_files(folder):
    """Files under outputs/ and reference/ larger than the per-file limit."""
    return [
        p
        for name in ("outputs", "reference")
        for p in sorted((folder / name).rglob("*"))
        if p.is_file() and p.stat().st_size > MAX_FILE_BYTES
    ]


def tracked_files(folder):
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", str(folder)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {ROOT / name for name in out.split("\0") if name}


def has_cold_run_reference(meta):
    """Whether the metadata gives a reason to keep its declared references."""
    reason = meta.get("cold_run_reference")
    return isinstance(reason, str) and bool(reason.strip() and meta.get("references"))


def check_contents(folder, meta, tracked):
    """Check allowed files and require a declaration for each new reference."""
    errors = []
    exempt = {folder / name for name in TEMPORARY_EXEMPTIONS.get(folder.name, ())}
    for path in sorted((tracked | set(folder.rglob("*.py"))) - exempt):
        rel = path.relative_to(folder)
        if rel.suffix == ".py" and rel.as_posix() not in MODULES:
            errors.append(
                f"{rel}: the only modules allowed are main.py, figures.py, and "
                "verify.py; move the code into tencirlab/ or main.py"
            )
        elif rel.as_posix() not in FILES and not (
            len(rel.parts) > 1 and rel.parts[0] in ("outputs", "reference")
        ):
            errors.append(f"{rel} not allowed in a reproduction folder")
    declared = {folder / r["path"]: r for r in meta.get("references", [])}
    present = {p for p in (folder / "reference").rglob("*") if p.is_file()}
    errors += [
        f"reference {p.relative_to(folder)} not declared"
        for p in present - declared.keys() - exempt
    ]
    errors += [
        f"reference {p.relative_to(folder)} missing from reference/"
        for p in declared.keys() - present
    ]
    errors += [
        f"reference {p.relative_to(folder)} has no source"
        for p, r in declared.items()
        if not isinstance(r.get("source"), str) or not r["source"].strip()
    ]
    errors += [
        f"reference {p.relative_to(folder)} not tracked by git"
        for p in declared.keys() & present
        if p not in tracked
    ]
    if "cold_run_reference" in meta and not has_cold_run_reference(meta):
        errors.append("cold_run_reference needs a reason and declared references")
    return errors


def check(folder, taxonomy):
    errors = [
        f"missing {name}"
        for name in ("main.py", "meta.yaml")
        if not (folder / name).is_file()
    ]
    if errors:
        return errors
    meta = yaml.safe_load((folder / "meta.yaml").read_text())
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
    imported = {m for m in imported if is_component(m)}
    if set(meta["components"]) != imported:
        errors.append(
            f"components {sorted(meta['components'])} do not match imports "
            f"{sorted(imported)}"
        )

    tracked = tracked_files(folder)
    errors += check_contents(folder, meta, tracked)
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
        f"{p.relative_to(folder)} larger than 2 MiB" for p in large_files(folder)
    ]

    lines = sum(counted_lines(p) for p in code_files)
    plot_lines = sum(counted_lines(p) for p in plot_files)
    verify = folder / "verify.py"
    verify_lines = counted_lines(verify) if verify.is_file() else 0
    print(
        f"{folder.name}: {lines} counted lines, {plot_lines} plotting lines, "
        f"{verify_lines} verification lines"
    )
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
    complete = [folder for folder in folders if (folder / "main.py").is_file()]
    for folder, (direct, via, exclusive) in reuse_report(
        complete, package_modules(), counted_code_lines
    ).items():
        total = counted_lines(folder / "main.py") + exclusive
        print(
            f"{folder.name}: shared_direct={','.join(direct) or '-'}, "
            f"shared_transitive={','.join(via) or '-'}, "
            f"single_paper_component_loc={exclusive}, effective_total_loc={total}"
        )
    for error in import_errors(ROOT / "tencirlab", folders) + home_path_errors():
        print(error)
        failed = True
    print(f"checked {len(folders)} reproductions")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
