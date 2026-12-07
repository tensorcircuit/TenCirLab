"""
Run reproductions at --scale test, then their verify.py.

The test scale runs from a temporary copy of the allowed tracked files.
Declared comparison data is copied when meta.yaml gives a cold_run_reference
reason. The legacy paths listed in check_meta.py also carry over. verify.py
runs in the original folder with access to the published outputs/.

    python scripts/run_reproductions.py               # all reproductions
    python scripts/run_reproductions.py --base REF    # those affected since REF

A reproduction is affected when its folder changed, or when a changed
tencirlab/ module is one it imports, directly or through other tencirlab/
modules. Changes to docs/, tests/, .github/, and .agents/ affect none. Any
other change, such as tencirlab/__init__.py, scripts/, or pyproject.toml,
affects every reproduction.
"""

import argparse
import ast
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

from check_meta import (
    FILES,
    REPRO,
    ROOT,
    TEMPORARY_EXEMPTIONS,
    has_cold_run_reference,
    reproduction_dirs,
    tencirlab_imports,
    tracked_files,
)

NO_EFFECT = (
    "docs/",
    "tests/",
    ".github/",
    ".agents/",
    "README.md",
    "AGENTS.md",
    "CLAUDE.md",
    "scripts/website.py",
)


def package_imports(path):
    """tencirlab modules imported by a module of the package."""
    found = tencirlab_imports(path)
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            names = [node.module] if node.module else [a.name for a in node.names]
            found.update(f"tencirlab.{name}" for name in names)
    return found


def dependencies(folder, graph):
    """tencirlab modules a reproduction imports, directly or transitively."""
    todo = set().union(*(tencirlab_imports(p) for p in folder.rglob("*.py")))
    seen = set()
    while todo:
        name = todo.pop()
        seen.add(name)
        todo |= graph.get(name, set()) - seen
    return seen


def affected(base):
    changed = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", f"{base}...HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return select(changed)


def select(changed):
    """Reproductions affected by the changed paths, relative to the root."""
    folders = set()
    modules = set()
    for name in changed:
        path = Path(name)
        if path.parts[0] == "reproductions":
            if len(path.parts) > 2:
                folders.add(REPRO / path.parts[1])
        elif path.parent == Path("tencirlab") and path.suffix == ".py":
            if path.stem == "__init__":
                return reproduction_dirs()
            modules.add(f"tencirlab.{path.stem}")
        elif not name.startswith(NO_EFFECT):
            return reproduction_dirs()
    graph = {
        f"tencirlab.{p.stem}": package_imports(p)
        for p in (ROOT / "tencirlab").glob("*.py")
    }
    return [
        f
        for f in reproduction_dirs()
        if f in folders or modules & dependencies(f, graph)
    ]


def cold_copy(folder, target):
    """Copy the tracked files needed for a cold run."""
    meta = yaml.safe_load((folder / "meta.yaml").read_text())
    allowed = FILES.union(TEMPORARY_EXEMPTIONS.get(folder.name, ()))
    if has_cold_run_reference(meta):
        for entry in meta["references"]:
            path = Path(entry["path"])
            if path.parts and path.parts[0] == "reference" and path.suffix != ".py":
                allowed.add(path.as_posix())
    target.mkdir()
    for source in tracked_files(folder):
        rel = source.relative_to(folder)
        if rel.as_posix() in allowed:
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest, follow_symlinks=False)
    return target


def run(cmd, cwd):
    start = time.time()
    code = subprocess.run(cmd, cwd=cwd, check=False).returncode
    print(f"  {' '.join(cmd[1:])}: exit {code}, {time.time() - start:.0f} s")
    return code == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base")
    args = parser.parse_args()
    folders = affected(args.base) if args.base else reproduction_dirs()
    failed = []
    for folder in folders:
        print(folder.name, flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            copy = cold_copy(folder, Path(tmp) / folder.name)
            out = str(Path(tmp) / "test_output")
            ok = run([sys.executable, "main.py", "--scale", "test", "--out", out], copy)
        if (folder / "verify.py").exists():
            ok = run([sys.executable, "verify.py"], folder) and ok
        if not ok:
            failed.append(folder.name)
    print(f"ran {len(folders)} reproductions, failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
