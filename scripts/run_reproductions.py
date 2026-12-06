"""
Run reproductions at --scale test, then their verify.py.

The test scale is a cold run: main.py runs in a copy of its folder without
outputs/ and reference/, so the computation cannot read stored results. A
folder whose meta.yaml declares cold_run_reference keeps reference/ in the
copy. verify.py runs in the folder itself, against the published outputs/.

    python scripts/run_reproductions.py               # all reproductions
    python scripts/run_reproductions.py --base REF    # those affected since REF

A reproduction is affected when its folder changed. Every reproduction is
affected when anything outside reproductions/, docs/, and .github/ changed,
since that covers tencirlab/, scripts/, and the dependencies.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

from check_meta import TEMPORARY_EXEMPTIONS, has_cold_run_reference

ROOT = Path(__file__).resolve().parent.parent
REPRO = ROOT / "reproductions"
NO_EFFECT = (
    "docs/",
    ".github/",
    "README.md",
    "AGENTS.md",
    "CLAUDE.md",
    "scripts/website.py",
)


def all_reproductions():
    return sorted(p.parent for p in REPRO.glob("*/main.py"))


def affected(base):
    changed = subprocess.run(
        ["git", "diff", "--name-only", f"{base}...HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    folders = set()
    for name in changed:
        parts = Path(name).parts
        if parts[0] == "reproductions":
            if len(parts) > 2:
                folders.add(REPRO / parts[1])
        elif not name.startswith(NO_EFFECT):
            return all_reproductions()
    return [f for f in all_reproductions() if f in folders]


def cold_copy(folder, target):
    """Copy a reproduction folder without stored results."""
    meta = yaml.safe_load((folder / "meta.yaml").read_text())
    keep_reference = has_cold_run_reference(meta) or folder.name in TEMPORARY_EXEMPTIONS
    removed = {"outputs", "test_output", "paper_output", "__pycache__"}
    if not keep_reference:
        removed.add("reference")
    shutil.copytree(
        folder,
        target,
        ignore=lambda directory, names: (
            removed.intersection(names) if directory == str(folder) else ()
        ),
    )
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
    folders = affected(args.base) if args.base else all_reproductions()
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
