# 0021. Lint Each Reproduction in Its Own Pylint Run

Date: 2026-12-10. Status: accepted.

Every reproduction has a `main.py` and a `figures.py`. A single `pylint tencirlab tests scripts reproductions` run resolves each of those names to one file and checks the others' imports against it. [Change record 0047](../changes/2026/0047-figures-follow-the-paper.md) worked around this with `ignored-modules = ["figures"]` in `pyproject.toml`, and each `verify.py` disabled `no-name-in-module` on its `from main import ...` line. The result was that no call into `figures` and no name imported from `main` was checked at all: a misspelled plotting function passed lint ([#63](https://github.com/tensorcircuit/TenCirLab/issues/63)).

`scripts/lint.py` now runs pylint once on `tencirlab/`, `tests/`, and `scripts/`, and once on each reproduction folder, in parallel. Each run resolves `main` and `figures` to the reproduction's own files, so `ignored-modules` and the `verify.py` disables are removed. The `ci` workflow runs the script in place of `pylint`. Together the runs use about three times the CPU time of the single run, because each one infers the imported libraries again; run in parallel on a few cores, they finish in about the same wall time.

A pylint plugin or an `init-hook` that rewrites `sys.path` per file was considered. Pylint caches modules by name within a run, so either would still need one run per folder to be correct, and both are harder to read than a loop over folders.
