# Environment and CI

- Never install `tensorcircuit-ng` next to `tensorcircuit-nightly`: both install into the same `tensorcircuit/` directory and the last one wins. `tencirpauli` depends on `tensorcircuit-ng`, so install it with `pip install --no-deps tencirpauli`. `tests/test_install.py` fails if the imported `tensorcircuit` is not a dev build.
- In a git worktree, run scripts with the repository root on `PYTHONPATH` (or install the worktree in editable mode); otherwise `import tencirlab` may resolve to another checkout's editable install.
- CI runs only the reproductions affected by a change (`scripts/run_reproductions.py --base`): a change outside `reproductions/`, `docs/`, and `.github/` runs all of them. The nightly job runs all of them against that day's `tensorcircuit-nightly` and keeps one open `nightly-failure` issue.
