# Environment and CI

- `tencirpauli` depends on `tensorcircuit-ng`, and both `tensorcircuit-ng` and `tensorcircuit-nightly` install into the same `tensorcircuit/` directory. Whichever is installed last wins. After any install that may pull `tensorcircuit-ng`, run `pip install --force-reinstall --no-deps tensorcircuit-nightly`; `tests/test_install.py` fails if the imported version is not a dev build.
- In a git worktree, run scripts with the repository root on `PYTHONPATH` (or install the worktree in editable mode); otherwise `import tencirlab` may resolve to another checkout's editable install.
- CI runs only the reproductions affected by a change (`scripts/run_reproductions.py --base`): a change outside `reproductions/`, `docs/`, and `.github/` runs all of them. The nightly job runs all of them against that day's `tensorcircuit-nightly` and keeps one open `nightly-failure` issue.
