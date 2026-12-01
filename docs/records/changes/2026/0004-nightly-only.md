---
pr: 4
date: 2026-12-01
kind: fix
reproductions: []
components: []
---

# Install tencirpauli without tensorcircuit-ng

`tencirpauli` depends on `tensorcircuit-ng`, which shares the `tensorcircuit/` directory with `tensorcircuit-nightly`. Instead of installing both and reinstalling the nightly last, `tencirpauli` is now installed with `--no-deps`, so an environment holds only the nightly. Owner's decision; the workflow files change accordingly.
