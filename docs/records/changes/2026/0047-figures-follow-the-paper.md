---
pr: 47
date: 2026-12-05
kind: docs
reproductions:
  - 2018_neural_quantum_tomography
  - 2023_mixed_dimensional_hole_pairing
  - 2026_measurement_unitary_ensembles
  - 2026_peps_tvmc_chern_edge
  - 2026_variational_mps_preparation
components: []
---

# One `figures.py` per reproduction, and figures that follow the paper's

## Plan

| Unit | Source | Cost |
|---|---|---|
| Drawing rules for reproductions | `docs/architecture.md` (Figures), stated and pointed to from `AGENTS.md`, `reproductions/README.md`, and the `reproduce-paper` skill | none |
| Review checks on figures and on reuse | `review-pr` skill and `docs/autonomy.md` | none |
| Rename to `figures.py` | the three `<name>_figures.py` modules and their importers | none |
| Plotting out of `main.py` | the two reproductions that drew inside `main.py` | none |

## Decisions

One plotting module per reproduction, always `figures.py`, recognized by name by `scripts/check_meta.py`; the old `<name>_figures.py` form is gone. The two reproductions that plotted inside `main.py` move their `plot` into `figures.py` unchanged, since the rule is one module and no plotting elsewhere; their figures and counted lines change by at most the moved lines. With six modules named `figures`, pylint resolves the name to whichever one it loaded first, and checks calls against another reproduction's signatures. `pyproject.toml` lists `figures` under `ignored-modules`, so the result no longer depends on the order of the arguments.

The drawing rules live in `docs/architecture.md` under Figures, with the figure-style, panel-correspondence, and out-of-scope rules; the other documents point there rather than repeat them. Content and panels are strict. Style asks for the same overall look and rules out quick default plots, but not pixel-level matching: exact colors, positions, label wording, and fonts are not worth the effort. The rules apply to new work and to existing figures when they are next regenerated; known gaps become issues. The review rules on reuse do not set a line limit: the counted length tells the reviewer how closely to look.

Recorded in [decision 0008](../../decisions/0008-figures-follow-the-paper.md).

## Review

| Finding | Disposition | Note |
|---|---|---|
| 1. Pylint checks a call against another reproduction's signature depending on argument order | Fixed | `ignored-modules = ["figures"]` in `pyproject.toml` replaces the inline disables; the combined run passes in three argument orders. |
| 2. The hole-pairing `figures.py` computes and saves the comparison with the paper | Fixed | `compare` moves to `main.py` and `reference` to `ladder.py`. From the archived `summary.npz` the new code writes a `comparison.json` byte-identical to the stored one. Counted lines rise from 165 to 203. |
| 3. The panel rule has no rollout scope, and the W-state figure breaks it | Fixed, W-state deferred | Figures states that the rules apply to new work and to existing figures when they are regenerated. The W-state panel order and extra panel are [#46](https://github.com/tensorcircuit/TenCirLab/issues/46). |

## Outcome

Documentation, file names, and moving code between files; no computation changed. `black` and `pylint` pass at 10.00/10, `pytest tests` passes 30 tests, all six reproductions pass at `--scale test`, all six `verify.py` pass, and `scripts/check_meta.py` reports each reproduction's counted and plotting lines.
