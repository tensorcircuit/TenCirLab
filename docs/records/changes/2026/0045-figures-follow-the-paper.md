---
pr: 45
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

One plotting module per reproduction, always `figures.py`, recognized by name by `scripts/check_meta.py`; the old `<name>_figures.py` form is gone. The two reproductions that plotted inside `main.py` move their `plot` into `figures.py` unchanged, since the rule is one module and no plotting elsewhere; their figures and counted lines change by at most the moved lines. Both modules now share the name with the other reproductions, so pylint resolves `figures` to whichever one it saw first; each importer carries the inline disable, as `from main import` in the variational preparation reproduction already did.

The drawing rules live in `docs/architecture.md` under Figures, with the figure-style, panel-correspondence, and out-of-scope rules; the other documents point there rather than repeat them. The review rules on reuse do not set a line limit: the counted length tells the reviewer how closely to look.

Recorded in [decision 0008](../../decisions/0008-figures-follow-the-paper.md).

## Review

| Finding | Disposition | Note |
|---|---|---|
| pending | | |

## Outcome

Documentation and names only. `black` and `pylint` pass at 10.00/10, `pytest tests` passes 30 tests, and `scripts/check_meta.py` reports all six reproductions with their new plotting lines.
