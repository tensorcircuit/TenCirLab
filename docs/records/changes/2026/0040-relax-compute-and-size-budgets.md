---
pr: 40
date: 2026-12-05
kind: docs
reproductions: [2023_mixed_dimensional_hole_pairing]
components: []
---

# Relax the compute and size budgets

## Plan

Rewrite the paper-scale reference budget as a feasibility check rather than an optimization target, and count plotting separately from the size budget, as recorded in [decision 0006](../../decisions/0006-relaxed-compute-and-size-budgets.md). Touches `AGENTS.md`, `docs/architecture.md`, `reproductions/README.md`, the `reproduce-paper` and `review-pr` skills, and `scripts/check_meta.py`.

## Decisions

Plotting files are recognized by name (`figures.py`, `<name>_figures.py`), which matches the three existing plotting modules and needs no new metadata key. The `budget_note` threshold moves from 300 to 400 counted lines so that 300 no longer reads as a limit. The hole-pairing reproduction drops to 168 counted lines without its plotting module, so its `budget_note` is removed.

## Review

| Finding | Disposition | Note |
|---|---|---|
| 1. The plotting exemption also excludes the scaling fit in the deep-thermalization `figures.py` | Declined, rule clarified | The three-line fit only draws the guide line and legend; its exponent is not saved, and `verify.py` refits it from the archived data. `docs/architecture.md` now states that simulation and saved analysis belong in counted code, while a short guide-line fit may stay in a plotting file. |

## Outcome

`check_meta.py` now prints counted and plotting lines for every reproduction; all five pass.
