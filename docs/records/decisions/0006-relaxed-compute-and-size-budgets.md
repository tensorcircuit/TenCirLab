# 0006. Relaxed Compute and Size Budgets

Date: 2026-12-05. Status: accepted.

The owner found two rules applied too strictly. The two-day single-GPU reference budget of [decision 0004](0004-paper-scale-reference-budget.md) was meant to push reproductions toward the paper's precision and scale and to catch methods that could not get there. In practice it was used as a target: an estimate of 2.5 days was pushed toward 1.5 days even when no simple optimization was left. The size budget of 150 counted lines, limit 300, counted plotting, although a figure that resembles the paper's needs plotting code of its own, and it encouraged merging code into harder-to-read forms to save lines.

The reference budget is a feasibility check. Take simple, maintainable optimizations; when none is left, record the estimate and stop. An estimate within a few times the reference stands as it is; a much larger one points to a possible algorithm gap. Reviews do not ask for optimizations whose only purpose is to meet the reference.

The size budget counts computation only. Plotting lives in `figures.py` or `<name>_figures.py`, has no limit, and is reported separately by `scripts/check_meta.py`. The target is about 200 counted lines as an order of magnitude; a `budget_note` is required above 400. Code is shortened by moving reusable units into components, never by compressing it.

Alternatives were to drop the numbers entirely, which would remove the signal that a reproduction is missing a component, or to keep counting plotting with a higher limit, which would let computation grow unnoticed behind a long plotting file.
