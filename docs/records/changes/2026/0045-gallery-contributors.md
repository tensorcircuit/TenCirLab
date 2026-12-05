---
pr: 45
date: 2026-12-05
kind: docs
reproductions: [2018_neural_quantum_tomography, 2023_mixed_dimensional_hole_pairing, 2025_charge_conserving_deep_thermalization, 2026_measurement_unitary_ensembles, 2026_peps_tvmc_chern_edge, 2026_variational_mps_preparation]
components: []
---

# Contributors on the gallery cards

## Plan

Add a `contributors` line to the gallery card in `scripts/website.py`, style it in
`docs/site/assets/stylesheets/extra.css`, and make the field a required key in
`scripts/check_meta.py`. The reproduction page already listed contributors; the
line now links each account to GitHub. Nothing else on the site changes.

## Decisions

`contributors` holds GitHub account names of whoever wrote the reproduction:
the original authors' accounts for a migration (`QingyunQian`, `Wow-01`), the
authors' own accounts for an external contribution, and `tensorcircuit-bot` for
one the maintaining agents wrote from scratch. The field is now required,
so the card template renders it without an empty-case branch. The W-state
migration's entry drops the display name `Junzi (Wow-01)` for the account
`Wow-01` itself.
`reproductions/README.md`, `.github/CONTRIBUTING.md` and the migration step of
the paper skill say the same thing.

## Review

| Finding | Disposition | Change |
|---|---|---|
| 1. Preserve credit for original external contributions. | Fixed | Both guides say external pull requests list their authors' own accounts and that `tensorcircuit-bot` marks the maintaining agents' work. |

## Outcome

`mkdocs build --strict` passes and all six cards show a "Reproduced by" line.
