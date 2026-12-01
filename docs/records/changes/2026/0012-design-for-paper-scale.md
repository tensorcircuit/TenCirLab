---
pr: 12
date: 2026-12-02
kind: docs
reproductions: [2026_peps_tvmc_chern_edge]
components: []
---

# Design reproductions for the paper's scale

## Plan

State the owner's paper-scale requirement as a rule (decision 0001): `reproductions/README.md` defines it, `AGENTS.md` summarizes it, the `reproduce-paper` and `review-pr` skills, `docs/autonomy.md`, and the pull request and paper request templates apply it. `scripts/check_meta.py` requires the new `paper_scale` key, and the PEPS–tVMC reproduction gets its estimate.

## Decisions

- One GPU for two days is the budget the design must fit at the paper's scale, with an exemption to comparable efficiency for papers that report much larger compute.
- The estimate is a required `meta.yaml` field rather than free text in `description`, so the check and the website can rely on it.
- The PEPS–tVMC estimate uses the operation count and largest intermediate of the cached exact path at 12×12, D=4, and the paper's Table I; the boundary-MPS gap is tracked in #11.

## Review

| Finding | Disposition | Note |
|---|---|---|

## Outcome

Documentation and metadata only; no code path changes.
