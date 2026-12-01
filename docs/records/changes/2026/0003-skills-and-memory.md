---
pr: 3
date: 2026-12-01
kind: docs
reproductions: []
components: []
---

# Reproduction and review skills, memory

## Plan
Add `.agents/skills/reproduce-paper` (the workflow from claiming a paper to merging, centred on inventorying computational units and moving reusable ones into `tencirlab/`), `.agents/skills/review-pr` (the one-round independent review), and `.agents/memory/` with its index and a first note on the environment and CI.

## Decisions
- The review is requested with a `needs-review` label and delivered as a pull request comment starting with `## Review by`; whoever runs the reviewer removes the label. This keeps the review visible on GitHub and independent of how the reviewer is scheduled.
- The skill does not name models, machines, or budgets; those depend on the runtime and stay out of the repository.

## Review
Bootstrap pull request written at the owner's request, before a reviewer is wired up.

## Outcome
Skills and memory in place for the first reproduction.
