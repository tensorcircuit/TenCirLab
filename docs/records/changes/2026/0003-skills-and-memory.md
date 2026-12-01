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
- The review runs on the author's branch before the pull request is opened, in a separate session of a different model, and writes a report file; the author posts it verbatim on the pull request. Opening the pull request then means the change is reviewed and ready to merge once CI passes, and the reviewer needs no GitHub write access.
- The skills do not name models, machines, budgets, or how tasks are scheduled.

## Review
Bootstrap pull request written at the owner's request, before a reviewer is wired up.

## Outcome
Skills and memory in place for the first reproduction.
