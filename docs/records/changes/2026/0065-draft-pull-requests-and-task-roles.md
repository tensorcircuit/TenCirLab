---
pr: 65
date: 2026-12-06
kind: docs
reproductions: []
components: []
---

# Do not review draft pull requests; write down task roles

Draft pull requests are not reviewed, merged, or switched out of draft by agents, and an issue an open draft references is left to it. The triage, review, and queue roles are written down once in `docs/autonomy.md` (Roles) and referred to from the skills. See [decision 0009](../../decisions/0009-draft-pull-requests-and-task-roles.md).

## Review

| Finding | Disposition | Note |
|---|---|---|
| 1. Pre-PR branch review has no role | Fixed | Review covers an agent's branch before its pull request, started by the queue task. |
| 2. Open-PR handoff comes after the already-triaged stop | Fixed | Handoff is now triage step 2; the sweep checks for a referencing pull request before changing an assignee. |

## Outcome

Strict documentation build passes.
