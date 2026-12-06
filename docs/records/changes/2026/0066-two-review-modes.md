---
pr: 66
date: 2026-12-06
kind: docs
reproductions: []
components: []
---

# Two review modes, and triage of comments on queued issues

`docs/autonomy.md` (Merge Gate, One Round, Roles, Tasks, Stage 2) and the `review-pr` skill separate the review of our own branch, which writes a report for the queue task and does nothing on GitHub, from the review of an external ready pull request, which posts its review, checks the author's changes, rebases or fixes very minor problems itself, and merges. A new comment on an issue assigned to the bot goes to triage, which keeps the bot assigned or returns the issue to the queue. The `triage` and `reproduce-paper` skills and `CONTRIBUTING.md` follow. Historical records are unchanged. See [decision 0010](../../decisions/0010-two-review-modes-and-comment-triage.md).

## Review

| Finding | Disposition | Note |
|---|---|---|

## Outcome

Strict documentation build passes.
