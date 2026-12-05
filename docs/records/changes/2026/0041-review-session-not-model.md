---
pr: 41
date: 2026-12-05
kind: docs
reproductions: []
components: []
---

# Review no longer requires a different model

## Plan

Remove "from a different model than its author" from the Review rule in `docs/autonomy.md` and from
the matching sentences in the `review-pr` and `reproduce-paper` skills, as recorded in
[decision 0007](../../decisions/0007-review-session-not-model.md). The separate-session requirement
stays.

## Decisions

The reviewer may be any model, including the author's; independence is the session that does not
share the author's context. Records already written keep their original wording.

## Review

| Finding | Disposition | Note |
|---|---|---|
| 1. The decision record overstates the old rule's cost: a different model need not be a different tier | Fixed | It now states the trade-off as the old rule restricting reviewer selection, with a fresh session sufficient for the gate. |

## Outcome

Documentation only: `docs/autonomy.md` and two skill files, no code.
