---
pr: 67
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
| 1. Verify and pin the head that will merge | Fixed | The check diffs against the reviewed commit, sends out-of-scope changes back, and merges with `--match-head-commit`. |
| 2. Carry reviewer updates through CI | Fixed | After a push or update, review waits for the required check and says what to do when it fails. |
| 3. Clear a blocking request for changes | Fixed | Review approves the head it checked before merging. |
| 4. Request the change record in the external review | Deferred | #66: the template exempts external contributors while the gate requires a record. |
| 5. Tell the queue task how to handle a cancellation | Fixed | Working on an Issue: a queue task reads new comments first and unassigns the bot when the request is withdrawn. |

## Outcome

Strict documentation build passes.
