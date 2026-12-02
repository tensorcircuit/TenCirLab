---
pr: 19
date: 2026-12-02
kind: docs
reproductions: []
components: []
---

# Issue triage, assignment, and the `proposal` label

## Plan

Rewrite the Issues section of `docs/autonomy.md` at the owner's request so that an issue's labels say
what it is and its assignee says who works on it, with triage, ownership, the working queue, and a
follow-up sweep. Add the rule that new reproductions start from the daily selection of open
`paper-request` issues. Bring the other documents that describe issue handling in line: the
`reproduce-paper` skill claims a paper by commenting and assigning the bot, `docs/architecture.md`
states how the component layer grows, and `AGENTS.md` and `reproductions/README.md` point there.

## Decisions

- The `proposal` label covers changes to scope, design, or process, which `component` and
  `paper-request` do not. It is created once on the repository; labels are not stored in Git.
- The lasting rule, that issue state lives in labels and assignees and new reproductions start only
  from the daily selection, is decision [0003](../../decisions/0003-issue-state-in-labels-and-assignees.md).
- The follow-up sweep is part of the agent runtime, not of a task: a task takes only its assigned
  issue, so the time-based reassignment and closing rules live with a scheduled run.
- `architecture.md` grows a `Growth` subsection under Components rather than a new top-level section:
  it extends the interface rules that were already there, and the owner asked for a forward-looking
  standard for what moves into `tencirlab/`, not for a new process.

## Review

| Finding | Disposition | Note |
|---|---|---|
| 1. Daily selection can take a request still waiting for the opener | Fixed | Pace and Budget and the `reproduce-paper` skill take only an unassigned request with no referencing pull request whose opener declined, confirmed, or left the bot's question 7 days unanswered. |
| 2. Late replies and expired claims have no handler | Fixed | Step 4 and the sweep apply a late reply to step 4; the sweep removes an expired assignee before routing the issue, so a released `paper-request` reaches the daily selection unassigned. |
| 3. No decision record for the rule change | Fixed | Added decision 0003. |

## Outcome

Documentation only; no code path changes. The record was numbered 18 before #18 merged first; it is
renumbered to this pull request.
