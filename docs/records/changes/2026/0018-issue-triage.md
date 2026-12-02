---
pr: 18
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
- The follow-up sweep is part of the agent runtime, not of a task: a task takes only its assigned
  issue, so the time-based reassignment and closing rules live with a scheduled run.
- `architecture.md` grows a `Growth` subsection under Components rather than a new top-level section:
  it extends the interface rules that were already there, and the owner asked for a forward-looking
  standard for what moves into `tencirlab/`, not for a new process.

## Review

| Finding | Disposition | Note |
|---|---|---|

## Outcome

Documentation only; no code path changes.
