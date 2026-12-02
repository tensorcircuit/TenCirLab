---
pr: 20
date: 2026-12-02
kind: docs
reproductions: []
components: []
---

# Issue wording, and triage as a skill

## Plan

Tighten the wording of the Issues section of `docs/autonomy.md` after #19, and fix what #19 left
inconsistent about assignment: assigning the bot is how an issue enters the queue, so it does not also
mean "work on it now". Record the procedure as a skill, `.agents/skills/triage/SKILL.md`, so that
triage runs the same steps every time instead of being improvised from the rules, and point the
document at it.

## Decisions

- `autonomy.md` keeps stating the rules and the skill holds the procedure. Triage and Who Works on It
  each name the skill; neither restates its steps in full, so there is one place to change them.
- A `bug` on the main path is fixed by the triaging task itself or queued by assigning the bot, not
  both. The skill's last section says the same for every kind: an issue that has been assigned is
  worked on by a later task, never by the one that assigned it.
- The queue rule now says what the sweep relied on already: the runtime hands out one issue per check,
  a task that could not finish an issue returns it to the queue only once it is archived, and an issue
  the bot itself opened stays with the task that opened it.
- Step 5 says assigning the bot puts an issue in the queue for later, which is what the sweep's
  "assigned to the bot: leave it" assumes. `paper-request` stays unassigned for the daily selection,
  unchanged.
- `reproduce-paper` no longer assigns the bot when it starts a paper, since the task holds the issue
  already; it comments only. This refines the consequence in decision
  [0003](../../decisions/0003-issue-state-in-labels-and-assignees.md) that "an agent must assign itself
  when it starts": the assignment happens when the issue is queued, not when the work begins.

## Review

| Finding | Disposition | Note |
|---|---|---|

## Outcome

Documentation only. `docs/autonomy.md`, `.agents/skills/reproduce-paper/SKILL.md`, and the new
`.agents/skills/triage/SKILL.md`; no code path changes.
