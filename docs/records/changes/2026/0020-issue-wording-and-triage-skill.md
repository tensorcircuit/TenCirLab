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
document at it. Add a `Tasks` subsection so that a task can tell what it is for from GitHub state
alone, without knowing anything about the runtime that started it.

## Decisions

- `autonomy.md` keeps stating the rules and the skill holds the procedure. Triage and Who Works on It
  each name the skill; neither restates its steps in full, so there is one place to change them.
- Triage never writes code. A `bug` on the main path is queued by assigning the bot and fixed by a
  later task, never in the triage task that found it. The skill's last section says the same for every
  kind: an issue that has been assigned is worked on by a later task, never by the one that assigned
  it.
- The sweep hands out one issue per check, a task that could not finish an issue returns it to the
  queue only once it is archived, and an issue the bot itself opened stays with the task that opened
  it. Those hold in the runtime; the document states only the states they imply.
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
| 1. Honor referencing pull requests and existing assignees before triage | Fixed | Steps 2 and 3 in the skill: a referencing pull request takes the issue and its author, an issue assigned to someone else is left with them. |
| 2. A triage that leaves an issue assigned conflicts with the task-end rule | Fixed | The task-end rule now applies to a task that works on an issue; Tasks lists the states a triage task may end in, and the queue handoff is one of them. |
| 3. The daily selection and the generic "triage it" rule collide | Fixed | Working on an Issue names the daily selection as the exception to "not assigned, triage it"; Tasks says the selection and the sweep follow their own sections. |
| 4. The bug branch then falls into the PR question | Fixed | Each kind's outcomes stop the procedure; step 8 is reached only from step 7's "worth doing". |
| 5. `upstream-tc` points at the wrong section | Fixed | Step 5 sends it to Upstream Pull Requests, not External Pull Requests. |

## Outcome

Documentation only. `docs/autonomy.md`, `.agents/skills/reproduce-paper/SKILL.md`, and the new
`.agents/skills/triage/SKILL.md`; no code path changes.
