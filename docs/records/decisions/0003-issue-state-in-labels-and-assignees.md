# 0003. Issues Carry Their State in Labels and Assignees

Date: 2026-12-02. Status: accepted.

## Context

`docs/autonomy.md` described issue handling as four bullets of instructions. Agents are long-lived and
do not remember earlier sessions, so whether a paper request had already been judged, whether a
contributor had claimed a component, and whose turn it was had to be read from GitHub alone. The old
text also let two paths start the same reproduction: a session claiming a request, and the daily paper
selection.

## Decision

An issue's labels say what it is and its assignee says who works on it (`docs/autonomy.md`, Issues).
Triage gives one kind label. Ownership is recorded by assigning the opener, the bot, or nobody, and
`docs/autonomy.md` says what each assignment means. Open issues assigned to the bot are the agents'
queue; a task takes only the issue it was given. A scheduled runtime sweep, not a task, runs the
time-based transitions: routing an answered request, releasing an expired claim, closing an
unanswered one.

New reproductions start only from the daily paper selection, never from a session choosing a paper on
its own. The selector takes a `paper-request` that is unassigned, unclaimed by an open pull request,
and cleared by triage.

## Alternatives

- A `cleared` or `ready` label for requests open to the daily selection: one more label to keep in
  sync, when the opener's answer or the age of the bot's unanswered question is already in the
  comments.
- One label per state (`in-progress`, `awaiting-opener`): overlapping with the assignee, which already
  says who is acting.
- A separate triage task per issue: more agent time than the issue is worth, and the sweep already
  visits every issue the bot has touched.

## Consequences

Anyone can read an issue's state from GitHub without prior context. The cost is discipline: an agent
must assign itself when it starts, and the runtime must actually run the sweep. A `paper-request`
waiting on the opener's answer is deliberately not selected by the daily run, so throughput depends on
the sweep clearing it.

Refined by [#20](../changes/2026/0020-issue-wording-and-triage-skill.md): the bot is assigned when an
issue is queued, not when the work on it starts, so a task finds its issue already assigned.
