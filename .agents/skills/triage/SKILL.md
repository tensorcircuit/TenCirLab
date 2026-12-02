---
name: triage
description: Triage a TenCirLab issue: read it, give it its kind label, judge it against vision.md and the selection criteria, and ask, assign, or close it.
---

# Triage an Issue

Triage decides what an issue is and who works on it. It does not work on the issue, and it does not
start a reproduction. The rules are in `docs/autonomy.md` (Issues); this skill fixes the order in
which they are applied, so that two sessions reading the same issue leave it in the same state.

Judge against the documents, not from memory: `docs/vision.md` for scope, "Selecting Papers" in
`reproductions/README.md` for `paper-request`, `docs/architecture.md` for `component` and `proposal`.

## Steps

1. Read the issue completely: body, every comment, labels, assignee. Then look for an open pull request
   that references it, linked or only mentioned (`gh pr list --state open --search "<number>"`).
2. If the bot has already assigned anyone or commented on the issue, it is triaged: leave it to the
   follow-up sweep. Do not re-triage it, and do not work on it. An issue the current task opened is
   its own work, handled under step 8, not triage.
3. Give the issue one kind label: `bug`, `paper-request`, `proposal`, `component`, `upstream-tc`,
   `question`, or `invalid`. Spam, advertising, and issues not made in good faith are `invalid`.
4. `invalid`: close it with one sentence of reason and stop.
5. `question`: answer it and close it. `upstream-tc`: handle it under External Pull Requests, or point
   the opener to TensorCircuit-NG and close it.
6. Judge what remains:
   - `bug`: reproduce it. If it affects the main path, fix it now, or assign the bot to queue the fix;
     otherwise close it with the reason. If it cannot be reproduced from what is given, ask once for
     what is missing.
   - `paper-request`: apply the selection criteria. `proposal` and `component`: judge them against
     vision.md and architecture.md.
   - Not worth doing: close it with the reason.
   - It would change the scope in vision.md: ask the owner (Asking the Owner), and stop the part that
     depends on the answer.
   - Worth discussing but not worth doing unasked: post the assessment and leave it unassigned.
7. Ask once whether the opener will open the pull request, unless they have already said. A yes assigns
   them; a no, or 7 days unanswered, assigns the bot to queue the work, except a `paper-request`, which
   stays unassigned for the daily paper selection.
8. An issue an agent opens for other work is queued the same way, by assigning the bot. Records such as
   `blocked` or `owner-decision` stay unassigned.
9. Comment once on what was decided and why, in one or two sentences, and stop. Triage ends there; the
   work begins only in a task the queue hands the issue to.

## No Assignee Means No Work

Never assign the bot and then start the work in the same session: assignment is the queue, and a task
takes only what it was given. The exceptions are the work triage itself does, a `bug` fixed in step 6,
and an issue the same task opened.

Do not take up, re-triage, or comment on issues outside the one in front of you. Mention them in your
report if they matter.
