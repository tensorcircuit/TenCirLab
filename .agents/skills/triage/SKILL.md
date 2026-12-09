---
name: triage
description: Triage a TenCirLab issue: read it, give it its kind label, judge it against vision.md and the selection criteria, and ask, assign, or close it; or judge a new comment on an issue assigned to the bot and keep it or return it to the queue.
---

# Triage an Issue

Triage decides what an issue is and who works on it. It is the job of a task given an issue that is
not assigned to the bot, or a new comment on an issue that is (Tasks in `docs/autonomy.md`). It
changes only the issue's state and comments; it does not work on the issue or on pull requests: no
code, no branch, no pull request, no review, no merge (Roles in `docs/autonomy.md`).
The rules are in `docs/autonomy.md` (Issues); this skill fixes the order in which they are applied,
so that two sessions reading the same issue leave it in the same state.

Judge against the documents, not from memory: `docs/vision.md` for scope, "Selecting Papers" in
`reproductions/README.md` for `paper-request`, `docs/architecture.md` for `component` and `proposal`.

## Steps

Go through the steps in order. A step that says "stop" ends triage; do nothing further on the issue.
Every stop that changes the issue leaves one comment of one or two sentences saying what was decided
and why, unless the step's action already is that comment.

1. Read the issue completely: body, every comment, labels, assignee. A pull request is not triaged
   here; it goes through Admission under External Pull Requests. Then look for an open pull request
   that references it, linked or only mentioned (`gh pr list --state open --search "<number>" --json
   number,author,isDraft`), and note whether it is a draft.
2. If an open pull request references it, assign the pull request's author unless already assigned,
   comment that the issue is left to that pull request, and stop. For a draft, say in the comment that
   it is handled once the pull request is marked ready; do not review it or change its draft state.
3. If the bot is assigned and you were given the issue for a new comment, judge whether the comment
   changes the work in substance: a new or changed requirement, a correction, a request to stop.
   - It does not (thanks, a status question, a remark that needs nothing done): leave the bot
     assigned, post nothing, and stop.
   - It does: unassign the bot and assign it again, which returns the issue to the queue, comment one
     sentence saying what changed, and stop. Do not take up the work.
4. If the bot has already assigned anyone or commented on the issue, it is triaged: leave it to the
   follow-up sweep and stop. If someone other than the bot is assigned, leave it with them and stop.
5. Give the issue one kind label: `bug`, `paper-request`, `proposal`, `component`, `upstream-tc`,
   `question`, or `invalid`. Spam, advertising, and issues not made in good faith are `invalid`.
6. `invalid`: close it with one sentence of reason and stop. `question`: answer it, close it, and stop.
   `upstream-tc`: handle it under Upstream Pull Requests in `docs/autonomy.md`, or point the opener to
   TensorCircuit-NG and close it; stop.
7. `bug`: reproduce it, then take exactly one of these and stop:
   - it affects the main path: assign the opener if they ticked "I plan to open the pull request for
     this myself" or said so in the issue; otherwise assign the bot to queue the fix, without asking;
     do not fix it here;
   - it does not: close it with the reason;
   - it cannot be reproduced from what is given: ask once for what is missing, and leave it unassigned.
8. `paper-request`, `proposal`, `component`: judge it, a `paper-request` by the selection criteria,
   the others against vision.md and architecture.md, and take one of these:
   - not worth doing: close it with the reason, and stop;
   - it would change the scope in vision.md: ask the owner (Asking the Owner), and stop;
   - worth discussing but not worth doing unasked: post the assessment, leave it unassigned, and stop;
   - worth doing: go on to step 9.
9. If the opener ticked "I plan to open the pull request for this myself" in the issue template, or
   said so in the issue, assign them and stop. Unless they have already said no, ask once: "Thank you!
   Do you plan to open a pull request for this?" An unticked or missing box is not an answer. A yes
   assigns them; a no assigns the bot, which queues it, except a `paper-request`, which stays
   unassigned for the daily paper selection. With no answer yet, leave it unassigned; the sweep
   continues after 7 days. Stop.

## No Assignee Means No Work

An issue left assigned to the bot is a finished triage, not an unfinished task. Assigning the bot,
or reassigning it after a comment, hands the issue to a later task; never start the work in the same
session.

Do not take up, re-triage, or comment on issues outside the one in front of you. Mention them in your
report if they matter.
