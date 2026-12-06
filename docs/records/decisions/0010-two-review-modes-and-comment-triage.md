# 0010. Two Review Modes, and Triage of Comments on Queued Issues

Date: 2026-12-06. Status: accepted.

The owner fixed how the review role and comments on queued issues are handled. This amends the role boundaries of [decision 0009](0009-draft-pull-requests-and-task-roles.md), which is left as written.

Review now has two modes. Reviewing the agents' own branch, it writes a report for the queue task that started it and does nothing on GitHub; the queue task posts the report, responds, and merges. Reviewing an external ready pull request, it posts the review on the pull request itself, checks the author's changes afterwards, and merges under the Merge Gate. In that mode it also updates a branch that only needs a rebase and fixes very minor problems (a typo, formatting, an obvious one-line correction) itself; anything larger goes back to the author in a comment. Before this, minor problems in an external pull request were fixed after the merge in a pull request of our own, and the rules said review never pushes; that left a separate follow-up for each typo and made rebases wait on the contributor. A ready pull request opened by the bot is an anomaly, since a queue task merges before it ends, and review does not review it.

A new comment on an issue assigned to the bot is now triage, not a continuation of the work. Triage judges whether the comment changes the work in substance; if not, it leaves the issue as it is, and if it does, it unassigns and reassigns the bot, which returns the issue to the queue, and says what changed. The earlier rule let the task that answered the comment continue the work, which mixed triage with queue work in one task.

The project documents state only that the review is one independent session that does not share the author's context. How that session is started belongs to the agent runtime, not to this repository.

The alternative of keeping one review mode that never touches GitHub was dropped: an external contributor would then get no review from anyone until a queue task posted it.
