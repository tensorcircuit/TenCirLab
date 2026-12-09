# 0014. Pull Request Intent in Issue Templates

Date: 2026-12-09. Status: accepted.

The owner asked that every issue template, including the paper request, end with a checkbox: "I plan to open the pull request for this myself." Before this, triage asked the opener of every issue worth doing whether they planned to open a pull request and waited up to 7 days for the answer, even when the opener had come to contribute the work.

Triage now reads the box first. A ticked box, or the same statement in the issue text, counts as a yes: triage assigns the opener at once and posts no question. This applies to a `bug` that affects the main path as well, which would otherwise go to the bot's queue. An unticked or missing box is not an answer, since the issue may have been written without the template or the opener may not have decided; triage then asks the question as before, and the 7-day rule and the sweep are unchanged. An opener who goes quiet after being assigned is released by the sweep's rule for issues assigned to someone else. That rule no longer reapplies the triage step, because the ticked box would assign the opener again: the sweep assigns the bot, or releases a paper request to the daily selection, and its comment counts as the clearance the selection requires.

The alternative of treating an unticked box as a no was dropped: it would send an issue straight to the bot or to the daily paper selection on the strength of a box the opener may not have noticed.
