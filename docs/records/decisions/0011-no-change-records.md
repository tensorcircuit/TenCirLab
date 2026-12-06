# 0011. No Change Records

Date: 2026-12-06. Status: accepted.

The owner decided that pull requests no longer add a change record under `docs/records/changes/`. The Merge Gate in `docs/autonomy.md` now asks only for a rebased head with passing CI and one independent review whose findings each have a disposition, posted on the pull request.

A change record repeated what the pull request already holds: the summary, plan and results in its description, the review report posted verbatim, and the dispositions in the comment that follows it. Writing it cost each pull request a file whose number had to be guessed before the pull request existed. It also left open who writes the record for an external pull request, since the template exempted contributors while the gate required a record ([#66](https://github.com/tensorcircuit/TenCirLab/issues/66)). Without change records that question does not arise.

The 34 existing records stay as written and remain on the website. Each reproduction and component page now links to its commit history on GitHub and lists the earlier change records that name it. The home page no longer counts merged changes. Decisions and the weekly journal are unchanged; a lasting decision still gets a decision record.

The alternatives were to exempt only external pull requests, or to have the review add the record to an external branch before merging. Both kept a file that mostly duplicates the pull request.
