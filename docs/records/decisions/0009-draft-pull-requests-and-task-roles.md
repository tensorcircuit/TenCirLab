# 0009. Draft Pull Requests Wait, and Each Task Keeps to One Role

Date: 2026-12-06. Status: accepted.

The owner set two rules. A draft pull request is not reviewed: its author is still working on it, a review would judge an unfinished change and spend the single review round on it, and only the author may mark it ready. An issue that an open draft references is assigned to the draft's author and waits until the pull request is ready. The rainbow-scars draft from an outside contributor, referencing its own issue, is the case that raised it.

The three kinds of task now have written boundaries in `docs/autonomy.md` (Roles): triage sorts issues and touches no code or pull request; review reviews ready pull requests and may merge them after checking the author's fixes, but changes no code and no draft state; queue implements an assigned issue and gets its review from a separate session. Before this, the boundaries were implied by the Tasks table and the two skills and could be read as letting a triage task review a referencing pull request, or a review task push fixes.

The alternative of reviewing drafts early to give feedback was dropped: it would either make a second round or leave the ready version unreviewed.
