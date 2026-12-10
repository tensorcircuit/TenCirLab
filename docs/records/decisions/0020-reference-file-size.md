# 0020. The Per-File Size Limit Covers `reference/`

Date: 2026-12-10. Status: accepted.

`scripts/check_meta.py` limited each file in `outputs/` to 2 MiB, but nothing limited files in `reference/` ([#61](https://github.com/tensorcircuit/TenCirLab/issues/61)). [Decision 0012](0012-reproduction-folder-contents.md) already requires each reference to be declared with a citable source and tracked by Git, so a reference cannot be our own run's data. The size of an external file was still unchecked, and a large archive of published data would enter the history of every clone.

The same limit now applies to every file in `outputs/` and `reference/`: at most 2 MiB (2,097,152 bytes). The largest reference at the time was about 150 KiB, so nothing had to change. Larger external data are not stored whole: a reproduction keeps the extract it compares against, such as the points a figure shows, and declares its source as before.

A separate limit for references was considered. Comparison data are tables and digitized points, usually far smaller than the figures in `outputs/`, so a second number would add a rule without a use. A limit on the total size of a folder would catch many small files, but no reproduction has come close to the per-file limit.

`check_meta.py` also prints the counted lines of `verify.py`, as information without a limit. Reviewers use it to notice when analysis moves from the counted computation into the verifier.
