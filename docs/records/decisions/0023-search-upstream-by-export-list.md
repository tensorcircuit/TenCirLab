# 0023. Search Upstream by Export List and Stem, Down to Short Formulas

Date: 2026-12-11. Status: accepted.

Step 3 of `reproduce-paper` asked for a `grep` with a keyword and a `help()` on a module. In [#109](https://github.com/tensorcircuit/TenCirLab/pull/109) the inventory missed `tc.quantum.anti_flatness`: the paper spells the quantity `antiflatness`, and an exact search for that spelling finds nothing upstream. The formula was two lines of `jax.numpy` inside a coarse unit, so nobody looked for it. A follow-up audit ([#112](https://github.com/tensorcircuit/TenCirLab/issues/112)) found the same pattern for `trace_distance` and `u1_inds`, fixed in [#113](https://github.com/tensorcircuit/TenCirLab/pull/113).

Step 3 now makes each observable and diagnostic its own unit, however short. It asks for a separator-tolerant stem instead of the paper's spelling, and for the export list (`dir()`) of each relevant upstream module. An inline formula kept next to an existing upstream function needs a reason in the inventory. `review-pr` and What the Reviewer Looks For in `docs/autonomy.md` now include short inline formulas checked against those export lists. `.agents/memory/upstream_api.md` records the defaults that made `trace_distance` and `u1_inds` easy to misuse.

A script that lists likely matches between a reproduction and the upstream exports was considered. Upstream names differ from the paper's in ways no fixed rule catches (`anti_flatness` against "third moment minus squared purity"), so it would need a hand-kept table of synonyms. Reading an export list of about a hundred names is cheaper and catches more.
