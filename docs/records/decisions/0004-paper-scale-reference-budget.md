# 0004. Paper-Scale Reference Budget

Date: 2026-12-03. Status: accepted, amended by [0006](0006-relaxed-compute-and-size-budgets.md).

[Decision 0001](0001-design-for-paper-scale.md) used two days on one GPU as a requirement for the design. The charge-conserving deep thermalization reproduction was marked partial while it waited for GPU measurements, even though it had a paper-scale implementation and representative CPU measurements. [Issue #15](https://github.com/tensorcircuit/TenCirLab/issues/15) · [PR #17](https://github.com/tensorcircuit/TenCirLab/pull/17)

The design must support the paper's sizes and parameters with comparable or better efficiency per unit of work. Its time and peak device memory estimates must rest on measurements. Use two days on one GPU, including repetitions and extrapolation, as a reference budget for performance work. For work that requires substantially larger compute, judge efficiency per unit of work regardless of whether the paper states hardware or wall time.

Record the size and cause of an overrun in the metadata and pull request. Track worthwhile performance work in its own issue. A reproduction's status describes agreement and unfinished work. The existing merge gate applies independently of the reference budget.
