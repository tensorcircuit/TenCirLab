# 0024. Two Reproduction Statuses: Reproduced and Partial

Date: 2026-12-22. Status: accepted.

The owner set the status of a reproduction to one of two values: `reproduced` or `partial`. The former third level for trend-only agreement is removed. A result that matches the paper only in trends is `partial`, with the specific disagreement written in `description` and `README.md` rather than hidden behind a weaker status.

The two reproductions that used the removed level now use `partial`. The graph-state Lindblad response ([#157](https://github.com/tensorcircuit/TenCirLab/pull/157)) reproduces the model and the four-site exact dynamics, while its peak is lower because the paper does not specify the random graph realization or the measured edge, whose coupling sets the response amplitude. The blurred-sampling tVMC migration ([#148](https://github.com/tensorcircuit/TenCirLab/pull/148)) matches its blurred curves against exact evolution, while its standard four-spin trace differs quantitatively after breakdown because the near-node sampling bias is sensitive to the stochastic realization.

`scripts/check_meta.py` accepts only `reproduced` and `partial`, and the gallery, its stylesheet, and the reproduction guide list only those two. Describing a disagreement as partial keeps every entry comparable and makes the reason for the disagreement explicit.
