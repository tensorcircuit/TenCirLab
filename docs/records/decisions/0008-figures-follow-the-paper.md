# 0008. Figures Follow the Paper's, in File Name and in Form

Date: 2026-12-05. Status: accepted.

The owner set what a reproduced figure has to be. It is not enough for its numbers to be right: the figure has to correspond to the paper's target figure panel by panel, and to look like the published figure overall rather than a quick default plot. Pixel-level matching of colors, positions, label wording, and fonts is not asked for; it is not worth the effort. A reproduction that plots the right quantity in a different color scheme, with a different panel order, or with an extra diagnostic panel mixed in, reads as a different figure and hides which panel was compared. The W-state reproduction made the cost visible: a panel named after the whole reproduction, and results outside the paper's panels drawn where the reader looks for the paper's.

Plotting is now one file per reproduction, always named `figures.py`, and `scripts/check_meta.py` recognizes that name only. The output figures take the paper's target figure as their specification: the same panel labels in the same order, each panel showing what the paper's panel shows, close to the published figure in overall look. The panel list is written down while reading the paper, before the code. Results beyond the paper's panels go in separate files. The reviewer checks all of this, not only the values. The counted length of a reproduction also became a review signal for reuse, not only a budget.

Alternatives were to keep the old `figures.py` / `<name>_figures.py` pair, which left the name carrying a paper-specific prefix and made the rule need a condition; and to ask only for numerical agreement, which the W-state reproduction had already met while its figures did not correspond to the paper's.
