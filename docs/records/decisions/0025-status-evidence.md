# 0025. Evidence for discrepancies in reproduction targets

Date: 2026-12-26. Status: proposed.

[Issue #120](https://github.com/tensorcircuit/TenCirLab/issues/120) asks how to assess a plot that contradicts a fully specified calculation, and how to handle parameters the authors never gave. [Decision 0024](0024-two-reproduction-statuses.md) keeps two statuses. This proposal defines the evidence for applying them.

Treating every printed marker as decisive would penalize a correct calculation when an exact identity excludes the marker. Accepting a plausible explanation alone could hide an implementation error. Adding a third status would leave the same evidentiary question open.

The [status criteria](../../../reproductions/README.md#status-criteria) require a published-scale calculation of the disputed target and independent evidence for both claims. A verifier must establish the contradiction and validate the computed value. The comparison remains visible. An unspecified parameter that matters requires a sensitivity check. An unresolved alternative explanation keeps the result partial.

The rule applies to individual targets before choosing the status of the entire reproduction. It changes no metadata fields. Reclassifying a past result requires its own evidence for every disputed target.
