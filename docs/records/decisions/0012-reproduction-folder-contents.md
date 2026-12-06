# 0012. Reproduction Folder Contents

Date: 2026-12-06. Status: accepted.

Extra modules made it possible to keep reusable methods inside reproductions. Archived results also made it possible for a test run to look complete without recomputing its results.

The metadata check enforces the allowed files and requires a source declaration for each reference. `budget_note` applies only to length. The test runner excludes `outputs/` and removes `reference/` by default. A test that needs declared external data for comparison can document the reason in `cold_run_reference`. Review checks the provenance and use of comparison data. [Folder Contents](../../architecture.md#folder-contents)

Keeping extra modules under `budget_note` would leave reusable code split among reproduction folders. Running the test scale in place would leave archived data available to the computation.

`TEMPORARY_EXEMPTIONS` lists the three legacy folders `2023_mixed_dimensional_hole_pairing`, `2026_measurement_driven_shallow_iqp`, and `2026_measurement_unitary_ensembles`. They retain `reference/` during the cold run and skip the folder contents check. The metadata check still reports their line counts. Each entry is removed when its folder meets the rules.
