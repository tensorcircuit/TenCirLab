# 0012. Reproduction Folder Contents

Date: 2026-12-06. Status: accepted.

Extra modules made it possible to keep reusable methods inside reproductions. Archived results also made it possible for a test run to look complete without recomputing its results.

The metadata check enforces the allowed files and requires a source declaration for each reference. `budget_note` applies only to length. The test runner copies allowed tracked files into a temporary directory, leaving out `outputs/` and any local artifacts. A test that needs declared external data for comparison can document the reason in `cold_run_reference`. Review checks the provenance and use of comparison data. [Folder Contents](../../architecture.md#folder-contents)

Keeping extra modules under `budget_note` would leave reusable code split among reproduction folders. Running the test scale in place would leave archived data available to the computation.

`TEMPORARY_EXEMPTIONS` lists the existing extra modules and reference files in `2023_mixed_dimensional_hole_pairing`, `2026_measurement_driven_shallow_iqp`, and `2026_measurement_unitary_ensembles`. Only the named paths get the exemption and carry over to the cold run. The metadata check still reports line counts for these folders. Each path is removed from the list when the reproduction no longer needs its exemption.
