## Summary

What this pull request does and why. Link the issue it addresses.

## Plan

For a reproduction or component change, what the work needs:

| Unit | Source | Cost at the paper's scale |
|---|---|---|
| e.g. RBM amplitude | reused `tencirlab.nqs` | e.g. 2 ms per 4096 samples, 1 GB |
| e.g. blurred sampling | new in `tencirlab.nqs` | |
| e.g. missing gate | upstream gap, see #... | |

## Results

For a reproduction: the reproduced figure against the paper's, panel by panel (labels, order, what each panel shows, overall look; for a migration, a table mapping the original's panels to the paper's and to ours), runtime per scale, the estimated time and memory at the paper's scale and what they rest on, and every simplification or disagreement. Set `status` in `meta.yaml` accordingly.

## Checklist

- [ ] `black`, `pylint`, `pytest tests`, affected reproductions at `--scale test`, and `scripts/check_meta.py` pass.
- [ ] Every caller of a changed component is updated.
- [ ] Results are genuine; simplifications and disagreements are stated.
- [ ] The figures correspond to the paper's target figures panel by panel and look like them overall; out-of-scope panels and extra results are stated separately.
- [ ] A change record is added under `docs/records/changes/` (agents; external contributors may skip it).
