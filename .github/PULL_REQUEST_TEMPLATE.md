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

For a reproduction: the reproduced figure against the paper's, runtime per scale, the estimated time and memory at the paper's scale and what they rest on, and every simplification or disagreement. Set `status` in `meta.yaml` accordingly.

## Checklist

- [ ] `black`, `pylint`, `pytest tests`, affected reproductions at `--scale test`, and `scripts/check_meta.py` pass.
- [ ] Every caller of a changed component is updated.
- [ ] Results are genuine; simplifications and disagreements are stated.
- [ ] A change record is added under `docs/records/changes/` (agents; external contributors may skip it).
