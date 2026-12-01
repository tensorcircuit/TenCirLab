---
pr: 12
date: 2026-12-02
kind: docs
reproductions: [2026_peps_tvmc_chern_edge]
components: []
---

# Design reproductions for the paper's scale

## Plan

State the owner's paper-scale requirement as a rule (decision 0001): `reproductions/README.md` defines it, `AGENTS.md` summarizes it, the `reproduce-paper` and `review-pr` skills, `docs/autonomy.md`, and the pull request and paper request templates apply it. `scripts/check_meta.py` requires the new `paper_scale` key, and the PEPS–tVMC reproduction gets its estimate.

## Decisions

- One GPU for two days is the budget the design must fit at the paper's scale, with an exemption to comparable efficiency for papers that report much larger compute.
- The estimate is a required `meta.yaml` field rather than free text in `description`, so the check and the website can rely on it.
- The PEPS–tVMC estimate is an analytical bound: the operation count and largest intermediate of the cached exact path at 12×12, D=4, the amplitudes per sample of the local energy and the exchange sweep, nominal FP64 throughput, and the paper's Table I. A measured run at that size is pointless when the bound misses by four orders of magnitude. The boundary-MPS gap is tracked in #11.

## Review

| Finding | Disposition | Note |
|---|---|---|
| 1. Skills drop the large-compute exception | Fixed | Both skills apply the whole-figure target or comparable efficiency, linking to Paper Scale. |
| 2. PEPS–tVMC estimate omits batch costs | Fixed | Counts 193 energy and 145 sweep amplitudes per sample and stage, the batched intermediate, and the throughput; labelled analytical; decision record updated to about 80 GPU-days per step. |

## Outcome

Documentation and metadata only; no code path changes.
