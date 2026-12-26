# Reproductions

Each folder reproduces one or more figures or tables of a paper on top of TenCirLab components. A folder contains only what is specific to that paper; everything reusable lives in `tencirlab/`.

## Layout

```
reproductions/
├── README.md
├── taxonomy.yaml              # controlled vocabulary for tags and features
└── <YYYY>_<keywords>/         # year of the paper, then a few keywords, e.g. 2026_blurred_tvmc
    ├── meta.yaml              # the single source for the website
    ├── main.py                # runs the reproduction; scale selectable
    ├── figures.py             # all plotting, styled after the paper's figures
    ├── verify.py              # optional independent checks, CPU, about a minute
    ├── README.md              # optional: setup and discussion beyond meta.yaml
    ├── outputs/               # figures and numerical results at the default scale
    └── reference/             # optional: external published data, declared in meta.yaml
```

Track only the files above. Put reusable code in `tencirlab/` as a component designed for general use. Put paper-specific computation in `main.py`. [Folder Contents](../docs/architecture.md#folder-contents) · [Growth](../docs/architecture.md#growth)

The computation never reads `outputs/`. Keep only citable external data in `reference/` for `verify.py` and `figures.py` to use in comparisons.

## Selecting Papers

A paper is a good candidate when:

- it has a concrete computational target, a figure or table, obtainable by classical simulation;
- it is challenging: it exercises existing components or calls for new ones, rather than repeating a small textbook example;
- a method can reach the target figure at the paper's scale with comparable or better efficiency per unit of work (see [Paper Scale](#paper-scale)), and a reduced default scale that preserves the phenomenon fits the compute limit below;
- the paper gives enough parameters, or missing ones can be chosen reasonably and stated.

Candidates come from the daily arXiv screening, `paper-request` issues, and reproductions to migrate from TensorCircuit-NG.

## Scales

`main.py` runs at a selectable scale, with the default producing the published figure:

```python
SCALES = {
    "test": dict(n_sites=6, n_samples=256, n_steps=20),        # CI: about a minute on CPU
    "default": dict(n_sites=16, n_samples=4096, n_steps=400),  # outputs/ figures
    "paper": dict(n_sites=36, n_samples=16384, n_steps=400),   # optional: the paper's scale
}
```

```
python main.py                          # default scale, writes outputs/
python main.py --scale test             # small run, writes test_output/
python main.py --scale test --out DIR   # small run, writes to DIR
python main.py --scale paper            # if supported, writes paper_output/
```

- The code path is identical at every scale; only parameters change.
- `test` runs the full pipeline, including compilation and plotting, in about a minute on a CI CPU. CI runs the affected reproductions in temporary copies of allowed tracked files, with `outputs/` always excluded and `reference/` excluded by default. The nightly job runs every reproduction. [Folder Contents](../docs/architecture.md#folder-contents)
- Add `--out` with `tencirlab._reproduction_io.add_output_argument(parser)` and resolve the directory with `output_directory(parser, __file__, args.out, scale=args.scale)` before running the simulation. The defaults are `outputs/` for the default scale, `test_output/` for test, and `paper_output/` for paper. These directories are next to `main.py`, and Git ignores the last two. An explicit relative path is relative to the working directory. Non-default scales reject destinations that resolve to `outputs/` or any directory inside it.

## Paper Scale

The paper's sizes and parameters for the target figure are the design target, even when the published run is smaller. Small runs save our time; they do not license a method that could not reach the paper.

- **Efficiency.** The method can produce the target figure at the paper's sizes and parameters. Per unit of work (an amplitude, a sweep, a time step, an optimizer step), its cost is comparable to the paper's or better. Use chunking or streaming where the paper's scale requires it.
- **Estimate.** Before building, estimate time and peak device memory at the paper's scale from the method's scaling. After building, measure at two or more representative sizes and extrapolate. Count the dominant costs, including contractions and their largest intermediates, sample count times cost per sample, and the number of steps.
- **Reference budget.** Two days on one GPU, including repetitions and any runs needed for extrapolation, is the reference for whether the paper-scale run is within reach. It is not a target. Take optimizations that are simple and keep the code maintainable; when none is left, record the estimate and stop optimizing. An estimate within a few times the reference is fine as it is; a much larger one is a sign to look for an algorithm gap. Spend the remaining effort on agreement with the paper: its sizes, precision, and statistics. For papers that require substantially more compute, judge per-unit efficiency without a wall-time target, whether or not hardware and wall time are reported.
- **Algorithm gaps.** Develop what the paper's scale requires, such as an approximate contraction, a streamed or low-memory solver, a symmetry, or a better sampler. The published run may still use smaller sizes with a stated extrapolation, fewer repetitions, or a shorter time window with a stated cost per step.
- **Exact reference paths stay.** A simple exact method, such as exact contraction or a dense solve, remains useful for small sizes and tests.
- **Record it.** State the estimate in `paper_scale` in `meta.yaml`. If it exceeds the reference budget, record the size of the overrun and the bottleneck in `paper_scale` and the pull request. Open a separate performance or `component` issue when the improvement is worth pursuing. Reproduction status, merging, and issue closure are independent of the reference budget. A missing algorithm leaves the reproduction incomplete and is tracked in a `component` issue.

## Compute Limit

The `default` scale should finish within two hours on CPU or four hours on one GPU. Larger default runs need the owner's approval; see [Asking the Owner](../docs/autonomy.md#asking-the-owner). A `paper` scale may be larger; it is run on request, not by the weekly rerun.

## `meta.yaml`

```yaml
title: "Paper Title in Title Case"
arxiv_id: "2601.01234"
journal: "Phys. Rev. Lett. 136, 010401 (2026)"  # optional; omit for unpublished preprints
url: "https://doi.org/10.1103/example"          # publisher DOI when published, else arXiv URL
year: 2026
authors:
  - "First Author"
tags:                      # 2-4 keys from taxonomy.yaml
  - "many-body-physics"
features:                  # upstream capabilities used, keys from taxonomy.yaml
  - "jit"
components:                # tencirlab components imported by the code, by dotted name; checked by CI
  - "tencirlab.nqs"
status: "reproduced"       # reproduced | partial
scales:
  test: {device: cpu, runtime: "40 s"}
  default: {device: gpu, runtime: "35 min", memory: "8 GB"}
  paper: {device: gpu, runtime: "6 h", memory: "40 GB"}
card_title: "Figure 5(a,b) · Standard and blurred tVMC"   # at most 60 characters
summary: "One sentence, at most 140 characters, describing what the figure shows."
setup: >-
  The model, the method, and the computed quantity, written for a reader who wants
  to rebuild the result roughly.
description: >-
  What is reproduced, how the default scale relates to the paper and why the
  physics is preserved, every simplification, and every disagreement with the paper.
paper_scale: >-
  The paper's sizes and parameters for the target, the estimated time and peak
  device memory, and the measurements behind the estimate. Include any applicable
  reference-budget overrun and its bottleneck, and any missing algorithm and its issue.
outputs:
  - target: "Figure 5(a,b)"
    path: outputs/result.png
contributors: ["tensorcircuit-bot"]  # GitHub accounts that wrote the reproduction
# references:                                           # external data in reference/, for verify.py and figures.py
#   - {path: reference/figure3.csv, source: "Digitized from Figure 3(b) of arXiv:2601.01234v2"}
# cold_run_reference: "Why the test run needs reference/."  # rare; see Folder Contents
# budget_note: "Why the code cannot be shorter."         # needed above 400 counted lines; never excuses structure
# migrated_from: "tensorcircuit-ng examples/reproduce_papers/2026_nqs_tvmc_blurred_sampling"
```

`contributors` is the GitHub account of whoever wrote the reproduction: the original authors' accounts for a migration (such as `QingyunQian` or `Wow-01`), the authors' own accounts for an external contribution, and `tensorcircuit-bot` for one the maintaining agents wrote from scratch. It is separate from the paper's `authors`, and the website shows it on the reproduction's gallery card.

`scripts/check_meta.py` checks the taxonomy keys, component imports, output declarations, folder contents, reference declarations, file sizes, and line counts. Across the repository it checks that imports only go downward and that no tracked file contains a local home-directory path.

- Choose `reproduced` or `partial` using the [status criteria](#status-criteria).
- Single files in `outputs/` and `reference/` are at most 2 MiB (2,097,152 bytes). Prefer PNG or WebP for figures and compressed `.npz` or `.json` for data, so the weekly rerun can compare numbers.

## Status Criteria

Check every declared target at the declared scale. Use `reproduced` when all agree quantitatively and the design meets [Paper Scale](#paper-scale). Use `partial` for any missing target, unresolved disagreement, trend-only match or algorithm gap. GPU timing and the reference budget are independent of status.

- **A figure conflicts with the paper's equations.** A target can still qualify if the paper specifies the calculation unambiguously, the reproduction runs it at the published scale for that target, and an independent check in `verify.py` both rules out the plotted value and confirms the computed result. An exact identity, a rigorous bound paired with an independent calculation, or a separately derived reference can supply that evidence. Account for reading precision and statistical uncertainty. A bound that only excludes a marker leaves the computed result unverified.
- **The paper omits a parameter.** Document the value used and why. For a choice that can affect agreement, show a sensitivity or convergence check against the target's precision. A converged equivalent integrator or an unspecified convention is compatible with `reproduced` when the targets still agree. If plausible choices change the conclusion and the ambiguity remains, use `partial`.

Give the panel, published and computed values, uncertainty and evidence in `description` and `README.md`. Keep the original comparison visible. For instance, a plotted bar below an exact lower bound calls for an independent check of the estimate too. Agreement after fitting an undocumented normalization to the same bar does not qualify. See [decision 0025](../docs/records/decisions/0025-status-evidence.md).

## Size Budget

Target around 200 counted lines. Plotting in `figures.py` is counted separately and has no limit. Above 400 counted lines, use `budget_note` to explain the length. [Size Budget](../docs/architecture.md#size-budget) · [Figures](../docs/architecture.md#figures)

## `verify.py`

Optional. Add it when there is an independent check worth keeping: exact diagonalization at small size, a conservation law, a known limit, or a number quoted in the paper. It runs on CPU in about a minute and fails with a plain assertion.

Use the same `add_output_argument(parser)` in `verify.py`. For checks that read numerical results, call `output_directory(parser, __file__, args.out)` to read from `outputs/` by default or from the rerun directory via `python verify.py --out DIR`. Checks based on a published curve may require default-scale data. Checks computed independently of saved results accept the same option and run without reading the directory.
