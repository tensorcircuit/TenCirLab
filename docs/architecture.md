# Architecture

How the repository is organized, how dependencies flow, and the rules for components and reproductions. Scope is in [vision.md](vision.md); decision rights are in [autonomy.md](autonomy.md).

## Layers and Dependency Direction

```
reproductions/<YYYY>_<keywords>/   paper-specific models, parameters, and plots
          |
tencirlab/                         reusable components
          |
TensorCircuit-NG (nightly), TensorNetwork-NG, TenCirPauli, JAX, Optax, ...
```

- Imports only go downward. A component never imports from `reproductions/`; one reproduction never imports from another or refers to another's folder. `scripts/check_meta.py` checks both.
- Only public APIs of TensorCircuit-NG, TensorNetwork-NG, and TenCirPauli are used: no private names, monkey-patching, or vendored copies.
- An upstream bug or gap is worked around in one place in `tencirlab/`, with a link to the upstream issue or pull request, and the workaround is removed once the fix lands in the nightly build.

## Repository Layout

```
README.md  AGENTS.md  CLAUDE.md  LICENSE  NOTICE  pyproject.toml
tencirlab/            the package
reproductions/        one folder per paper, plus README.md and taxonomy.yaml
tests/                component tests
scripts/              metadata check, lint and reproduction runners, website generator
docs/                 vision, autonomy, architecture, records/, and site/ (website configuration)
.agents/skills/       agent workflows
.agents/memory/       durable lessons, indexed by .agents/memory/index.md
.github/              CONTRIBUTING.md, issue and pull request templates, workflows
```

The root stays small. Documents go under `docs/`, grouped by purpose; working notes that are not part of the repository stay out of Git.

## Package Structure

The internal structure of `tencirlab/` is not fixed in advance. It grows with the reproductions and is reorganized whenever a better structure becomes clear; topics overlap, and the layout should follow how the code is actually reused rather than a predefined taxonomy. Agents decide the structure and record significant reorganizations as decisions in [records/](records/README.md).

A module or subpackage whose name starts with an underscore is internal, not a component: shared tooling such as `tencirlab._reproduction_io`, the command-line output convention of every reproduction, or a helper that components share. It is tested like a component and CI still follows it as a dependency when choosing which reproductions to rerun, but `meta.yaml` `components`, the component reference, and the gallery's component filter leave it out ([decision 0016](records/decisions/0016-internal-modules.md)).

## Components

### Interface

- Design each component as the natural, general interface for its concept, consistent with similar interfaces here and in TensorCircuit-NG. It does not need to be trimmed to exactly what the current reproduction uses: options that obviously belong to the concept are fine even if nothing uses them yet. What is not fine is speculative machinery — extra layers, plug-in systems, or configuration for needs nobody has.
- Components are plain functions and small classes or dataclasses that work as JAX pytrees where they carry arrays. Randomness is passed explicitly as `jax.random` keys.
- Library code does not change global state such as `tc.set_backend`, `tc.set_dtype`, or JAX's x64 flag. Reproductions set these at the top of the script.
- Public functions have a docstring stating the conventions that are not obvious (shapes, ordering, normalization) and the reference for the method.
- Open-boundary MPS components exchange a tuple of JAX site tensors ordered from left to right. Each site has shape `(left_bond, physical_dimension, right_bond)`, with boundary bonds of size one. Sequential measurement expects a normalized state with its canonical center at site zero. A component may pack sites internally for a fixed-shape scan or batched truncation. See [decision 0018](records/decisions/0018-mps-site-tensors.md). `tencirlab.rtm` keeps charge blocks between layers and converts with `split_sectors`; see [decision 0026](records/decisions/0026-charge-block-mps.md).
- No input validation or defensive branches beyond what the main path needs. Let wrong input fail naturally.

### Performance

Components are written to be fast, since mature ones should be able to graduate into TensorCircuit-NG or a library of their own:

- JAX only. Use `jax.numpy` and JAX transformations directly.
- Static shapes inside compiled code; dynamic content uses masks rather than data-dependent shapes or in-place mutation.
- Value-dependent control flow uses `jax.lax`; loops over steps or layers use `scan` where compile time matters.
- Kernels called repeatedly are defined at module level and compiled once.
- Batch with `vmap`; use `scan` or chunking when `vmap` would materialize too much.
- Prebuild static structures such as contraction paths and operators outside compiled and differentiated functions.
- Device-agnostic code with no device branches. Follow TensorCircuit-NG's known GPU practice, for example the QR-based SVD for complex matrices on GPU and disabling TF32 when complex64 results matter.
- Optimize where it pays: a clear gain on a common path is worth some complexity; a marginal gain or a rare path is not.

### Where `jit` Sits

- A component that reproductions call from eager Python, for example once per parameter value or
  in a Python loop over steps, carries `@jax.jit` at module level with its Python-valued arguments
  in `static_argnames`. Without it each operation is dispatched on its own, several times slower
  per call. A builder that prebuilds static structure from Python values returns a jitted step,
  compiled once per builder call, as `thermal_mps.thermal_step` and `unitary_lbfgs.unitary_lbfgs` do.
- A function meant as one step inside a caller's compiled loop may leave compilation to the caller.
  A `jit` on it stays a nested `jit` in the caller's jaxpr under `scan`, `vmap`, and `grad`, but the
  outer compilation inlines it; on the composed workload of [decision 0019](records/decisions/0019-where-jit-sits.md)
  compile time and runtime agreed within measurement noise. Neither form is drift, and an existing
  decorator is not removed for this reason. A suspected cost of a nested `jit` is measured on the
  workload in question.
- Static arguments, not `jit`, limit composition. Make an argument a Python value only when the
  function needs that value: a size, a loop count, a callable, or a tolerance the solver fixes at
  compile time. Such an argument cannot be traced, with or without `jit`, so a value that callers
  sweep under `vmap` or `scan`, or differentiate, stays an array. Pass module-level functions as
  static callables; a new closure or `partial` on each call compiles again.

### Tests

A component comes with a small correctness test against an exact or independent reference on its main path, plus a gradient check if it is meant to be differentiated. No tests for corner cases the main path does not hit.

### Change and Removal

- No compatibility shims. A pull request that changes a component updates every caller.
- Remove code that is superseded or abandoned: an old interface replaced by a better one, a component whose purpose moved elsewhere, a workaround whose upstream fix has landed.
- Do not remove an option or function merely because nothing calls it right now if it is a coherent part of a general interface.
- Merge components that do the same job.

### Growth

A reproduction pushes code into `tencirlab/` only when that code is a component: a natural, general
interface for its concept, designed as if later reproductions will use it. Moving helpers, plotting
utilities, and one-off wrappers out of `main.py` to shorten the reproduction is not the goal, and a
reproduction that stays short only because its code was renamed into the package has gained nothing.

- Extract an operation when two reproductions need it. A small, general primitive with a clear
  independent test can qualify on its first use. Keep a solver specific to one paper in its
  reproduction and explain its size in `budget_note` when necessary. Reviewers apply this rule
  to the proposed interface. [Decision 0017](records/decisions/0017-component-extraction.md)
- Before adding anything, look for the concept already there: extend or merge an existing component
  rather than placing a near-duplicate beside it.
- Shape the interface after the concept, not after the paper in hand, and keep it consistent with
  neighbouring components in `tencirlab/` and in TensorCircuit-NG: argument order, pytrees, dtype and
  key handling, and where a paper-specific parameter becomes an argument.
- Prefer one coherent interface for a family of methods, such as a single sampler with a proposal
  option, over one function per paper.
- Paper-specific values, plotting, and the composition of units stay in the reproduction.

When the layer seems to need a different structure, reorganize it and record the decision; see
[records/](records/README.md).

### Computational-basis sectors

For a sector spanned by qubit bitstrings, use a one-dimensional integer basis in
ascending order with site zero as the most significant bit. Sparse matrix
coordinates index that ordering. For additive charges use TenCirPauli's public
sector restriction when the Hamiltonian conserves the charge. A blockade basis
has its own membership rule, and a translation-orbit basis also needs orbit
coefficients.

## Reproductions

### Folder Contents

A reproduction folder tracks only the files listed below. `scripts/check_meta.py` checks the folder contents independently of `budget_note`.

- The only Python modules are `main.py`, `figures.py`, and the optional `verify.py`. Put other code in a component in `tencirlab/` or in `main.py`.
- `meta.yaml` and an optional `README.md`.
- The default scale writes to `outputs/`. The computation never reads these files for resuming, caching, or input to another stage. `figures.py` may read them for plotting, and `verify.py` may check them.
- The optional `reference/` directory holds citable external data such as a table from the paper, points digitized from a published figure, or public data. Declare every file and its `source` under `references` in `meta.yaml`. Only `verify.py` and `figures.py` may read these files for comparison. Data from our own runs, including a migrated original's outputs, cannot be stored as references or metadata.
- Each file in `outputs/` and `reference/` is at most 2 MiB (2,097,152 bytes) ([decision 0020](records/decisions/0020-reference-file-size.md)).

```yaml
references:
  - path: reference/figure3_markers.csv
    source: "Digitized from Figure 3(b) of arXiv:2601.01234v2"
```

CI runs `--scale test` cold, in a temporary copy of the allowed tracked files. The copy always excludes `outputs/` and excludes `reference/` by default. When the test run needs external comparison data, give the reason under `cold_run_reference` in `meta.yaml` and declare each file the run needs as above. For example, a figure may need to overlay the paper's published values. The paths listed in `TEMPORARY_EXEMPTIONS` in `scripts/check_meta.py` are exempt from the new folder rules and stay available during a cold run. Every other path in those three folders follows the new rules. Remove paths from the list as they are brought into line.

Reviewers check whether each declared source is genuinely external and whether the code uses stored files only in the allowed ways. The cold run detects missing files on the test path. To run the same check locally, use `python scripts/run_reproductions.py`.

### Scales

Every reproduction can run at several sizes, selected on the command line:

```
python main.py                 # default: the scale used for the published figure
python main.py --scale test    # small: seconds to about a minute on CPU, used by CI
python main.py --scale paper   # optional: the paper's full scale when it differs from default
```

The design targets the paper's scale whatever scale is run; see [Paper Scale](../reproductions/README.md#paper-scale).

- The scales are defined in one module-level dictionary `SCALES` at the top of `main.py`; each entry only sets parameters such as system size, sample counts, and steps. The code path is the same at every scale.
- Use `tencirlab._reproduction_io` for the [shared output directory convention](../reproductions/README.md#scales). `default` writes to `outputs/`, `test` and `paper` write to the ignored `test_output/` and `paper_output/` respectively, and `--out DIR` overrides the destination. Non-default scales reject paths that resolve to or inside `outputs/`. CI runs the test scale [cold](#folder-contents) and writes to a temporary directory.
- The `test` scale must exercise the full pipeline, including compilation, and finish in about a minute on a CI CPU.
- `meta.yaml` declares the runtime and hardware of each scale.

### Checks

`verify.py` is optional. Add it when there is an independent check worth keeping, such as comparison with exact diagonalization, a conservation law, or a number from the paper. It runs on CPU in about a minute. Use the [shared verifier CLI](../reproductions/README.md#verifypy) so a verifier can read published outputs or a rerun in another directory.

### Figures

- All plotting of a reproduction lives in one module, `figures.py`, next to `main.py`. No other name or second plotting module.
- The figures in `outputs/` correspond to the paper's target figures panel by panel: the same panel labels in the same order, each panel showing what the paper's panel shows, with the same axes and quantities. A target panel that is out of scope is left out and named in `description`, not replaced by something else. Results beyond the paper's panels, such as diagnostics or extra sizes, go in separate files with their own `meta.yaml` target, never as extra panels inside a reproduced figure.
- The `meta.yaml` targets, `description`, and `README.md` name figures and panels as the paper's captions do. Check them against the captions.
- Content is strict: the same quantities, normalizations, units, and ranges as the paper's figure.
- Style is close, not exact. Seen side by side, the two should read as the same kind of figure: a similar color scheme, background, axis scales and ranges, legend, markers and line styles, and panel layout. A figure drawn with matplotlib's defaults and no regard for the original is not enough. Pixel-level replication is not the goal either: exact color values, positions, label wording and placement, and fonts need not match, and are not worth much effort.
- Comparison overlays, such as the paper's values as reference markers, are welcome; mark them in the legend. State a large deliberate departure, such as a different plot type or scale, in `meta.yaml` or the reproduction's `README.md`.
- When the published figure is not available, for example a table, a figure only described in the text, or a version that cannot be obtained, say so in `meta.yaml` `description` and follow the paper's other figures and conventions.
- These rules apply to new reproductions and to an existing reproduction when its figures are next regenerated or its plotting changes. Known gaps in existing figures are tracked as issues.

### Size Budget

- Count the lines in `main.py`, excluding blank lines, comments, and docstrings. For temporarily exempt folders, count every `.py` file except `verify.py` and `figures.py`. `scripts/check_meta.py` prints the counted, plotting, and verification lines of every reproduction. The `verify.py` count has no limit; reviewers use it to notice analysis drifting there.
- The plotting file is `figures.py`, one per reproduction (see [Figures](#figures)). Making a figure look like the paper's takes lines, so it has no limit; `scripts/check_meta.py` reports its lines separately. Keep computation out of it: simulation and any analysis whose results are saved belong in counted code, while a short fit that only draws a guide line on a figure may stay.
- Target around 200 counted lines. A reproduction that needs 300 lines can use them. Above 400, `meta.yaml` must give a `budget_note` explaining why the rest cannot be a component. The note applies only to length. Reviewers use the counted length to guide how closely they look for code that could be reused.
- Shorten code by moving reusable units into components. Never shorten it by merging unrelated steps, packing logic into dense expressions, or other contortions that make it harder to read.
- These numbers are provisional and will be recalibrated from the observed distribution.

`scripts/check_meta.py` also reports reuse from each paper's computation code. It lists public
physics symbols directly referenced by at least two papers and symbols that become shared when
following component calls. A module reached by just one paper contributes all its counted lines
to that paper. In shared modules, only definitions reached from that paper alone contribute.
The effective total adds those lines to the counted lines in `main.py`. This informational report
uses statically resolvable names, including import aliases. It excludes plotting, verification
and output-path utilities. The existing 400-line check still uses the reproduction's own code.

## Dependencies

- Required: `tensorcircuit-nightly` (built daily from TensorCircuit-NG's master), `tensornetwork-ng`, `tencirpauli`, `jax`, `numpy`, `scipy`, `matplotlib`. `tencirpauli` is installed with `--no-deps`, since its dependency `tensorcircuit-ng` would replace `tensorcircuit-nightly`; the two never share an environment.
- Others are added when merged code needs them, under a permissive license, with a decision record. Frameworks that overlap the component layer itself, such as full neural-quantum-state or tensor-network packages, are avoided unless a decision record argues otherwise.
- The project's own version is not released to PyPI; installation is from Git.

## CI

| Job | Trigger | Runs |
|---|---|---|
| `ci` | every pull request and push to `main` | `black --check`, `pylint` (`scripts/lint.py`: one run for `tencirlab/`, `tests/`, and `scripts/`, and one per reproduction), `pytest tests/`, metadata check, size budget, folder contents, import direction, local home-directory paths in tracked files, and at `--scale test`, cold, every reproduction whose folder changed or that imports a changed `tencirlab/` module, directly or through other modules (all of them when `tencirlab/__init__.py`, `scripts/`, or the dependencies change), with its `verify.py` |
| `nightly` | schedule | every reproduction at `--scale test`, cold, and every `verify.py`, against that day's `tensorcircuit-nightly`; opens an issue on failure |
| `site` | every pull request (build only) and push to `main` | build the website with `--strict`; publish it on push to `main` |
| full rerun | weekly, on a maintainer GPU machine, from `main` only | every reproduction at `default` scale, compared against the stored numerical outputs |

No job runs code from forks on maintainer machines or self-hosted runners.

## Website

The website, [tensorcircuit.github.io/TenCirLab](https://tensorcircuit.github.io/TenCirLab/), is generated from the repository and published with GitHub Pages:

- **Gallery** of reproductions on the home page, filterable by topic, upstream feature, component, and status.
- **One page per reproduction**: the reproduced figures, the setup (model, method, computed quantity), agreement and simplifications, the paper-scale estimate, scales and runtimes, components and upstream features used, the reproduction's `README.md`, the code, and a link to its commit history. The paper's own figures are linked through the paper rather than embedded; one is embedded only when the paper's license allows it, such as CC BY.
- **Component reference** generated from docstrings, with the reproductions using each component and its history.
- **Records**: decisions, the weekly journal, and the change records from before decision 0011.
- **About**: the project documents (`docs/`, `reproductions/README.md`, `AGENTS.md`, contributing).
- **Trends** (number of reproductions, reproduction size, and component reuse over time) are added once there is a history worth plotting.

It uses MkDocs Material, as TenCirPauli does, with mkdocstrings for the component reference and a little JavaScript for the gallery filters. Every page is generated at build time by the MkDocs hook `scripts/website.py` from `meta.yaml`, `taxonomy.yaml`, the reproduction folders, `tencirlab/`, and `docs/`; the configuration, home-page text, and styles are in `docs/site/`. Nothing generated is stored in Git, so a merged reproduction appears on the site without further work. The text fields of `meta.yaml` are rendered as Markdown. Formulas in `$...$` and `$$...$$` are typeset with MathJax, served from the site ([decision 0022](records/decisions/0022-math-on-the-website.md)); inside a table row, write a vertical bar as `\lvert` or `\rvert`. To preview:

```bash
pip install -r docs/site/requirements.txt
mkdocs serve -f docs/site/mkdocs.yml
```
