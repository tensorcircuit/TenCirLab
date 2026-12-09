---
name: gardener
description: Audit tencirlab/ from its overall state, open at most three consolidation issues, and write the weekly journal entry.
---

# Gardener

Reproductions grow `tencirlab/` one paper at a time, and each sees only its own needs. The same
concept ends up with two interfaces, a general method stays in a `main.py`, and a helper that is one
paper's convenience lands in the package to shorten a script. Review and triage read one change at a
time, so none of this is visible from where they stand.

The gardener looks at the layer as a whole, from its first commit rather than from the last week, and
turns what it sees into the few tasks worth doing next. The question it answers is whether each
reproduction leaves the layer more structured, not only whether it got its figure. It audits and
suggests: it implements none of what it finds, and it runs no reproduction.

Read `AGENTS.md`, `docs/vision.md`, `docs/architecture.md`, and `docs/autonomy.md` once if you have
not in this session; this skill does not repeat their rules.

## The Run

1. **Read the layer** as it stands: all of `tencirlab/`, its shared utilities included, and `tests/`.
2. **Judge** it against the component rules and settle on at most three things worth a task now.
3. **Open one issue per thing**, assigned to the bot, for the queue to take up on its own.
4. **Write the week's journal entry** and merge it under the Merge Gate.

A run that finds nothing worth an issue is a normal result: open none, and say in the journal what
you looked at and what kept it from being worth a task.

## Reading the Layer

Read every module of `tencirlab/` and of `tests/`, not only the changed parts. The layer is a few thousand
lines, and seeing it at once is the point of the run; a digest of what changed is not enough.

Then get the facts that reading does not give:

```bash
git log --oneline --since=<date of the last journal entry, or eight weeks ago> -- tencirlab tests
python scripts/check_meta.py             # counted lines per reproduction; it runs nothing

python - <<'PY'                          # fan-in, and reproductions a change reaches
import pathlib
import sys

import yaml

sys.path.insert(0, "scripts")
from run_reproductions import select

users = {}
for meta in sorted(pathlib.Path("reproductions").glob("*/meta.yaml")):
    for name in yaml.safe_load(meta.read_text())["components"]:
        users.setdefault(name, []).append(meta.parent.name)
for path in sorted(pathlib.Path("tencirlab").glob("*.py")):
    if path.stem == "__init__":
        continue
    name = f"tencirlab.{path.stem}"
    reached = [f.name for f in select([f"tencirlab/{path.stem}.py"])]
    print(f"{name:40} {' '.join(users.get(name, [])) or '-'}")
    print(f"{'':40} reaches {len(reached)}: {', '.join(reached) or '-'}")
PY
```

The first line of each entry is direct use, the reproductions that list the module in `meta.yaml`.
The second follows the package's own imports, relative ones included, which is what a change reaches
and what CI reruns; use its answer when a proposal says which reproductions to rerun.

`gh issue list --state open` and `gh pr list --state open` say what is already in hand, and the
journals of earlier weeks hold the trends.

## What to Judge

- **Duplicate abstractions.** Two modules doing the same job with different conventions: one object in
  two layouts, such as a tuple of tensors and a padded array; two samplers that differ by an option;
  two fits, two contractions over the same structure, one estimator computed twice. Say which one
  survives and the interface it takes, and move the other's callers onto it.
- **Convention drift.** Array layouts, parameter pytrees (a flat complex vector against a real
  `ravel_pytree` of a named tuple), static arguments and eager entry points that break
  [Where `jit` Sits](../../../docs/architecture.md#where-jit-sits), key and dtype handling. A convention two
  modules share and a third breaks is one issue, not three. A defensible local choice whose docstring
  gives the reason is not drift.
- **Boundaries.** Paper-specific values, plotting, or one paper's sequence of steps inside `tencirlab/`;
  a general method still in a reproduction's computation code, which the metadata check counts in
  every `.py` except `figures.py` and `verify.py` and which in a folder with extra modules is far more
  than its `main.py` (read the largest counts first, every such file of each); a helper in the package
  that is not a concept but one paper's convenience; a name
  that hides the concept, such as a module named after a paper, or two names for one concept.
- **Superseded code.** An interface replaced by a better one, a workaround whose upstream fix has
  landed (check the linked issue or pull request), a module whose concept moved elsewhere. Removal is
  a component change like any other.
- **Reuse.** Fan-in over this run and the earlier journals: is it growing, or is each reproduction
  adding a module of its own? A single-use component is not a fault, since components are designed for
  the reproductions still to come; a single-use module whose concept another module already has is.
- **Upstream.** A capability in `tencirlab/` that TensorCircuit-NG's own scope now covers, an
  upstream gap a reproduction works around, or a workaround whose fix has landed. The gardener opens
  no upstream pull request. A gap or a now-unnecessary workaround is an `upstream-tc` issue, handled
  under Upstream Pull Requests in `docs/autonomy.md`; where the local code is what goes, the removal
  is a `component` issue like any other.

## The Issues

At most three per run: the ones with the largest and nearest payoff, such as a consolidation that the
next reproductions in the same area would otherwise work around. Each is one task, so each must stand
on its own: what to merge, move, or remove, where the code lives afterwards, how the surviving
interface looks, and every caller and test the change touches, with the reproductions that must be
rerun at `--scale test`.

Each is labelled `component` or `upstream-tc` and assigned to the bot in the same command, so it
joins the queue when it is opened:

```bash
gh issue create --title "Component: <the surviving interface>" --label component \
  --assignee tensorcircuit-bot --body-file <file>
gh issue create --title "Upstream: <the gap or the workaround>" --label upstream-tc \
  --assignee tensorcircuit-bot --body-file <file>
```

A `component` issue has the sections of `.github/ISSUE_TEMPLATE/component_proposal.md`:

- Proposal: the modules and functions that overlap or have drifted, and what each of them assumes;
  the interface that survives, by name and signature; where the code lives after the change and what
  happens to the rest; the callers, tests, and reproductions it touches.
- Use: the reproductions that will call it, and what it replaces.
- Upstream: why this belongs in `tencirlab/` rather than in TensorCircuit-NG.

An `upstream-tc` issue says what TensorCircuit-NG lacks or now covers, the workaround in `tencirlab/`
and where it is, the reproductions that need it, and the scope assessment its `VISION.md` asks for.
The queue takes it under Upstream Pull Requests: keep the workaround in one place, open the upstream
pull request when a reproduction here already needs the capability, and remove the workaround once
the fix reaches the nightly build.

Look for what already covers the item before opening one: `gh issue list --state all --search`,
the open pull requests, and the decision records. An item already in hand is not a new issue; say in
the journal that it is being handled.

Leave out what the documents do not treat as a problem: a name that is only a matter of taste, a
docstring, a length within the size budget, style that `black` and `pylint` enforce, a corner case the main path does not hit. Leave out a
reproduction's results and figures, and the mistakes of one pull request: those belong to CI, review,
and triage. A consolidation that needs an abstraction layer, such as a registry, a base class, or an
options object, is over-designed; propose the natural interface instead.

## The Journal

The entry is `docs/records/journal/YYYY-Www.md`, named after the ISO week the run falls in
(`date +%G-W%V`). It covers everything since the previous entry, not a calendar week: it starts at the
end date the previous entry recorded, or seven days before the run for the first entry, so that no
day falls between two entries. Write what `docs/records/README.md` asks of it in about a page:
reproductions merged or blocked, component changes, size and reuse trends, CI health, upstream pull
requests, usage against the owner's budget, and what the owner should know. Link those pull
requests, decisions, and the issues this run opened.

```bash
gh pr list --state merged --search "merged:>=<start>" --json number,title,author
gh issue list --state all --label blocked --search "updated:>=<start>"
gh run list --workflow nightly --created ">=<start>" --json conclusion,createdAt
```

- One `# YYYY-Www: <what stood out>` title, and no front matter, which change records have. The
  first line under the title is the period, `<start> to <run date>`, which the next run starts from.
- The owner's budget and its thresholds are not public in amount: state usage against it as a level,
  below the slowdown threshold or slowdown in effect, never as money or a percentage.
- Everything there is public: repository-relative paths, no machine names, nothing from
  `AGENTS.local.md`.

The entry is a change like any other. Commit it on a branch from the current `origin/main`, rebase,
and get one independent review in a separate session that does not share your context, following
`.agents/skills/review-pr/SKILL.md` in Mode A and giving the reviewer only the branch, the base, and
a report path. Post the report verbatim on the pull request, respond to each finding, and squash-merge
under the Merge Gate. Open the issues first, so that the pull request can link them.

## Not the Gardener's Job

- **Running reproductions.** No `--scale test`, no `verify.py`, no default scale, no GPU. CI checks
  every changed reproduction and the weekly full rerun compares the stored outputs.
- **Implementing.** A suggestion becomes an issue, never a branch or a pull request; the queue takes
  it up on its own. The journal is the only change the gardener writes.
- **Triage and review.** It opens issues and assigns them. It does not label, answer, or reassign
  issues someone else opened, and it reviews no pull request, including its own.
- **Editing the documents.** A rule or skill that keeps the layer from staying structured can be one
  of its issues; the gardener does not change the documents it applies.
