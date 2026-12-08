# Records

TenCirLab is maintained without human review, so its history has to be readable afterwards: why a paper was chosen, why a component looks the way it does, which rules changed and why. These records, together with the pull requests on GitHub, are that history. They are written by the agents as part of the work, not after it, and are published on the website.

## Layout

```
docs/records/
├── README.md
├── decisions/      NNNN-short-title.md   lasting design decisions
├── changes/        YYYY/NNNN-short-title.md   kept from before decision 0011
└── journal/        YYYY-Www.md           one per week
```

Numbers are sequential within each folder and never reused. A new decision takes the next free number when it is written. Concurrent branches can pick the same one without a Git conflict, so after the rebase before merging, renumber the record and its links if `main` has taken the number meanwhile.

## Change Records

Pull requests merged before [decision 0011](decisions/0011-no-change-records.md) each added a change record under `changes/`. They are kept as written. New pull requests do not add one: the plan, the choices made, the review report, and the dispositions are on the pull request.

## Decisions

Write a decision record when a choice has lasting consequences: adding a dependency, a significant restructuring of the package, a change to a rule in the documents, or a choice between designs that later work will build on. Give the context, the decision, the alternatives, and the consequences in a few paragraphs. When a later decision replaces an earlier one, mark the old record as superseded with a link; do not delete it.

## Journal

Each week the gardener run writes one entry, `YYYY-Www.md` after the ISO week it falls in: reproductions merged or blocked, component changes, size and reuse trends, CI health, upstream pull requests, usage against the budget, and anything the owner should know. It links to the pull requests and decisions of that week. The run's procedure is `.agents/skills/gardener/SKILL.md`.

## What Is Not Recorded Here

- Lessons that should change how agents work go to `.agents/memory/`.
- Discussion with contributors stays on GitHub.
