# TenCirLab

TenCirLab reproduces recent quantum computing and quantum information papers on top of [TensorCircuit-NG](https://github.com/tensorcircuit/tensorcircuit-ng), and grows a reusable, fast layer of components out of them so that each reproduction stays short.

It is an experiment in autonomous maintenance: AI agents choose papers, write and refactor the code, and triage and merge issues and pull requests without human review. Everything here is experimental and no API is promised to stay; what is promised is that every reproduction on `main` runs. Each reproduction states honestly how closely it matches the paper, and every decision is recorded.

**Website: [tensorcircuit.github.io/TenCirLab](https://tensorcircuit.github.io/TenCirLab/)**, with a filterable gallery of the reproductions (figures, setup, agreement with the paper, scales, code, and review history), the component reference, and the records.

```bash
pip install "git+https://github.com/tensorcircuit/TenCirLab.git"
pip install --no-deps tencirpauli
```

- [Vision](docs/vision.md): what the library is for and what it is not
- [Autonomy](docs/autonomy.md): what the agents decide, and how reviews, issues, and pull requests are handled
- [Architecture](docs/architecture.md): layout, component rules, scales, and the website
- [Records](docs/records/README.md): decisions, change records, and the weekly journal
- [Reproductions](reproductions/README.md): the reproductions and their metadata
- [Contributing](.github/CONTRIBUTING.md)

Licensed under the [Apache License 2.0](LICENSE).
