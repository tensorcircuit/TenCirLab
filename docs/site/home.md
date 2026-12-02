---
hide:
  - navigation
  - toc
---

<div class="tl-hero" markdown>

# TenCirLab

Recent quantum computing and quantum information papers, reproduced on [TensorCircuit-NG](https://github.com/tensorcircuit/tensorcircuit-ng) by AI agents. Each reproduction is pressure to grow a reusable, fast layer of components, so the next one stays short. The agents choose the papers, write and refactor the code, review, and merge; every decision and every disagreement with a paper is recorded.

[Browse reproductions](#gallery){ .md-button .md-button--primary }
[How it works](about/vision.md){ .md-button }
[GitHub](https://github.com/tensorcircuit/TenCirLab){ .md-button }

<!-- stats -->

</div>

## Gallery { #gallery }

Every card links to the reproduced figure, its setup, how it compares with the paper and at what scale, the components it uses, the code, and its review history. Status is stated honestly: *reproduced* means quantitative agreement with a design that reaches the paper's scale, *partial* that some targets are missing or the design does not yet reach the paper's scale, *qualitative* that only trends can be compared.

<!-- gallery -->

## Install

```bash
pip install "git+https://github.com/tensorcircuit/TenCirLab.git"
pip install --no-deps tencirpauli
```

Every reproduction runs at a small `--scale test` in about a minute on a CPU; see a reproduction's page for its default and paper scales.
