# 0022. Math on the Website: MathJax Served from the Site

Date: 2026-12-10. Status: accepted.

## Context

Reproduction READMEs and a few change records write formulas as `$...$` and `$$...$$`. GitHub renders them, but the website had neither a Markdown extension nor a renderer for math, so every formula appeared as raw TeX ([#86](https://github.com/tensorcircuit/TenCirLab/issues/86)). Worse, Python-Markdown read the TeX as Markdown: in `2022_rainbow_scars`, `$5\,\mathbf{S}_N\cdot\mathbf{S}_{N+1}$` became emphasis with a stray attribute. At the time, fourteen pages held about 800 formulas, three of them display equations. The site sets `theme.font: false`, so until now it made no third-party requests for page assets.

## Decision

`pymdownx.arithmatex` with `generic: true` protects each formula from Markdown and wraps it in `\(...\)` or `\[...\]` inside an `arithmatex` element. MathJax 3.2.2, the `tex-svg-full` bundle, typesets those elements and the table-of-contents copies of headings with math. No Python dependency is added: `pymdown-extensions` comes with `mkdocs-material`.

The scripts are not in `extra_javascript`, which Material emits on every page. A theme override, `docs/site/overrides/main.html`, adds them at the end of the page only when its content contains an `arithmatex` element, so the gallery, the component index, and the documents load no MathJax. The menu is off (`options.enableMenu: false`): its entries load further MathJax components, which the site does not serve. Assistive MathML for screen readers does not depend on the menu and stays on.

Material's built-in `privacy` plugin downloads the bundle at build time and points the script at the site's copy, so readers make no request to a CDN. `assets_include` limits the plugin to `cdn.jsdelivr.net`, which keeps it from also fetching Mermaid, which the site does not use. The plugin also mirrors `wicked-good-xpath`, which the bundle references. The two files add about 2.3 MB to the site; a page with formulas downloads about 0.7 MB compressed.

The site now redistributes those two files, so it carries their licenses, in `docs/site/assets/licenses/` and linked from the Third-party licenses page that `scripts/website.py` generates: Apache License 2.0 for MathJax and MIT for wicked-good-xpath.

Authors write formulas as they would for GitHub. Two rules keep them working on both: inside a table row, write a vertical bar as `\lvert`, `\rvert`, or `\Vert`, because a bare `|` ends the cell; and keep TeX out of the `meta.yaml` fields that `card()` in `scripts/website.py` writes as raw HTML (`title`, `card_title`, `summary`).

## Alternatives

- KaTeX is smaller and faster, but the self-hosted version needs about 60 font files and a CSS file next to the script. That is either 60 assets for the privacy plugin or a vendored directory in Git. MathJax's SVG output carries its glyphs inside the script, so one file serves everything. Both cover every macro the pages used at the time.
- MathJax's CHTML output is smaller (about 0.3 MB compressed), but it loads its web fonts at run time from a path that a mirrored file cannot follow.
- Loading MathJax from a pinned CDN URL in the reader's browser needs no build step, and the CDN carries the components the menu would load. It would also be the site's only third-party request, and the page would break if the CDN is down or blocked. The privacy plugin removes both problems, and the cost is one download during the build.
- Rendering math to HTML at build time (for example with `markdown-katex` or a Node step) avoids JavaScript on the page. It adds a dependency, and possibly a Node toolchain, to a build that is now pure Python.

## Consequences

Formulas render on the site as they do on GitHub, including inside tables and headings. Material's `navigation.instant` is off, so MathJax typesets once per page load. Turning instant navigation on would need a `document$.subscribe` hook in the override. MathJax 4 exists; moving to it means changing the pinned URL and checking the pages, and nothing here depends on 3. Re-enabling the menu means mirroring the accessibility and CHTML components it loads, or letting those requests go to a CDN.
