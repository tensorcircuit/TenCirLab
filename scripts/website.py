"""
MkDocs hook that generates the website from the repository: the gallery and one
page per reproduction from each meta.yaml, the component reference, the records,
and the project documents. Nothing it generates is stored in Git.

    pip install -r docs/site/requirements.txt
    mkdocs build --strict -f docs/site/mkdocs.yml     # writes site/
    mkdocs serve -f docs/site/mkdocs.yml
"""

import ast
import html
import posixpath
import re
from pathlib import Path

import yaml
from mkdocs.structure.files import File  # pylint: disable=import-error

from check_meta import is_component, package_modules

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/tensorcircuit/TenCirLab"
# repository path -> site path, in navigation order
DOCUMENTS = {
    "docs/vision.md": ("Vision", "about/vision.md"),
    "docs/autonomy.md": ("Autonomy", "about/autonomy.md"),
    "docs/architecture.md": ("Architecture", "about/architecture.md"),
    "reproductions/README.md": ("Reproduction format", "about/reproductions.md"),
    "AGENTS.md": ("Agent guide", "about/agents.md"),
    ".github/CONTRIBUTING.md": ("Contributing", "about/contributing.md"),
}
STATUS = {
    "reproduced": "Reproduced",
    "partial": "Partial",
}
FACETS = {
    "tags": "Topic",
    "features": "Upstream feature",
    "components": "Component",
    "status": "Status",
}
IMAGES = {".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif"}
LINK = re.compile(r"(\]\()([^)\s]+)(\))")
LICENSES = [
    (
        "MathJax 3.2.2",
        "https://github.com/mathjax/MathJax",
        "Apache License 2.0",
        "licenses/mathjax.txt",
    ),
    (
        "wicked-good-xpath 1.3.0",
        "https://github.com/google/wicked-good-xpath",
        "MIT License",
        "licenses/wicked-good-xpath.txt",
    ),
]


def front_matter(text):
    if text.startswith("---\n"):
        head, body = text[4:].split("\n---\n", 1)
        return yaml.safe_load(head), body
    return {}, text


def relink(text, source, page, mapping):
    """
    Point relative links of a repository file at their site pages, or at GitHub
    when the target is not on the site.
    """

    def substitute(match):
        target = match.group(2)
        if re.match(r"[a-z]+:|#|/", target):
            return match.group(0)
        path, _, anchor = target.partition("#")
        repo = posixpath.normpath(posixpath.join(posixpath.dirname(source), path))
        if repo in mapping:
            new = posixpath.relpath(mapping[repo], posixpath.dirname(page) or ".")
        elif (ROOT / repo).exists():
            kind = "tree" if (ROOT / repo).is_dir() else "blob"
            new = f"{REPO}/{kind}/main/{repo}"
        else:
            raise ValueError(f"{source}: broken link {target}")
        anchor = f"#{anchor}" if anchor else ""
        return f"{match.group(1)}{new}{anchor}{match.group(3)}"

    return LINK.sub(substitute, text)


def demote(text):
    """Drop the first-level title and lower every other heading by one level."""
    out, fenced = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced and line.startswith("# "):
            continue
        elif not fenced and line.startswith("#"):
            line = "#" + line
        out.append(line)
    return "\n".join(out)


def link(target, page):
    return posixpath.relpath(target, posixpath.dirname(page) or ".")


def component_page(name):
    return f"components/{name.removeprefix('tencirlab.').replace('.', '/')}.md"


def load():
    taxonomy = yaml.safe_load((ROOT / "reproductions/taxonomy.yaml").read_text())
    taxonomy["components"] = {}
    taxonomy["status"] = {k: {"label": v} for k, v in STATUS.items()}
    reproductions = []
    for meta_path in sorted(ROOT.glob("reproductions/*/meta.yaml")):
        folder = meta_path.parent
        meta = yaml.safe_load(meta_path.read_text())
        meta["folder"] = folder.name
        meta["page"] = f"reproductions/{folder.name}/index.md"
        reproductions.append(meta)
    components = []
    for name, source in package_modules().items():
        if not is_component(name):
            continue
        doc = ast.get_docstring(ast.parse(source.read_text())) or ""
        components.append(
            {
                "name": name,
                "page": component_page(name),
                "source": source.relative_to(ROOT).as_posix(),
                "summary": " ".join(doc.split("\n\n")[0].split()),
            }
        )
        taxonomy["components"][name] = {"label": name}
    records = []
    for path in sorted((ROOT / "docs/records").rglob("*.md")):
        if path.name == "README.md":
            continue
        rel = path.relative_to(ROOT / "docs/records").as_posix()
        meta, body = front_matter(path.read_text())
        records.append(
            {
                "kind": rel.split("/")[0],
                "source": f"docs/records/{rel}",
                "page": f"records/{rel}",
                "meta": meta,
                "body": body,
                "title": re.search(r"^# (.+)$", body, re.M).group(1),
            }
        )
    return taxonomy, reproductions, components, records


def card(meta, taxonomy):
    image = next(
        (o["path"] for o in meta["outputs"] if Path(o["path"]).suffix in IMAGES), None
    )
    data = " ".join(
        f'data-{facet}="{" ".join(meta[facet]) if facet != "status" else meta[facet]}"'
        for facet in FACETS
    )
    first = meta["authors"][0] + (" et al." if len(meta["authors"]) > 1 else "")
    byline = (
        f"{first} · {meta['journal']}"
        if meta.get("journal")
        else f"{first} ({meta['year']})"
    )
    tags = "".join(
        f'<span class="tl-tag">{taxonomy["tags"][t]["label"]}</span>'
        for t in meta["tags"]
    )
    thumb = (
        f'<img src="reproductions/{meta["folder"]}/{image}" alt="" loading="lazy">'
        if image
        else ""
    )
    contributors = html.escape(", ".join(meta["contributors"]))
    return (
        f'<a class="tl-card" href="reproductions/{meta["folder"]}/" {data}>'
        f'<div class="tl-thumb">{thumb}</div><div class="tl-card-body">'
        f'<span class="tl-status tl-{meta["status"]}">{STATUS[meta["status"]]}</span>'
        f'<h3>{html.escape(meta["card_title"])}</h3>'
        f'<p class="tl-paper">{html.escape(meta["title"])} · '
        f"{html.escape(byline)}</p>"
        f'<p>{html.escape(meta["summary"])}</p>'
        f'<p class="tl-contributors">Reproduced by {contributors}</p>'
        f'<div class="tl-tags">{tags}</div>'
        "</div></a>"
    )


def gallery(reproductions, taxonomy):
    facets = []
    for facet, name in FACETS.items():
        used = sorted(
            {
                v
                for m in reproductions
                for v in ([m[facet]] if facet == "status" else m[facet])
            }
        )
        chips = "".join(
            f'<button class="tl-chip" data-facet="{facet}" data-value="{v}">'
            f'{html.escape(taxonomy[facet][v]["label"])}</button>'
            for v in used
        )
        facets.append(
            f'<div class="tl-facet"><span class="tl-facet-name">{name}</span>'
            f"{chips}</div>"
        )
    cards = "".join(card(m, taxonomy) for m in reproductions)
    return (
        '<div class="tl-filters">'
        + "".join(facets)
        + '<div class="tl-filter-bar"><span class="tl-count"></span>'
        '<button class="tl-clear">Clear filters</button></div></div>'
        f'<div class="tl-gallery">{cards}</div>'
    )


def home(reproductions, components, records, taxonomy):
    template = (ROOT / "docs/site/home.md").read_text()
    stats = (
        '<div class="tl-stats">'
        f"<div><strong>{len(reproductions)}</strong>reproductions</div>"
        f"<div><strong>{len(components)}</strong>components</div>"
        f"<div><strong>{sum(r['kind'] == 'decisions' for r in records)}</strong>"
        "decisions</div></div>"
    )
    return template.replace("<!-- stats -->", stats).replace(
        "<!-- gallery -->", gallery(reproductions, taxonomy)
    )


def history(records, page, key, value, source):
    out = f"[Commit history]({REPO}/commits/main/{source})"
    rows = [
        r for r in records if r["kind"] == "changes" and value in r["meta"].get(key, [])
    ]
    if not rows:
        return out
    lines = [out, "", "Earlier change records:", ""]
    lines += ["| Date | Pull request | Kind | Change |", "|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r["meta"]["pr"], reverse=True):
        m = r["meta"]
        lines.append(
            f"| {m['date']} | [#{m['pr']}]({REPO}/pull/{m['pr']}) | {m['kind']} "
            f"| [{r['title']}]({link(r['page'], page)}) |"
        )
    return "\n".join(lines)


def reproduction(meta, taxonomy, records, mapping):
    folder, page = meta["folder"], meta["page"]
    source = f"reproductions/{folder}"
    authors = ", ".join(meta["authors"])
    citation = (
        f"[{meta['journal']}]({meta['url']}) · "
        f"[arXiv:{meta['arxiv_id']}](https://arxiv.org/abs/{meta['arxiv_id']})"
        if meta.get("journal")
        else f"[arXiv:{meta['arxiv_id']}]({meta['url']})"
    )
    out = [
        f"# {meta['title']}",
        "",
        f'<span class="tl-status tl-{meta["status"]}">{STATUS[meta["status"]]}</span> '
        f"{authors} · {citation} · "
        f"[Code]({REPO}/tree/main/{source})",
        "",
        f"**{meta['card_title']}.** {meta['summary']}",
        "",
    ]
    shown = set()
    for o in meta["outputs"]:
        if Path(o["path"]).suffix in IMAGES:
            out += [f"![{o['target']}]({o['path']})", f"*{o['target']}*", ""]
            shown.add(o["path"])
    data = [o for o in meta["outputs"] if o["path"] not in shown]
    if data:
        out += [
            "Data: "
            + "; ".join(
                f"[{Path(o['path']).name}]({o['path']}) ({o['target']})" for o in data
            ),
            "",
        ]
    out += ["## Setup", "", meta["setup"], ""]
    out += ["## Agreement and simplifications", "", meta["description"], ""]
    out += ["## Paper scale", "", meta["paper_scale"], ""]
    out += [
        "## Scales",
        "",
        "| Scale | Device | Runtime | Memory |",
        "|---|---|---|---|",
    ]
    for name, scale in meta["scales"].items():
        out.append(
            f"| `{name}` | {scale.get('device', '')} | {scale.get('runtime', '')} "
            f"| {scale.get('memory', '')} |"
        )
    out += [
        "",
        "```bash",
        f"python {source}/main.py  # default scale, writes outputs/",
        f"python {source}/main.py --scale test --out /tmp/out",
        "```",
        "",
        "## Components and features",
        "",
    ]
    out.append(
        "- Components: "
        + ", ".join(
            f"[`{c}`]({link(component_page(c), page)})" for c in meta["components"]
        )
    )
    if meta["features"]:
        out.append(
            "- Upstream features: "
            + ", ".join(
                f"{feature['label']} (`{feature['api']}`)"
                for feature in (taxonomy["features"][f] for f in meta["features"])
            )
        )
    out.append(
        "- Topics: " + ", ".join(taxonomy["tags"][t]["label"] for t in meta["tags"])
    )
    if meta.get("migrated_from"):
        out.append(f"- Migrated from: {meta['migrated_from']}")
    out.append(
        "- Reproduced by: "
        + ", ".join(f"[{c}](https://github.com/{c})" for c in meta["contributors"])
    )
    out.append("")
    readme = ROOT / source / "README.md"
    if readme.exists():
        body = "\n".join(
            line
            for line in readme.read_text().splitlines()
            if not any(line.startswith("![") and f"]({p})" in line for p in shown)
        )
        out += [
            "## Details",
            "",
            relink(demote(body), f"{source}/README.md", page, mapping),
            "",
        ]
    out += ["## Code", ""]
    for path in sorted((ROOT / source).rglob("*.py")):
        rel = path.relative_to(ROOT / source).as_posix()
        code = "\n".join("    " + line for line in path.read_text().splitlines())
        out += [f'??? abstract "{rel}"', "", "    ```python", code, "    ```", ""]
    out += [
        "## History",
        "",
        history(records, page, "reproductions", folder, source),
        "",
    ]
    return "\n".join(out)


def component(comp, reproductions, records):
    page = comp["page"]
    users = [m for m in reproductions if comp["name"] in m["components"]]
    used = ", ".join(f"[{m['card_title']}]({link(m['page'], page)})" for m in users)
    return "\n".join(
        [
            f"# `{comp['name']}`",
            "",
            f"[Source]({REPO}/blob/main/{comp['source']}) · "
            f"Used by: {used or 'no reproduction yet'}",
            "",
            f"::: {comp['name']}",
            "",
            "## History",
            "",
            history(records, page, "components", comp["name"], comp["source"]),
            "",
        ]
    )


def components_index(components, reproductions):
    lines = [
        "# Components",
        "",
        "Reusable components grown out of the reproductions. Everything is "
        "experimental and may change; every reproduction on `main` runs against "
        "the current version.",
        "",
        "| Component | Purpose | Used by |",
        "|---|---|---|",
    ]
    for comp in components:
        users = [m for m in reproductions if comp["name"] in m["components"]]
        used = ", ".join(
            f"[{m['folder']}]({link(m['page'], 'components/index.md')})" for m in users
        )
        lines.append(
            f"| [`{comp['name']}`]({link(comp['page'], 'components/index.md')}) "
            f"| {comp['summary']} | {used} |"
        )
    return "\n".join(lines) + "\n"


def record(rec, reproductions, mapping):
    body = relink(rec["body"], rec["source"], rec["page"], mapping)
    m = rec["meta"]
    if not m:
        return body
    folders = {r["folder"]: r["page"] for r in reproductions}
    line = [
        f"[Pull request #{m['pr']}]({REPO}/pull/{m['pr']})",
        str(m["date"]),
        m["kind"],
    ]
    line += [
        f"[{f}]({link(folders[f], rec['page'])})" if f in folders else f
        for f in m.get("reproductions", [])
    ]
    line += [f"`{c}`" for c in m.get("components", [])]
    head, title, rest = re.split(r"^(# .+)$", body, maxsplit=1, flags=re.M)
    return f"{head}{title}\n\n{' · '.join(line)}\n{rest}"


def records_index(records, mapping):
    page = "records/index.md"
    readme = ROOT / "docs/records/README.md"
    out = [relink(readme.read_text(), "docs/records/README.md", page, mapping), ""]
    for kind, title in (
        ("decisions", "Decision records"),
        ("changes", "Change records"),
        ("journal", "Journal"),
    ):
        rows = [r for r in records if r["kind"] == kind]
        if not rows:
            continue
        out += [f"## {title}", ""]
        for r in sorted(rows, key=lambda r: r["page"], reverse=True):
            date = f"{r['meta']['date']} · " if r["meta"] else ""
            out.append(f"- {date}[{r['title']}]({link(r['page'], page)})")
        out.append("")
    return "\n".join(out)


def licenses(page):
    """Licenses of the third-party files the site serves from its own copy."""
    lines = [
        "# Third-party licenses",
        "",
        "The site serves these files from its own copy, downloaded and published "
        "during the build. Everything else on the site is the repository's own "
        f"work, under the [Apache License 2.0]({REPO}/blob/main/LICENSE).",
        "",
        "| Component | License | Text |",
        "|---|---|---|",
    ]
    for name, url, kind, text in LICENSES:
        lines.append(f"| [{name}]({url}) | {kind} | [{kind}]({link(text, page)}) |")
    return "\n".join(lines) + "\n"


def on_files(files, config):
    taxonomy, reproductions, components, records = load()
    mapping = {src: dst for src, (_, dst) in DOCUMENTS.items()}
    mapping |= {"docs/records/README.md": "records/index.md"}
    mapping |= {"docs/records": "records/index.md"}
    mapping |= {r["source"]: r["page"] for r in records}
    mapping |= {f"reproductions/{m['folder']}": m["page"] for m in reproductions}
    mapping |= {
        f"reproductions/{m['folder']}/README.md": m["page"] for m in reproductions
    }
    pages = {"index.md": home(reproductions, components, records, taxonomy)}
    for meta in reproductions:
        for o in meta["outputs"]:
            src = ROOT / "reproductions" / meta["folder"] / o["path"]
            uri = f"reproductions/{meta['folder']}/{o['path']}"
            files.append(File.generated(config, uri, abs_src_path=str(src)))
            mapping[f"reproductions/{meta['folder']}/{o['path']}"] = uri
    for meta in reproductions:
        pages[meta["page"]] = reproduction(meta, taxonomy, records, mapping)
    pages["components/index.md"] = components_index(components, reproductions)
    for comp in components:
        pages[comp["page"]] = component(comp, reproductions, records)
    pages["records/index.md"] = records_index(records, mapping)
    for rec in records:
        pages[rec["page"]] = record(rec, reproductions, mapping)
    for src, (_, dst) in DOCUMENTS.items():
        pages[dst] = relink((ROOT / src).read_text(), src, dst, mapping)
    pages["about/licenses.md"] = licenses("about/licenses.md")
    for uri, content in pages.items():
        files.append(File.generated(config, uri, content=content))

    def records_nav(kind):
        rows = sorted(
            (r for r in records if r["kind"] == kind),
            key=lambda r: r["page"],
            reverse=True,
        )
        return [{r["title"]: r["page"]} for r in rows]

    config["nav"] = [
        {"Gallery": ["index.md"] + [{m["title"]: m["page"]} for m in reproductions]},
        {
            "Components": ["components/index.md"]
            + [{c["name"]: c["page"]} for c in components]
        },
        {
            "Records": ["records/index.md"]
            + [
                {title: records_nav(kind)}
                for kind, title in (
                    ("decisions", "Decisions"),
                    ("changes", "Changes"),
                    ("journal", "Journal"),
                )
                if records_nav(kind)
            ]
        },
        {
            "About": [{title: dst} for title, dst in DOCUMENTS.values()]
            + [{"Third-party licenses": "about/licenses.md"}]
        },
    ]
    return files
