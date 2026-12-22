"""Build the offline and Pages manual with Pandoc and native MathML."""
import html
import posixpath
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = (ROOT / "VERSION").read_text().strip()
PAGES = [
    ("Guide", "Manual", "docs/index.md"),
    ("Guide", "Getting started", "docs/start.md"),
    ("Guide", "API reference", "docs/api.md"),
    ("Guide", "Examples", "docs/examples.md"),
    ("Guide", "Migration", "docs/migration.md"),
    ("Research", "Analytic step", "docs/method.md"),
    ("Research", "Verification", "docs/verification.md"),
    ("Research", "Experiment", "docs/experiment.md"),
    ("Research", "Citation", "docs/citation.md"),
    ("Project", "Overview", "README.md"),
    ("Project", "Release notes", "RELEASE_NOTES.md"),
    ("Project", "Changelog", "CHANGELOG.md"),
    ("Project", "Contributing", "CONTRIBUTING.md"),
    ("Project", "Release checklist", "docs/release.md"),
    ("Italiano", "Introduzione", "README.it.md"),
    ("Italiano", "Guida alla release", "docs/release.it.md"),
]
SLUG = {path: Path(path).stem.lower()+".html" for _, _, path in PAGES}


def render(site, source):
    def link(match):
        url = html.unescape(match[1])
        if url.startswith(("https://", "#")):
            return match[0]
        path = posixpath.normpath(posixpath.join(posixpath.dirname(source), url))
        if path in SLUG:
            return f'href="{SLUG[path]}"'
        original = (ROOT / path).resolve()
        if not original.is_relative_to(ROOT) or not original.is_file():
            raise ValueError(f"Bad link from {source}: {path}")
        target = "files/" + path.replace(".github/", "github/")
        if original.suffix in {".py", ".cpp", ".hpp", ".m", ".yml", ".toml"}:
            target += ".txt"
        dest = site / target
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, dest)
        return f'href="{html.escape(target)}"'

    proc = subprocess.run(
        ["pandoc", "-f", "gfm+tex_math_dollars", "-t", "html5", "--mathml",
         "--no-highlight", "--wrap=none", "--fail-if-warnings", str(ROOT / source)],
        stdout=subprocess.PIPE, check=True, encoding="utf-8")
    # Keep badge links readable offline without fetching external images.
    body = re.sub(r'<img src="https://[^"]+"[^>]*?alt="([^"]*)"[^>]*>', r'\1', proc.stdout)
    body = re.sub(r'href="([^"]+)"', link, body)
    body = re.sub(r"<colgroup>.*?</colgroup>", "", body, flags=re.S)
    return body.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")


def navigation(active):
    group = None
    elements = []
    for section, label, page in PAGES:
        if group != section:
            elements.append(f"<h2>{section}</h2>")
            group = section
        current = ' aria-current="page"' if active == page else ""
        elements.append(f'<a href="{SLUG[page]}"{current}>{label}</a>')
    return "".join(elements)


def build(site):
    shutil.copyfile(ROOT / "tools/manual.css", site / "manual.css")
    for n, (group, title, source) in enumerate(PAGES):
        neighbors = []
        for j, caption in [(n-1, "Previous"), (n+1, "Next")]:
            if 0 <= j < len(PAGES):
                _, label, path = PAGES[j]
                neighbors.append(f'<a href="{SLUG[path]}">{caption} · {label}</a>')
        lang = "it" if group == "Italiano" else "en"
        page = f"""<!doctype html>
<html lang="{lang}">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · CPSO {VERSION}</title><link rel="stylesheet" href="manual.css"></head>
<body><a class="skip" href="#content">Skip to content</a>
<header><div><a class="brand" href="index.html">CPSO</a><span>v{VERSION}</span>
<a class="repo" href="https://github.com/GiovanniIacuzzo/cpso">GitHub</a></div></header>
<div class="layout"><aside><nav aria-label="Manual">{navigation(source)}</nav></aside>
<main id="content"><p class="section">{group} &nbsp; / &nbsp; {n+1:02d}</p>
{render(site,source)}
<footer>{''.join(neighbors)}</footer></main></div></body></html>"""
        (site / SLUG[source]).write_text(page, encoding="utf-8")
    total = 0
    for path in site.glob("*.html"):
        for url in re.findall(r'(?:href|src)="([^"]+)"', path.read_text(encoding="utf-8")):
            if url.startswith(("https://", "#")):
                continue
            if not (site / url).is_file():
                raise ValueError(f"Broken link from {path}: {url}")
            total += 1
    print(f"{len(PAGES)} pages and {total} local links verified")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        build(Path(work))
        shutil.copytree(work, ROOT / "site", dirs_exist_ok=True)
