"""Check internal Markdown links, package versions and the benchmark summary."""
import csv
import re
import sys
import tomllib
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[1]
version = (root / "VERSION").read_text().strip()
pyversion = version.replace("-rc.", "rc")
metadata = tomllib.loads((root / "pyproject.toml").read_text())["project"]
citation = yaml.safe_load((root / "CITATION.cff").read_text())
if metadata["version"] != pyversion or citation["version"] != version:
    sys.exit("Inconsistent version metadata")
if "version = {" + version + "}" not in (root / "CITATION.bib").read_text():
    sys.exit("Check the BibTeX version")
if metadata["license"] != citation["license"]:
    sys.exit("Inconsistent license")
for path in (root / ".github/workflows").glob("*.yml"):
    yaml.safe_load(path.read_text())
links = 0
for path in [*root.glob("*.md"), *root.glob("docs/*.md"), *root.glob("python/*.md")]:
    prose = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
    for href in re.findall(r'\]\(([^)]+)\)', prose):
        if href.startswith("https://"):
            continue
        target = (path.parent / href).resolve()
        if not target.is_relative_to(root) or not target.exists():
            sys.exit(f"Broken local link in {path.name}: {href}")
        links += 1
with (root/"benchmarks/data/table1.csv").open(newline="") as file:
    rows = list(csv.DictReader(file))
if [int(r["seed"]) for r in rows] != list(range(1,1001)):
    sys.exit("Incorrect seed sequence")
for lang in ("python", "cpp"):
    flags = [int(r[lang+"_success"]) for r in rows]
    if flags != [int(float(r[lang+"_max_error"]) < 1e-6) for r in rows] or sum(flags) != 985:
        sys.exit("Review archived experiment and update documentation")
print(f"CPSO {version}: {links} local Markdown links and 1000 experiment records verified")
