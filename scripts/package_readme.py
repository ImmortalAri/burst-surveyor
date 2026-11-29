"""Prepare release links and check metadata in a temporary distribution checkout."""

import argparse
import re
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

REPOSITORY = "immortalari/burst-surveyor"


def prepare(source, ref):
    version = tomllib.loads((source / "pyproject.toml").read_text("utf-8"))["project"]["version"]
    cff = (source / "CITATION.cff").read_text("utf-8")
    citation = re.search(r'^version: *"([^"]+)"$', cff, re.M)
    module = (source / "src/burstsurveyor/__init__.py").read_text("utf-8")
    if not citation or citation[1] != version or f'__version__ = "{version}"' not in module:
        raise ValueError("Package, module and citation versions differ")
    if ref.startswith("v"):
        if ref != f"v{version}":
            raise ValueError(f"Release tag {ref} differs from package version {version}")
        if not re.search(r"^date-released:[ \t]+[^#\s]", cff, re.M):
            raise ValueError("Set date-released in CITATION.cff before tagging a release")
    elif not re.fullmatch(r"[0-9a-f]{40}", ref):
        raise ValueError("Expected a release tag or a full commit hash")

    def resolve(match):
        label, target = match.groups()
        url = urlsplit(target)
        if url.scheme or url.netloc or not url.path:
            return match[0]
        path = source / url.path
        if not path.resolve().is_relative_to(source.resolve()) or not path.exists():
            raise ValueError(f"Invalid README link: {target}")
        if label.startswith("!"):
            base = f"https://raw.githubusercontent.com/{REPOSITORY}/{ref}"
        else:
            base = f"https://github.com/{REPOSITORY}/blob/{ref}"
        return f"{label}({base}/{target})"

    readme = source / "README.md"
    # The closing bracket alone matches the outer link around a linked image.
    text = re.sub(r"(!?\[[^\[\]\n]*\]|\])\(([^\s)]+)\)", resolve, readme.read_text("utf-8"))
    readme.write_text(text, "utf-8")

    # Validation archives stay in the repository. Installed docs link to this revision.
    validation = source / "docs/validation.md"
    raw = f"https://raw.githubusercontent.com/{REPOSITORY}/{ref}/docs/"
    text = re.sub(r"(?<=\]\()(data/[^\s)]+\.zip)(?=\))", lambda m: raw + m[1],
                  validation.read_text("utf-8"))
    validation.write_text(text, "utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Temporary checkout to package")
    parser.add_argument("ref", help="Published tag or build commit")
    args = parser.parse_args()
    prepare(args.source, args.ref)
