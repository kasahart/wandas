"""Keep CITATION.cff in step with the version of the package."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_citation_has_the_version_of_the_package() -> None:
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    version = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.MULTILINE)
    assert version is not None
    assert str(citation["version"]) == version[1], (
        f"CITATION.cff says {citation['version']}, pyproject.toml says {version[1]}.\n"
        "Rule: a release sets both (see docs/src/contributing.md).\n"
        "Fix: version and date-released in CITATION.cff"
    )
