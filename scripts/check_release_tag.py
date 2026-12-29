"""Stop a release whose tag is on the wrong commit, before anything is built or published.

cd.yml runs this first, in a checkout of the tag: ``python scripts/check_release_tag.py vX.Y.Z``.
"""

import re
import subprocess
import sys
from pathlib import Path

RULE_DOC = "docs/src/contributing.md"


def _git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], check=True, capture_output=True, text=True).stdout.strip()


def problem_of(tag: str) -> str | None:
    """Return why the checked-out commit may not be released as ``tag``, or None."""
    version = re.search(r'^version = "([^"]+)"', Path("pyproject.toml").read_text(encoding="utf-8"), re.MULTILINE)
    if version is None or tag != f"v{version[1]}":
        return f"pyproject.toml there says {version[1] if version else 'no version'}"
    tip = _git("ls-remote", "origin", f"refs/heads/release/{tag}").split("\t")[0]
    if not tip:
        return f"the branch release/{tag} does not exist"
    if tip != _git("rev-parse", "HEAD"):
        return f"the tip of release/{tag} is {tip}"
    return None


def main() -> int:
    """Report the problem of the tag given on the command line."""
    tag = sys.argv[1]
    problem = problem_of(tag)
    if problem is None:
        return 0
    print(
        f"Tag {tag} is on commit {_git('rev-parse', 'HEAD')}, but {problem}. Nothing was published.\n"
        "Rule: a version is tagged at the tip of its release branch, release/vX.Y.Z, "
        f"whose pyproject.toml has that version (see {RULE_DOC}).\n"
        f"Fix: delete the GitHub Release and the tag, put release/{tag} right, then tag its tip.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
