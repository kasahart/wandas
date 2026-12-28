"""Guard the actions that run where wandas is published."""

import re
from pathlib import Path

import pytest

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


@pytest.mark.parametrize("name", ["cd.yml", "deploy-docs.yml", "release-drafter.yml"])
def test_publishing_workflows_pin_actions_to_a_commit(name: str) -> None:
    uses = re.findall(r"^\s*(?:- )?uses: (.+?)\s*$", (WORKFLOWS / name).read_text(encoding="utf-8"), re.MULTILINE)
    assert uses
    loose = [use for use in uses if not use.startswith("./") and not re.search(r"@[0-9a-f]{40} # v\d+\.\d+\.\d+$", use)]
    assert not loose, (
        f"{name} runs actions whose code can change without a commit here: {loose}\n"
        "Rule: workflows that publish pin every action to a commit (see .github/dependabot.yml).\n"
        "Fix: write `owner/action@<40-digit commit> # vX.Y.Z`; "
        "`git ls-remote https://github.com/owner/action` lists the commits."
    )
