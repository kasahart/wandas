"""Guard the actions that run where wandas is published."""

import re
from pathlib import Path

import pytest

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def _uses(name: str) -> list[str]:
    """Actions of a workflow and of the workflows of this repository that it calls."""
    uses = re.findall(r"^\s*(?:- )?uses: (.+?)\s*$", (WORKFLOWS / name).read_text(encoding="utf-8"), re.MULTILINE)
    called = [use for use in uses if use.startswith("./")]
    return [use for use in uses if use not in called] + [use for path in called for use in _uses(Path(path).name)]


@pytest.mark.parametrize("name", ["cd.yml", "deploy-docs.yml", "release-drafter.yml"])
def test_publishing_workflows_pin_actions_to_a_commit(name: str) -> None:
    uses = _uses(name)
    assert uses
    loose = [use for use in uses if not re.search(r"@[0-9a-f]{40} # v\d+\.\d+\.\d+$", use)]
    assert not loose, (
        f"{name}, or a workflow it calls, runs actions whose code can change without a commit here: {loose}\n"
        "Rule: workflows that publish pin every action to a commit (see .github/dependabot.yml).\n"
        "Fix: write `owner/action@<40-digit commit> # vX.Y.Z`; "
        "`git ls-remote https://github.com/owner/action` lists the commits."
    )


@pytest.mark.parametrize("name", ["cd.yml", "deploy-docs.yml"])
def test_publishing_workflows_do_not_restore_the_uv_cache(name: str) -> None:
    text = (WORKFLOWS / name).read_text(encoding="utf-8")
    setups = len(re.findall(r"uses: astral-sh/setup-uv@", text))
    assert setups
    assert len(re.findall(r"^\s*enable-cache: false\b", text, re.MULTILINE)) == setups, (
        f"{name} restores a uv cache that other workflows can write\n"
        "Rule: workflows that publish build without a shared cache, because the other workflows "
        "use actions by tag (see .github/dependabot.yml).\n"
        "Fix: write `enable-cache: false` under every setup-uv step."
    )
