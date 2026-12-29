"""Run scripts/check_release_tag.py in a repository whose release branch has left main."""

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_release_tag.py"
RULE = (
    "Rule: a version is tagged at the tip of release/vX.Y.Z (see docs/src/contributing.md).\n"
    "Fix: scripts/check_release_tag.py or .github/workflows/cd.yml"
)

Check = Callable[[str, str], "subprocess.CompletedProcess[str]"]


@pytest.fixture
def check(tmp_path: Path) -> Check:
    """Check a tag at a commit; main has gone on, and release/v1.2.3 has a fix that main has not."""
    origin, work = tmp_path / "origin", tmp_path / "work"

    def git(*arguments: str) -> None:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "-C", str(work), *identity, *arguments], check=True, capture_output=True)

    subprocess.run(["git", "init", "--bare", str(origin)], check=True, capture_output=True)
    subprocess.run(["git", "init", "-b", "main", str(work)], check=True, capture_output=True)
    git("remote", "add", "origin", str(origin))
    (work / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "1.2.3"\n', encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "Release v1.2.3")
    git("checkout", "-b", "release/v1.2.3")
    git("commit", "--allow-empty", "-m", "A fix for the version")
    git("checkout", "main")
    git("commit", "--allow-empty", "-m", "Work for the version after")
    git("push", "origin", "main", "release/v1.2.3")

    def run(tag: str, commit: str) -> "subprocess.CompletedProcess[str]":
        git("checkout", "--detach", commit)
        return subprocess.run([sys.executable, str(SCRIPT), tag], cwd=work, capture_output=True, text=True)

    return run


def test_tip_of_release_branch_passes_though_it_is_not_on_main(check: Check) -> None:
    result = check("v1.2.3", "release/v1.2.3")

    assert result.returncode == 0, f"{result.stderr}\n{RULE}"


@pytest.mark.parametrize(
    ("tag", "commit", "why"),
    [
        ("v1.2.3", "main", "the tip of release/v1.2.3 is"),
        ("v1.2.3", "release/v1.2.3~1", "the tip of release/v1.2.3 is"),
        ("v1.2.4", "release/v1.2.3", "pyproject.toml there says 1.2.3"),
    ],
)
def test_tag_elsewhere_stops_the_release(check: Check, tag: str, commit: str, why: str) -> None:
    result = check(tag, commit)

    assert result.returncode == 1, f"The tag was let through.\n{RULE}"
    assert why in result.stderr, f"{result.stderr}\n{RULE}"


def test_tag_without_release_branch_stops_the_release(check: Check, tmp_path: Path) -> None:
    subprocess.run(
        ["git", "-C", str(tmp_path / "work"), "push", "origin", "--delete", "release/v1.2.3"],
        check=True,
        capture_output=True,
    )

    result = check("v1.2.3", "main")

    assert result.returncode == 1, f"The tag was let through.\n{RULE}"
    assert "does not exist" in result.stderr, f"{result.stderr}\n{RULE}"


def test_cd_checks_the_tag_before_every_other_job() -> None:
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "cd.yml").read_text(encoding="utf-8"))["jobs"]
    first, *others = jobs

    assert any("check_release_tag.py" in step.get("run", "") for step in jobs[first]["steps"]), RULE
    assert all("needs" in jobs[name] for name in others), RULE
