"""Run scripts/report_scheduled_run.sh against a fake ``gh``."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "report_scheduled_run.sh"
WORKFLOWS = ROOT / ".github" / "workflows"
TITLE = "Scheduled run failed: Full Compatibility"

pytestmark = pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None or shutil.which("jq") is None, reason="needs bash and jq"
)

FAKE_GH = """#!/usr/bin/env bash
# Answers reads from $FAKE/*.json through jq and records writes in $FAKE/writes.
shift
write=false; jq_filter=.; url=
while (($#)); do
  case "$1" in
    -X) write=true; shift ;;
    -f) write=true; printf '%s\\n' "$2" >>"$FAKE/writes"; shift ;;
    --jq) jq_filter="$2"; shift ;;
    --paginate | --silent) ;;
    *) url="$1" ;;
  esac
  shift
done
if $write; then echo "-> $url" >>"$FAKE/writes"; echo '{"number": 9}' | jq -r "$jq_filter"; exit; fi
case "$url" in
  */jobs*) file=jobs ;;
  */actions/runs/*) file=run ;;
  */issues*) file=issues ;;
esac
jq -r "$jq_filter" "$FAKE/$file.json"
"""


def _report(tmp_path: Path, conclusion: str, issues: list[dict[str, object]]) -> str:
    gh = tmp_path / "gh"
    gh.write_text(FAKE_GH)
    gh.chmod(0o755)
    run = {"status": "completed", "conclusion": conclusion, "name": "Full Compatibility", "html_url": "https://run/1"}
    jobs = [
        {"name": "Lint", "conclusion": "success"},
        {"name": "Test on ubuntu", "conclusion": "failure"},
        {"name": "Docs", "conclusion": "cancelled"},
    ]
    (tmp_path / "run.json").write_text(json.dumps(run))
    (tmp_path / "jobs.json").write_text(json.dumps({"jobs": jobs}))
    (tmp_path / "issues.json").write_text(json.dumps(issues))
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "FAKE": str(tmp_path), "GITHUB_REPOSITORY": "o/r"}
    subprocess.run(["bash", str(SCRIPT), "1"], check=True, env=env)
    writes = tmp_path / "writes"
    return writes.read_text() if writes.exists() else ""


def test_the_first_failure_opens_an_issue_with_the_failed_jobs(tmp_path: Path) -> None:
    writes = _report(tmp_path, "failure", [{"number": 3, "title": "Another issue"}])
    assert f"title={TITLE}" in writes
    assert "https://run/1" in writes
    assert "- Test on ubuntu: failure\n- Docs: cancelled" in writes
    assert "Lint" not in writes
    assert writes.endswith("-> repos/o/r/issues\n")


def test_a_further_failure_comments_on_the_open_issue(tmp_path: Path) -> None:
    writes = _report(tmp_path, "failure", [{"number": 7, "title": TITLE}])
    assert writes.endswith("-> repos/o/r/issues/7/comments\n")
    assert "title=" not in writes


def test_the_next_green_run_closes_the_issue(tmp_path: Path) -> None:
    writes = _report(tmp_path, "success", [{"number": 7, "title": TITLE}])
    assert "state=closed" in writes
    assert writes.endswith("-> repos/o/r/issues/7\n")


def test_a_green_run_without_an_issue_writes_nothing(tmp_path: Path) -> None:
    assert _report(tmp_path, "success", []) == ""


def test_every_scheduled_workflow_is_watched() -> None:
    watched = re.search(r"workflows: (\[.*\])", (WORKFLOWS / "report-scheduled-run.yml").read_text(encoding="utf-8"))
    assert watched is not None
    scheduled = set()
    for path in WORKFLOWS.glob("*.yml"):
        text = path.read_text(encoding="utf-8")
        if re.search(r"^ +schedule:", text, re.MULTILINE):
            name = re.search(r"^name: (.*)$", text, re.MULTILINE)
            assert name is not None
            scheduled.add(name.group(1))
    assert scheduled == set(json.loads(watched.group(1))), (
        "Rule: every scheduled workflow reports its failures (see .github/workflows/report-scheduled-run.yml).\n"
        "Fix: list the workflow's name under on.workflow_run.workflows in that file."
    )
