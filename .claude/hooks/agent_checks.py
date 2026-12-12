"""Deterministic checks that Claude Code runs through the hooks in .claude/settings.json.

Subcommands, one per hook event:

- ``format``: after Edit or Write, format and lint-fix the edited Python file.
- ``stop``: before the agent finishes a turn that changed Python files, run the
  CI lint and type gates; a failure sends the agent back to fix it.
- ``session-start``: in Claude Code on the web, install the CI environment.

Standard library only, so it runs before the project environment exists.
Every tool runs with ``uv run --no-sync`` so a hook never changes the
environment; a missing tool skips the check instead of failing the hook.
See docs/src/contributing/agent-harness.md.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2])

# Keep these in step with .github/workflows/ci.yml (tests/docs/test_local_gates_match_ci.py checks them).
LINT_GATES = (
    "uv run --no-sync ruff format --check wandas tests scripts learning-path",
    "uv run --no-sync ruff check wandas tests scripts learning-path",
    "uv run --no-sync ty check wandas tests scripts learning-path",
)
CLOUD_SETUP = "uv sync --frozen --all-groups --extra io --extra effects --extra marimo --extra psychoacoustic"
TESTS_REMINDER = "Also run the relevant `uv run pytest` tests before finishing (see AGENTS.md)."


def _read_event() -> dict:
    try:
        return json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return {}


def _run(command: list[str], timeout: int) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(command, cwd=PROJECT_DIR, capture_output=True, text=True, timeout=timeout, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


def _tool_available(result: subprocess.CompletedProcess[str] | None) -> bool:
    # `uv run --no-sync` exits 2 with "Failed to spawn" when the tool is not installed.
    return result is not None and "Failed to spawn" not in result.stderr


def format_edited_file() -> int:
    event = _read_event()
    file_path = (event.get("tool_input") or {}).get("file_path")
    if not file_path:
        return 0
    path = Path(file_path).resolve()
    if path.suffix != ".py" or not path.is_file() or not path.is_relative_to(PROJECT_DIR.resolve()):
        return 0

    # Fix first: removing unused imports can leave lines that formatting then tidies.
    checked = _run(["uv", "run", "--no-sync", "ruff", "check", "--fix", str(path)], timeout=60)
    if not _tool_available(checked) or checked is None:
        return 0
    _run(["uv", "run", "--no-sync", "ruff", "format", str(path)], timeout=60)
    if checked.returncode != 0:
        print(f"ruff check found problems it could not fix in {path}:\n{checked.stdout}", file=sys.stderr)
        return 2
    return 0


def _changed_python_files() -> list[str]:
    status = _run(["git", "status", "--porcelain", "--untracked-files=all"], timeout=30)
    if status is None or status.returncode != 0:
        return []
    paths = [line[3:].split(" -> ")[-1] for line in status.stdout.splitlines()]
    return [path for path in paths if path.endswith(".py")]


def check_before_stop() -> int:
    event = _read_event()
    if event.get("stop_hook_active"):
        return 0  # The agent is already fixing a failure reported by this hook.
    if not _changed_python_files():
        return 0

    failures = []
    for gate in LINT_GATES:
        result = _run(shlex.split(gate), timeout=300)
        if not _tool_available(result):
            return 0
        if result is not None and result.returncode != 0:
            failures.append(f"$ {gate}\n{(result.stdout + result.stderr).strip()}")
    if failures:
        print("\n\n".join(failures) + f"\n\nFix these before finishing. {TESTS_REMINDER}", file=sys.stderr)
        return 2
    return 0


def set_up_cloud_session() -> int:
    if os.environ.get("CLAUDE_CODE_REMOTE") != "true":
        return 0
    result = _run(shlex.split(CLOUD_SETUP), timeout=900)
    if result is None or result.returncode != 0:
        detail = "" if result is None else result.stderr.strip()[-2000:]
        print(f"`{CLOUD_SETUP}` failed; run it before using `uv run --no-sync`.\n{detail}")
    else:
        print(f"Installed the CI environment: {CLOUD_SETUP}")
    return 0


COMMANDS = {"format": format_edited_file, "stop": check_before_stop, "session-start": set_up_cloud_session}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDS:
        print(f"usage: agent_checks.py {{{','.join(COMMANDS)}}}", file=sys.stderr)
        sys.exit(1)
    sys.exit(COMMANDS[sys.argv[1]]())
