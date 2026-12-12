"""Deterministic checks that Claude Code runs through the hooks in .claude/settings.json.

Subcommands, one per hook event:

- ``format``: after Edit or Write, format the edited Python file and remember it.
- ``stop``: before the agent finishes a turn, run ruff and ty on the Python files
  it edited in this session; a failure sends the agent back once to fix it.
- ``session-start``: in Claude Code on the web, install the CI environment.

The hooks follow the edited files, so they also cover linked worktrees of this
repository and leave other uncommitted work alone. Standard library only, so it
runs before the project environment exists. Every tool runs with
``uv run --no-sync`` so a hook never changes the environment; a missing tool
skips the check instead of failing the hook.
See docs/src/contributing/agent-harness.md.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_DIR = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2]).resolve()
# The directories that the CI lint job checks (.github/workflows/ci.yml).
LINT_TARGETS = ("wandas", "tests", "scripts", "learning-path")
CLOUD_SETUP = "uv sync --frozen --all-groups --extra io --extra effects --extra marimo --extra psychoacoustic"
TESTS_REMINDER = "Also run the relevant `uv run pytest` tests before finishing (see AGENTS.md)."
STATE_DIR = Path(tempfile.gettempdir()) / "wandas-claude-hooks"


def _read_event() -> dict:
    try:
        return json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return {}


def _run(command: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False)
    except (FileNotFoundError, NotADirectoryError, subprocess.TimeoutExpired):
        return None


def _tool_available(result: subprocess.CompletedProcess[str] | None) -> bool:
    # `uv run --no-sync` exits 2 with "Failed to spawn" when the tool is not installed.
    return result is not None and "Failed to spawn" not in result.stderr


def _git_common_dir(directory: Path) -> Path | None:
    result = _run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], directory, timeout=30)
    if result is None or result.returncode != 0:
        return None
    return Path(result.stdout.strip()).resolve()


def _worktree_root(path: Path) -> Path | None:
    """Return the root of the checkout or linked worktree of this repository that holds path."""
    result = _run(["git", "rev-parse", "--show-toplevel"], path.parent, timeout=30)
    if result is None or result.returncode != 0:
        return None
    root = Path(result.stdout.strip()).resolve()
    project_common_dir = _git_common_dir(PROJECT_DIR)
    if project_common_dir is None or _git_common_dir(root) != project_common_dir:
        return None  # Another repository.
    return root


def _state_file(event: dict) -> Path:
    session = "".join(char for char in str(event.get("session_id") or "default") if char.isalnum() or char in "-_")
    return STATE_DIR / f"{session or 'default'}.json"


def _edited_files(event: dict) -> set[str]:
    try:
        return set(json.loads(_state_file(event).read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return set()


def _save_edited_files(event: dict, paths: set[str]) -> None:
    state = _state_file(event)
    try:
        if paths:
            state.parent.mkdir(parents=True, exist_ok=True)
            state.write_text(json.dumps(sorted(paths)), encoding="utf-8")
        else:
            state.unlink(missing_ok=True)
    except OSError:
        pass


def _lint_target(path: Path) -> Path | None:
    """Return the worktree root when path is a Python file that the CI lint job checks."""
    if path.suffix != ".py" or not path.is_file():
        return None
    root = _worktree_root(path)
    if root is None:
        return None
    relative = path.relative_to(root)
    return root if relative.parts and relative.parts[0] in LINT_TARGETS else None


def format_edited_file() -> int:
    event = _read_event()
    file_path = (event.get("tool_input") or {}).get("file_path")
    if not file_path:
        return 0
    path = Path(file_path).resolve()
    root = _lint_target(path)
    if root is None:
        return 0

    # Format only. Lint fixes wait for the Stop check: `ruff check --fix` here would
    # delete an import that the next edit is about to use.
    _run(["uv", "run", "--no-sync", "ruff", "format", str(path)], root, timeout=60)
    _save_edited_files(event, _edited_files(event) | {str(path)})
    return 0


def check_before_stop() -> int:
    event = _read_event()
    if event.get("stop_hook_active"):
        return 0  # Send the agent back once only, so a failure it cannot fix does not loop.

    by_root: dict[Path, list[str]] = {}
    for file_path in sorted(_edited_files(event)):
        path = Path(file_path)
        root = _lint_target(path)
        if root is not None:
            by_root.setdefault(root, []).append(str(path.relative_to(root)))
    if not by_root:
        _save_edited_files(event, set())
        return 0

    failures = []
    for root, files in by_root.items():
        for gate in (["ruff", "format", "--check"], ["ruff", "check"], ["ty", "check"]):
            command = ["uv", "run", "--no-sync", *gate, *files]
            result = _run(command, root, timeout=300)
            if not _tool_available(result):
                return 0
            if result is not None and result.returncode != 0:
                output = (result.stdout + result.stderr).strip()
                failures.append(f"$ (cd {root} && {shlex.join(command)})\n{output}")
    if failures:
        print("\n\n".join(failures) + f"\n\nFix these before finishing. {TESTS_REMINDER}", file=sys.stderr)
        return 2
    _save_edited_files(event, set())
    return 0


def set_up_cloud_session() -> int:
    if os.environ.get("CLAUDE_CODE_REMOTE") != "true":
        return 0
    result = _run(shlex.split(CLOUD_SETUP), PROJECT_DIR, timeout=900)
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
