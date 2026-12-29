"""Contract tests for CI path routing and validation lanes."""

import os
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import tomli
import yaml
from packaging.requirements import Requirement

from scripts.ci_route import CHECKS, classify_paths

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_LANES_DOC = "docs/src/contributing.md (CI Validation Lanes)"
BASH_GATE_ONLY = pytest.mark.skipif(os.name == "nt", reason="CI Gate runs Bash on ubuntu-latest")
REQUIRED_OUTPUT_NAMES = (
    "NATIVE_REQUIRED",
    "LINT_REQUIRED",
    "DOCS_REQUIRED",
    "WHEEL_REQUIRED",
    "PYODIDE_REQUIRED",
    "BROWSER_EXAMPLE_REQUIRED",
)
RESULT_NAMES = (
    "NATIVE_RESULT",
    "LINT_RESULT",
    "DOCS_RESULT",
    "WHEEL_RESULT",
    "PYODIDE_INSTALL_RESULT",
    "BROWSER_EXAMPLE_RESULT",
)
FULL_VALIDATION_JOBS = ("lint", "docs", "core-install-smoke", "pyodide", "native-test", "python-3-10-test")


def _workflow(name: str) -> dict[str, Any]:
    path = REPO_ROOT / ".github" / "workflows" / name
    data = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert isinstance(data, dict)
    return data


def _is_checkout(step: dict[str, Any]) -> bool:
    """Match actions/checkout by name, so a version bump in the workflows needs no test change."""
    return str(step.get("uses", "")).startswith("actions/checkout@")


def _decision(**selected: bool) -> dict[str, bool]:
    return {**{check: False for check in CHECKS}, "unknown": False, **selected}


def _gate_script() -> str:
    workflow = _workflow("ci.yml")
    steps = workflow["jobs"]["ci-gate"]["steps"]
    assert len(steps) == 1
    script = steps[0]["run"]
    assert isinstance(script, str)
    return script


def _full_gate_script() -> str:
    workflow = _workflow("full-compatibility.yml")
    steps = workflow["jobs"]["full-gate"]["steps"]
    assert len(steps) == 1
    script = steps[0]["run"]
    assert isinstance(script, str)
    return script


def _resolver_script() -> str:
    workflow = _workflow("full-compatibility.yml")
    resolver = workflow["jobs"]["resolve-ref"]
    step = next(step for step in resolver["steps"] if step.get("id") == "resolve")
    script = step["run"]
    assert isinstance(script, str)
    return script


def _run_gate(
    *,
    route_result: str = "success",
    required: dict[str, str] | None = None,
    results: dict[str, str] | None = None,
    omit_required: str | None = None,
) -> subprocess.CompletedProcess[str]:
    environment = {
        "ROUTE_RESULT": route_result,
        **dict.fromkeys(REQUIRED_OUTPUT_NAMES, "false"),
        **dict.fromkeys(RESULT_NAMES, "skipped"),
        "PYODIDE_SYSTEM_RESULT": "skipped",
    }
    environment.update(required or {})
    environment.update(results or {})
    if omit_required is not None:
        environment.pop(omit_required)
    return subprocess.run(
        ["bash"],
        input=_gate_script(),
        text=True,
        capture_output=True,
        check=False,
        env={**os.environ, **environment},
    )


def _run_full_gate(
    *,
    resolve_result: str = "success",
    resolved_sha: str = "a" * 40,
) -> subprocess.CompletedProcess[str]:
    environment = {
        "RESOLVE_RESULT": resolve_result,
        "RESOLVED_SHA": resolved_sha,
        **dict.fromkeys(RESULT_NAMES, "success"),
        "PYODIDE_RESULT": "success",
    }
    return subprocess.run(
        ["bash"],
        input=_full_gate_script(),
        text=True,
        capture_output=True,
        check=False,
        env={**os.environ, **environment},
    )


def test_documentation_only_paths_skip_native_validation() -> None:
    assert classify_paths(["docs/src/contributing.md"]) == _decision(docs=True)
    assert classify_paths(["README.md"]) == _decision(docs=True)
    assert classify_paths(["README.ja.md"]) == _decision(docs=True)
    assert classify_paths(["learning-path/03_working_with_frames.py"]) == _decision(lint=True, docs=True)


def test_product_and_configuration_paths_select_required_checks() -> None:
    assert classify_paths(["wandas/frames/base.py"]) == _decision(
        native=True,
        lint=True,
        docs=True,
        wheel=True,
        pyodide=True,
    )
    assert classify_paths(["pyproject.toml"]) == _decision(
        native=True,
        lint=True,
        docs=True,
        wheel=True,
        pyodide=True,
    )
    assert classify_paths(["uv.lock"]) == _decision(
        native=True,
        lint=True,
        docs=True,
        wheel=True,
        pyodide=True,
    )
    assert classify_paths(["tests/io/test_wav_io.py"]) == _decision(native=True, lint=True)
    assert classify_paths(["tests/pyodide/test_wav_smoke.py"]) == _decision(
        native=True,
        lint=True,
        pyodide=True,
    )
    assert classify_paths(["tests/docs/test_readme_examples.py"]) == _decision(native=True, lint=True, docs=True)


@pytest.mark.parametrize(
    "path",
    [
        "docs/src/how-to/pyodide-browser.md",
        "examples/pyodide/index.html",
        "scripts/test_pyodide.sh",
        "scripts/run_pyodide_tests.mjs",
    ],
)
def test_browser_example_and_harness_select_published_install(path: str) -> None:
    assert classify_paths([path])["browser_example"] is True


def test_candidate_version_change_runs_predeployment_install_and_system_tests() -> None:
    decision = classify_paths(["pyproject.toml"])
    assert decision["pyodide"] is True
    assert decision["browser_example"] is False


def test_browser_example_change_does_not_select_candidate_pyodide_tests() -> None:
    decision = classify_paths(["examples/pyodide/index.html"])
    assert decision == _decision(browser_example=True)


@pytest.mark.parametrize(
    "path",
    [
        "tests/core/test_base_frame.py",
        "tests/frame_helpers.py",
        "tests/__init__.py",
        "tests/pyodide/test_wav_smoke.py",
    ],
)
def test_pyodide_harness_inputs_select_pyodide(path: str) -> None:
    assert classify_paths([path])["pyodide"] is True


def test_pyodide_requirements_do_not_override_bundled_dask() -> None:
    requirement_lines = (REPO_ROOT / "scripts" / "pyodide" / "requirements.txt").read_text(encoding="utf-8")
    requirements = {
        Requirement(line).name.casefold()
        for raw_line in requirement_lines.splitlines()
        if (line := raw_line.partition("#")[0].strip())
    }

    assert "dask" not in requirements


def test_pyodide_harness_uses_locked_requirements_as_constraints() -> None:
    harness = (REPO_ROOT / "scripts" / "run_pyodide_tests.mjs").read_text(encoding="utf-8")

    constraint_argument = "constraints=json.loads(wandas_locked_constraints_json)"
    assert harness.count(constraint_argument) == 2
    assert "[*json.loads(wandas_locked_constraints_json)" not in harness
    assert "wandas_locked_requirements_json" not in harness


def test_unrelated_test_changes_do_not_select_pyodide() -> None:
    assert classify_paths(["tests/io/test_wav_io.py"]) == _decision(native=True, lint=True)


def test_path_routing_uses_the_union_of_all_changed_paths() -> None:
    assert classify_paths(["tests/core/test_base_frame.py", "docs/src/contributing.md"]) == _decision(
        native=True,
        lint=True,
        docs=True,
        pyodide=True,
    )


def test_workflow_changes_select_every_check() -> None:
    assert classify_paths([".github/workflows/ci.yml"]) == _decision(
        native=True,
        lint=True,
        docs=True,
        wheel=True,
        pyodide=True,
        browser_example=True,
    )


def test_routing_script_changes_select_every_check() -> None:
    assert classify_paths(["scripts/ci_route.py"]) == _decision(
        native=True,
        lint=True,
        docs=True,
        wheel=True,
        pyodide=True,
        browser_example=True,
    )


def test_unknown_or_empty_paths_select_everything() -> None:
    expected = {**{check: True for check in CHECKS}, "unknown": True}

    assert classify_paths([".vscode/settings.json"]) == expected
    assert classify_paths(["scripts/new_tool.sh"]) == expected
    assert classify_paths(["__ci_route_unknown__"]) == expected
    assert classify_paths([]) == expected


def _assert_numpy_floor_resolves_dependencies(native_job: dict[str, Any], workflow_name: str, version: str) -> None:
    sync_step = next(step for step in native_job["steps"] if step.get("name") == "依存関係をインストール")
    numpy_step = next(step for step in native_job["steps"] if step.get("name") == "NumPy下限をインストール")
    extras = ",".join(re.findall(r"--extra (\S+)", sync_step["run"]))
    minimums = 'uv run --no-sync python scripts/minimum_requirements.py > "$RUNNER_TEMP/minimum.txt"'
    command = f'uv pip install "numpy=={version}" -r "$RUNNER_TEMP/minimum.txt" -e ".[{extras}]" --group test'
    assert all(text in numpy_step["run"] for text in (minimums, command, "uv pip check")), (
        f"{workflow_name} does not install the NumPy floor together with the other declared minimums, "
        "so a minimum that does not work reaches users unnoticed.\n"
        "Rule: the NumPy floor is tested with the oldest versions that pyproject.toml allows "
        f"(see {CI_LANES_DOC}).\n"
        f"Fix: in the 'NumPy下限をインストール' step of .github/workflows/{workflow_name}, run\n"
        f"  {minimums}\n  {command}\n  uv pip check"
    )


def test_fast_lane_has_three_representative_native_environments() -> None:
    workflow = _workflow("ci.yml")
    native_job = workflow["jobs"]["native-test"]
    matrix = native_job["strategy"]["matrix"]["include"]
    test_step = next(step for step in native_job["steps"] if step.get("name") == "テスト実行 (pytest、カバレッジなし)")
    numpy_step = next(step for step in native_job["steps"] if step.get("name") == "NumPy下限をインストール")

    assert {(item["os"], item["python-version"], item["coverage"]) for item in matrix} == {
        ("ubuntu-latest", "3.11", "false"),
        ("ubuntu-latest", "3.14", "true"),
        ("windows-latest", "3.14", "false"),
        ("ubuntu-latest", "3.15", "false"),
    }
    assert {(item["os"], item["python-version"], item.get("numpy-version")) for item in matrix} >= {
        ("ubuntu-latest", "3.11", "1.26.4")
    }
    _assert_hdf5_only_for_python_315(native_job)
    assert "--no-cov" in test_step["run"]
    assert numpy_step["if"] == "matrix.numpy-version != ''"
    _assert_numpy_floor_resolves_dependencies(native_job, "ci.yml", "${{ matrix.numpy-version }}")
    gate_rule = (
        "Rule: the 'CI Gate' job is the stable required check for main, so it keeps its name and always runs "
        f"(see {CI_LANES_DOC})."
    )
    assert workflow["jobs"]["ci-gate"]["if"] == "always()", (
        "ci.yml job ci-gate no longer has 'if: always()', so skipped or failed lanes could leave it unreported.\n"
        f"{gate_rule}\nFix: restore 'if: always()' on the ci-gate job in .github/workflows/ci.yml."
    )
    assert workflow["jobs"]["ci-gate"]["name"] == "CI Gate", (
        "ci.yml job ci-gate is no longer named 'CI Gate'; branch protection requires that exact name.\n"
        f"{gate_rule}\nFix: restore 'name: CI Gate' on the ci-gate job in .github/workflows/ci.yml."
    )


def test_prepublication_pyodide_jobs_are_independent_and_required() -> None:
    jobs = _workflow("ci.yml")["jobs"]
    install = jobs["pyodide-install"]
    system = jobs["pyodide-system"]
    browser = jobs["browser-example"]
    gate = jobs["ci-gate"]

    assert install["if"] == system["if"] == "needs.route.outputs.pyodide == 'true'"
    assert browser["if"] == "needs.route.outputs.browser_example == 'true'"
    assert any(step.get("run") == "bash scripts/test_pyodide.sh candidate-install" for step in install["steps"])
    assert any(step.get("run") == "bash scripts/test_pyodide.sh candidate-system" for step in system["steps"])
    assert any(step.get("run") == "bash scripts/test_pyodide.sh browser-install" for step in browser["steps"])
    assert {"pyodide-install", "pyodide-system", "browser-example"} <= set(gate["needs"])


def test_documentation_job_runs_contract_tests_without_coverage() -> None:
    workflow = _workflow("ci.yml")
    docs_job = workflow["jobs"]["docs"]
    steps = docs_job["steps"]

    sync_commands = [step["run"] for step in steps if isinstance(step, dict) and "uv sync" in step.get("run", "")]
    contract_commands = [
        step["run"] for step in steps if isinstance(step, dict) and "tests/docs" in step.get("run", "")
    ]

    assert len(sync_commands) == 1
    assert "--group docs --group test" in sync_commands[0]
    assert contract_commands == ["uv run --no-sync pytest tests/docs -q --no-cov"]


LANES_DOC = "docs/src/contributing.md (CI Validation Lanes)"


def _step_commands(workflow_name: str, job_name: str) -> list[str]:
    steps = _workflow(workflow_name)["jobs"][job_name]["steps"]
    return [step["run"] for step in steps if isinstance(step, dict) and "run" in step]


def _step_env_and_commands(workflow_name: str, job_name: str) -> list[tuple[object, str]]:
    steps = _workflow(workflow_name)["jobs"][job_name]["steps"]
    return [(step.get("env"), step["run"]) for step in steps if isinstance(step, dict) and "run" in step]


def test_full_lane_docs_job_runs_every_pr_lane_docs_step() -> None:
    pr_commands = _step_env_and_commands("ci.yml", "docs")
    full_commands = _step_env_and_commands("full-compatibility.yml", "docs")
    missing = [command for command in pr_commands if command not in full_commands]

    assert missing == [], (
        f"full-compatibility.yml docs job lacks (env, run) steps that ci.yml docs runs: {missing}\n"
        f"Rule: the release (Full) lane checks at least what the PR lane checks (see {LANES_DOC}).\n"
        "Fix: copy the missing step, with its env, from the ci.yml docs job into the full-compatibility.yml docs job."
    )


def test_both_lanes_run_the_shared_wheel_smoke_script() -> None:
    expected = '"$RUNNER_TEMP/wandas-core-smoke/bin/python" test_installation.py'
    for workflow_name in ("ci.yml", "full-compatibility.yml"):
        commands = "\n".join(_step_commands(workflow_name, "core-install-smoke"))
        assert expected in commands and "<<" not in commands, (
            f"{workflow_name} core-install-smoke does not run scripts/test_installation.py as its only smoke.\n"
            f"Rule: the PR and Full lanes run one shared wheel smoke script, the one cd.yml runs (see {LANES_DOC}).\n"
            "Fix: put new smoke checks in scripts/test_installation.py and call it from the job; "
            "do not add an inline heredoc."
        )


def test_docs_deploy_uses_the_docs_job_python() -> None:
    pr_python = next(command for command in _step_commands("ci.yml", "docs") if "uv python install" in command)
    deploy_setup = next(
        step
        for step in _workflow("deploy-docs.yml")["jobs"]["deploy"]["steps"]
        if "python-version" in step.get("with", {})
    )
    deploy_version = deploy_setup["with"]["python-version"]

    assert pr_python == f"uv python install {deploy_version}", (
        f"deploy-docs.yml builds docs on Python {deploy_version}, but the ci.yml docs job runs {pr_python!r}.\n"
        f"Rule: the Pages deploy uses the Python the docs jobs validated before merge (see {LANES_DOC}).\n"
        "Fix: set the same version in deploy-docs.yml python-version and in the docs jobs of "
        "ci.yml and full-compatibility.yml."
    )


def test_full_lane_tests_python_310_without_the_lock() -> None:
    with (REPO_ROOT / "pyproject.toml").open("rb") as stream:
        pyproject = tomli.load(stream)
    steps = _workflow("full-compatibility.yml")["jobs"]["python-3-10-test"]["steps"]
    commands = "\n".join(step.get("run", "") for step in steps)

    assert (
        pyproject["project"]["requires-python"] == ">=3.10"
        and pyproject["tool"]["uv"]["environments"] == ["python_version >= '3.11'"]
        and "uv venv --python 3.10" in commands
        and "uv sync" not in commands
        and ".venv/bin/python -m pytest" in commands
    ), (
        "Python 3.10 can no longer be installed, is back in uv.lock, or is not tested by the python-3-10-test job.\n"
        "Rule: Wandas installs on Python 3.10 without official support; uv.lock leaves 3.10 out and "
        f"Full Compatibility tests it with the newest dependencies it can get (see {CI_LANES_DOC}).\n"
        "Fix: restore requires-python and [tool.uv] environments in pyproject.toml and the python-3-10-test job in "
        "full-compatibility.yml, or end Python 3.10 in all of them, the documentation and this test together."
    )


def test_full_lane_preserves_the_compatibility_matrix() -> None:
    workflow = _workflow("full-compatibility.yml")
    native_job = workflow["jobs"]["native-test"]
    matrix = native_job["strategy"]["matrix"]["include"]
    numpy_step = next(step for step in native_job["steps"] if step.get("name") == "NumPy下限をインストール")
    resolver = workflow["jobs"]["resolve-ref"]
    resolver_step = next(step for step in resolver["steps"] if step.get("id") == "resolve")
    resolver_checkout = next(step for step in resolver["steps"] if _is_checkout(step))

    full_matrix_message = (
        "full-compatibility.yml native-test matrix is not Ubuntu and Windows on Python 3.11-3.14 "
        "plus Ubuntu on Python 3.15 (9 entries, one per pair).\n"
        "Rule: Full Compatibility runs Ubuntu and Windows on Python 3.11-3.14 and Ubuntu on 3.15 "
        f"(see {CI_LANES_DOC}).\n"
        "Fix: restore the matrix include list in .github/workflows/full-compatibility.yml, or change the "
        "documented policy and this test together."
    )
    assert len(matrix) == 9, full_matrix_message
    assert {(item["os"], item["python-version"]) for item in matrix} == {
        (os_name, python_version)
        for os_name in ("ubuntu-latest", "windows-latest")
        for python_version in ("3.11", "3.12", "3.13", "3.14")
    } | {("ubuntu-latest", "3.15")}, full_matrix_message
    _assert_hdf5_only_for_python_315(native_job)
    assert sum(item["coverage"] == "true" for item in matrix) == 1
    assert {(item["os"], item["python-version"], item.get("numpy-version")) for item in matrix} >= {
        ("ubuntu-latest", "3.11", "1.26.4"),
        ("ubuntu-latest", "3.12", "1.26.4"),
    }
    assert numpy_step["if"] == "matrix.numpy-version != ''"
    assert numpy_step["env"] == {"NUMPY_VERSION": "${{ matrix.numpy-version }}"}
    assert 'requires("wandas")' in numpy_step["run"]
    assert "target in requirement.specifier" in numpy_step["run"]
    assert "checked-out revision does not declare support" in numpy_step["run"]
    _assert_numpy_floor_resolves_dependencies(native_job, "full-compatibility.yml", "$NUMPY_VERSION")
    assert "if [ -f scripts/minimum_requirements.py ]" in numpy_step["run"], (
        "full-compatibility.yml runs scripts/minimum_requirements.py without checking that it exists, "
        "so the run fails for a ref from before the script was added.\n"
        f"Rule: Full Compatibility can test an older ref (see {CI_LANES_DOC}).\n"
        "Fix: in the 'NumPy下限をインストール' step, run the script only if [ -f scripts/minimum_requirements.py ]."
    )
    assert workflow["on"]["schedule"]
    assert "workflow_dispatch" in workflow["on"]
    assert "workflow_call" in workflow["on"]
    assert workflow["jobs"]["full-gate"]["if"] == "always()"
    assert resolver["outputs"]["resolved_sha"] == "${{ steps.resolve.outputs.resolved_sha }}"
    assert resolver_checkout["with"]["ref"] == "${{ github.sha }}"
    assert resolver_checkout["with"]["fetch-depth"] == "0"
    assert resolver_step["env"]["REQUESTED_REF"] == "${{ inputs.ref || github.sha }}"
    assert "git ls-remote origin" in resolver_step["run"]
    assert "git fetch --no-tags --depth=1 origin" in resolver_step["run"]
    assert "git check-ref-format --allow-onelevel" in resolver_step["run"]
    assert "Resolved SHA:" in resolver_step["run"]
    assert workflow["jobs"]["full-gate"]["needs"] == ["resolve-ref", *FULL_VALIDATION_JOBS], (
        "full-compatibility.yml job full-gate does not wait for exactly resolve-ref and every full validation job.\n"
        "Rule: Full Compatibility covers lint, type checking, docs, core-only wheel smoke, Pyodide, the native "
        f"matrix, and Python 3.10, and full-gate reports them as one result (see {CI_LANES_DOC}).\n"
        "Fix: list resolve-ref and FULL_VALIDATION_JOBS (in that order) under full-gate needs, and keep "
        "FULL_VALIDATION_JOBS in this test in step with the workflow."
    )
    for job_name in FULL_VALIDATION_JOBS:
        assert workflow["jobs"][job_name]["needs"] == "resolve-ref"
        checkout_steps = [step for step in workflow["jobs"][job_name]["steps"] if _is_checkout(step)]
        assert len(checkout_steps) == 1
        checkout_ref = checkout_steps[0]["with"]["ref"]
        assert checkout_ref == "${{ needs['resolve-ref'].outputs.resolved_sha }}"
        assert "inputs.ref" not in checkout_ref
        assert "github.ref" not in checkout_ref


@BASH_GATE_ONLY
def test_full_resolver_rejects_ambiguous_bare_branch_and_tag(tmp_path: Path) -> None:
    remote = tmp_path / "remote.git"
    source = tmp_path / "source"
    clone = tmp_path / "clone"
    output = tmp_path / "github-output"

    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True, text=True)
    subprocess.run(["git", "init", "--initial-branch", "main", str(source)], check=True, capture_output=True, text=True)
    subprocess.run(["git", "-C", str(source), "config", "user.email", "ci@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(source), "config", "user.name", "CI contract test"], check=True)
    (source / "state.txt").write_text("branch\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(source), "add", "state.txt"], check=True)
    subprocess.run(
        ["git", "-C", str(source), "commit", "-m", "branch target"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(["git", "-C", str(source), "remote", "add", "origin", str(remote)], check=True)
    subprocess.run(
        ["git", "-C", str(source), "push", "origin", "HEAD:refs/heads/collision"],
        check=True,
        capture_output=True,
        text=True,
    )
    (source / "state.txt").write_text("tag\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(source), "commit", "-am", "tag target"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(["git", "-C", str(source), "tag", "collision"], check=True)
    subprocess.run(
        ["git", "-C", str(source), "push", "origin", "refs/tags/collision"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(source), "push", "origin", "HEAD:refs/heads/nested/refs/heads/missing"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(["git", "clone", str(remote), str(clone)], check=True, capture_output=True, text=True)

    result = subprocess.run(
        ["bash"],
        input=_resolver_script(),
        cwd=clone,
        text=True,
        capture_output=True,
        check=False,
        env={**os.environ, "REQUESTED_REF": "collision", "GITHUB_OUTPUT": str(output)},
    )

    assert result.returncode != 0
    assert "ambiguous" in result.stderr.lower()

    glob_result = subprocess.run(
        ["bash"],
        input=_resolver_script(),
        cwd=clone,
        text=True,
        capture_output=True,
        check=False,
        env={**os.environ, "REQUESTED_REF": "collision*", "GITHUB_OUTPUT": str(output)},
    )

    assert glob_result.returncode != 0
    assert "valid literal" in glob_result.stderr.lower()

    suffix_result = subprocess.run(
        ["bash"],
        input=_resolver_script(),
        cwd=clone,
        text=True,
        capture_output=True,
        check=False,
        env={**os.environ, "REQUESTED_REF": "missing", "GITHUB_OUTPUT": str(output)},
    )

    assert suffix_result.returncode != 0
    assert "missing or ambiguous" in suffix_result.stderr.lower()


def test_release_publish_waits_for_full_compatibility() -> None:
    workflow = _workflow("cd.yml")
    full_job = workflow["jobs"]["full-compatibility"]
    build_job = workflow["jobs"]["build"]
    installation_job = workflow["jobs"]["test-installation"]
    publish_job = workflow["jobs"]["publish-to-pypi"]
    pyodide_verify_job = workflow["jobs"]["verify-pypi-pyodide"]
    github_release_job = workflow["jobs"]["github-release"]

    assert full_job["uses"] == "./.github/workflows/full-compatibility.yml"
    assert full_job["with"]["ref"] == "${{ github.sha }}"
    assert build_job["needs"] == "full-compatibility"
    assert "full-compatibility" in publish_job["needs"]
    build_checkout = [step for step in build_job["steps"] if _is_checkout(step)]
    assert len(build_checkout) == 1
    assert build_checkout[0]["with"]["ref"] == "${{ github.sha }}"
    installation_checkout = [step for step in installation_job["steps"] if _is_checkout(step)]
    assert len(installation_checkout) == 1
    assert installation_checkout[0]["with"]["ref"] == "${{ github.sha }}"
    assert installation_job["needs"] == "build"
    assert pyodide_verify_job["needs"] == "publish-to-pypi"
    assert "verify-pypi-pyodide" in github_release_job["needs"]
    pyodide_verify_step = next(
        step for step in pyodide_verify_job["steps"] if "test_pyodide.sh published" in step.get("run", "")
    )
    assert '"${GITHUB_REF_NAME#v}"' in pyodide_verify_step["run"]


@pytest.mark.parametrize(
    ("resolve_result", "resolved_sha"),
    [("failure", ""), ("success", ""), ("success", "not-a-sha")],
)
@BASH_GATE_ONLY
def test_full_gate_rejects_resolver_failure_or_invalid_sha(resolve_result: str, resolved_sha: str) -> None:
    result = _run_full_gate(resolve_result=resolve_result, resolved_sha=resolved_sha)

    assert result.returncode != 0
    assert "resolver" in result.stderr.lower()


@BASH_GATE_ONLY
def test_ci_gate_rejects_route_failure() -> None:
    result = _run_gate(route_result="failure")

    assert result.returncode != 0
    assert "routing job" in result.stderr


@pytest.mark.parametrize("output_name", REQUIRED_OUTPUT_NAMES)
@BASH_GATE_ONLY
def test_ci_gate_rejects_missing_required_outputs(output_name: str) -> None:
    result = _run_gate(omit_required=output_name)

    assert result.returncode != 0
    assert "Invalid CI routing outputs" in result.stderr


@pytest.mark.parametrize("output_name", REQUIRED_OUTPUT_NAMES)
@pytest.mark.parametrize("invalid_value", ["", "TRUE", "unexpected"])
@BASH_GATE_ONLY
def test_ci_gate_rejects_missing_or_invalid_required_outputs(output_name: str, invalid_value: str) -> None:
    result = _run_gate(required={output_name: invalid_value})

    assert result.returncode != 0
    assert "Invalid CI routing outputs" in result.stderr


@pytest.mark.parametrize(
    ("required_name", "result_name"),
    list(zip(REQUIRED_OUTPUT_NAMES, RESULT_NAMES, strict=True)),
)
@pytest.mark.parametrize("job_result", ["failure", "cancelled", "skipped"])
@BASH_GATE_ONLY
def test_ci_gate_rejects_non_success_for_required_jobs(
    required_name: str,
    result_name: str,
    job_result: str,
) -> None:
    result = _run_gate(required={required_name: "true"}, results={result_name: job_result})

    assert result.returncode != 0
    assert "Selected CI checks did not succeed" in result.stderr


@BASH_GATE_ONLY
def test_ci_gate_accepts_successful_candidate_install_and_system_tests() -> None:
    result = _run_gate(
        required={"PYODIDE_REQUIRED": "true"},
        results={"PYODIDE_INSTALL_RESULT": "success", "PYODIDE_SYSTEM_RESULT": "success"},
    )
    assert result.returncode == 0


@BASH_GATE_ONLY
def test_ci_gate_rejects_failed_candidate_system_test() -> None:
    result = _run_gate(required={"PYODIDE_REQUIRED": "true"}, results={"PYODIDE_SYSTEM_RESULT": "failure"})
    assert result.returncode != 0
    assert "pyodide-system:failure" in result.stderr


@BASH_GATE_ONLY
def test_ci_gate_accepts_intentionally_skipped_non_required_jobs() -> None:
    result = _run_gate()

    assert result.returncode == 0
    assert "intentionally skipped checks are accepted" in result.stdout


@pytest.mark.parametrize(
    "workflow_name", ["ci.yml", "full-compatibility.yml", "deploy-docs.yml", "operation-benchmark.yml"]
)
def test_dependency_syncs_fail_on_lockfile_drift(workflow_name: str) -> None:
    workflow = _workflow(workflow_name)
    sync_commands = [
        step["run"]
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if isinstance(step, dict) and "uv sync" in step.get("run", "")
    ]

    assert sync_commands
    unlocked = [command for command in sync_commands if "--locked" not in command]
    assert not unlocked, (
        f"{workflow_name} runs 'uv sync' without --locked: {unlocked}.\n"
        "Rule: CI installs exactly what uv.lock records, so lockfile drift fails CI instead of being re-resolved "
        f"(see {CI_LANES_DOC}).\n"
        f"Fix: add --locked to these uv sync commands in .github/workflows/{workflow_name}."
    )


def test_release_installation_test_imports_the_wheel_outside_the_checkout() -> None:
    steps = _workflow("cd.yml")["jobs"]["test-installation"]["steps"]
    commands = "\n".join(step.get("run", "") for step in steps if isinstance(step, dict))

    assert "uv run" not in commands
    assert 'cd "$RUNNER_TEMP"' in commands
    assert '"$RUNNER_TEMP/test-install-env/bin/python" test_installation.py' in commands


def test_package_ships_the_typing_marker() -> None:
    assert (REPO_ROOT / "wandas" / "py.typed").is_file()


def _assert_hdf5_only_for_python_315(native_job: dict[str, Any]) -> None:
    """h5py has no cp315 wheel, so only the Python 3.15 job builds it against system HDF5."""
    matrix = native_job["strategy"]["matrix"]["include"]
    message = (
        "native-test does not install system HDF5 for exactly the Python 3.15 job before syncing.\n"
        f"Rule: h5py publishes no Python 3.15 wheel, so that job builds it against libhdf5-dev (see {CI_LANES_DOC}).\n"
        "Fix: give the 3.15 matrix entry 'hdf5-from-source: true' and keep the HDF5 step before the uv sync step."
    )
    flagged = {item["python-version"] for item in matrix if str(item.get("hdf5-from-source", "")).lower() == "true"}
    assert flagged == {"3.15"}, message
    names = [step.get("name", "") for step in native_job["steps"]]
    hdf5_index = next((i for i, name in enumerate(names) if name.startswith("HDF5")), None)
    sync_index = names.index("依存関係をインストール")
    assert hdf5_index is not None and hdf5_index < sync_index, message
    hdf5_step = native_job["steps"][hdf5_index]
    assert hdf5_step["if"] == "matrix.hdf5-from-source == true", message
    assert "libhdf5-dev" in hdf5_step["run"] and "HDF5_DIR=" in hdf5_step["run"], message
