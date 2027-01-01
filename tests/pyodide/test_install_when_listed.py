"""Run scripts/pyodide/install_when_listed.py with an index that lists the version late."""

import asyncio
import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "pyodide" / "install_when_listed.py"
NOT_LISTED = ValueError("Can't find a pure Python 3 wheel for 'wandas==1.2.3'.")


def _install(errors: list[ValueError], wait_seconds: float) -> int:
    """Install from an index that fails with each of ``errors`` first; return the number of calls."""
    install_when_listed = runpy.run_path(str(SCRIPT))["install_when_listed"]
    install_when_listed.__globals__["RETRY_SECONDS"] = 0.0
    calls = 0

    async def install(requirement: str, *, constraints: list[str]) -> None:
        nonlocal calls
        assert (requirement, constraints) == ("wandas==1.2.3", ["xarray==1"])
        calls += 1
        if errors:
            raise errors.pop(0)

    asyncio.run(install_when_listed(install, "wandas==1.2.3", constraints=["xarray==1"], wait_seconds=wait_seconds))
    return calls


def test_waits_until_the_index_lists_the_version() -> None:
    assert _install([NOT_LISTED, NOT_LISTED], wait_seconds=60) == 3


def test_version_that_never_appears_fails() -> None:
    with pytest.raises(ValueError, match="wandas==1.2.3"):
        _install([NOT_LISTED] * 2, wait_seconds=0)


def test_other_failures_are_not_retried() -> None:
    errors = [ValueError("Can't find a pure Python 3 wheel for 'numba'."), NOT_LISTED]

    with pytest.raises(ValueError, match="numba"):
        _install(errors, wait_seconds=60)

    assert errors == [NOT_LISTED]
