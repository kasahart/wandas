"""Whole Recipes written by released versions load, and give the values that release produced.

``scripts/add_released_recipes.py`` saved them by running each release from PyPI on the fixed input
``released_recipes/input.npy``. Loading and giving the same value are tested separately.
"""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.add_released_recipes import RELEASED, ROUTES, describe_result, read_input
from wandas.pipeline import RecipePlan

ROOT = Path(__file__).resolve().parents[2]
DOC = "docs/src/contributing.md"
POLICY = "docs/src/explanation/public-api-stability.md"

# Largest accepted difference. The recorded numbers come from other NumPy and SciPy builds, so the last digits differ.
DB_TOLERANCE = 1e-6  # dB, for results that are levels
RELATIVE_TOLERANCE = 1e-9  # of the largest value of the channel, for the others

RECIPES = [
    pytest.param(path, id=f"{path.parent.name}-{path.name.removesuffix('.recipe.json')}")
    for path in sorted(RELEASED.glob("v*/*.recipe.json"))
]


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.removeprefix("v").split("."))


def _replay(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        plan = RecipePlan.load(path)
    except Exception:
        pytest.skip("The Recipe does not load; see test_released_recipe_loads.")
    if "octave" in path.name:
        pytest.importorskip("mosqito")
    return describe_result(plan.apply(read_input()))


def _recorded(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    route = path.name.removesuffix(".recipe.json")
    state = json.loads((path.parent / "results.json").read_text(encoding="utf-8"))["results"][route]
    with np.load(path.parent / "results.npz") as results:
        return {name: results[f"{route}.{name}"] for name in ("values", "axis")}, state


def _fix(path: Path) -> str:
    return (
        f"Rule: what a release saved in {RELEASED.relative_to(ROOT).as_posix()} is never edited to pass (see {DOC}).\n"
        "Fix: give the changed operation a new version and keep the replay of the released one. If the change is "
        "meant to reach saved Recipes, record it and ask the maintainer first."
    )


@pytest.mark.parametrize("path", RECIPES)
def test_released_recipe_loads(path: Path) -> None:
    try:
        RecipePlan.load(path)
    except Exception as error:
        pytest.fail(f"A Recipe saved by Wandas {path.parent.name} no longer loads: {error}\n{_fix(path)}")


@pytest.mark.parametrize("path", RECIPES)
def test_released_recipe_gives_the_same_values(path: Path) -> None:
    expected, state = _recorded(path)
    arrays, _ = _replay(path)

    np.testing.assert_allclose(arrays["axis"], expected["axis"], rtol=1e-12, err_msg=_fix(path))
    assert arrays["values"].dtype == expected["values"].dtype, _fix(path)
    assert arrays["values"].shape == expected["values"].shape, _fix(path)
    # Per channel: the two channels have different units and sizes.
    difference = np.abs(arrays["values"] - expected["values"]).max(axis=-1)
    is_level = all(unit.startswith("dB") for unit in state["units"])
    tolerance = DB_TOLERANCE if is_level else RELATIVE_TOLERANCE * np.abs(expected["values"]).max(axis=-1)
    assert np.all(difference <= tolerance), (
        f"{path.name} saved by Wandas {path.parent.name} gives other values: "
        f"largest difference per channel {difference}, accepted {tolerance}.\n{_fix(path)}"
    )


@pytest.mark.parametrize("path", RECIPES)
def test_released_recipe_gives_the_same_frame_type_and_units(path: Path) -> None:
    _, expected = _recorded(path)
    _, state = _replay(path)
    assert {name: state[name] for name in expected} == expected, _fix(path)


def test_the_policy_promises_what_is_replayed() -> None:
    """The 12-month promise lists each saved route, from the first release it was saved with."""
    rows = re.findall(r"^\| `(\w+)` \|.*\| (\d+\.\d+\.\d+) or later", (ROOT / POLICY).read_text(encoding="utf-8"), re.M)
    promised = {route: _version(release) for route, release in rows}
    replayed: dict[str, tuple[int, ...]] = {}
    for path in RELEASED.glob("v*/*.recipe.json"):
        route, release = path.name.removesuffix(".recipe.json"), _version(path.parent.name)
        replayed[route] = min(release, replayed.get(route, release))
    assert promised == replayed, (
        f"The policy promises {promised}, but the saved Recipes cover {replayed}.\n"
        f"Rule: the 12-month promise covers exactly what the tests replay (see {POLICY}).\n"
        f"Fix: update the table in {POLICY}, or restore the saved release if its 12 months are not over (see {DOC})."
    )


@pytest.mark.parametrize("route", ROUTES)
def test_the_policy_shows_the_replayed_settings(route: str) -> None:
    row = re.search(rf"^\| `{route}` \| (.*?) \|", (ROOT / POLICY).read_text(encoding="utf-8"), re.M)
    source = inspect.getsource(ROUTES[route]).split("_calibrated(x)", 1)[1]
    replayed = re.findall(r"\.(\w+\([^()]*\))", source)
    promised = re.findall(r"`([^`]+)`", row[1]) if row else []
    assert promised == replayed, (
        f"The policy promises {route} as {promised}, but the tests replay {replayed}.\n"
        f"Rule: the 12-month promise covers exactly what the tests replay (see {POLICY}).\n"
        f"Fix: update the table in {POLICY} to match ROUTES in scripts/add_released_recipes.py."
    )


def test_the_recipes_of_the_last_published_release_are_saved() -> None:
    """The newest release note may be of a version that is not on PyPI yet, so the one before it counts."""
    notes = (ROOT / "docs/src/release-notes").glob("v*.md")
    releases = sorted(_version(path.stem) for path in notes if re.fullmatch(r"v\d+\.\d+\.\d+", path.stem))
    previous = releases[-2]
    text = ".".join(str(part) for part in previous)
    assert max(_version(path.name) for path in RELEASED.glob("v*")) >= previous, (
        f"No Recipes written by Wandas {text} are saved in {RELEASED.relative_to(ROOT).as_posix()}.\n"
        f"Rule: the Recipes of a release are saved once it is on PyPI (see {DOC}).\n"
        f"Fix: run `uv run python scripts/add_released_recipes.py {text}` and commit the new directory."
    )
