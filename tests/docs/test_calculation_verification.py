"""Check every row of the calculation verification page, so a value outside its tolerance fails CI."""

import re
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from scripts import calculation_verification as verification
from wandas.processing import filters, temporal, weighting

REPO_ROOT = Path(__file__).resolve().parents[2]
PAGE = REPO_ROOT / "docs" / "src" / "explanation" / "calculation-verification.md"


@pytest.fixture(autouse=True)
def _phonometry_only_where_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    # Only the docs group installs phonometry; the docs job runs this file with it.
    if find_spec("phonometry") is None:
        monkeypatch.setattr(verification, "HAS_PHONOMETRY_SUPPORT", False)


@pytest.mark.parametrize("section", verification.SECTIONS)
def test_every_value_is_inside_its_tolerance(section: str) -> None:
    assert "| wandas |" in verification.render(section)


def test_page_shows_every_section() -> None:
    shown = re.findall(r'verification\.render\("([^"]+)"\)', PAGE.read_text(encoding="utf-8"))
    assert shown == list(verification.SECTIONS), (
        "The page does not show the sections that the script computes.\n"
        "Rule: every computed section is on the page (see docs/src/explanation/calculation-verification.md).\n"
        "Fix: add or remove the render() block on the page, or the entry in SECTIONS."
    )


@pytest.mark.parametrize("section", ["a-weighting", "laeq"])
def test_filter_from_before_617_fails(section: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def old_filter(fs: float, curve: str, *, bilinear: bool = False) -> np.ndarray:
        return weighting._bilinear_weighting_sos(fs, curve)

    for module in (filters, temporal, weighting):
        monkeypatch.setattr(module, "_weighting_sos", old_filter)

    with pytest.raises(verification.VerificationError, match="outside its tolerance"):
        verification.render(section)


@pytest.mark.parametrize("actual", [1.1, 0.9, float("nan")])
def test_value_outside_its_tolerance_is_not_rendered(actual: float, monkeypatch: pytest.MonkeyPatch) -> None:
    row = verification.Row("changed", 1.0, actual, -0.05, 0.05)
    group = verification.Group(verification.CLOSED_FORM, ("", ""), (row,))
    monkeypatch.setitem(verification.SECTIONS, "fft", lambda: [group])

    with pytest.raises(verification.VerificationError, match="changed: expected 1.0"):
        verification.render("fft")
