"""Tests for the lightweight public documentation checks."""

import pytest

from scripts import check_public_docstrings
from scripts.check_public_docstrings import (
    check_docstring_examples,
    check_public_exports,
    known_example_names,
    unknown_example_calls,
)


def test_public_exports_are_importable_and_documented() -> None:
    """Every declared public export has a usable runtime docstring."""
    assert check_public_exports() == []


def test_docstring_examples_call_methods_that_exist() -> None:
    """Every ``x.method(...)`` in a ``>>>`` example names a method of some class."""
    errors = check_docstring_examples()
    assert not errors, (
        "\n".join(errors) + "\nRule: docstring examples call only methods that exist (see docs/src/contributing.md)."
        "\nFix: correct the call in the docstring, for example wd.read(...) or frame.noct_spectrum(...)."
    )


def test_example_check_finds_a_method_that_was_removed() -> None:
    docstring = """
    >>> signal = ChannelFrame.from_wav("audio.wav")
    >>> bands = signal.fft().noct(n=3)
    >>> first = signal.head()
    >>> ax = wd.read("audio.wav").noct_spectrum(n=3).plot()
    >>> ax.set_title("Bands")
    >>> peak = np.max(bands.data.max())
    """
    assert unknown_example_calls(docstring, known_example_names()) == [
        "ChannelFrame.from_wav",
        "signal.fft().noct",
        "signal.head",
    ]


def test_example_that_does_not_parse_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> None:
        """
        >>> for channel in frame:
        >>>     print(channel)
        """

    monkeypatch.setattr(check_public_docstrings, "_documented_objects", lambda: iter([("wandas.broken", broken)]))
    assert [error.split(": ")[:2] for error in check_docstring_examples()] == [
        ["wandas.broken", "the example does not parse"]
    ]
