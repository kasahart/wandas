"""Plots accept Matplotlib's short names and name the arguments they ignore."""

import warnings
from collections.abc import Iterator
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest

import wandas as wd


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    yield
    plt.close("all")


@pytest.fixture
def frame() -> Any:
    return wd.from_numpy(np.random.default_rng(0).normal(size=(2, 4_096)), 8_000)


@pytest.mark.parametrize(
    ("short", "value", "getter"),
    [
        ("lw", 5, "get_linewidth"),
        ("c", "red", "get_color"),
        ("ls", "--", "get_linestyle"),
        ("ms", 3, "get_markersize"),
        ("mfc", "red", "get_markerfacecolor"),
        ("mec", "red", "get_markeredgecolor"),
        ("mew", 2, "get_markeredgewidth"),
        ("aa", False, "get_antialiased"),
        ("ds", "steps", "get_drawstyle"),
    ],
)
@pytest.mark.parametrize("overlay", [True, False])
def test_short_line_names_work(frame: Any, short: str, value: Any, getter: str, overlay: bool) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="plot arguments")
        plotted = frame.plot(overlay=overlay, **{short: value})

    axes = [plotted] if overlay else list(plotted)
    assert [getattr(line, getter)() for ax in axes for line in ax.lines] == [value, value]


def test_a_short_and_a_long_name_together_are_refused(frame: Any) -> None:
    with pytest.raises(TypeError, match="aliases of one another"):
        frame.plot(overlay=True, lw=5, linewidth=2)


@pytest.mark.parametrize(
    "make",
    [
        lambda frame, **names: frame.plot(**names),
        lambda frame, **names: frame.fft().plot(**names),
        lambda frame, **names: frame.fft().plot("matrix", **names),
        lambda frame, **names: frame.stft().plot(**names),
        lambda frame, **names: frame.coherence().plot(**names),
        lambda frame, **names: frame.cross_correlation().plot(**names),
        lambda frame, **names: frame.describe(is_close=False, **names),
        lambda frame, **names: frame.plot("describe", **names),
    ],
    ids=["waveform", "frequency", "matrix", "spectrogram", "coherence", "lag", "describe", "plot-describe"],
)
def test_a_misspelled_name_warns_once_at_the_caller(frame: Any, make: Any) -> None:
    with pytest.warns(UserWarning) as caught:
        make(frame, xlmi=(0, 1))

    named = [item for item in caught if "'xlmi'" in str(item.message)]
    assert [item.filename for item in named] == [__file__]


def test_short_image_names_work(frame: Any) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="plot arguments")
        axes = list(frame.stft().plot(aa=True))

    assert axes[0].collections[0].get_antialiased()


def test_axes_names_do_not_warn(frame: Any) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="plot arguments")
        ax = frame.plot(overlay=True, xlim=(0, 0.1), yscale="symlog", lw=2)

    assert ax.get_yscale() == "symlog"
