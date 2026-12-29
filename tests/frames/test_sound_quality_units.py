"""Sound-quality metrics warn for channels that are not in pascal."""

import warnings
from typing import Any

import numpy as np
import pytest

import wandas as wd

pytest.importorskip("mosqito")

_METRICS = ["loudness_zwtv", "loudness_zwst", "roughness_dw", "roughness_dw_spec", "sharpness_din", "sharpness_din_st"]


def _tone(*units: str) -> wd.ChannelFrame:
    time = np.arange(24_000) / 48_000
    tone = 0.5 * np.sin(2 * np.pi * 1_000 * time)
    return wd.from_numpy(np.tile(tone, (len(units), 1)), 48_000, ch_units=list(units))


@pytest.mark.parametrize("metric", _METRICS)
@pytest.mark.parametrize("unit", ["FS", "", "m/s^2"])
def test_another_unit_warns_once_at_the_caller(metric: str, unit: str) -> None:
    with pytest.warns(UserWarning, match=rf"{metric} takes .* in Pa.*with_calibration\(.*unit=\"Pa\"") as caught:
        getattr(_tone(unit), metric)()

    assert [item.filename for item in caught] == [__file__]


@pytest.mark.parametrize("metric", _METRICS)
def test_pascal_does_not_warn(metric: str) -> None:
    frame: Any = _tone("Pa")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        getattr(frame, metric)()


def test_only_the_channels_in_another_unit_are_named() -> None:
    with pytest.warns(UserWarning, match=r"for 'ch1' \[FS\];"):
        _tone("Pa", "FS").loudness_zwtv()


@pytest.mark.parametrize("metric", ["loudness_zwtv", "roughness_dw", "roughness_dw_spec", "sharpness_din"])
def test_replaying_a_released_v1_recipe_warns_too(metric: str) -> None:
    with pytest.warns(UserWarning, match=f"{metric} takes") as caught:
        getattr(_tone("FS"), f"_{metric}_recipe_v1")()

    assert len(caught) == 1


def test_the_advised_calibration_stops_the_warning() -> None:
    frame = _tone("FS").with_calibration([wd.ChannelCalibration(2.0, unit="Pa")])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame.loudness_zwtv()
