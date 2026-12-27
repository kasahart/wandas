"""Tests of the boundary between MoSQITo and what wandas corrects around it.

The tests of the corrections run MoSQITo itself and check that it still has the
problem. When one fails after a MoSQITo update, the correction it names is no
longer needed.
"""

import re
from pathlib import Path

import mosqito.sq_metrics
import numpy as np
import pytest

import wandas
from wandas.processing import _mosqito_metrics
from wandas.utils.types import NDArrayReal

_SR = 48000
_DOC = "wandas/processing/_mosqito_metrics.py"


def _tone(sampling_rate: int = _SR, level_db: float = 60.0, seconds: float = 0.5) -> NDArrayReal:
    t = np.arange(int(sampling_rate * seconds)) / sampling_rate
    return 2e-5 * 10 ** (level_db / 20) * np.sqrt(2) * np.sin(2 * np.pi * 1000 * t)


def _no_longer_needed(correction: str) -> str:
    return (
        f"MoSQITo no longer has the problem that {correction} corrects.\n"
        f"Rule: wandas corrects only what MoSQITo gets wrong (see {_DOC})\n"
        f"Fix: remove {correction} from {_DOC}, and this test"
    )


def test_only_one_module_calls_the_sound_quality_metrics() -> None:
    package = Path(wandas.__file__).parent
    allowed = {package / "processing/_mosqito_metrics.py", package / "utils/optional_imports.py"}
    callers = [
        str(path.relative_to(package))
        for path in package.rglob("*.py")
        if path not in allowed and re.search("mosqito.*sq_metric", path.read_text(encoding="utf-8"))
    ]

    assert not callers, (
        f"{callers} use MoSQITo's sound-quality metrics directly.\n"
        f"Rule: only one module calls them, so that MoSQITo and wandas's corrections stay apart (see {_DOC})\n"
        f"Fix: call the metric through {_DOC}"
    )


@pytest.mark.parametrize(
    ("metric", "kwargs", "mosqito_name", "mosqito_kwargs"),
    [
        ("loudness_zwtv", {"field_type": "free"}, "loudness_zwtv", {"field_type": "free"}),
        ("loudness_zwst", {"field_type": "free"}, "loudness_zwst", {"field_type": "free"}),
        ("roughness_dw", {"window": 9600, "hop": 2400}, "roughness_dw", {"overlap": 0}),
        (
            "sharpness_din_tv",
            {"weighting": "din", "field_type": "free"},
            "sharpness_din_tv",
            {"weighting": "din", "field_type": "free", "skip": 0},
        ),
        (
            "sharpness_din_st",
            {"weighting": "din", "field_type": "free"},
            "sharpness_din_st",
            {"weighting": "din", "field_type": "free"},
        ),
    ],
)
def test_run_keeps_what_mosqito_was_given_and_what_it_returned(
    metric: str, kwargs: dict[str, object], mosqito_name: str, mosqito_kwargs: dict[str, object]
) -> None:
    run = getattr(_mosqito_metrics, metric)(_tone(), _SR, **kwargs)

    direct = getattr(mosqito.sq_metrics, mosqito_name)(run.passed, run.passed_rate, **mosqito_kwargs)

    returned = run.returned if isinstance(run.returned, tuple) else (run.returned,)
    expected = direct if isinstance(direct, tuple) else (direct,)
    assert len(returned) == len(expected)
    for got, want in zip(returned, expected, strict=True):
        np.testing.assert_array_equal(got, want)


def test_mosqito_still_needs_the_windows_cut_for_it() -> None:
    signal = _tone(seconds=1.0)
    overlap = 0.75
    window = int(0.2 * _SR)
    hop = window // 4

    values = mosqito.sq_metrics.roughness_dw(signal, _SR, overlap=overlap)[0]

    assert len(values) != (signal.size - window) // hop + 1, _no_longer_needed("lay_windows_end_to_end")


@pytest.mark.parametrize("sampling_rate", [51200, 96000])
def test_time_varying_metrics_above_48k_equal_resampling_first(sampling_rate: int) -> None:
    frame = wandas.ChannelFrame.from_numpy(_tone(sampling_rate)[np.newaxis], sampling_rate=sampling_rate)
    resampled = frame.resampling(48000)

    for got, want in (
        (frame.loudness_zwtv(), resampled.loudness_zwtv()),
        (frame.sharpness_din(), resampled.sharpness_din()),
    ):
        np.testing.assert_array_equal(got.data, want.data)
        assert got.sampling_rate == want.sampling_rate


def test_loudness_above_48k_equals_the_same_sound_recorded_at_48k() -> None:
    at_96k = _mosqito_metrics.loudness_zwtv(_tone(96000), 96000, field_type="free").result
    at_48k = _mosqito_metrics.loudness_zwtv(_tone(48000), 48000, field_type="free").result

    # Resampling smooths the abrupt start and end of the tone; compare between them.
    np.testing.assert_allclose(at_96k[100:-10], at_48k[100:-10], rtol=1e-3)


@pytest.mark.parametrize("sampling_rate", [44100, 48000])
def test_rates_up_to_48k_reach_mosqito_unchanged(sampling_rate: int) -> None:
    signal = _tone(sampling_rate)

    run = _mosqito_metrics.loudness_zwtv(signal, sampling_rate, field_type="free")

    assert run.passed is signal
    assert run.passed_rate == sampling_rate


def test_mosqito_still_needs_the_rate_lowered_for_it() -> None:
    try:
        mosqito.sq_metrics.loudness_zwtv(_tone(96000), 96000)
    except ValueError:
        return
    pytest.fail(_no_longer_needed("lower_rate_to_48k"))
