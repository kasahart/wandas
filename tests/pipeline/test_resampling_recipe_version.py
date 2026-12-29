"""Resampling: the response of the anti-aliasing filter and the replay of released Recipes (#775, #805)."""

from typing import Any

import numpy as np
import pytest
from scipy import signal

import wandas as wd
from wandas.pipeline import RecipePlan

_RATES = [(48_000, 16_000), (96_000, 48_000), (48_000, 44_100)]


def _level_of_resampled_tone(rate: int, target: int, relative_frequency: float) -> float:
    """Level in dB of a full-scale tone at ``relative_frequency`` of the new Nyquist frequency."""
    time = np.arange(rate // 2) / rate
    tone = np.sin(2 * np.pi * relative_frequency * target / 2 * time)
    values = np.asarray(wd.from_numpy(tone, rate).resampling(target).data)
    middle = values[len(values) // 4 : -len(values) // 4]
    return float(10 * np.log10(2 * np.mean(middle**2)))


@pytest.mark.parametrize(("rate", "target"), _RATES)
def test_the_passband_is_flat_and_nothing_folds_back(rate: int, target: int) -> None:
    for relative_frequency in (0.05, 0.5, 0.9):
        assert _level_of_resampled_tone(rate, target, relative_frequency) == pytest.approx(0.0, abs=0.1)
    assert _level_of_resampled_tone(rate, target, 0.95) == pytest.approx(-3.3, abs=0.2)
    assert _level_of_resampled_tone(rate, target, 0.98) < -25
    assert _level_of_resampled_tone(rate, target, 1.05) < -80


@pytest.mark.parametrize(("rate", "target"), [*_RATES, (44_100, 48_000)])
def test_the_result_keeps_its_length_and_place_in_time(rate: int, target: int) -> None:
    time = np.arange(rate) / rate
    pulse = np.exp(-(((time - 0.5) / 0.002) ** 2))
    result = wd.from_numpy(pulse, rate).resampling(target)

    assert result.n_samples == target
    np.testing.assert_allclose(result.data, np.exp(-(((result.time - 0.5) / 0.002) ** 2)), atol=1e-4)


def _recipe(version: int, target: float = 16_000) -> dict[str, Any]:
    return {
        "schema": "wandas.recipe",
        "version": 3,
        "inputs": [{"id": "input-0", "name": "signal", "kind": "frame"}],
        "nodes": [
            {
                "id": "node-0",
                "operation": "wandas.audio.resampling",
                "version": version,
                "inputs": ["input-0"],
                "params": {"$type": "map", "entries": [["target_sr", target]]},
            }
        ],
        "output": "node-0",
    }


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_released_v1_replays_the_default_filter_of_scipy(dtype: type[Any]) -> None:
    values = np.random.default_rng(0).normal(size=(2, 4_800)).astype(dtype)
    source = wd.from_numpy(values, 48_000)

    replayed = RecipePlan.from_dict(_recipe(1)).apply({"signal": source})

    np.testing.assert_array_equal(replayed.data, signal.resample_poly(values, 1, 3, axis=-1))
    assert replayed.sampling_rate == 16_000
    assert replayed.operation_history[-1]["version"] == 1


def test_released_v2_replays_the_longer_ratio_and_the_fft() -> None:
    values = np.random.default_rng(0).normal(size=(1, 2_000))
    taps = signal.firwin(2 * 74 * 80_001 + 1, 0.9565 / 80_001, window=("kaiser", 10.0))

    # 8000 to 8000.1 Hz: version 3 takes a simpler ratio.
    source = wd.from_numpy(values, 8_000)
    replayed = RecipePlan.from_dict(_recipe(2, 8_000.1)).apply({"signal": source})
    released = signal.resample_poly(values, 80_001, 80_000, axis=-1, window=taps)
    np.testing.assert_array_equal(np.atleast_2d(replayed.data), released)
    assert replayed.operation_history[-1]["version"] == 2
    assert not np.array_equal(replayed.data, source.resampling(8_000.1).data)

    # A ratio beyond a factor of 1,000,000 went through the FFT.
    replayed = RecipePlan.from_dict(_recipe(2, 8_000.0001)).apply({"signal": source})
    np.testing.assert_array_equal(np.atleast_2d(replayed.data), signal.resample(values, 2_001, axis=-1))


def test_current_calls_record_v3() -> None:
    source = wd.from_numpy(np.random.default_rng(0).normal(size=(2, 4_800)), 48_000)
    result = source.resampling(16_000)

    assert result.operation_history[-1]["version"] == 3
    np.testing.assert_array_equal(RecipePlan.from_dict(_recipe(3)).apply({"signal": source}).data, result.data)
    # Between common rates, both versions give the same values.
    np.testing.assert_array_equal(RecipePlan.from_dict(_recipe(2)).apply({"signal": source}).data, result.data)
