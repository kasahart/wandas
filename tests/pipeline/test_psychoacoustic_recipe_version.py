"""Recipe compatibility for the psychoacoustic result units (#652) and the rate above 48 kHz (#775)."""

from __future__ import annotations

from typing import Any

import dask.array as da
import numpy as np
import pytest
from scipy import signal

from tests.frame_helpers import channel_first_values
from wandas.core.metadata import ChannelCalibration, ChannelMetadata
from wandas.frames.channel import ChannelFrame
from wandas.pipeline import RecipePlan, default_recipe_registry

pytest.importorskip("mosqito")

_SAMPLING_RATE = 48_000.0


def _source() -> ChannelFrame:
    times = np.arange(int(_SAMPLING_RATE * 0.5)) / _SAMPLING_RATE
    values = np.vstack([0.2 * np.sin(2 * np.pi * 1000.0 * times), 0.1 * np.sin(2 * np.pi * 500.0 * times)])
    return ChannelFrame(
        da.from_array(values, chunks=(1, -1)),
        sampling_rate=_SAMPLING_RATE,
        channel_metadata=[
            ChannelMetadata(label="mic0", calibration=ChannelCalibration(factor=2.0, unit="Pa", ref=2e-5)),
            ChannelMetadata(label="mic1", calibration=ChannelCalibration(factor=1.0, unit="Pa", ref=2e-5)),
        ],
    )


def _payload(operation: str, version: int, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "wandas.recipe",
        "version": 3,
        "inputs": [{"id": "input-0", "name": "signal", "kind": "frame"}],
        "nodes": [
            {
                "id": "node-0",
                "operation": operation,
                "version": version,
                "inputs": ["input-0"],
                "params": {"$type": "map", "entries": [[key, value] for key, value in sorted(params.items())]},
            }
        ],
        "output": "node-0",
    }


# (method, Recipe params, unit of the result, version of a current call)
_CASES = [
    pytest.param("loudness_zwtv", {"field_type": "free"}, "sone", 4, id="loudness_zwtv"),
    pytest.param("roughness_dw", {"overlap": 0.5}, "asper", 2, id="roughness_dw"),
    pytest.param("roughness_dw_spec", {"overlap": 0.5}, "asper/Bark", 2, id="roughness_dw_spec"),
    pytest.param("sharpness_din", {"weighting": "din", "field_type": "free"}, "acum", 4, id="sharpness_din"),
]


@pytest.mark.parametrize(("method", "params", "unit", "version"), _CASES)
def test_result_carries_the_metric_unit_and_released_payload_keeps_the_input_unit(
    method: str,
    params: dict[str, Any],
    unit: str,
    version: int,
) -> None:
    """The current call records its version with the metric unit; version 1 replays the input unit."""
    source = _source()
    operation_id = f"wandas.audio.{method}"

    current = getattr(source, method)(**params)
    assert [(channel.unit, channel.ref) for channel in current.channels] == [(unit, 1.0), (unit, 1.0)]
    assert [channel.calibration.level for channel in current.channels] == ["none", "none"]
    assert current.operation_history[-1]["version"] == version
    current_replayed = RecipePlan.from_frame(current, input_names=("signal",)).apply({"signal": source})
    assert [channel.unit for channel in current_replayed.channels] == [unit, unit]
    np.testing.assert_allclose(channel_first_values(current_replayed), channel_first_values(current))

    assert default_recipe_registry().require(operation_id, 1).version == 1
    replayed = RecipePlan.from_dict(_payload(operation_id, 1, params)).apply({"signal": source})
    assert [(channel.unit, channel.ref) for channel in replayed.channels] == [("Pa", 2e-5), ("Pa", 2e-5)]
    assert [channel.calibration.level for channel in replayed.channels] == ["amplitude", "amplitude"]
    assert replayed.operation_history == [{"operation": operation_id, "version": 1, "params": params}]
    assert replayed.labels == current.labels
    # Only the unit metadata differs between the versions.
    np.testing.assert_array_equal(channel_first_values(replayed), channel_first_values(current))


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    ("method", "params"),
    [("loudness_zwtv", {"field_type": "free"}), ("sharpness_din", {"weighting": "din", "field_type": "free"})],
)
def test_released_versions_lower_the_rate_with_the_filter_they_were_saved_with(
    method: str, params: dict[str, Any], version: int
) -> None:
    """Above 48 kHz, versions 1 and 2 use SciPy's default filter and version 4 that of ``resampling()``."""
    samples = 0.2 * np.random.default_rng(0).normal(size=(1, 48_000))
    pascal = ChannelMetadata(label="mic", calibration=ChannelCalibration(factor=1.0, unit="Pa", ref=2e-5))

    def frame(values: Any, rate: float) -> ChannelFrame:
        return ChannelFrame(da.from_array(values, chunks=(1, -1)), sampling_rate=rate, channel_metadata=[pascal])

    source = frame(samples, 96_000.0)
    operation_id = f"wandas.audio.{method}"
    replayed = RecipePlan.from_dict(_payload(operation_id, version, params)).apply({"signal": source})
    released = getattr(frame(signal.resample_poly(samples, 1, 2, axis=-1), 48_000.0), method)(**params)
    np.testing.assert_array_equal(channel_first_values(replayed), channel_first_values(released))
    assert replayed.channels[0].unit == ("Pa" if version == 1 else released.channels[0].unit)
    assert replayed.operation_history[-1]["version"] == version

    current = getattr(source, method)(**params)
    lowered = getattr(source.resampling(48_000), method)(**params)
    np.testing.assert_array_equal(channel_first_values(current), channel_first_values(lowered))
    assert not np.array_equal(channel_first_values(current), channel_first_values(replayed))


@pytest.mark.parametrize(
    ("method", "params"),
    [("loudness_zwtv", {"field_type": "free"}), ("sharpness_din", {"weighting": "din", "field_type": "free"})],
)
def test_released_v3_lowers_the_rate_with_the_ratio_of_resampling_v2(method: str, params: dict[str, Any]) -> None:
    """A measured rate above 48 kHz: version 4 takes the ratio to 8 significant digits (#805)."""
    samples = 0.2 * np.random.default_rng(0).normal(size=(1, 24_000))
    pascal = ChannelMetadata(label="mic", calibration=ChannelCalibration(factor=1.0, unit="Pa", ref=2e-5))
    source = ChannelFrame(da.from_array(samples, chunks=(1, -1)), sampling_rate=96_000.5, channel_metadata=[pascal])
    operation_id = f"wandas.audio.{method}"

    replayed = RecipePlan.from_dict(_payload(operation_id, 3, params)).apply({"signal": source})
    lowered = RecipePlan.from_dict(_payload("wandas.audio.resampling", 2, {"target_sr": 48_000})).apply(
        {"signal": source}
    )
    expected = getattr(lowered, method)(**params)
    np.testing.assert_array_equal(channel_first_values(replayed), channel_first_values(expected))
    assert replayed.channels[0].unit == expected.channels[0].unit
    assert replayed.operation_history[-1]["version"] == 3
