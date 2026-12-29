import math
import tracemalloc
from fractions import Fraction
from unittest import mock

import numpy as np
import pytest
from dask.array.core import Array as DaArray
from scipy import signal as scipy_signal

from wandas.processing.base import create_operation, get_operation, register_operation
from wandas.processing.temporal import (
    _LEVEL_FILTER_PREFIX_ATOL_DB,
    FixLength,
    ReSampling,
    RmsTrend,
    SoundLevel,
    Trim,
    _anti_alias_filter,
    _bounded_db_from_log_ratio,
    _exponential_power_from_log_amplitude,
    _exponential_power_log,
    _filter_table_saves_memory,
    _frame_log_rms_from_log_amplitude,
    _frame_rms,
    _frequency_weight_log_amplitude,
    _level_filter_first_unsafe_samples,
    _level_filter_scaled_channels,
    _reference_floor_requires_log_power,
    _requires_scaled_square,
    _resample_with_filter_table,
    _resampling_ratio,
    _scaled_sos_log_amplitude,
    _scaled_sum,
)
from wandas.processing.weighting import a_weighting_db, frequency_weighting
from wandas.utils.dask_helpers import da_from_array
from wandas.utils.types import NDArrayReal

_SR: int = 16000
_RANDOM_FALLBACK_REGRESSION_ATOL_DB = 1e-5
_EXTREME_CALIBRATION_REGRESSION_ATOL_DB = 1e-9


def test_trim_processing_operation_is_deprecated_compatibility_surface() -> None:
    """Direct processing use warns while preserving one-release compatibility."""
    with pytest.warns(DeprecationWarning, match=r"wandas.processing.Trim is deprecated"):
        operation = create_operation("trim", 8, start=0.25, end=0.75)

    assert isinstance(operation, Trim)
    values = da_from_array(np.arange(16).reshape(2, 8), chunks=(1, -1))
    np.testing.assert_array_equal(
        operation.process(values).compute(),
        np.arange(16).reshape(2, 8)[:, 2:6],
    )


@pytest.mark.parametrize(
    ("start", "end"),
    [
        pytest.param(1.25, 1.75, id="start-after-input"),
        pytest.param(0.75, 0.25, id="reverse-range"),
    ],
)
def test_trim_deprecated_compatibility_surface_reports_empty_slice_shape(
    start: float,
    end: float,
) -> None:
    with pytest.warns(DeprecationWarning, match=r"wandas.processing.Trim is deprecated"):
        operation = Trim(8, start=start, end=end)
    values = da_from_array(np.arange(8).reshape(1, 8), chunks=(1, -1))

    assert operation.calculate_output_shape(values.shape) == (1, 0)
    assert operation.process(values).shape == (1, 0)
    np.testing.assert_array_equal(operation.process(values).compute(), np.empty((1, 0), dtype=int))


class TestAWeightingDb:
    """A-weighting dB reference checks."""

    def test_a_weighting_db_is_zero_db_near_1000_hz(self) -> None:
        weights = a_weighting_db(np.array([1000.0]), min_db=None)
        np.testing.assert_allclose(weights, 0.0, atol=0.01)

    def test_a_weighting_db_zero_hz_is_negative_infinity_without_floor(self) -> None:
        weights = a_weighting_db(np.array([0.0]), min_db=None)
        assert np.isneginf(weights[0])

    def test_a_weighting_db_zero_hz_uses_default_floor(self) -> None:
        weights = a_weighting_db(np.array([0.0]))
        np.testing.assert_allclose(weights, -45.0)


def test_bounded_db_from_log_ratio_floors_and_preserves_nonfinite_values() -> None:
    log_ratio = np.array(
        [
            [-np.inf, 0.0, np.nan, np.inf],
            [-np.inf, 400.0 * np.log(10.0), np.nan, np.inf],
        ]
    )

    result = _bounded_db_from_log_ratio(
        log_ratio,
        scale=10.0,
        ratio_floor=1e-20,
    )

    assert result.shape == log_ratio.shape
    np.testing.assert_array_equal(result[:, 0], np.array([-200.0, -200.0]))
    np.testing.assert_allclose(result[:, 1], np.array([0.0, 4000.0]))
    assert np.isnan(result[:, 2]).all()
    assert (result[:, 3] == np.inf).all()


@pytest.mark.parametrize(
    ("values", "accumulation_terms", "expected"),
    [
        pytest.param(np.array([[0.0, 1.0, -2.0]]), 2048, False, id="normal-and-zero"),
        pytest.param(np.array([[1e-200, 1.0], [2.0, 3.0]]), 2048, True, id="mixed-tiny-channel"),
        pytest.param(np.array([[1e200, 1.0], [2.0, 3.0]]), 1, True, id="mixed-huge-channel"),
        pytest.param(np.array([[np.nan]]), 1, True, id="nan"),
        pytest.param(np.array([[np.inf]]), 1, True, id="positive-infinity"),
    ],
)
def test_scaled_square_range_gate_covers_fast_and_stable_domains(
    values: np.ndarray,
    accumulation_terms: int,
    expected: bool,
) -> None:
    assert _requires_scaled_square(values, accumulation_terms=accumulation_terms) is expected


@pytest.mark.parametrize(
    ("accumulation_terms", "minimum_power_scale"),
    [
        pytest.param(3, 1.0 / 3.0, id="rms-mean"),
        pytest.param(
            1,
            1.0 - np.exp(-1.0 / (48000.0 * 0.125)),
            id="exponential-power",
        ),
    ],
)
def test_scaled_square_range_gate_uses_strict_representable_boundaries(
    accumulation_terms: int,
    minimum_power_scale: float,
) -> None:
    min_normal = np.finfo(np.float64).tiny
    lower = np.nextafter(np.sqrt(min_normal / minimum_power_scale), np.inf)
    upper = np.nextafter(np.sqrt(np.finfo(np.float64).max / accumulation_terms), 0.0)

    assert np.isfinite(lower) and lower > 0.0
    assert np.isfinite(upper) and upper > lower
    assert (
        _requires_scaled_square(
            np.array([[lower]]),
            accumulation_terms=accumulation_terms,
            minimum_power_scale=minimum_power_scale,
        )
        is False
    )
    assert (
        _requires_scaled_square(
            np.array([[np.nextafter(lower, 0.0)]]),
            accumulation_terms=accumulation_terms,
            minimum_power_scale=minimum_power_scale,
        )
        is True
    )
    assert (
        _requires_scaled_square(
            np.array([[upper]]),
            accumulation_terms=accumulation_terms,
            minimum_power_scale=minimum_power_scale,
        )
        is False
    )
    assert (
        _requires_scaled_square(
            np.array([[np.nextafter(upper, np.inf)]]),
            accumulation_terms=accumulation_terms,
            minimum_power_scale=minimum_power_scale,
        )
        is True
    )


def test_sound_level_reference_floor_gate_is_conservative_at_float64_underflow() -> None:
    minimum_reference = np.sqrt(np.finfo(np.float64).tiny / 1e-20)

    assert _reference_floor_requires_log_power(np.array([minimum_reference])) is True
    assert _reference_floor_requires_log_power(np.array([minimum_reference / 2.0])) is True
    assert _reference_floor_requires_log_power(np.array([minimum_reference * 2.0])) is False
    assert _reference_floor_requires_log_power(np.array([minimum_reference * 2.0]), np.array([2.0])) is True


def test_level_filter_scaled_channel_detection_is_channel_independent() -> None:
    data = np.array(
        [
            [1e308, -1e-100, 0.0, 1.0, np.nextafter(0.0, 1.0)],
            [0.0, np.nan, np.inf, -np.inf, 0.0],
            [1.0, -2.0, 0.25, 0.0, 4.0],
        ]
    )

    np.testing.assert_array_equal(_level_filter_scaled_channels(data), [True, False, False])
    np.testing.assert_array_equal(_level_filter_first_unsafe_samples(data), [0, -1, -1])
    np.testing.assert_array_equal(_level_filter_scaled_channels(np.empty((0, 4))), np.empty(0, dtype=bool))


def test_level_filter_scaled_channel_detection_uses_exact_power_of_two_boundaries() -> None:
    lower = np.ldexp(1.0, -257)
    upper = np.ldexp(1.0, 256)
    data = np.array(
        [
            [lower, np.nextafter(upper, 0.0)],
            [np.nextafter(lower, 0.0), 1.0],
            [1.0, upper],
        ]
    )

    np.testing.assert_array_equal(_level_filter_scaled_channels(data), [False, True, True])


def test_level_filter_first_unsafe_sample_covers_boundary_positions_per_channel() -> None:
    upper = np.ldexp(1.0, 256)
    data = np.array(
        [
            [upper, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, upper, 1.0, 1.0],
            [1.0, 1.0, 1.0, upper],
        ]
    )

    np.testing.assert_array_equal(_level_filter_first_unsafe_samples(data), [0, -1, 1, 3])


@pytest.mark.parametrize("curve", ["A", "C"])
@pytest.mark.parametrize("sampling_rate", [44_100, 48_000])
@pytest.mark.parametrize("length", [31, 4096])
def test_scaled_sos_state_matches_scipy_on_signed_normal_inputs(
    curve: str,
    sampling_rate: int,
    length: int,
) -> None:
    rng = np.random.default_rng(20260731)
    signal = rng.normal(size=length)
    signal[::7] *= -1.0
    signal[::11] = 0.0
    if length > 2:
        signal[1:3] = (1.0, -1.0)
    sos = frequency_weighting(sampling_rate, curve=curve, output="sos")

    actual = _scaled_sos_log_amplitude(signal, sos)
    expected_linear = scipy_signal.sosfilt(sos, signal)
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.log(np.abs(expected_linear))

    # Direct state rounding stays tightly bounded before the documented dB-level gate.
    # A sample whose output nearly cancels (|y| ~ 2e-5 for 48 kHz A) amplifies
    # rounding of about 4e-13 in the log domain, hence 5e-8.
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=5e-8)


@pytest.mark.parametrize("curve", ["A", "C"])
@pytest.mark.parametrize("sampling_rate", [44_100, 48_000, 96_000])
def test_unsafe_at_zero_fallback_agrees_with_normal_scale_scipy_in_db(
    curve: str,
    sampling_rate: int,
) -> None:
    scale_exponent = 900
    scale = math.ldexp(1.0, scale_exponent)
    log_scale = scale_exponent * math.log(2.0)
    db_scale = 20.0 / math.log(10.0)
    sos = frequency_weighting(sampling_rate, curve=curve, output="sos")
    maximum_error_db = 0.0

    for seed in range(30):
        normal_scale = np.random.default_rng(20260731 + seed).normal(size=1024)
        exceptional = (normal_scale * scale).reshape(1, -1)
        first_unsafe_samples = _level_filter_first_unsafe_samples(exceptional)
        actual_log_amplitude = _frequency_weight_log_amplitude(
            exceptional,
            sampling_rate,
            curve=curve,
            first_unsafe_samples=first_unsafe_samples,
        )[0]
        normal_weighted = scipy_signal.sosfilt(sos, normal_scale)
        with np.errstate(divide="ignore", invalid="ignore"):
            actual_db = np.maximum((actual_log_amplitude - log_scale) * db_scale, -240.0)
            expected_db = np.maximum(np.log(np.abs(normal_weighted)) * db_scale, -240.0)

        np.testing.assert_array_equal(first_unsafe_samples, [0])
        maximum_error_db = max(
            maximum_error_db,
            float(np.nanmax(np.abs(actual_db - expected_db))),
        )

    # This seeded sweep is a representative regression guardrail, not a
    # universal dB agreement contract near filter cancellation.
    assert maximum_error_db <= _RANDOM_FALLBACK_REGRESSION_ATOL_DB


@pytest.mark.parametrize("sampling_rate", [44_100, 48_000, 96_000])
def test_near_cancellation_fallback_remains_finite_and_causal(
    sampling_rate: int,
) -> None:
    sos = frequency_weighting(sampling_rate, curve="A", output="sos")
    normal_scale = np.random.default_rng(368).normal(size=128)
    normal_scale[-1] = 0.0
    response_without_last = scipy_signal.sosfilt(sos, normal_scale)[-1]
    last_sample_impulse = np.zeros_like(normal_scale)
    last_sample_impulse[-1] = 1.0
    last_sample_gain = scipy_signal.sosfilt(sos, last_sample_impulse)[-1]
    normal_scale[-1] = (1e-10 - response_without_last) / last_sample_gain
    expected_weighted = scipy_signal.sosfilt(sos, normal_scale)

    scale_exponent = 900
    exceptional = np.ldexp(normal_scale, scale_exponent).reshape(1, -1)
    with_future_extreme = np.concatenate((exceptional, np.array([[1e308]])), axis=-1)
    operation = RmsTrend(
        sampling_rate,
        frame_length=1,
        hop_length=1,
        ref=1.0,
        dB=True,
        Aw=True,
        _calibration_scale=math.ldexp(1.0, -scale_exponent),
    )

    result = operation._process(exceptional)
    future_result = operation._process(with_future_extreme)

    assert expected_weighted[-1] == pytest.approx(1e-10, rel=1e-5)
    assert np.isfinite(result).all()
    assert np.isfinite(future_result).all()
    assert -201.0 < result[0, -1] < -199.0
    np.testing.assert_array_equal(future_result[:, : exceptional.shape[-1]], result)


@pytest.mark.parametrize("curve", ["A", "C"])
def test_scaled_sos_state_preserves_nonfinite_poison_transition(curve: str) -> None:
    sos = frequency_weighting(48_000, curve=curve, output="sos")
    signal = np.array([1e308, -1e308, np.inf, 1e308, np.nan])

    result = _scaled_sos_log_amplitude(signal, sos)

    assert np.isfinite(result[:2]).all()
    assert result[2] == np.inf
    assert np.isnan(result[3:]).all()


def test_scaled_state_handles_exact_cancellation_and_nonunit_sos_denominator() -> None:
    assert _scaled_sum((0.5, 8), (-0.5, 8)) == (0.0, 0)
    signal = np.array([1.0, -0.5, 0.0, 0.25])
    nonunit_sos = np.array([[0.5, 0.25, 0.0, 2.0, -0.5, 0.0]])
    normalized_sos = nonunit_sos / nonunit_sos[:, 3, np.newaxis]
    actual = _scaled_sos_log_amplitude(signal, nonunit_sos)
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.log(np.abs(scipy_signal.sosfilt(normalized_sos, signal)))

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("curve", ["A", "C"])
def test_scaled_sos_state_continues_from_exact_scipy_state(curve: str) -> None:
    sampling_rate = 48_000
    rng = np.random.default_rng(368)
    prefix = rng.normal(size=257)
    suffix = rng.normal(size=97)
    sos = frequency_weighting(sampling_rate, curve=curve, output="sos")
    weighted_prefix, final_state = scipy_signal.sosfilt(
        sos,
        prefix,
        zi=np.zeros((sos.shape[0], 2)),
    )

    actual_suffix = _scaled_sos_log_amplitude(suffix, sos, initial_state=final_state)
    expected_suffix = scipy_signal.sosfilt(sos, suffix, zi=final_state)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        expected_log_suffix = np.log(np.abs(expected_suffix))

    assert np.isfinite(weighted_prefix).all()
    np.testing.assert_allclose(actual_suffix, expected_log_suffix, rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("curve", ["A", "C"])
def test_frequency_weight_log_amplitude_handles_mixed_safe_and_scaled_channels(curve: str) -> None:
    sampling_rate = 48_000
    time = np.arange(512, dtype=np.float64) / sampling_rate
    carrier = np.sin(2.0 * np.pi * 997.0 * time)
    data = np.array([carrier, carrier * 1e308])
    first_unsafe_samples = _level_filter_first_unsafe_samples(data)

    result = _frequency_weight_log_amplitude(
        data,
        sampling_rate,
        curve=curve,
        first_unsafe_samples=first_unsafe_samples,
    )
    expected_safe = scipy_signal.sosfilt(
        frequency_weighting(sampling_rate, curve=curve, output="sos"),
        data[0],
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        expected_safe_log = np.log(np.abs(expected_safe))

    np.testing.assert_array_equal(first_unsafe_samples, [-1, 1])
    np.testing.assert_allclose(result[0], expected_safe_log, rtol=0.0, atol=0.0)
    assert np.isfinite(result[1, 1:]).all()


@pytest.mark.parametrize("curve", ["A", "C"])
@pytest.mark.parametrize("sampling_rate", [44_100, 48_000])
def test_frequency_weight_log_amplitude_preserves_safe_prefix_bit_exact(
    curve: str,
    sampling_rate: int,
) -> None:
    rng = np.random.default_rng(365 + sampling_rate)
    prefix = rng.normal(size=513)
    prefix[::17] = 0.0
    data = np.concatenate((prefix, np.array([1e308]))).reshape(1, -1)
    first_unsafe_samples = _level_filter_first_unsafe_samples(data)

    actual = _frequency_weight_log_amplitude(
        data,
        sampling_rate,
        curve=curve,
        first_unsafe_samples=first_unsafe_samples,
    )
    expected_prefix = scipy_signal.sosfilt(
        frequency_weighting(sampling_rate, curve=curve, output="sos"),
        prefix,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        expected_prefix = np.log(np.abs(expected_prefix))

    np.testing.assert_array_equal(first_unsafe_samples, [prefix.size])
    np.testing.assert_array_equal(actual[0, : prefix.size], expected_prefix)
    assert np.isfinite(actual[0, -1])


@pytest.mark.parametrize("curve", ["A", "C"])
def test_frequency_weight_state_transition_matches_scipy_immediately_around_boundary(curve: str) -> None:
    sampling_rate = 48_000
    unsafe_sample = 129
    rng = np.random.default_rng(386)
    data = rng.normal(size=260)
    data[unsafe_sample] = np.ldexp(1.0, 256)
    data = data.reshape(1, -1)
    first_unsafe_samples = _level_filter_first_unsafe_samples(data)
    sos = frequency_weighting(sampling_rate, curve=curve, output="sos")

    actual = _frequency_weight_log_amplitude(
        data,
        sampling_rate,
        curve=curve,
        first_unsafe_samples=first_unsafe_samples,
    )[0]
    expected_linear = scipy_signal.sosfilt(sos, data[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.log(np.abs(expected_linear))

    np.testing.assert_array_equal(first_unsafe_samples, [unsafe_sample])
    np.testing.assert_array_equal(actual[:unsafe_sample], expected[:unsafe_sample])
    np.testing.assert_allclose(
        actual[unsafe_sample - 1 : unsafe_sample + 2],
        expected[unsafe_sample - 1 : unsafe_sample + 2],
        rtol=0.0,
        atol=1e-8,
    )


@pytest.mark.parametrize("nonfinite", [np.inf, -np.inf, np.nan])
def test_frequency_weight_state_handoff_preserves_nonfinite_poison(
    nonfinite: float,
) -> None:
    sampling_rate = 48_000
    prefix = np.array([1.0, nonfinite, 0.5, -0.25])
    data = np.concatenate((prefix, np.array([1e308, 1.0]))).reshape(1, -1)
    first_unsafe_samples = _level_filter_first_unsafe_samples(data)
    sos = frequency_weighting(sampling_rate, curve="A", output="sos")

    actual = _frequency_weight_log_amplitude(
        data,
        sampling_rate,
        curve="A",
        first_unsafe_samples=first_unsafe_samples,
    )[0]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        expected = np.log(np.abs(scipy_signal.sosfilt(sos, data[0])))

    np.testing.assert_array_equal(first_unsafe_samples, [prefix.size])
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0, equal_nan=True)


def test_frequency_weight_fallback_only_processes_unsafe_suffix() -> None:
    sampling_rate = 48_000
    rng = np.random.default_rng(368)
    prefix = rng.normal(size=4096)
    data = np.concatenate((prefix, np.array([1e308]))).reshape(1, -1)
    first_unsafe_samples = _level_filter_first_unsafe_samples(data)
    sos = frequency_weighting(sampling_rate, curve="A", output="sos")
    expected_state = scipy_signal.sosfilt(
        sos,
        prefix,
        zi=np.zeros((sos.shape[0], 2)),
    )[1]

    with (
        mock.patch(
            "scipy.signal.sosfilt",
            wraps=scipy_signal.sosfilt,
        ) as scipy_filter,
        mock.patch(
            "wandas.processing.temporal._scaled_sos_log_amplitude",
            wraps=_scaled_sos_log_amplitude,
        ) as scaled_filter,
    ):
        result = _frequency_weight_log_amplitude(
            data,
            sampling_rate,
            curve="A",
            first_unsafe_samples=first_unsafe_samples,
        )

    assert np.isfinite(result).all()
    assert scipy_filter.call_count == 1
    assert scipy_filter.call_args.args[1].shape == (prefix.size,)
    assert scaled_filter.call_count == 1
    assert scaled_filter.call_args.args[0].shape == (1,)
    np.testing.assert_array_equal(scaled_filter.call_args.kwargs["initial_state"], expected_state)


def test_log_amplitude_downstream_helpers_never_unscale_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    with np.errstate(divide="ignore"):
        log_amplitude = np.log(np.array([[1e-100, 2e-100, 0.0, 4e-100]]))

    def reject_unscale(*args: object, **kwargs: object) -> None:
        raise AssertionError("sample amplitudes must remain in the log domain")

    monkeypatch.setattr(np, "ldexp", reject_unscale)
    framed = _frame_log_rms_from_log_amplitude(log_amplitude, frame_length=2, hop_length=1)
    smoothed = _exponential_power_from_log_amplitude(log_amplitude, alpha=0.5)

    assert np.isfinite(framed).all()
    assert np.isfinite(smoothed).all()


def test_level_filter_causal_fallback_keeps_normal_weighted_output_bit_exact() -> None:
    sampling_rate = 48_000
    t = np.arange(4096, dtype=float) / sampling_rate
    data = np.array(
        [
            np.sin(2.0 * np.pi * 997.0 * t),
            0.25 * np.cos(2.0 * np.pi * 1234.0 * t),
        ]
    )
    operations = (
        RmsTrend(
            sampling_rate,
            frame_length=256,
            hop_length=128,
            ref=[1.0, 0.2],
            dB=True,
            Aw=True,
        ),
        SoundLevel(sampling_rate, ref=[1.0, 0.2], freq_weighting="A", dB=True),
        SoundLevel(sampling_rate, ref=[1.0, 0.2], freq_weighting="C", dB=True),
    )

    for operation in operations:
        result = operation._process(data)
        with mock.patch(
            "wandas.processing.temporal._frequency_weight_log_amplitude",
            side_effect=AssertionError("normal inputs must not enter the scaled fallback"),
        ):
            released_order = operation._process(data)

        np.testing.assert_array_equal(result, released_order)


@pytest.mark.parametrize(
    ("operation_name", "curve"),
    [
        pytest.param("rms", "A", id="rms-a"),
        pytest.param("sound", "A", id="sound-a"),
        pytest.param("sound", "C", id="sound-c"),
    ],
)
@pytest.mark.parametrize(
    ("sampling_rate", "prefix_length"),
    [
        pytest.param(44_100, 2048, id="44k-short"),
        pytest.param(48_000, 8192, id="48k-long"),
    ],
)
@pytest.mark.parametrize(
    ("prefix_amplitude", "reference"),
    [
        pytest.param(1e-100, 1e-100, id="tiny-prefix"),
        pytest.param(1.0, 1.0, id="normal-prefix"),
    ],
)
def test_weighted_level_prefix_is_invariant_to_a_future_extreme(
    operation_name: str,
    curve: str,
    sampling_rate: int,
    prefix_length: int,
    prefix_amplitude: float,
    reference: float,
) -> None:
    time = np.arange(prefix_length, dtype=np.float64) / sampling_rate
    prefix = (prefix_amplitude * np.sin(2.0 * np.pi * 1000.0 * time)).reshape(1, -1)
    with_future_extreme = np.concatenate((prefix, np.array([[1e308]])), axis=-1)

    if operation_name == "rms":
        frame_length = 128
        hop_length = 64
        operation = RmsTrend(
            sampling_rate,
            frame_length=frame_length,
            hop_length=hop_length,
            ref=reference,
            dB=True,
            Aw=True,
        )
        prefix_result = operation._process(prefix)
        full_result = operation._process(with_future_extreme)
        safe_frame_count = ((prefix_length - frame_length // 2) // hop_length) + 1
        np.testing.assert_allclose(
            full_result[:, :safe_frame_count],
            prefix_result[:, :safe_frame_count],
            rtol=0.0,
            atol=_LEVEL_FILTER_PREFIX_ATOL_DB,
        )
        assert np.max(prefix_result[:, 4:safe_frame_count]) > -20.0
    else:
        operation = SoundLevel(
            sampling_rate,
            ref=reference,
            freq_weighting=curve,
            dB=True,
        )
        prefix_result = operation._process(prefix)
        full_result = operation._process(with_future_extreme)
        np.testing.assert_allclose(
            full_result[:, :prefix_length],
            prefix_result,
            rtol=0.0,
            atol=_LEVEL_FILTER_PREFIX_ATOL_DB,
        )
        assert np.max(prefix_result[:, prefix_length // 2 :]) > -20.0

    assert np.isfinite(full_result).all()


@pytest.mark.parametrize("sampling_rate", [44_100, 48_000])
@pytest.mark.parametrize("prefix_kind", ["random", "zeros"])
def test_weighted_rms_frame_one_is_exactly_invariant_to_future_extreme(
    sampling_rate: int,
    prefix_kind: str,
) -> None:
    if prefix_kind == "random":
        prefix = np.random.default_rng(368 + sampling_rate).normal(size=769)
    else:
        prefix = np.zeros(769)
    prefix = prefix.reshape(1, -1)
    with_future_extreme = np.concatenate((prefix, np.array([[1e308]])), axis=-1)
    operation = RmsTrend(
        sampling_rate,
        frame_length=1,
        hop_length=1,
        ref=1.0,
        dB=True,
        Aw=True,
    )

    prefix_result = operation._process(prefix)
    full_result = operation._process(with_future_extreme)

    np.testing.assert_array_equal(full_result[:, : prefix.shape[-1]], prefix_result)
    assert np.isfinite(full_result).all()


@pytest.mark.parametrize("sampling_rate", [44_100, 48_000])
def test_weighted_rms_frame_one_tiny_prefix_is_invariant_to_future_huge(
    sampling_rate: int,
) -> None:
    prefix = np.tile(np.array([0.0, 1e-100, -1e-100, 2e-100]), 193).reshape(1, -1)
    with_future_huge = np.concatenate((prefix, np.array([[1e308]])), axis=-1)
    operation = RmsTrend(
        sampling_rate,
        frame_length=1,
        hop_length=1,
        ref=1e-100,
        dB=True,
        Aw=True,
    )

    prefix_result = operation._process(prefix)
    full_result = operation._process(with_future_huge)

    np.testing.assert_array_equal(full_result[:, : prefix.shape[-1]], prefix_result)
    assert np.isfinite(full_result).all()


class TestReSampling:
    """ReSampling operation: Layer 1 + Layer 2 + Layer 3 (scipy reference)."""

    _ORIG_SR: int = _SR
    _TARGET_SR: int = 8000

    # -- Layer 1: Unit tests -----------------------------------------------

    def test_resampling_init_stores_rates(self) -> None:
        """Test ReSampling stores source and target sampling rates."""
        r = ReSampling(self._ORIG_SR, self._TARGET_SR)
        assert r.sampling_rate == self._ORIG_SR
        assert r.target_sr == self._TARGET_SR

    def test_resampling_registry_returns_correct_class(self) -> None:
        """Test that ReSampling is registered as 'resampling'."""
        assert get_operation("resampling") == ReSampling
        r = create_operation("resampling", 16000, target_sr=22050)
        assert isinstance(r, ReSampling)
        assert r.sampling_rate == 16000
        assert r.target_sr == 22050

    @pytest.mark.parametrize(
        ("source", "target", "ratio"),
        [
            # Rates up to 65,536 Hz in whole hertz, and other simple ratios, are exact.
            (44100, 48000, (160, 147)),
            (48000, 44101, (44101, 48000)),
            (65536, 11025, (11025, 65536)),
            (192000, 44100, (147, 640)),
            (51200, 0.5, (1, 102400)),
            # Others are the simplest fraction within 1e-8.
            (44100.5, 48000, (13811, 12689)),
            (44100.12345, 48000, (2437, 2239)),
            (48000.0, 48000.0001, (1, 1)),
            (48000.12, 48000, (398407, 398408)),
        ],
    )
    def test_resampling_ratio_takes_eight_significant_digits(
        self, source: float, target: float, ratio: tuple[int, int]
    ) -> None:
        assert _resampling_ratio(source, target) == ratio

    def test_resampling_ratio_stays_within_its_tolerance(self) -> None:
        """36 microseconds in an hour, whatever the rates (#805)."""
        for source, target in np.random.default_rng(805).uniform(1000, 200_000, size=(200, 2)):
            up, down = _resampling_ratio(source, target)
            assert abs(Fraction(up, down) / (Fraction(str(target)) / Fraction(str(source))) - 1) <= Fraction(1, 10**8)

    @pytest.mark.parametrize(
        ("source", "target", "n_samples"),
        [
            pytest.param(44100.12345, 48000, 53589, id="the-rounded-ratio-gives-one-sample-more"),
            pytest.param(8000.123, 8192, 5587, id="the-rounded-ratio-gives-one-sample-less"),
            pytest.param(1000.0, 1000.0001, 1001, id="almost-equal-rates"),
        ],
    )
    def test_resampling_keeps_the_length_of_the_exact_ratio(self, source: float, target: float, n_samples: int) -> None:
        data = np.cos(2 * np.pi * 100.0 * np.arange(n_samples) / source).reshape(1, -1)
        resampler = ReSampling(source, target)

        result = resampler._process(data)

        assert result.shape == resampler.calculate_output_shape(data.shape)
        expected = np.cos(2 * np.pi * 100.0 * np.arange(result.shape[-1]) / target)
        # Away from the ends of the recording. 1.2e-3 is 0.01 dB, the ripple of the filter.
        np.testing.assert_allclose(result[0, 200:-200], expected[200:-200], rtol=0, atol=1.2e-3)

    @pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int16])
    @pytest.mark.parametrize(
        ("up", "down", "n_samples"),
        [
            (12_007, 11_003, 3000),
            (11_003, 12_007, 3000),
            (2_003, 12_007, 6000),
            (12_007, 2_003, 700),
            (12_007, 11_003, 1),
            (11_003, 12_007, 40),
            (12_007, 11_003, 0),
        ],
    )
    def test_filter_table_equals_resample_poly_to_rounding(
        self, up: int, down: int, n_samples: int, dtype: type
    ) -> None:
        """The table replaces only the way to the weights, not the filter (#805)."""
        data = (np.random.default_rng(805).standard_normal((2, n_samples)) * 1000).astype(dtype)
        whole_filter = _anti_alias_filter(up, down, np.dtype(np.float64))
        expected = scipy_signal.resample_poly(data.astype(np.float64), up, down, axis=-1, window=whole_filter)

        result = _resample_with_filter_table(data, up, down)

        # 1e-12 of the largest input: rounding of the 150 or more products in each output sample.
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12 * np.abs(data).max(initial=0))

    @pytest.mark.parametrize("source", [44100.12345, 48000.12])
    def test_resampling_between_measured_rates_needs_little_memory(self, source: float) -> None:
        """Such rates took 3.9 and 2.6 GB (#805)."""
        resampler = ReSampling(source, 48000)
        time = np.arange(44100, dtype=np.float64) / source
        data = np.sin(2 * np.pi * 1000.0 * time).reshape(1, -1)

        tracemalloc.start()
        try:
            result = resampler._process(data)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

        assert peak < 100e6
        assert result.shape == resampler.calculate_output_shape(data.shape)
        # Away from the ends, where the filter sees the start and the end of the tone.
        inner = slice(200, -200)
        expected = np.sin(2 * np.pi * 1000.0 * np.arange(result.shape[-1]) / 48000)
        # 0.01 dB: the passband ripple of the filter at 1 kHz.
        np.testing.assert_allclose(result[0, inner], expected[inner], rtol=0, atol=1.2e-3)

    @pytest.mark.parametrize(
        ("source", "target", "expected"),
        [
            (48000.12, 48000, True),
            (44100.12345, 48000, False),
            (44100, 48000, False),
            # The table would be larger than the whole filter.
            (51200, 0.5, False),
            (100_001, 1, False),
        ],
    )
    def test_filter_table_is_used_only_where_it_saves_memory(
        self, source: float, target: float, expected: bool
    ) -> None:
        assert _filter_table_saves_memory(*_resampling_ratio(source, target)) is expected

    @pytest.mark.parametrize(("source", "target"), [(44100, 48000), (48000, 44100), (51200, 48000), (48000, 44101)])
    def test_resampling_between_common_rates_uses_resample_poly(
        self, source: int, target: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Results between common rates must stay the same to the last bit (#805)."""

        def fail_table(*args: object) -> None:
            raise AssertionError("common rates should use the whole filter")

        monkeypatch.setattr("wandas.processing.temporal._resample_with_filter_table", fail_table)

        assert ReSampling(source, target)._process(np.ones((1, 100))).shape[0] == 1

    def test_resampling_negative_source_sr_raises(self) -> None:
        """Test negative source sampling rate provides WHAT/WHY/HOW error."""
        with pytest.raises(ValueError) as exc_info:
            ReSampling(sampling_rate=-44100, target_sr=22050)
        error_msg = str(exc_info.value)
        assert "Invalid source sampling rate" in error_msg
        assert "-44100" in error_msg
        assert "Positive value" in error_msg
        assert "Common values:" in error_msg

    def test_resampling_zero_source_sr_raises(self) -> None:
        """Test zero source sampling rate raises error."""
        with pytest.raises(ValueError, match="Invalid source sampling rate"):
            ReSampling(sampling_rate=0, target_sr=22050)

    def test_resampling_negative_target_sr_raises(self) -> None:
        """Test negative target sampling rate provides WHAT/WHY/HOW error."""
        with pytest.raises(ValueError) as exc_info:
            ReSampling(sampling_rate=44100, target_sr=-22050)
        error_msg = str(exc_info.value)
        assert "Invalid target sampling rate" in error_msg
        assert "-22050" in error_msg
        assert "Positive value" in error_msg

    def test_resampling_zero_target_sr_raises(self) -> None:
        """Test zero target sampling rate raises error."""
        with pytest.raises(ValueError, match="Invalid target sampling rate"):
            ReSampling(sampling_rate=44100, target_sr=0)

    # -- Layer 2: Domain (shape + immutability) ----------------------------

    def test_resampling_preserves_immutability_and_dask_type(self, pure_sine_440hz_dask: tuple[DaArray, int]) -> None:
        """Input unchanged after resampling; result is DaArray."""
        dask_input, sr = pure_sine_440hz_dask
        resampler = ReSampling(sr, self._TARGET_SR)
        input_copy = dask_input.compute().copy()

        result_da = resampler.process(dask_input)

        # Pillar 1: immutability
        assert result_da is not dask_input
        np.testing.assert_array_equal(dask_input.compute(), input_copy)
        assert isinstance(result_da, DaArray)

    def test_resampling_sampling_rate_reassignment_does_not_change_delayed_result(self) -> None:
        data = np.arange(10, dtype=float).reshape(1, -1)
        dask_input = da_from_array(data, chunks=(1, -1))
        resampler = ReSampling(sampling_rate=10, target_sr=5)

        result_da = resampler.process(dask_input)
        with pytest.raises(AttributeError):
            setattr(resampler, "sampling_rate", 5)

        assert resampler.sampling_rate == 10
        assert result_da.shape == (1, 5)
        assert result_da.compute().shape == (1, 5)

    def test_resampling_downsample_shape_mono(self, pure_sine_440hz_dask: tuple[DaArray, int]) -> None:
        """Downsample 16 kHz -> 8 kHz halves sample count for mono."""
        dask_input, sr = pure_sine_440hz_dask
        resampler = ReSampling(sr, self._TARGET_SR)

        result = resampler.process(dask_input).compute()
        expected_len = int(np.ceil(dask_input.shape[1] * (self._TARGET_SR / sr)))
        assert result.shape == (1, expected_len)

    def test_resampling_polyphase_output_length_matches_shape_calculation(self) -> None:
        """Polyphase resampling output length follows ceil(input_len * target / source)."""
        data = np.arange(10, dtype=float).reshape(1, -1)
        dask_input = da_from_array(data, chunks=(1, -1))
        resampler = ReSampling(sampling_rate=10, target_sr=3)

        result = resampler.process(dask_input).compute()

        assert result.shape == resampler.calculate_output_shape(data.shape)
        assert result.shape == (1, 3)

    def test_resampling_standard_44100_to_48000_exact_length(self) -> None:
        """Standard 44.1 kHz to 48 kHz conversion advertises the exact polyphase length."""
        data = np.arange(44100, dtype=float).reshape(1, -1)
        dask_input = da_from_array(data, chunks=(1, -1))
        resampler = ReSampling(sampling_rate=44100, target_sr=48000)

        result_da = resampler.process(dask_input)
        result = result_da.compute()

        assert resampler.calculate_output_shape(data.shape) == (1, 48000)
        assert result_da.shape == (1, 48000)
        assert result.shape == (1, 48000)

    def test_resampling_integer_input_reports_float_dtype(self) -> None:
        data = np.array([[0, 1000, -1000, 500]], dtype=np.int16)
        dask_input = da_from_array(data, chunks=(1, -1))
        resampler = ReSampling(sampling_rate=4, target_sr=8)

        result_da = resampler.process(dask_input)
        result = result_da.compute()

        assert result_da.dtype == np.float64
        assert result.dtype == np.float64

    @pytest.mark.parametrize("target_sr", [48_000.0, 48_000.0001])
    def test_resampling_integers_without_a_change_of_rate_gives_the_reported_dtype(self, target_sr: float) -> None:
        data = np.array([[0, 1000, -1000, 500]], dtype=np.int16)
        lazy = ReSampling(48_000.0, target_sr).process(da_from_array(data, chunks=(1, -1)))
        result = lazy.compute()
        assert result.dtype == lazy.dtype == np.float64
        np.testing.assert_array_equal(result[:, :4], data)

    def test_resampling_upsample_shape_mono(self, pure_sine_440hz_dask: tuple[DaArray, int]) -> None:
        """Upsample 16 kHz -> 32 kHz doubles sample count."""
        dask_input, sr = pure_sine_440hz_dask
        upsampler = ReSampling(sr, sr * 2)

        result = upsampler.process(dask_input).compute()
        expected_len = int(np.ceil(dask_input.shape[1] * 2))
        assert result.shape == (1, expected_len)

    def test_resampling_stereo_shape(self, stereo_sine_440_880hz_dask: tuple[DaArray, int]) -> None:
        """Stereo resampling preserves channel count."""
        dask_input, sr = stereo_sine_440_880hz_dask
        resampler = ReSampling(sr, self._TARGET_SR)

        result = resampler.process(dask_input).compute()
        expected_len = int(np.ceil(dask_input.shape[1] * (self._TARGET_SR / sr)))
        assert result.shape == (2, expected_len)

    # -- Layer 3: Frequency preservation -----------------------------------

    def test_resampling_preserves_peak_frequency(self, pure_sine_440hz_dask: tuple[DaArray, int]) -> None:
        """Peak frequency preserved after resampling (FFT verification).

        Tolerance: rtol=0.1 — FFT bin resolution difference between rates.
        """
        dask_input, sr = pure_sine_440hz_dask
        resampler = ReSampling(sr, self._TARGET_SR)

        result = resampler.process(dask_input).compute()

        # Measure peak frequency in both signals
        orig = dask_input.compute()[0]
        peak_orig = self._peak_freq(orig, sr)
        peak_resampled = self._peak_freq(result[0], self._TARGET_SR)

        np.testing.assert_allclose(
            peak_orig,
            peak_resampled,
            rtol=0.1,  # FFT bin resolution difference between 16 kHz and 8 kHz
        )

    @staticmethod
    def _peak_freq(signal: NDArrayReal, sr: int) -> float:
        """Get the dominant frequency from FFT."""
        fft_result = np.abs(np.fft.rfft(np.asarray(signal, dtype=np.float64)))
        freqs = np.fft.rfftfreq(len(signal), 1 / sr)
        return float(freqs[np.argmax(fft_result)])


class TestRmsTrend:
    """RmsTrend operation: Layer 1 + Layer 2 + Layer 3 (NumPy reference)."""

    _FRAME: int = 2048
    _HOP: int = 512

    # -- Layer 1: Unit tests -----------------------------------------------

    def test_rms_trend_init_default_params(self) -> None:
        """Test RmsTrend default parameters."""
        rms = RmsTrend(_SR)
        assert rms.sampling_rate == _SR
        assert rms.frame_length == 2048
        assert rms.hop_length == 512
        assert rms.dB is False
        assert rms.Aw is False

    def test_rms_trend_init_custom_params(self) -> None:
        """Test RmsTrend stores custom parameters."""
        rms = RmsTrend(_SR, frame_length=1024, hop_length=256, dB=True, Aw=True)
        assert rms.frame_length == 1024
        assert rms.hop_length == 256
        assert rms.dB is True
        assert rms.Aw is True

    def test_rms_trend_ref_params_are_defensive_for_pending_compute(self) -> None:
        data = np.ones((1, 8), dtype=float)
        dask_data = da_from_array(data, chunks=(1, -1))
        rms = RmsTrend(_SR, frame_length=4, hop_length=2, dB=True, ref=[1.0])
        result = rms.process(dask_data)

        rms.params["ref"][0] = 100.0
        rms.to_params()["ref"][0] = 100.0

        assert rms.params["ref"].tolist() == [1.0]
        np.testing.assert_allclose(
            result.compute(), np.array([[-3.010299956639812, 0.0, 0.0, 0.0, -3.010299956639812]])
        )

    def test_rms_trend_registry_returns_correct_class(self) -> None:
        """Test that RmsTrend is registered as 'rms_trend'."""
        assert get_operation("rms_trend") == RmsTrend
        rms_op = create_operation("rms_trend", 16000, frame_length=1024, hop_length=256, dB=True)
        assert isinstance(rms_op, RmsTrend)
        assert rms_op.frame_length == 1024
        assert rms_op.hop_length == 256
        assert rms_op.dB is True

    def test_rms_trend_ref_as_list_converts_to_ndarray(self) -> None:
        """Test that ref provided as a list is converted to numpy array."""
        rms = RmsTrend(_SR, dB=True, ref=[1.0])
        assert isinstance(rms.ref, np.ndarray)
        assert rms.ref.shape == (1,)

    def test_rms_trend_reference_count_is_validated_before_graph_construction(self) -> None:
        data = da_from_array(np.ones((1, 4)), chunks=(1, -1))
        operation = RmsTrend(
            8,
            frame_length=1,
            hop_length=1,
            ref=[1.0, 2.0],
            dB=True,
        )

        with pytest.raises(ValueError, match="Reference count mismatch"):
            operation.process(data)

    def test_rms_trend_reference_count_supports_scalar_per_channel_and_zero_channel(self) -> None:
        data = da_from_array(np.array([[1.0, 1.0], [2.0, 2.0]]), chunks=(2, -1))
        scalar = RmsTrend(8, frame_length=1, hop_length=1, ref=1.0, dB=True).process(data)
        per_channel = RmsTrend(8, frame_length=1, hop_length=1, ref=[1.0, 2.0], dB=True).process(data)
        empty = da_from_array(np.empty((0, 2)), chunks=(0, 2))
        zero_channel = RmsTrend(8, frame_length=1, hop_length=1, ref=1.0, dB=True).process(empty)

        np.testing.assert_allclose(scalar.compute(), [[0.0, 0.0], [20.0 * np.log10(2.0)] * 2])
        np.testing.assert_allclose(per_channel.compute(), np.zeros((2, 2)))
        assert zero_channel.shape == (0, 2)
        np.testing.assert_array_equal(zero_channel.compute(), np.empty((0, 2)))

    def test_rms_trend_internal_calibration_scale_is_validated_and_not_public(self) -> None:
        data = da_from_array(np.ones((2, 4)), chunks=(2, -1))
        operation = RmsTrend(
            8,
            frame_length=1,
            hop_length=1,
            dB=True,
            _calibration_scale=[2.0, 3.0, 4.0],
        )

        assert "_calibration_scale" not in operation.params
        with pytest.raises(ValueError, match="Calibration scale count mismatch"):
            operation.process(data)
        for invalid in ([], 0.0, -1.0, np.nan, np.inf, -np.inf):
            with pytest.raises(ValueError, match="Invalid RMS level calibration scale"):
                RmsTrend(8, dB=True, _calibration_scale=invalid)

    @pytest.mark.parametrize(
        ("raw_amplitude", "factor", "reference"),
        [
            pytest.param(1.0, 2.5, 1.0, id="normal"),
            pytest.param(1e308, 1e-308, 1.0, id="overflow-cancellation"),
            pytest.param(
                np.nextafter(0.0, 1.0),
                1e308,
                np.nextafter(0.0, 1.0),
                id="underflow-cancellation",
            ),
        ],
    )
    def test_rms_trend_a_weighting_commutes_with_internal_calibration_scale(
        self,
        raw_amplitude: float,
        factor: float,
        reference: float,
    ) -> None:
        sampling_rate = 48_000
        t = np.arange(4096, dtype=float) / sampling_rate
        data = np.array([np.sin(2.0 * np.pi * 997.0 * t)]) * raw_amplitude
        effective = data * factor

        calibrated_in_log_domain = RmsTrend(
            sampling_rate,
            frame_length=256,
            hop_length=128,
            ref=reference,
            dB=True,
            Aw=True,
            _calibration_scale=factor,
        )._process(data)
        calibrated_before_weighting = RmsTrend(
            sampling_rate,
            frame_length=256,
            hop_length=128,
            ref=reference,
            dB=True,
            Aw=True,
        )._process(effective)

        assert np.isfinite(calibrated_in_log_domain).all()
        tolerance = 3e-12 if raw_amplitude == 1.0 else _EXTREME_CALIBRATION_REGRESSION_ATOL_DB
        np.testing.assert_allclose(
            calibrated_in_log_domain,
            calibrated_before_weighting,
            rtol=0.0,
            atol=tolerance,
        )

    def test_rms_trend_a_weighting_preserves_extreme_impulse_decay(self) -> None:
        raw = np.zeros((1, 100_000))
        raw[0, 0] = 1e308
        factor = 1e-308

        result = RmsTrend(
            48_000,
            frame_length=256,
            hop_length=128,
            dB=True,
            Aw=True,
            _calibration_scale=factor,
        )._process(raw)
        expected = RmsTrend(
            48_000,
            frame_length=256,
            hop_length=128,
            dB=True,
            Aw=True,
        )._process(raw * factor)

        assert np.isfinite(result).all()
        np.testing.assert_allclose(result, expected, rtol=0.0, atol=2e-7)

    def test_rms_trend_a_weighting_preserves_nonfinite_state_transitions(self) -> None:
        raw = np.array([[1e308, -1e308, np.nan, 1e308, np.inf, 1e308]])
        factor = 1e-308

        result = RmsTrend(
            48_000,
            frame_length=1,
            hop_length=1,
            dB=True,
            Aw=True,
            _calibration_scale=factor,
        )._process(raw)
        expected = RmsTrend(
            48_000,
            frame_length=1,
            hop_length=1,
            dB=True,
            Aw=True,
        )._process(raw * factor)
        finite = np.isfinite(expected)

        assert np.isfinite(result[0, :2]).all()
        assert np.isnan(result[0, 2:]).all()
        np.testing.assert_array_equal(np.isnan(result), np.isnan(expected))
        np.testing.assert_array_equal(result == np.inf, expected == np.inf)
        np.testing.assert_allclose(result[finite], expected[finite], rtol=0.0, atol=3e-12)

    def test_rms_trend_db_silence_uses_documented_floor(self) -> None:
        data = da_from_array(np.zeros((1, 8)), chunks=(1, -1))

        result = RmsTrend(_SR, frame_length=4, hop_length=2, dB=True).process(data)

        np.testing.assert_array_equal(result.compute(), np.full((1, 5), -240.0))

    def test_rms_trend_db_handles_subnormal_reference_in_log_domain(self) -> None:
        data = da_from_array(np.ones((1, 8)), chunks=(1, -1))
        reference = 1e-320

        result_da = RmsTrend(_SR, frame_length=4, hop_length=2, ref=reference, dB=True).process(data)
        result = result_da.compute()

        expected_center = -20.0 * np.log10(reference)
        assert isinstance(result_da, DaArray)
        assert np.isfinite(result).all()
        np.testing.assert_allclose(result[0, 1:4], expected_center)

    def test_rms_trend_db_avoids_reference_relevant_subnormal_quantization(self) -> None:
        signal = 2.63000362010729e-162
        reference = 2.434910213969903e-150
        data = da_from_array(np.array([[signal]]), chunks=(1, -1))

        result = RmsTrend(
            48000,
            frame_length=1,
            hop_length=1,
            ref=reference,
            dB=True,
        ).process(data)

        expected = 20.0 * (np.log10(signal) - np.log10(reference))
        assert isinstance(result, DaArray)
        np.testing.assert_allclose(result.compute()[0, 0], expected, rtol=0.0, atol=5e-11)
        np.testing.assert_allclose(expected, -239.33053210369386, rtol=0.0, atol=5e-11)

    @pytest.mark.parametrize(
        ("signal", "reference", "expected_center"),
        [
            pytest.param(1e-200, 1e-200, 0.0, id="tiny-signal-tiny-reference"),
            pytest.param(1e200, 1.0, 4000.0, id="huge-signal"),
            pytest.param(1e200, 1e-200, 8000.0, id="huge-ratio"),
        ],
    )
    def test_rms_trend_db_is_range_safe_on_signal_and_reference_sides(
        self,
        signal: float,
        reference: float,
        expected_center: float,
    ) -> None:
        data = da_from_array(np.full((1, 8), signal), chunks=(1, -1))

        result = RmsTrend(
            _SR,
            frame_length=4,
            hop_length=2,
            ref=reference,
            dB=True,
        ).process(data)

        assert isinstance(result, DaArray)
        computed = result.compute()
        assert np.isfinite(computed).all()
        np.testing.assert_allclose(computed[0, 1:4], expected_center, atol=1e-12)

    def test_rms_trend_db_preserves_power_below_the_fast_mean_threshold(self) -> None:
        signal = 2.3e-162
        reference = 1e-200
        data = da_from_array(np.array([[signal, 0.0, 0.0, 0.0]]), chunks=(1, -1))

        result = RmsTrend(
            8,
            frame_length=4,
            hop_length=2,
            ref=reference,
            dB=True,
        ).process(data)

        expected_nonzero = 20.0 * (np.log10(signal) - np.log10(2.0) - np.log10(reference))
        assert isinstance(result, DaArray)
        np.testing.assert_allclose(result.compute()[0], [expected_nonzero, expected_nonzero, -240.0])

    def test_rms_trend_db_avoids_overflow_at_the_fast_accumulation_boundary(self) -> None:
        signal = np.sqrt(np.finfo(np.float64).max / 3.0)
        data = da_from_array(np.full((1, 3), signal), chunks=(1, -1))

        result = RmsTrend(
            8,
            frame_length=3,
            hop_length=1,
            ref=1.0,
            dB=True,
        ).process(data)

        expected = 20.0 * (np.log10(signal) + 0.5 * np.log10(np.array([2.0 / 3.0, 1.0, 2.0 / 3.0])))
        assert isinstance(result, DaArray)
        computed = result.compute()[0]
        assert np.isfinite(computed).all()
        np.testing.assert_allclose(computed, expected, rtol=0.0, atol=5e-13)

    def test_rms_trend_db_matches_direct_division_at_normal_scale(self) -> None:
        data = np.array([[0.25, -0.5, 1.0, -2.0, 0.125, 0.75, -1.25, 0.5]])
        current = RmsTrend(_SR, frame_length=4, hop_length=2, ref=0.25, dB=True)._process(data)
        direct = 20 * np.log10(_frame_rms(data, frame_length=4, hop_length=2) / 0.25)

        np.testing.assert_allclose(current, direct, rtol=1e-14, atol=1e-14)

    def test_rms_trend_db_selects_fast_and_scaled_square_paths(self) -> None:
        normal = np.ones((1, 8))
        extreme = np.full((1, 8), 1e200)

        with mock.patch("wandas.processing.temporal._frame_rms", wraps=_frame_rms) as fast_path:
            RmsTrend(_SR, frame_length=4, hop_length=2, dB=True)._process(normal)
            fast_path.assert_called_once()
        with mock.patch("wandas.processing.temporal._frame_rms", wraps=_frame_rms) as fast_path:
            RmsTrend(_SR, frame_length=4, hop_length=2, dB=True)._process(extreme)
            fast_path.assert_not_called()

    def test_rms_trend_db_preserves_zero_nan_and_positive_infinity_states(self) -> None:
        data = np.array([[0.0, 1.0, np.nan, np.inf]])

        result = RmsTrend(_SR, frame_length=1, hop_length=1, ref=1.0, dB=True)._process(data)

        assert result[0, 0] == -240.0
        assert result[0, 1] == 0.0
        assert np.isnan(result[0, 2])
        assert result[0, 3] == np.inf

    @pytest.mark.parametrize("db_output", [False, True])
    @pytest.mark.parametrize("ref", [[], 0.0, -1.0, np.nan, np.inf, -np.inf])
    def test_rms_trend_rejects_invalid_reference(self, ref: list[float] | float, db_output: bool) -> None:
        with pytest.raises(ValueError, match="Invalid RMS level reference"):
            RmsTrend(_SR, dB=db_output, ref=ref)

    def test_public_ref_arrays_are_defensive_copies(self) -> None:
        """Mutating exposed references leaves configuration and later results unchanged."""
        rms = RmsTrend(_SR, frame_length=4, hop_length=2, dB=True, ref=[1.0])
        sound_level = SoundLevel(_SR, dB=True, ref=[1.0])

        rms.ref[0] = 100.0
        sound_level.ref[0] = 100.0

        np.testing.assert_array_equal(rms.ref, np.array([1.0]))
        np.testing.assert_array_equal(sound_level.ref, np.array([1.0]))

        data = da_from_array(np.ones((1, 8)), chunks=(1, -1))
        expected = RmsTrend(_SR, frame_length=4, hop_length=2, dB=True, ref=[1.0]).process(data).compute()
        np.testing.assert_allclose(rms.process(data).compute(), expected)

    # -- Layer 2: Domain (shape + immutability) ----------------------------

    def test_rms_trend_preserves_immutability_and_dask_type(self, pure_sine_440hz_dask: tuple[DaArray, int]) -> None:
        """Input unchanged after RMS computation; result is DaArray."""
        dask_input, sr = pure_sine_440hz_dask
        rms = RmsTrend(sr, frame_length=self._FRAME, hop_length=self._HOP)
        input_copy = dask_input.compute().copy()

        result_da = rms.process(dask_input)

        assert result_da is not dask_input
        np.testing.assert_array_equal(dask_input.compute(), input_copy)
        assert isinstance(result_da, DaArray)

    def test_rms_trend_output_shape_matches_centered_frame_count(
        self, pure_sine_440hz_dask: tuple[DaArray, int]
    ) -> None:
        """Output frame count matches centered zero-padded frame calculation."""

        dask_input, sr = pure_sine_440hz_dask
        rms = RmsTrend(sr, frame_length=self._FRAME, hop_length=self._HOP)
        result = rms.process(dask_input).compute()

        pad = self._FRAME // 2
        expected_frames = 1 + ((dask_input.shape[-1] + 2 * pad - self._FRAME) // self._HOP)
        assert result.shape == (1, expected_frames)

    def test_rms_trend_centered_frame_values(self) -> None:
        """RMS trend uses centered zero-padded frames with expected values."""
        data = np.array([[1.0, 2.0, 3.0, 4.0]])
        dask_input = da_from_array(data, chunks=(1, -1))
        rms = RmsTrend(_SR, frame_length=4, hop_length=2)

        result = rms.process(dask_input).compute()

        expected = np.array(
            [
                [
                    np.sqrt((0.0**2 + 0.0**2 + 1.0**2 + 2.0**2) / 4.0),
                    np.sqrt((1.0**2 + 2.0**2 + 3.0**2 + 4.0**2) / 4.0),
                    np.sqrt((3.0**2 + 4.0**2 + 0.0**2 + 0.0**2) / 4.0),
                ]
            ]
        )
        np.testing.assert_allclose(result, expected)

    def test_rms_trend_integer_frames_do_not_overflow_before_square(self) -> None:
        """Integer PCM-like samples are cast to float before RMS squaring."""
        data = np.array([[30000, -30000, 30000, -30000]], dtype=np.int16)
        dask_input = da_from_array(data, chunks=(1, -1))
        rms = RmsTrend(_SR, frame_length=4, hop_length=2)

        result = rms.process(dask_input).compute()

        expected = np.array(
            [
                [
                    np.sqrt((0.0**2 + 0.0**2 + 30000.0**2 + (-30000.0) ** 2) / 4.0),
                    30000.0,
                    np.sqrt((30000.0**2 + (-30000.0) ** 2 + 0.0**2 + 0.0**2) / 4.0),
                ]
            ]
        )
        np.testing.assert_allclose(result, expected)
        assert np.isfinite(result).all()

    @pytest.mark.parametrize("db", [False, True])
    def test_rms_trend_float32_keeps_float32_dtype(self, db: bool) -> None:
        data = np.ones((1, 16), dtype=np.float32)
        dask_input = da_from_array(data, chunks=(1, -1))
        rms = RmsTrend(_SR, frame_length=4, hop_length=2, dB=db)

        result_da = rms.process(dask_input)
        result = result_da.compute()

        assert result_da.dtype == np.float32
        assert result.dtype == np.float32

    def test_rms_trend_empty_input_odd_frame_length_raises(self) -> None:
        """Empty centered input shorter than an odd frame raises instead of unsafe striding."""
        data = np.empty((1, 0), dtype=float)
        rms = RmsTrend(_SR, frame_length=5, hop_length=2)

        with pytest.raises(ValueError, match="Input is too short"):
            rms._process(data)
        with pytest.raises(ValueError, match="Input is too short"):
            rms.calculate_output_shape(data.shape)

    # -- Layer 3: Numerical verification -----------------------------------

    def test_rms_trend_sine_wave_matches_theoretical_rms(self, pure_sine_440hz_dask: tuple[DaArray, int]) -> None:
        """Steady-state sine RMS approaches 1/sqrt(2).

        Tolerance: rtol=0.1 — windowed RMS frames have boundary effects.
        """
        dask_input, sr = pure_sine_440hz_dask
        rms = RmsTrend(sr, frame_length=self._FRAME, hop_length=self._HOP)
        result = rms.process(dask_input).compute()

        expected_rms = 1 / np.sqrt(2)  # Theoretical RMS for amplitude-1 sine
        np.testing.assert_allclose(
            np.mean(result),
            expected_rms,
            rtol=0.1,  # Boundary frames pull the mean slightly
        )

    def test_rms_trend_am_signal_has_high_variance(self) -> None:
        """Amplitude-modulated signal produces RMS with high variance."""
        t = np.linspace(0, 1, _SR, endpoint=False)
        am = np.array([np.sin(2 * np.pi * 440 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 5 * t))])
        dask_am = da_from_array(am, chunks=(1, -1))
        rms = RmsTrend(_SR, frame_length=self._FRAME, hop_length=self._HOP)

        result_da = rms.process(dask_am)
        assert isinstance(result_da, DaArray)  # Pillar 1: Dask graph preserved
        result = result_da.compute()
        # AM modulation should create significant RMS variation
        assert np.std(result) > 0.1 * np.mean(result)

    def test_rms_trend_db_conversion_matches_formula(self, pure_sine_440hz_dask: tuple[DaArray, int]) -> None:
        """dB output matches 20*log10(RMS/ref).

        Tolerance: rtol=0.1 — windowed boundary effects.
        """
        dask_input, sr = pure_sine_440hz_dask
        rms_db = RmsTrend(sr, dB=True, ref=1.0)
        result = rms_db.process(dask_input).compute()

        expected_rms_linear = 1 / np.sqrt(2)
        expected_rms_db = 20 * np.log10(expected_rms_linear)
        np.testing.assert_allclose(
            np.mean(result),
            expected_rms_db,
            rtol=0.1,
        )

    def test_rms_trend_db_with_custom_ref(self, pure_sine_440hz_dask: tuple[DaArray, int]) -> None:
        """dB output with custom ref matches 20*log10(RMS/ref).

        Tolerance: rtol=0.1 — windowed boundary effects.
        """
        dask_input, sr = pure_sine_440hz_dask
        rms_db = RmsTrend(sr, dB=True, ref=0.5)
        result = rms_db.process(dask_input).compute()

        rms_value = 1 / np.sqrt(2)
        expected_rms_db = 20 * np.log10(rms_value / 0.5)
        np.testing.assert_allclose(
            np.mean(result),
            expected_rms_db,
            rtol=0.1,
        )

    def test_rms_trend_a_weighting_attenuates_low_freq(self) -> None:
        """A-weighting attenuates 50 Hz RMS compared to unweighted."""
        t = np.linspace(0, 1, _SR, endpoint=False)
        low_freq = np.array([np.sin(2 * np.pi * 50 * t)])
        dask_low = da_from_array(low_freq, chunks=(1, -1))

        rms_normal = RmsTrend(_SR)
        rms_aw = RmsTrend(_SR, Aw=True)

        result_normal = rms_normal.process(dask_low)
        result_aw = rms_aw.process(dask_low)
        assert isinstance(result_normal, DaArray)  # Pillar 1: Dask graph preserved
        assert isinstance(result_aw, DaArray)

        assert np.mean(result_aw.compute()) < np.mean(result_normal.compute())

    def test_rms_trend_accepts_tuple_return_from_a_weight(self) -> None:
        """A tuple returned by the mocked A_weight yields a two-dimensional result."""
        rms = RmsTrend(_SR, Aw=True)
        t = np.linspace(0, 1, _SR, endpoint=False)
        arr = np.array([np.sin(2 * np.pi * 440 * t)])
        tuple_result = (arr, None)
        with mock.patch("wandas.processing.temporal.A_weight", return_value=tuple_result):
            result = rms._process(arr)
        assert result.shape[0] == 1
        assert result.ndim == 2

    def test_rms_trend_a_weighting_unexpected_type_raises(self) -> None:
        """A_weight returning unexpected type raises ValueError."""
        rms = RmsTrend(_SR, Aw=True)
        t = np.linspace(0, 1, _SR, endpoint=False)
        arr = np.array([np.sin(2 * np.pi * 440 * t)])
        with mock.patch("wandas.processing.temporal.A_weight", return_value=42):
            with pytest.raises(ValueError, match="A_weighting returned an unexpected type"):
                rms._process(arr)


class TestFixLength:
    """FixLength operation: Layer 1 + Layer 2 + Layer 3 (pad/truncate verification)."""

    _TARGET: int = 8000

    # -- Layer 1: Unit tests -----------------------------------------------

    def test_fix_length_init_with_length(self) -> None:
        """Test FixLength stores target length from samples."""
        fl = FixLength(_SR, length=self._TARGET)
        assert fl.sampling_rate == _SR
        assert fl.target_length == self._TARGET

    def test_fix_length_init_with_duration(self) -> None:
        """Test FixLength computes target length from duration."""
        fl = FixLength(_SR, duration=0.5)
        assert fl.target_length == int(0.5 * _SR)

    def test_fix_length_init_no_param_raises(self) -> None:
        """Test FixLength without length or duration raises ValueError."""
        with pytest.raises(ValueError, match=r"Either length or duration must be provided"):
            FixLength(_SR)

    def test_fix_length_registry_returns_correct_class(self) -> None:
        """Test that FixLength is registered as 'fix_length'."""
        assert get_operation("fix_length") == FixLength
        fl = create_operation("fix_length", 16000, length=12000)
        assert isinstance(fl, FixLength)
        assert fl.target_length == 12000

        fl2 = create_operation("fix_length", 16000, duration=0.75)
        assert isinstance(fl2, FixLength)
        assert fl2.target_length == int(0.75 * 16000)

    # -- Layer 2: Domain (shape + immutability) ----------------------------

    def test_fix_length_preserves_immutability_and_dask_type(self, pure_sine_440hz_dask: tuple[DaArray, int]) -> None:
        """Input unchanged after fix_length; result is DaArray."""
        dask_input, sr = pure_sine_440hz_dask
        fl = FixLength(sr, length=self._TARGET)
        input_copy = dask_input.compute().copy()

        result_da = fl.process(dask_input)

        assert result_da is not dask_input
        np.testing.assert_array_equal(dask_input.compute(), input_copy)
        assert isinstance(result_da, DaArray)

    def test_fix_length_mono_shape(self, pure_sine_440hz_dask: tuple[DaArray, int]) -> None:
        """Mono output shape matches target length."""
        dask_input, sr = pure_sine_440hz_dask
        fl = FixLength(sr, length=self._TARGET)
        result = fl.process(dask_input).compute()
        assert result.shape == (1, self._TARGET)

    def test_fix_length_stereo_shape(self, stereo_sine_440_880hz_dask: tuple[DaArray, int]) -> None:
        """Stereo output shape preserves channels and matches target."""
        dask_input, sr = stereo_sine_440_880hz_dask
        fl = FixLength(sr, length=self._TARGET)
        result = fl.process(dask_input).compute()
        assert result.shape == (2, self._TARGET)

    def test_fix_length_short_signal_reaches_target_shape(self) -> None:
        """A short signal produces the requested output shape."""
        t_short = np.linspace(0, 0.25, int(_SR * 0.25), endpoint=False)
        short_sig = np.array([np.sin(2 * np.pi * 440 * t_short)])
        dask_short = da_from_array(short_sig, chunks=(1, -1))
        fl = FixLength(_SR, length=self._TARGET)

        result_da = fl.process(dask_short)
        assert isinstance(result_da, DaArray)  # Pillar 1: Dask graph preserved
        result = result_da.compute()
        assert result.shape == (1, self._TARGET)

    def test_fix_length_long_signal_reaches_target_shape(self) -> None:
        """A long signal produces the requested output shape."""
        t_long = np.linspace(0, 2, int(_SR * 2), endpoint=False)
        long_sig = np.array([np.sin(2 * np.pi * 440 * t_long)])
        dask_long = da_from_array(long_sig, chunks=(1, -1))
        fl = FixLength(_SR, length=self._TARGET)

        result_da = fl.process(dask_long)
        assert isinstance(result_da, DaArray)  # Pillar 1: Dask graph preserved
        result = result_da.compute()
        assert result.shape == (1, self._TARGET)

    # -- Layer 3: Content verification -------------------------------------

    def test_fix_length_padding_matches_prefix_and_zeros_suffix(self) -> None:
        """The original prefix matches within tolerance; padding is exactly zero."""
        t_short = np.linspace(0, 0.25, int(_SR * 0.25), endpoint=False)
        short_sig = np.array([np.sin(2 * np.pi * 440 * t_short)])
        dask_short = da_from_array(short_sig, chunks=(1, -1))
        fl = FixLength(_SR, length=self._TARGET)

        result_da = fl.process(dask_short)
        assert isinstance(result_da, DaArray)  # Pillar 1: Dask graph preserved
        result = result_da.compute()

        # Compare the original part within numerical tolerance.
        np.testing.assert_allclose(result[0, : short_sig.shape[1]], short_sig[0])
        # Padding is zero
        np.testing.assert_array_equal(
            result[0, short_sig.shape[1] :],
            np.zeros(self._TARGET - short_sig.shape[1]),
        )

    def test_fix_length_truncation_matches_input_prefix(self) -> None:
        """The truncated result matches the input prefix within numerical tolerance."""
        t_long = np.linspace(0, 2, int(_SR * 2), endpoint=False)
        long_sig = np.array([np.sin(2 * np.pi * 440 * t_long)])
        dask_long = da_from_array(long_sig, chunks=(1, -1))
        fl = FixLength(_SR, length=self._TARGET)

        result_da = fl.process(dask_long)
        assert isinstance(result_da, DaArray)  # Pillar 1: Dask graph preserved
        result = result_da.compute()
        np.testing.assert_allclose(result[0], long_sig[0, : self._TARGET])


class TestSoundLevel:
    """SoundLevel operation: Layer 1 + Layer 2 + Layer 3 (theoretical RC + weighted power)."""

    _DURATION: float = 8.0
    _AMPLITUDE: float = 2.0
    _LOW_FREQ: float = 50.0

    # -- Layer 1: Unit tests -----------------------------------------------

    def test_sound_level_init_stores_params(self) -> None:
        """Test SoundLevel stores freq/time weighting and dB flag."""
        op = SoundLevel(_SR, freq_weighting="A", time_weighting="Fast", ref=2e-5, dB=True)
        assert op.sampling_rate == _SR
        assert op.freq_weighting == "A"
        assert op.time_weighting == "Fast"
        assert op.dB is True

    def test_sound_level_snapshots_external_ref_array(self) -> None:
        """Mutating a caller-owned ref array must not change operation config."""
        ref = np.array([1.0])
        op = SoundLevel(_SR, ref=ref, dB=True)

        ref[0] = 100.0

        np.testing.assert_array_equal(op.ref, np.array([1.0]))

    def test_sound_level_defaults_to_linear(self) -> None:
        """Test SoundLevel defaults to linear (dB=False) output."""
        op = SoundLevel(_SR, ref=2e-5)
        assert op.dB is False

    def test_sound_level_db_silence_uses_documented_floor(self) -> None:
        data = da_from_array(np.zeros((1, 8)), chunks=(1, -1))

        result = SoundLevel(_SR, ref=1.0, dB=True).process(data)

        np.testing.assert_array_equal(result.compute(), np.full((1, 8), -200.0))

    def test_sound_level_db_handles_reference_square_underflow_in_log_domain(self) -> None:
        reference = 1e-200
        silence = da_from_array(np.zeros((1, 8)), chunks=(1, -1))
        signal = da_from_array(np.ones((1, 8)), chunks=(1, -1))

        operation = SoundLevel(_SR, ref=reference, freq_weighting="Z", dB=True)
        silent_result_da = operation.process(silence)
        signal_result_da = operation.process(signal)
        silent_result = silent_result_da.compute()
        signal_result = signal_result_da.compute()

        alpha = np.exp(-1.0 / (_SR * operation.time_constant))
        expected_first = 10.0 * np.log10(1.0 - alpha) - 20.0 * np.log10(reference)
        assert isinstance(silent_result_da, DaArray)
        assert isinstance(signal_result_da, DaArray)
        np.testing.assert_array_equal(silent_result, np.full((1, 8), -200.0))
        assert np.isfinite(signal_result).all()
        np.testing.assert_allclose(signal_result[0, 0], expected_first)

    def test_sound_level_internal_calibration_scale_is_validated_and_not_public(self) -> None:
        data = da_from_array(np.ones((2, 4)), chunks=(2, -1))
        operation = SoundLevel(8, dB=True, _calibration_scale=[2.0, 3.0, 4.0])

        assert "_calibration_scale" not in operation.params
        with pytest.raises(ValueError, match="Calibration scale count mismatch"):
            operation.process(data)
        for invalid in ([], 0.0, -1.0, np.nan, np.inf, -np.inf):
            with pytest.raises(ValueError, match="Invalid sound level calibration scale"):
                SoundLevel(8, dB=True, _calibration_scale=invalid)

    @pytest.mark.parametrize("curve", ["A", "C"])
    @pytest.mark.parametrize(
        ("raw_amplitude", "factor", "reference"),
        [
            pytest.param(1.0, 2.5, 1.0, id="normal"),
            pytest.param(1e308, 1e-308, 1.0, id="overflow-cancellation"),
            pytest.param(
                np.nextafter(0.0, 1.0),
                1e308,
                np.nextafter(0.0, 1.0),
                id="underflow-cancellation",
            ),
        ],
    )
    def test_sound_level_frequency_weighting_commutes_with_internal_calibration_scale(
        self,
        curve: str,
        raw_amplitude: float,
        factor: float,
        reference: float,
    ) -> None:
        sampling_rate = 48_000
        t = np.arange(4096, dtype=float) / sampling_rate
        data = np.array([np.sin(2.0 * np.pi * 997.0 * t)]) * raw_amplitude
        effective = data * factor

        calibrated_in_log_domain = SoundLevel(
            sampling_rate,
            ref=reference,
            freq_weighting=curve,
            dB=True,
            _calibration_scale=factor,
        )._process(data)
        calibrated_before_weighting = SoundLevel(
            sampling_rate,
            ref=reference,
            freq_weighting=curve,
            dB=True,
        )._process(effective)

        assert np.isfinite(calibrated_in_log_domain).all()
        tolerance = 3e-12 if raw_amplitude == 1.0 else _EXTREME_CALIBRATION_REGRESSION_ATOL_DB
        np.testing.assert_allclose(
            calibrated_in_log_domain,
            calibrated_before_weighting,
            rtol=0.0,
            atol=tolerance,
        )

    @pytest.mark.parametrize("curve", ["A", "C"])
    def test_sound_level_weighting_preserves_extreme_impulse_decay(self, curve: str) -> None:
        raw = np.zeros((1, 100_000))
        raw[0, 0] = 1e308
        factor = 1e-308

        result = SoundLevel(
            48_000,
            freq_weighting=curve,
            dB=True,
            _calibration_scale=factor,
        )._process(raw)
        expected = SoundLevel(
            48_000,
            freq_weighting=curve,
            dB=True,
        )._process(raw * factor)

        assert np.isfinite(result).all()
        np.testing.assert_allclose(
            result,
            expected,
            rtol=0.0,
            atol=_EXTREME_CALIBRATION_REGRESSION_ATOL_DB,
        )

    @pytest.mark.parametrize("curve", ["A", "C"])
    def test_sound_level_weighting_preserves_nonfinite_state_transitions(self, curve: str) -> None:
        raw = np.array([[1e308, -1e308, np.nan, 1e308, np.inf, 1e308]])
        factor = 1e-308

        result = SoundLevel(
            48_000,
            freq_weighting=curve,
            dB=True,
            _calibration_scale=factor,
        )._process(raw)
        expected = SoundLevel(
            48_000,
            freq_weighting=curve,
            dB=True,
        )._process(raw * factor)
        finite = np.isfinite(expected)

        assert np.isfinite(result[0, :2]).all()
        assert np.isnan(result[0, 2:]).all()
        np.testing.assert_array_equal(np.isnan(result), np.isnan(expected))
        np.testing.assert_array_equal(result == np.inf, expected == np.inf)
        np.testing.assert_allclose(result[finite], expected[finite], rtol=0.0, atol=3e-12)

    @pytest.mark.parametrize(
        ("signal", "reference"),
        [
            pytest.param(1e-200, 1e-200, id="tiny-signal-tiny-reference"),
            pytest.param(1e200, 1.0, id="huge-signal"),
            pytest.param(1e200, 1e-200, id="huge-ratio"),
        ],
    )
    def test_sound_level_db_is_range_safe_on_signal_and_reference_sides(
        self,
        signal: float,
        reference: float,
    ) -> None:
        data = da_from_array(np.full((1, 8), signal), chunks=(1, -1))
        operation = SoundLevel(_SR, ref=reference, freq_weighting="Z", dB=True)

        result = operation.process(data)
        computed = result.compute()

        alpha = np.exp(-1.0 / (_SR * operation.time_constant))
        expected_first = 10.0 * np.log10(1.0 - alpha) + 20.0 * (np.log10(signal) - np.log10(reference))
        assert isinstance(result, DaArray)
        assert np.isfinite(computed).all()
        np.testing.assert_allclose(computed[0, 0], expected_first, atol=1e-11)

    def test_sound_level_db_preserves_power_below_the_fast_beta_threshold(self) -> None:
        signal = 1e-161
        reference = 1e-200
        data = da_from_array(np.full((1, 4), signal), chunks=(1, -1))
        operation = SoundLevel(
            48000,
            ref=reference,
            freq_weighting="Z",
            time_weighting="Fast",
            dB=True,
        )

        result = operation.process(data)

        alpha = np.exp(-1.0 / (48000.0 * operation.time_constant))
        sample_numbers = np.arange(1.0, 5.0)
        accumulated_fraction = -np.expm1(sample_numbers * np.log(alpha))
        expected = 10.0 * np.log10(accumulated_fraction) + 20.0 * (np.log10(signal) - np.log10(reference))
        assert isinstance(result, DaArray)
        computed = result.compute()[0]
        assert np.isfinite(computed).all()
        np.testing.assert_allclose(computed, expected, rtol=0.0, atol=5e-11)

    def test_sound_level_db_preserves_reference_relevant_power_after_linear_decay_underflows(self) -> None:
        reference = 1e-200
        raw = np.zeros((1, 110))
        raw[0, 0] = 1.0
        data = da_from_array(raw, chunks=(1, -1))
        operation = SoundLevel(
            1.0,
            ref=reference,
            freq_weighting="Z",
            time_weighting="Fast",
            dB=True,
        )

        result = operation.process(data)

        alpha = np.exp(-1.0 / operation.time_constant)
        beta = 1.0 - alpha
        sample_numbers = np.arange(raw.shape[-1])
        expected = 10.0 * np.log10(beta) + sample_numbers * 10.0 * np.log10(alpha) - 20.0 * np.log10(reference)
        assert isinstance(result, DaArray)
        computed = result.compute()[0]
        np.testing.assert_allclose(computed, expected, rtol=0.0, atol=5e-11)
        np.testing.assert_allclose(computed[[94, 109]], expected[[94, 109]], rtol=0.0, atol=5e-11)
        assert (computed[[94, 109]] > -200.0).all()

    def test_sound_level_db_avoids_reference_relevant_subnormal_quantization(self) -> None:
        signal = 2.0372769278194342e-160
        reference = 2.434910213969903e-152
        data = da_from_array(np.array([[signal]]), chunks=(1, -1))
        operation = SoundLevel(
            48000,
            ref=reference,
            freq_weighting="Z",
            time_weighting="Fast",
            dB=True,
        )

        result = operation.process(data)

        alpha = np.exp(-1.0 / (48000.0 * operation.time_constant))
        expected = 10.0 * np.log10(1.0 - alpha) + 20.0 * (np.log10(signal) - np.log10(reference))
        assert isinstance(result, DaArray)
        np.testing.assert_allclose(result.compute()[0, 0], expected, rtol=0.0, atol=5e-11)
        np.testing.assert_allclose(expected, -199.3305321036945, rtol=0.0, atol=5e-11)

    def test_sound_level_db_matches_square_then_divide_at_normal_scale(self) -> None:
        data = np.array([[0.25, -0.5, 1.0, -2.0, 0.125, 0.75, -1.25, 0.5]])
        operation = SoundLevel(_SR, ref=0.25, freq_weighting="Z", dB=True)
        current = operation._process(data)
        alpha = np.exp(-1.0 / (_SR * operation.time_constant))
        smoothed = scipy_signal.lfilter([1.0 - alpha], [1.0, -alpha], np.square(data), axis=-1)
        direct = 10.0 * np.log10(smoothed / 0.25**2)

        np.testing.assert_allclose(current, direct, rtol=1e-11, atol=1e-11)

    def test_sound_level_db_selects_fast_and_log_power_paths(self) -> None:
        normal = np.ones((1, 8))
        extreme = np.full((1, 8), 1e200)

        with mock.patch(
            "wandas.processing.temporal._exponential_power_log",
            wraps=_exponential_power_log,
        ) as stable_path:
            SoundLevel(_SR, dB=True)._process(normal)
            stable_path.assert_not_called()
        with mock.patch(
            "wandas.processing.temporal._exponential_power_log",
            wraps=_exponential_power_log,
        ) as stable_path:
            SoundLevel(_SR, dB=True)._process(extreme)
            stable_path.assert_called_once()

    def test_sound_level_db_preserves_zero_nan_and_infinity_state_transitions(self) -> None:
        data = np.array(
            [
                [0.0, 1.0, np.nan, 1.0, 1.0],
                [0.0, 1.0, np.inf, 1.0, 1.0],
            ]
        )

        result = SoundLevel(_SR, ref=[1.0, 1.0], freq_weighting="Z", dB=True)._process(data)

        assert (result[:, 0] == -200.0).all()
        assert np.isfinite(result[:, 1]).all()
        assert np.isnan(result[0, 2:]).all()
        assert (result[1, 2:] == np.inf).all()

    @pytest.mark.parametrize("alpha", [0.0, 0.75])
    def test_log_exponential_power_matches_scipy_filter(self, alpha: float) -> None:
        data = np.array([[0.25, -0.5, 1.0, -2.0]])

        log_power = _exponential_power_log(data, alpha)
        expected = scipy_signal.lfilter([1.0 - alpha], [1.0, -alpha], np.square(data), axis=-1)

        np.testing.assert_allclose(np.exp(log_power), expected, rtol=1e-14, atol=1e-14)

    def test_sound_level_registry_returns_correct_class(self) -> None:
        """Test that SoundLevel is registered as 'sound_level'."""
        assert get_operation("sound_level") == SoundLevel
        op = create_operation("sound_level", 16000, freq_weighting="A", time_weighting="Slow", ref=2e-5, dB=True)
        assert isinstance(op, SoundLevel)
        assert op.freq_weighting == "A"
        assert op.time_weighting == "Slow"
        assert op.dB is True

    # -- Layer 2: Domain (shape + dtype + immutability) --------------------

    def test_sound_level_preserves_shape(self) -> None:
        """Output shape matches input shape."""
        t = np.linspace(0, self._DURATION, int(self._DURATION * _SR), endpoint=False)
        sig = np.array([self._AMPLITUDE * np.sin(2 * np.pi * self._LOW_FREQ * t)])
        dask_sig = da_from_array(sig, chunks=(1, -1))

        op = SoundLevel(_SR, ref=1.0)
        result_da = op.process(dask_sig)
        assert isinstance(result_da, DaArray)  # Pillar 1: Dask graph preserved
        result = result_da.compute()
        assert result.shape == sig.shape

    def test_sound_level_linear_default_matches_explicit(self) -> None:
        """Default (dB=False) equals explicit linear output."""
        t = np.linspace(0, self._DURATION, int(self._DURATION * _SR), endpoint=False)
        sig = np.array([self._AMPLITUDE * np.sin(2 * np.pi * self._LOW_FREQ * t)])
        dask_sig = da_from_array(sig, chunks=(1, -1))

        default_op = SoundLevel(_SR, ref=2e-5)
        explicit_op = SoundLevel(_SR, ref=2e-5, dB=False)
        default_da = default_op.process(dask_sig)
        explicit_da = explicit_op.process(dask_sig)
        assert isinstance(default_da, DaArray)  # Pillar 1: Dask graph preserved
        assert isinstance(explicit_da, DaArray)
        np.testing.assert_allclose(
            default_da.compute(),
            explicit_da.compute(),
        )

    def test_sound_level_int_input_returns_float64(self) -> None:
        """Integer input produces float64 output."""
        signal_int = np.array([[0, 1000, -1000, 500, -500, 250, -250]], dtype=np.int16)
        signal_float = signal_int.astype(np.float64)
        dask_int = da_from_array(signal_int, chunks=(1, -1))
        dask_float = da_from_array(signal_float, chunks=(1, -1))

        op = SoundLevel(_SR, ref=1.0, freq_weighting="Z", time_weighting="Fast", dB=False)

        int_result_da = op.process(dask_int)
        float_result_da = op.process(dask_float)

        assert int_result_da.dtype == np.float64
        int_result = int_result_da.compute()
        float_result = float_result_da.compute()
        assert int_result.dtype == np.float64
        # Default tolerance: same algorithm, different input dtypes (int16 vs float64)
        np.testing.assert_allclose(int_result, float_result)

    def test_sound_level_float32_preserves_dtype(self) -> None:
        """float32 input keeps float32 output."""
        t = np.linspace(0, self._DURATION, int(self._DURATION * _SR), endpoint=False)
        sig_f32 = (self._AMPLITUDE * np.sin(2 * np.pi * self._LOW_FREQ * t)).astype(np.float32).reshape(1, -1)
        dask_f32 = da_from_array(sig_f32, chunks=(1, -1))

        op = SoundLevel(_SR, ref=1.0, freq_weighting="Z", time_weighting="Fast", dB=False)
        result_da = op.process(dask_f32)
        result = result_da.compute()

        assert result_da.dtype == np.float32
        assert result.dtype == np.float32

    def test_sound_level_float32_db_preserves_dtype_and_aliases(self) -> None:
        """float32 dB output normalizes aliases and preserves float32 dtype.

        Tolerance: rtol=1e-4, atol=1e-4 — float32 lfilter/log10 precision.
        """
        t = np.linspace(0, self._DURATION, int(self._DURATION * _SR), endpoint=False)
        sig_f32 = (self._AMPLITUDE * np.sin(2 * np.pi * self._LOW_FREQ * t)).astype(np.float32).reshape(1, -1)
        dask_f32 = da_from_array(sig_f32, chunks=(1, -1))

        f32_op = SoundLevel(_SR, ref=1.0, freq_weighting=None, time_weighting="s", dB=True)
        f64_ref = SoundLevel(_SR, ref=1.0, freq_weighting="Z", time_weighting="Slow", dB=True)

        result_da = f32_op.process(dask_f32)
        result = result_da.compute()
        reference = f64_ref.process(dask_f32.astype(np.float64)).compute()

        assert f32_op.freq_weighting == "Z"
        assert f32_op.time_weighting == "Slow"
        assert result_da.dtype == np.float32
        assert result.dtype == np.float32
        np.testing.assert_allclose(
            result,
            reference,
            rtol=1e-4,
            atol=1e-4,  # float32 precision limits
        )

    # -- Layer 3: Theoretical verification ---------------------------------

    @pytest.mark.parametrize(("curve", "expected_gain"), [("Z", 1.0), ("A", None), ("C", None)])
    def test_sound_level_db_matches_theoretical_weighted_power(self, curve: str, expected_gain: float | None) -> None:
        """Steady-state dB output matches theoretical (A*G/sqrt(2))^2.

        Tolerance: rtol=1e-6 — float64 IIR filter steady state.
        """
        t = np.linspace(0, self._DURATION, int(self._DURATION * _SR), endpoint=False)
        sig = np.array([self._AMPLITUDE * np.sin(2 * np.pi * self._LOW_FREQ * t)])
        dask_sig = da_from_array(sig, chunks=(1, -1))

        if expected_gain is None:
            sos = frequency_weighting(_SR, curve=curve, output="sos")
            _, response = scipy_signal.freqz_sos(sos, worN=self._LOW_FREQ, fs=_SR)
            expected_gain = float(np.abs(np.asarray(response)).item())

        expected_rms = (self._AMPLITUDE * expected_gain) / np.sqrt(2.0)
        expected_power = expected_rms**2

        op = SoundLevel(_SR, ref=1.0, freq_weighting=curve, time_weighting="Fast", dB=True)
        result_db = op.process(dask_sig).compute()

        steady_state_db = result_db[..., result_db.shape[-1] // 2 :]
        measured_power = np.mean(10.0 ** (steady_state_db / 10.0))

        np.testing.assert_allclose(
            measured_power,
            expected_power,
            rtol=1e-6,
            atol=0.0,
        )

    def test_sound_level_pa_reference_produces_known_db_spl(self) -> None:
        """A 0.2 Pa steady pressure is 80 dB SPL re 20 µPa.

        Tolerance: atol=1e-10 dB after 8 s — Fast exponential startup has
        decayed to machine precision.
        """
        pressure = np.full((1, int(self._DURATION * _SR)), 0.2, dtype=np.float64)
        dask_pressure = da_from_array(pressure, chunks=(1, -1))

        result = SoundLevel(
            _SR,
            ref=2e-5,
            freq_weighting="Z",
            time_weighting="Fast",
            dB=True,
        ).process(dask_pressure)

        np.testing.assert_allclose(result.compute()[0, -1], 80.0, atol=1e-10)

    def test_sound_level_db_names_reference_through_numerical_offset(self) -> None:
        """Changing only the amplitude reference shifts every finite dB value."""
        pressure = np.full((1, _SR), 0.2, dtype=np.float64)
        dask_pressure = da_from_array(pressure, chunks=(1, -1))
        db_spl = SoundLevel(_SR, ref=2e-5, freq_weighting="Z", dB=True).process(dask_pressure).compute()
        relative_db = SoundLevel(_SR, ref=1.0, freq_weighting="Z", dB=True).process(dask_pressure).compute()

        expected_offset = 20.0 * np.log10(1.0 / 2e-5)
        np.testing.assert_allclose(db_spl - relative_db, expected_offset, rtol=1e-12)

    @pytest.mark.parametrize(("curve", "expected_gain"), [("Z", 1.0), ("A", None), ("C", None)])
    def test_sound_level_linear_squared_output_matches_theoretical_weighted_power(
        self, curve: str, expected_gain: float | None
    ) -> None:
        """Squared linear output matches theoretical time-weighted power.

        Tolerance: rtol=1e-6 — float64 IIR filter steady state.
        """
        t = np.linspace(0, self._DURATION, int(self._DURATION * _SR), endpoint=False)
        sig = np.array([self._AMPLITUDE * np.sin(2 * np.pi * self._LOW_FREQ * t)])
        dask_sig = da_from_array(sig, chunks=(1, -1))

        if expected_gain is None:
            sos = frequency_weighting(_SR, curve=curve, output="sos")
            _, response = scipy_signal.freqz_sos(sos, worN=self._LOW_FREQ, fs=_SR)
            expected_gain = float(np.abs(np.asarray(response)).item())

        expected_rms = (self._AMPLITUDE * expected_gain) / np.sqrt(2.0)
        expected_power = expected_rms**2

        op = SoundLevel(_SR, ref=1.0, freq_weighting=curve, time_weighting="Fast", dB=False)
        result_rms = op.process(dask_sig).compute()
        steady_state_rms = result_rms[..., result_rms.shape[-1] // 2 :]
        measured_power = np.mean(np.square(steady_state_rms))

        np.testing.assert_allclose(
            measured_power,
            expected_power,
            rtol=1e-6,
            atol=0.0,
        )

    @pytest.mark.parametrize(("time_weighting", "tau"), [("Fast", 0.125), ("Slow", 1.0)])
    def test_sound_level_rc_step_response_matches_theory(self, time_weighting: str, tau: float) -> None:
        """Time weighting follows theoretical discrete-time RC step response.

        Tolerance: rtol=1e-6 — float64 exponential filter precision.
        """
        step_start = _SR
        step_amplitude = 0.5
        step_signal: NDArrayReal = np.zeros((1, 4 * _SR), dtype=np.float64)
        step_signal[0, step_start:] = step_amplitude
        dask_step = da_from_array(step_signal, chunks=(1, -1))

        op = SoundLevel(_SR, ref=1.0, freq_weighting="Z", time_weighting=time_weighting, dB=True)
        result_db = op.process(dask_step).compute()

        measured_power = 10.0 ** (result_db / 10.0)
        alpha = np.exp(-1.0 / (_SR * tau))
        num_samples = step_signal.shape[-1] - step_start
        n = np.arange(num_samples, dtype=np.float64)
        input_power = step_amplitude**2
        expected_power = input_power * (1.0 - alpha ** (n + 1.0))

        np.testing.assert_allclose(
            measured_power[0, step_start:],
            expected_power,
            rtol=1e-6,
            atol=0.0,
        )


# Register FixLength in the operation registry (if not done in __init__.py)
register_operation(FixLength)


class TestRmsTrendMetadataUpdates:
    """Test metadata updates for RmsTrend operation."""

    def test_rms_trend_metadata_updates(self) -> None:
        """Test that RmsTrend returns correct metadata updates."""
        operation = RmsTrend(sampling_rate=44100, frame_length=2048, hop_length=512)

        updates = operation.get_metadata_updates()

        assert "sampling_rate" in updates
        expected_sr = 44100 / 512
        # Default tolerance: exact integer division (sampling_rate / hop_length)
        np.testing.assert_allclose(updates["sampling_rate"], expected_sr)

    def test_rms_trend_metadata_with_different_hop_length(self) -> None:
        """Test metadata updates with different hop_length values."""
        hop_length = 256
        operation = RmsTrend(sampling_rate=48000, frame_length=2048, hop_length=hop_length)

        updates = operation.get_metadata_updates()

        expected_sr = 48000 / hop_length
        # Default tolerance: exact integer division (sampling_rate / hop_length)
        np.testing.assert_allclose(updates["sampling_rate"], expected_sr)


class TestTemporalHelperMethods:
    """Target helper methods and edge branches for temporal operations."""

    def test_resampling_helper_methods(self) -> None:
        """Resampling helper methods should report output metadata consistently."""
        operation = ReSampling(44100, 22050)

        assert operation.get_metadata_updates() == {"sampling_rate": 22050}
        assert operation.calculate_output_shape((2, 441)) == (2, 221)
        assert operation.get_display_name() == "rs"

    def test_fix_length_helper_methods(self) -> None:
        """FixLength helper methods should expose target length metadata."""
        operation = FixLength(16000, duration=0.25)

        assert operation.target_length == 4000
        assert operation.calculate_output_shape((2, 16000)) == (2, 4000)
        assert operation.get_display_name() == "fix"

    def test_rms_trend_helper_methods(self) -> None:
        """RmsTrend helper methods should report derived sampling information."""
        operation = RmsTrend(16000, frame_length=512, hop_length=128, dB=True)

        assert operation.get_display_name() == "RMS"
        assert operation.get_metadata_updates() == {"sampling_rate": 125.0}
        assert operation.calculate_output_shape((2, 16000)) == (2, 126)

    def test_sound_level_helper_methods_and_reference_validation(self) -> None:
        """SoundLevel helper methods should validate references and expose helpers."""
        linear_operation = SoundLevel(
            16000,
            ref=1.0,
            freq_weighting=None,
            time_weighting="fast",
            dB=False,
        )
        db_operation = SoundLevel(
            16000,
            ref=[1.0, 2.0],
            freq_weighting="c",
            time_weighting="s",
            dB=True,
        )

        assert linear_operation.calculate_output_shape((2, 16)) == (2, 16)
        assert linear_operation.time_constant == 0.125
        assert linear_operation.get_display_name() == "ZFRMS"
        np.testing.assert_array_equal(linear_operation._reference_values(2), np.array([1.0, 1.0]))
        np.testing.assert_array_equal(SoundLevel(16000, ref=[1.0])._reference_values(1), np.array([1.0]))
        assert linear_operation._output_dtype(np.dtype(np.float32)) == np.dtype(np.float32)
        assert linear_operation._output_dtype(np.dtype(np.int16)) == np.dtype(np.float64)

        assert db_operation.time_weighting == "Slow"
        assert db_operation.freq_weighting == "C"
        assert db_operation.time_constant == 1.0
        assert db_operation.get_display_name() == "LCS"
        np.testing.assert_array_equal(db_operation._reference_values(2), np.array([1.0, 2.0]))

        with pytest.raises(ValueError, match="Reference count mismatch"):
            db_operation._reference_values(3)

        for db_output in (False, True):
            for invalid_ref in ([], 0.0, -1.0, np.nan, np.inf, -np.inf):
                with pytest.raises(ValueError, match="Invalid sound level reference"):
                    SoundLevel(16000, ref=invalid_ref, dB=db_output)

        with pytest.raises(ValueError, match="Invalid frequency weighting"):
            SoundLevel(16000, ref=1.0, freq_weighting="B")

        with pytest.raises(ValueError, match="Invalid time weighting"):
            SoundLevel(16000, ref=1.0, time_weighting="Medium")
