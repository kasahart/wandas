"""Every ChannelFrame analysis method against the same input invariants.

Per-operation tests each check their own subset of inputs. This matrix lists
every public analysis method of ``ChannelFrame`` once and runs each invariant
over the whole list, so a property that holds for one operation is checked
for all of them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import dask.array as da
import numpy as np
import pytest

from tests.frame_helpers import channel_first_values
from wandas.core.base_frame import BaseFrame
from wandas.frames.channel import ChannelFrame
from wandas.frames.segments import ChannelFrameSegments

_SPEC_DOC = "docs/src/contributing/component-test-specification.md"
_SR = 48_000
_N_SAMPLES = _SR // 2
_LABELS = ["left", "right"]
_FACTORS = (3.0, 0.25)
# Rounding of one multiplication per sample: the factor is applied before or after the level formula.
_CALIBRATION_RTOL = 1e-12


def _samples() -> np.ndarray:
    """Two different channels: a tone, and a quieter tone with noise."""
    time = np.arange(_N_SAMPLES) / _SR
    noise = np.random.default_rng(0).standard_normal(_N_SAMPLES)
    return 0.1 * np.stack(
        [
            np.sin(2 * np.pi * 440 * time),
            0.5 * np.sin(2 * np.pi * 1000 * time) + 0.05 * noise,
        ]
    )


def _frame(values: np.ndarray, unit: str = "Pa") -> ChannelFrame:
    labels = _LABELS[: values.shape[0]]
    return ChannelFrame.from_numpy(values, sampling_rate=_SR, ch_labels=labels, ch_units=[unit] * len(labels))


def _values(result: Any) -> np.ndarray:
    """Return the computed values of any operation result with the channel axis kept."""
    if isinstance(result, BaseFrame):
        return channel_first_values(result)
    if isinstance(result, ChannelFrameSegments):
        return np.asarray(result.to_numpy())
    return np.asarray(result)


@dataclass(frozen=True)
class Case:
    """One public analysis method and how the invariants apply to it."""

    apply: Callable[[ChannelFrame], Any]
    # The output unit for a "Pa" input; None for results that are not Frames.
    unit: str | None = "Pa"
    # False when one output channel reads more than one input channel (sums, pairs, trigger cuts).
    channelwise: bool = True
    # Why integer samples are not compared against float64 samples (None: compared).
    integer_exempt: str | None = None
    # True when integer samples stay integers: selection copies them, sum() adds them exactly.
    keeps_integer_dtype: bool = False
    # Why a NaN in the other channel is not checked (None: checked).
    nan_exempt: str | None = None
    # True when a NaN elsewhere in the frame may move this channel by rounding (not by a NaN).
    nan_moves_rounding: bool = False
    # Where the channel axis is in the computed values; segments are (segment, channel, sample).
    channel_axis: int = 0
    # Input unit; integration needs a unit it can integrate.
    input_unit: str = "Pa"


_HPSS_INT = "librosa rejects integer audio (test_hpss_integer_input_keeps_whole_frame_exception)"
_HPSS_NAN = "librosa rejects non-finite audio for the whole frame"
# sound_level(dB=True) picks its overflow-safe evaluation once per frame, so a
# non-finite sample in one channel changes the rounding of the others.
_NAN_ROUNDING_ATOL_DB = 1e-9
# MoSQITo returns finite values for the channel holding the NaN
# (https://github.com/kasahart/wandas/issues/727); every other method must return a NaN there.
_NAN_ABSORBED = frozenset({"loudness_zwtv", "loudness_zwst", "roughness_dw", "roughness_dw_spec", "sharpness_din"})

# Keyed by the public ChannelFrame attribute the case exercises.
CASES: dict[str, Case] = {
    # ChannelProcessingMixin
    "high_pass_filter": Case(lambda f: f.high_pass_filter(100)),
    "low_pass_filter": Case(lambda f: f.low_pass_filter(2000)),
    "band_pass_filter": Case(lambda f: f.band_pass_filter(100, 2000)),
    "band_stop_filter": Case(lambda f: f.band_stop_filter(100, 2000)),
    "normalize": Case(lambda f: f.normalize()),
    "remove_dc": Case(lambda f: f.remove_dc()),
    "envelope": Case(lambda f: f.envelope()),
    "integrate": Case(lambda f: f.integrate(), unit="m/s", input_unit="m/s^2"),
    "a_weighting": Case(lambda f: f.a_weighting()),
    "abs": Case(lambda f: f.abs()),
    "power": Case(lambda f: f.power(2), unit="Pa^2"),
    "sum": Case(lambda f: f.sum(), channelwise=False, keeps_integer_dtype=True),
    "mean": Case(lambda f: f.mean(), channelwise=False),
    "trim": Case(lambda f: f.trim(0.1, 0.3), keeps_integer_dtype=True),
    "fix_length": Case(lambda f: f.fix_length(length=_N_SAMPLES + 100), keeps_integer_dtype=True),
    "rms_trend": Case(lambda f: f.rms_trend()),
    "sound_level": Case(
        lambda f: f.sound_level(freq_weighting="A", dB=True), unit="dB SPL re 2e-05 Pa", nan_moves_rounding=True
    ),
    "channel_difference": Case(lambda f: f.channel_difference(len(f) - 1), channelwise=False),
    "resampling": Case(lambda f: f.resampling(16_000)),
    "hpss_harmonic": Case(lambda f: f.hpss_harmonic(), integer_exempt=_HPSS_INT, nan_exempt=_HPSS_NAN),
    "hpss_percussive": Case(lambda f: f.hpss_percussive(), integer_exempt=_HPSS_INT, nan_exempt=_HPSS_NAN),
    "loudness_zwtv": Case(lambda f: f.loudness_zwtv(), unit="sone"),
    "loudness_zwst": Case(lambda f: f.loudness_zwst(), unit=None),
    "roughness_dw": Case(lambda f: f.roughness_dw(), unit="asper"),
    "roughness_dw_spec": Case(lambda f: f.roughness_dw_spec(), unit="asper/Bark"),
    "fade": Case(lambda f: f.fade(fade_ms=10)),
    "sharpness_din": Case(lambda f: f.sharpness_din(), unit="acum"),
    "sharpness_din_st": Case(lambda f: f.sharpness_din_st(), unit=None),
    # ChannelTransformMixin
    "cepstrum": Case(lambda f: f.cepstrum()),
    "fft": Case(lambda f: f.fft()),
    "welch": Case(lambda f: f.welch()),
    "noct_spectrum": Case(lambda f: f.noct_spectrum()),
    "stft": Case(lambda f: f.stft()),
    "coherence": Case(lambda f: f.coherence(), unit="1", channelwise=False),
    "cross_correlation": Case(lambda f: f.cross_correlation(), unit="1", channelwise=False),
    "csd": Case(lambda f: f.csd(), unit="Pa^2", channelwise=False),
    "transfer_function": Case(lambda f: f.transfer_function(), unit="1", channelwise=False),
    # ChannelFrame
    "rms": Case(lambda f: f.rms, unit=None),
    "crest_factor": Case(lambda f: f.crest_factor, unit=None),
    "peak": Case(lambda f: f.peak, unit=None),
    "kurtosis": Case(lambda f: f.kurtosis, unit=None),
    "leq": Case(lambda f: f.leq(freq_weighting="A"), unit=None),
    "percentile_levels": Case(lambda f: f.percentile_levels([10, 90]), unit=None, nan_moves_rounding=True),
    "segment": Case(
        lambda f: f.segment([0.05, 0.2], duration=0.05), unit=None, keeps_integer_dtype=True, channel_axis=1
    ),
    "trigger": Case(
        lambda f: f.trigger(threshold=0.02, duration=0.01),
        unit=None,
        keeps_integer_dtype=True,
        channelwise=False,
        channel_axis=1,
    ),
}

# Public ChannelFrame attributes that are not analysis of the samples, with the reason.
NOT_ANALYSIS: dict[str, str] = {
    "apply": "runs a caller-supplied operation",
    "add_channel": "channel collection",
    "concat_frame": "channel collection",
    "remove_channel": "channel collection",
    "mix": "combines two frames",
    "with_calibration": "metadata; exercised by the calibration invariant",
    "derive_calibration": "metadata",
    "duration": "time axis",
    "n_samples": "time axis",
    "source_time": "time axis",
    "time": "time axis",
    "info": "display",
    "describe": "display",
    "plot": "display",
    "rms_plot": "display",
    "from_file": "construction and I/O",
    "from_ndarray": "construction and I/O",
    "from_numpy": "construction and I/O",
    "load": "construction and I/O",
    "read_csv": "construction and I/O",
    "read_wav": "construction and I/O",
    "to_wav": "construction and I/O",
}

_CASE_IDS = list(CASES)


def _public_names(owner: type) -> set[str]:
    return {name for name in vars(owner) if not name.startswith("_")}


def test_every_public_channel_frame_method_is_listed() -> None:
    # ChannelFrame and every wandas mixin in its bases, so a new mixin is covered too.
    # BaseFrame holds what all Frame types share (metadata, lineage, storage).
    owners = [
        owner for owner in ChannelFrame.__mro__ if owner.__module__.startswith("wandas.") and owner is not BaseFrame
    ]
    assert len(owners) >= 3
    public = set().union(*(_public_names(owner) for owner in owners))
    listed = set(CASES) | set(NOT_ANALYSIS)

    missing = sorted(public - listed)
    stale = sorted(listed - public)
    both = sorted(set(CASES) & set(NOT_ANALYSIS))

    assert not (missing or stale or both), (
        "The ChannelFrame input-invariant matrix no longer matches ChannelFrame's public methods\n"
        f"  Not listed: {missing}\n"
        f"  Listed but no longer public: {stale}\n"
        f"  Listed twice: {both}\n"
        "Rule: every public analysis method of ChannelFrame runs the shared input invariants "
        f"(see {_SPEC_DOC}, X-06).\n"
        "Fix: in tests/frames/test_operation_input_invariants.py add a new analysis method to CASES, "
        "add any other new public name to NOT_ANALYSIS with its reason, and remove the stale names."
    )


@pytest.mark.parametrize("name", _CASE_IDS)
def test_lazy_input_is_read_only_for_values_and_matches_in_memory_input(name: str) -> None:
    case = CASES[name]
    samples = _samples()
    # Each frame owns its buffer, so an operation writing into its input cannot also rewrite the reference.
    in_memory = _frame(samples.copy(), case.input_unit)
    reads: list[int] = []

    def read(block: np.ndarray) -> np.ndarray:
        # Dask probes the function with an empty block to learn the result type.
        if block.size:
            reads.append(block.size)
        return block

    # A source split along time, as a file reader may deliver it. The Frame joins
    # the time axis lazily, so every operation sees one block per channel.
    source = da.from_array(samples.copy(), chunks=(1, 7001)).map_blocks(read, dtype=samples.dtype)
    lazy = ChannelFrame(
        source,
        sampling_rate=_SR,
        channel_metadata=[{"label": label, "unit": case.input_unit} for label in _LABELS],
    )
    label_before = lazy.label
    history_before = list(lazy.operation_history)
    assert reads == []

    result = case.apply(lazy)

    assert isinstance(result, BaseFrame) == (case.unit is not None), (
        f"CASES[{name!r}].unit must be the result unit for a Frame result and None otherwise"
    )
    if isinstance(result, BaseFrame):
        assert reads == [], f"{name} read the samples before its values were requested"
    np.testing.assert_array_equal(_values(result), _values(case.apply(in_memory)))
    assert reads != []
    np.testing.assert_array_equal(channel_first_values(lazy), samples)
    np.testing.assert_array_equal(channel_first_values(in_memory), samples)
    assert lazy.label == label_before
    assert list(lazy.operation_history) == history_before
    assert [channel.unit for channel in lazy.channels] == [case.input_unit] * 2


@pytest.mark.parametrize("name", _CASE_IDS)
def test_calibrated_frame_matches_frame_holding_calibrated_samples(name: str) -> None:
    case = CASES[name]
    samples = _samples()
    calibrated = _frame(samples, case.input_unit).with_calibration(list(_FACTORS))
    physical = _frame(samples * np.array(_FACTORS)[:, None], case.input_unit)

    actual = _values(case.apply(calibrated))
    expected = _values(case.apply(physical))

    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=_CALIBRATION_RTOL, atol=0.0)


@pytest.mark.parametrize("name", [name for name in _CASE_IDS if CASES[name].integer_exempt is None])
def test_integer_samples_match_the_same_samples_as_float64(name: str) -> None:
    case = CASES[name]
    # Whole-number samples of a few Pa keep MoSQITo within its level range.
    integers = np.round(_samples() * 30).astype(np.int32)

    from_integer = case.apply(_frame(integers, case.input_unit))
    from_float = case.apply(_frame(integers.astype(np.float64), case.input_unit))

    actual = _values(from_integer)
    np.testing.assert_array_equal(actual, _values(from_float))
    if case.keeps_integer_dtype:
        assert np.issubdtype(actual.dtype, np.integer)
    else:
        assert actual.dtype in (np.dtype(np.float64), np.dtype(np.complex128))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(
    "name", [name for name in _CASE_IDS if CASES[name].channelwise and CASES[name].nan_exempt is None]
)
def test_nan_in_one_channel_stays_out_of_the_other_channel(name: str) -> None:
    case = CASES[name]
    samples = _samples()
    with_nan = samples.copy()
    # 0.21 s: inside the window trim() and segment() keep.
    with_nan[0, 10_000] = np.nan

    actual = _values(case.apply(_frame(with_nan, case.input_unit)))
    expected = _values(case.apply(_frame(samples, case.input_unit)))

    clean_actual = np.take(actual, 1, axis=case.channel_axis)
    clean_expected = np.take(expected, 1, axis=case.channel_axis)
    # The NaN must reach the result, or the comparison below proves nothing.
    assert np.isnan(np.take(actual, 0, axis=case.channel_axis)).any() != (name in _NAN_ABSORBED), (
        f"{name}: whether NaN reaches the result of its own channel changed. "
        "Rule: NaN input gives NaN, except the MoSQITo metrics listed in _NAN_ABSORBED (see issue #727). "
        "Fix: update _NAN_ABSORBED in this file and the Notes in the method docstring."
    )
    if case.nan_moves_rounding:
        np.testing.assert_allclose(clean_actual, clean_expected, rtol=0.0, atol=_NAN_ROUNDING_ATOL_DB)
    else:
        np.testing.assert_array_equal(clean_actual, clean_expected)


@pytest.mark.parametrize("name", [name for name in _CASE_IDS if CASES[name].unit is not None])
def test_result_keeps_labels_order_and_states_its_unit(name: str) -> None:
    case = CASES[name]

    result = case.apply(_frame(_samples(), case.input_unit))

    assert isinstance(result, BaseFrame)
    assert {channel.unit for channel in result.channels} == {case.unit}
    if case.channelwise:
        assert result.n_channels == 2
        assert ["left" in result.labels[0], "right" in result.labels[1]] == [True, True]
        assert "right" not in result.labels[0]
        assert "left" not in result.labels[1]


@pytest.mark.parametrize("name", _CASE_IDS)
def test_single_channel_frame_keeps_one_channel(name: str) -> None:
    case = CASES[name]
    mono = _frame(_samples()[:1], case.input_unit)
    stereo = _frame(_samples(), case.input_unit)

    actual = _values(case.apply(mono))
    reference = _values(case.apply(stereo))

    assert actual.shape[case.channel_axis] == 1
    if case.channelwise:
        np.testing.assert_array_equal(
            np.take(actual, 0, axis=case.channel_axis), np.take(reference, 0, axis=case.channel_axis)
        )


_SHAPE_PRESERVING: dict[str, Callable[[ChannelFrame], ChannelFrame]] = {
    "abs": lambda f: f.abs(),
    "power": lambda f: f.power(2),
    "remove_dc": lambda f: f.remove_dc(),
    "channel_difference": lambda f: f.channel_difference(1),
    "add": lambda f: f + f,
    "multiply": lambda f: f * 2,
}


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("name", list(_SHAPE_PRESERVING))
@pytest.mark.parametrize("n_samples", [0, 1])
def test_shape_preserving_operation_keeps_an_empty_or_one_sample_frame(name: str, n_samples: int) -> None:
    source = _frame(_samples()[:, 100 : 100 + n_samples])

    result = _SHAPE_PRESERVING[name](source)
    values = channel_first_values(result)

    assert values.shape == (2, n_samples)
    assert result.n_samples == n_samples
    assert result.n_channels == 2
    assert len(result.labels) == 2
    assert all(result.labels)


def test_selection_outside_the_recording_gives_an_empty_frame_with_its_channels() -> None:
    source = _frame(_samples())

    beyond = source.trim(10.0, 11.0)
    sliced = source[:, 0:0]

    for empty in (beyond, sliced):
        assert channel_first_values(empty).shape == (2, 0)
        assert empty.n_samples == 0
        assert empty.duration == 0.0
        assert empty.labels == _LABELS
        assert [channel.unit for channel in empty.channels] == ["Pa", "Pa"]


def test_one_sample_frame_reports_its_absolute_value_as_rms_and_peak() -> None:
    source = _frame(np.array([[0.5], [-0.25]]))

    np.testing.assert_array_equal(source.peak, [0.5, 0.25])
    np.testing.assert_array_equal(source.rms, [0.5, 0.25])
    np.testing.assert_array_equal(source.crest_factor, [1.0, 1.0])
