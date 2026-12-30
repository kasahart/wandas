"""float32 frames stay float32 through operations that compute in float64."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from wandas.frames.channel import ChannelFrame

_SR = 48_000


def _frame(dtype: type) -> ChannelFrame:
    time = np.arange(_SR // 2) / _SR
    data = np.stack([np.sin(2 * np.pi * 1_000 * time), 0.5 * np.sin(2 * np.pi * 250 * time)])
    return ChannelFrame.from_numpy(data.astype(dtype), _SR)


_CASES: dict[str, Callable[[ChannelFrame], Any]] = {
    "high_pass_filter": lambda frame: frame.high_pass_filter(cutoff=100),
    "low_pass_filter": lambda frame: frame.low_pass_filter(cutoff=5_000),
    "band_pass_filter": lambda frame: frame.band_pass_filter(low_cutoff=100, high_cutoff=5_000),
    "band_stop_filter": lambda frame: frame.band_stop_filter(low_cutoff=100, high_cutoff=5_000),
    "a_weighting": lambda frame: frame.a_weighting(),
    "rms_trend": lambda frame: frame.rms_trend(),
    "rms_trend_db": lambda frame: frame.rms_trend(dB=True),
    "fade": lambda frame: frame.fade(fade_ms=10),
    "fft": lambda frame: frame.fft(),
    "ifft": lambda frame: frame.fft().ifft(),
    "stft": lambda frame: frame.stft(),
    "istft": lambda frame: frame.stft().istft(),
    "noct_spectrum": lambda frame: frame.noct_spectrum(),
    "noct_synthesis": lambda frame: frame.fft().noct_synthesis(fmin=125, fmax=4_000),
    "cepstrum": lambda frame: frame.cepstrum(),
    "spectrogram_cepstrum": lambda frame: frame.stft().cepstrum(),
    "spectral_envelope": lambda frame: frame.cepstrum().lifter(0.002).to_spectral_envelope(),
    "loudness_zwtv": lambda frame: frame.loudness_zwtv(),
    "sharpness_din": lambda frame: frame.sharpness_din(),
    "roughness_dw": lambda frame: frame.roughness_dw(),
    "roughness_dw_spec": lambda frame: frame.roughness_dw_spec(),
}


def _single_precision(dtype: np.dtype[Any]) -> bool:
    return dtype in (np.dtype(np.float32), np.dtype(np.complex64))


@pytest.mark.parametrize("case", list(_CASES))
def test_float32_input_keeps_single_precision(case: str) -> None:
    result = _CASES[case](_frame(np.float32))

    assert _single_precision(result._data.dtype)
    assert result.data.dtype.itemsize == result._data.dtype.itemsize
    assert result.data.dtype.kind == result._data.dtype.kind


@pytest.mark.parametrize("case", ["high_pass_filter", "a_weighting", "rms_trend_db", "fft", "noct_spectrum"])
def test_float64_input_keeps_double_precision(case: str) -> None:
    result = _CASES[case](_frame(np.float64))

    assert result.data.dtype in (np.dtype(np.float64), np.dtype(np.complex128))


@pytest.mark.parametrize("case", ["high_pass_filter", "a_weighting", "rms_trend_db", "fft", "noct_spectrum"])
def test_float32_results_match_float64_to_single_precision(case: str) -> None:
    single = _CASES[case](_frame(np.float32)).data
    double = _CASES[case](_frame(np.float64)).data

    scale = float(np.max(np.abs(double)))
    np.testing.assert_allclose(single, double, rtol=1e-4, atol=1e-4 * scale)


def test_float32_spectral_levels_are_float32() -> None:
    spectrum = _frame(np.float32).fft()

    assert spectrum.dB.dtype == np.float32
    assert spectrum.dBA.dtype == np.float32


@pytest.mark.parametrize("case", ["loudness_zwtv", "sharpness_din", "roughness_dw", "a_weighting", "noct_spectrum"])
def test_integer_input_returns_float64_without_truncation(case: str) -> None:
    # Small integer samples keep MoSQITo within its level range.
    time = np.arange(_SR // 2) / _SR
    integer = ChannelFrame.from_numpy(np.round(2 * np.sin(2 * np.pi * 1_000 * time))[None].astype(np.int16), _SR)

    result = _CASES[case](integer)

    assert result._data.dtype == result.data.dtype == np.dtype(np.float64)
    assert np.any(result.data != np.round(result.data))


def test_keeping_precision_rejects_a_non_floating_output_dtype() -> None:
    import dask.array as da

    from wandas.processing.base import AudioOperation

    class _IntegerOutput(AudioOperation[Any, Any]):
        name = "test_integer_output"
        _keeps_input_precision = True

        def _process(self, x: Any) -> Any:
            return x * 0.5

    data = da.from_array(np.ones((1, 8), dtype=np.int16), chunks=(1, -1))

    with pytest.raises(TypeError, match="non-floating"):
        _IntegerOutput(_SR).process(data).compute()


_WELCH_FAMILY: dict[str, Callable[[ChannelFrame], Any]] = {
    "welch": lambda frame: frame.welch(),
    "welch_median": lambda frame: frame.welch(average="median"),
    "csd": lambda frame: frame.csd(),
    "csd_median": lambda frame: frame.csd(average="median"),
    "coherence": lambda frame: frame.coherence(),
    "transfer_function": lambda frame: frame.transfer_function(),
    "segments_transfer_function": lambda frame: frame.segment([0.01, 0.2], duration=0.1).transfer_function(input=0),
    "segments_coherence": lambda frame: frame.segment([0.01, 0.2], duration=0.1).coherence(input=0),
}


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.uint8, np.uint16, np.int32, np.int64])
@pytest.mark.parametrize("case", list(_WELCH_FAMILY))
def test_welch_family_computes_integer_samples_in_float64(case: str, dtype: type) -> None:
    # NumPy promotes 8- and 16-bit integers with float32 to float32; these
    # operations must not inherit that and compute short integers in single precision.
    noise = np.random.default_rng(0).standard_normal((2, _SR // 2))
    samples = np.round(noise * 20 + 60).astype(dtype)
    integer = ChannelFrame.from_numpy(samples, _SR)
    double = ChannelFrame.from_numpy(samples.astype(np.float64), _SR)

    result = _WELCH_FAMILY[case](integer)
    expected = _WELCH_FAMILY[case](double)

    assert result._data.dtype == result.data.dtype == expected.data.dtype
    assert result.data.dtype in (np.dtype(np.float64), np.dtype(np.complex128))
    np.testing.assert_array_equal(result.data, expected.data)


@pytest.mark.parametrize("case", list(_WELCH_FAMILY))
def test_welch_family_keeps_float32_input_in_single_precision(case: str) -> None:
    result = _WELCH_FAMILY[case](_frame(np.float32))

    assert _single_precision(result._data.dtype)
    assert result._data.dtype == result.data.dtype
