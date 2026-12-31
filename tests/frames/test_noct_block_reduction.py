"""``noct_spectrum`` of a long file is computed block by block, with the values of the whole recording."""

import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

import wandas as wd
from wandas.pipeline import RecipePlan
from wandas.processing import _blocks
from wandas.processing._noct_blocks import _Decimator
from wandas.processing.spectral import NOctSpectrum

pytest.importorskip("mosqito")

_BLOCK = 5000


@pytest.fixture(autouse=True)
def small_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make a block 5000 samples, so short files are long."""
    monkeypatch.setattr(_blocks, "_BLOCK_ELEMENTS", 1)
    monkeypatch.setattr(_blocks, "_MIN_BLOCK_SAMPLES", _BLOCK)


def _write(path: Path, n_samples: int, sampling_rate: int) -> Path:
    """Write noise, a tone over an offset with weak noise, and a slow drift."""
    rng = np.random.default_rng(n_samples)
    time = np.arange(n_samples) / sampling_rate
    noise = 0.1 * rng.standard_normal(n_samples)
    tone = 0.3 + 0.4 * np.sin(2 * np.pi * 3000 * time) + 1e-4 * rng.standard_normal(n_samples)
    drift = np.cumsum(rng.standard_normal(n_samples)) / np.sqrt(n_samples) / 4
    sf.write(path, np.stack([noise, tone, drift], axis=1), sampling_rate, subtype="FLOAT")
    return path


def _assert_same_levels(actual: Any, expected: Any, dtype: str) -> None:
    """Allow 1e-10 dB for float64. SciPy decimates float32 samples in float32, so allow 1e-4 dB there."""
    assert actual.dtype == expected.dtype == np.dtype(dtype)
    np.testing.assert_allclose(20 * np.log10(actual / expected), 0, atol=1e-4 if dtype == "float32" else 1e-10)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("sampling_rate", [16000, 44100, 96000])
@pytest.mark.parametrize("n_samples", [_BLOCK + 1, 6 * _BLOCK, 6 * _BLOCK + 17], ids=["short", "even", "odd"])
def test_every_band_has_the_level_of_the_whole_recording(
    tmp_path: Path, dtype: Any, sampling_rate: int, n_samples: int
) -> None:
    frame = wd.read(_write(tmp_path / "a.wav", n_samples, sampling_rate), dtype=dtype)

    blocks, whole = frame.noct_spectrum(), frame.cache().noct_spectrum()

    assert blocks.data.shape == whole.data.shape
    _assert_same_levels(blocks.data, whole.data, dtype)


@pytest.mark.parametrize(
    "bands", [{"n": 1, "fmin": 31.5}, {"n": 12, "fmin": 100}, {"G": 2}, {"fmin": 1000, "fmax": 1000}]
)
def test_other_bands(tmp_path: Path, bands: dict[str, Any]) -> None:
    frame = wd.read(_write(tmp_path / "a.wav", 6 * _BLOCK, 48000), dtype="float64")

    blocks, whole = frame.noct_spectrum(**bands), frame.cache().noct_spectrum(**bands)

    _assert_same_levels(blocks.data, whole.data, "float64")


@pytest.mark.parametrize("factor", [2, 10, 39])
@pytest.mark.parametrize("lengths", [(4000, 4000, 1), (200, 37, 9000, 60), (30,)])
def test_decimation_in_blocks_is_scipy_decimate(factor: int, lengths: tuple[int, ...]) -> None:
    from scipy.signal import decimate

    samples = 0.5 + np.random.default_rng(0).standard_normal((2, sum(lengths)))
    decimator = _Decimator(factor, samples.dtype)

    parts = [decimator.push(block) for block in np.split(samples, np.cumsum(lengths)[:-1], axis=1)]
    result = np.concatenate([*parts, decimator.finish()], axis=1)

    np.testing.assert_allclose(result, decimate(samples, factor, axis=1), rtol=0, atol=1e-11)


def test_channels_calibration_weighting_and_recipe(tmp_path: Path) -> None:
    path = _write(tmp_path / "a.wav", 6 * _BLOCK, 48000)
    frame = wd.read(path).with_calibration([wd.ChannelCalibration(factor, "Pa") for factor in (2.0, 3.0, 0.5)])

    blocks, whole = (f.a_weighting().noct_spectrum() for f in (frame, frame.cache()))

    _assert_same_levels(blocks.data, whole.data, "float64")
    np.testing.assert_allclose(blocks.dB, whole.dB, atol=1e-9)
    assert blocks.labels == whole.labels
    np.testing.assert_array_equal(blocks.freqs, whole.freqs)
    assert blocks.operation_history[-2:] == whole.operation_history[-2:]
    plan = RecipePlan.from_dict(RecipePlan.from_frame(blocks).to_dict())
    np.testing.assert_array_equal(plan.apply(wd.read(path)).data, blocks.data)


def test_many_channels_share_a_bounded_number_of_reads(tmp_path: Path) -> None:
    samples = 0.1 * np.random.default_rng(0).standard_normal((2 * _BLOCK, 11))
    sf.write(tmp_path / "a.wav", samples, 16000, subtype="FLOAT")
    frame = wd.read(tmp_path / "a.wav")

    result = frame.noct_spectrum(fmin=500, fmax=2000)

    assert result._data.shape == (11, 7)
    _assert_same_levels(result.data, frame.cache().noct_spectrum(fmin=500, fmax=2000).data, "float64")


def test_missing_values_make_every_band_missing(tmp_path: Path) -> None:
    samples = 0.1 * np.random.default_rng(0).standard_normal(6 * _BLOCK)
    samples[3 * _BLOCK] = np.nan
    sf.write(tmp_path / "a.wav", samples, 48000, subtype="FLOAT")

    assert np.isnan(wd.read(tmp_path / "a.wav").noct_spectrum().data).all()


def test_peak_memory_does_not_grow_with_the_length(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_blocks, "_BLOCK_ELEMENTS", 2**15)

    def peak(n_samples: int) -> int:
        frame = wd.read(_write(tmp_path / f"{n_samples}.wav", n_samples, 16000), channel=0)
        tracemalloc.start()
        try:
            _ = frame.noct_spectrum().data
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    peak(2**16)  # imports
    short, long = peak(2**17), peak(2**20)

    assert long < 1.2 * short
    assert long < 2**20 * 8 / 2


def test_the_block_kernel_is_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: Any) -> Any:
        raise AssertionError("read the whole recording")

    frame = wd.read(_write(tmp_path / "a.wav", 2 * _BLOCK, 48000))
    monkeypatch.setattr(NOctSpectrum, "_process", fail)

    assert np.isfinite(frame.noct_spectrum().data).all()


@pytest.mark.parametrize(
    ("dtype", "sampling_rate", "fmin", "in_blocks"),
    [
        ("float32", 48000, 12.5, True),
        ("float32", 48000, 2, False),
        ("float32", 192000, 25, False),
        ("float64", 48000, 2, True),
        ("float64", 192000, 25, True),
    ],
)
def test_very_low_bands_of_float32_samples_are_computed_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: Any, sampling_rate: int, fmin: float, in_blocks: bool
) -> None:
    frame = wd.read(_write(tmp_path / "a.wav", 40 * _BLOCK, sampling_rate), dtype=dtype)
    whole = frame.cache().noct_spectrum(fmin=fmin, fmax=50).data
    used: list[bool] = []
    original = NOctSpectrum._process_blocks
    monkeypatch.setattr(NOctSpectrum, "_process_blocks", lambda *args: used.append(True) or original(*args))

    result = frame.noct_spectrum(fmin=fmin, fmax=50).data

    assert bool(used) is in_blocks
    if in_blocks:
        _assert_same_levels(result, whole, dtype)
    else:
        np.testing.assert_array_equal(result, whole)
