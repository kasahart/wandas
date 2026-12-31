"""A long file is reduced block by block, with the values of the whole recording computed at once."""

import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

import wandas as wd
from wandas.frames.channel import ChannelFrame
from wandas.io.readers import SoundFileReader
from wandas.pipeline import RecipePlan
from wandas.processing import _blocks, spectral
from wandas.processing.filters import AWeighting, LowPassFilter, _RecipeAWeightingV1

_SR = 16000
_BLOCK = 1000


@pytest.fixture(autouse=True)
def small_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make a block 1000 samples and a Welch run a few segments, so short files are long."""
    monkeypatch.setattr(_blocks, "_BLOCK_ELEMENTS", 1)
    monkeypatch.setattr(_blocks, "_MIN_BLOCK_SAMPLES", _BLOCK)
    monkeypatch.setattr(spectral, "_WELCH_RUN_ELEMENTS", 4096)


@pytest.fixture
def longest_read(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the number of samples of every read."""
    reads: list[int] = []
    original = SoundFileReader.get_data

    def record(path: Any, channels: list[int], start_idx: int, frames: int, **kwargs: Any) -> Any:
        reads.append(frames)
        return original(path, channels, start_idx, frames, **kwargs)

    monkeypatch.setattr(SoundFileReader, "get_data", staticmethod(record))
    return reads


def _write(path: Path, n_samples: int) -> Path:
    rng = np.random.default_rng(n_samples)
    time = np.arange(n_samples) / _SR
    loud_end = 0.2 * rng.standard_normal(n_samples) * np.linspace(0, 1, n_samples)
    tone = 0.3 + 0.4 * np.sin(2 * np.pi * 50 * time) + 1e-4 * rng.standard_normal(n_samples)
    sf.write(path, np.stack([loud_end, tone], axis=1), _SR, subtype="FLOAT")
    return path


def _calibrated(frame: ChannelFrame) -> ChannelFrame:
    return frame.with_calibration([wd.ChannelCalibration(2.5, "Pa"), wd.ChannelCalibration(0.5, "Pa")])


_REDUCTIONS: list[Any] = [
    pytest.param(lambda f: f.welch(n_fft=512).data, id="welch"),
    pytest.param(lambda f: f.welch(n_fft=512, win_length=400, hop_length=400).data, id="welch-no-overlap"),
    pytest.param(lambda f: f.welch(n_fft=2048, hop_length=100).data, id="welch-window-over-a-block"),
    pytest.param(lambda f: f.welch(n_fft=8192).data, id="welch-one-run"),
    pytest.param(lambda f: f.rms, id="rms"),
    pytest.param(lambda f: f.a_weighting().rms, id="a-weighted-rms"),
    pytest.param(lambda f: f.a_weighting().with_label("x").rms, id="a-weighted-then-labelled-rms"),
    pytest.param(lambda f: f.a_weighting()["Aw(ch1)"].rms, id="a-weighted-channel-rms"),
    pytest.param(lambda f: _calibrated(f.a_weighting()).rms, id="a-weighted-then-calibrated-rms"),
    pytest.param(lambda f: f.a_weighting().welch(n_fft=512).data, id="a-weighted-welch"),
    pytest.param(lambda f: f.leq("Z"), id="lzeq"),
    pytest.param(lambda f: f.leq("A"), id="laeq"),
    pytest.param(lambda f: f.leq("C"), id="lceq"),
    pytest.param(lambda f: f.a_weighting().leq("Z"), id="a-weighted-leq"),
]


@pytest.mark.parametrize("reduce", _REDUCTIONS)
@pytest.mark.parametrize("n_samples", [10 * _BLOCK, 10 * _BLOCK + 1, 12 * _BLOCK - 1], ids=["even", "one-over", "odd"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("prepare", [lambda f: f, _calibrated], ids=["raw", "calibrated"])
def test_blocks_give_the_values_of_the_whole_recording(
    tmp_path: Path,
    longest_read: list[int],
    reduce: Callable[[ChannelFrame], Any],
    n_samples: int,
    dtype: Any,
    prepare: Callable[[ChannelFrame], ChannelFrame],
) -> None:
    frame = wd.read(_write(tmp_path / "long.wav", n_samples), dtype=dtype)
    whole = reduce(prepare(frame.cache()))
    longest_read.clear()

    blocks = reduce(prepare(frame))

    assert 0 < max(longest_read) <= _BLOCK
    # Welch does not use the samples after its last whole segment.
    assert n_samples - 2 * _BLOCK < sum(longest_read) <= n_samples
    assert blocks.dtype == whole.dtype
    np.testing.assert_allclose(blocks, whole, rtol=5e-7 if dtype == "float32" else 1e-13)


def test_a_weighted_samples_and_the_welch_mean_are_identical(tmp_path: Path) -> None:
    frame = wd.read(_write(tmp_path / "long.wav", 10 * _BLOCK + 7), dtype="float32")
    weighted = frame.a_weighting()

    source = weighted._calibrated_blocks()
    assert source is not None
    np.testing.assert_array_equal(np.concatenate(list(source.blocks(_BLOCK)), axis=1), weighted.data)
    np.testing.assert_array_equal(weighted.welch(n_fft=512).data, frame.cache().a_weighting().welch(n_fft=512).data)


def test_the_result_frame_and_recipe_are_the_same(tmp_path: Path) -> None:
    path = _write(tmp_path / "long.wav", 10 * _BLOCK)
    frame = _calibrated(wd.read(path))
    result, whole = (f.a_weighting().welch(n_fft=512) for f in (frame, frame.cache()))

    assert [c.to_dict() if hasattr(c, "to_dict") else c for c in result.channels.to_list()] == [
        c.to_dict() if hasattr(c, "to_dict") else c for c in whole.channels.to_list()
    ]
    assert result.metadata == whole.metadata
    assert result.operation_history[-2:] == whole.operation_history[-2:]
    plan = RecipePlan.from_dict(RecipePlan.from_frame(result).to_dict())
    np.testing.assert_array_equal(plan.apply(wd.read(path)).data, result.data)


@pytest.mark.parametrize(
    "reduce",
    [
        pytest.param(lambda f: f.welch(n_fft=512, average="median").data, id="median"),
        pytest.param(lambda f: f.low_pass_filter(1000).rms, id="forward-and-backward-filter"),
        pytest.param(lambda f: f.a_weighting().normalize().rms, id="after-a-whole-recording-step"),
    ],
)
def test_what_needs_the_whole_recording_still_reads_it(
    tmp_path: Path, longest_read: list[int], reduce: Callable[[ChannelFrame], Any]
) -> None:
    frame = wd.read(_write(tmp_path / "long.wav", 10 * _BLOCK))
    whole = reduce(frame.cache())
    longest_read.clear()

    np.testing.assert_array_equal(reduce(frame), whole)
    assert set(longest_read) == {10 * _BLOCK}


def test_a_short_file_is_read_at_once(tmp_path: Path, longest_read: list[int]) -> None:
    frame = wd.read(_write(tmp_path / "short.wav", _BLOCK))

    assert np.all(frame.rms > 0)
    assert longest_read == [_BLOCK]


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_levels_of_extreme_samples_stay_finite(tmp_path: Path, scale: float) -> None:
    samples = np.random.default_rng(0).standard_normal(10 * _BLOCK) * scale
    samples[: 2 * _BLOCK] = 0.0
    sf.write(tmp_path / "extreme.wav", samples, _SR, subtype="DOUBLE")
    frame = wd.read(tmp_path / "extreme.wav")

    from wandas.processing.temporal import log10_weighted_rms, log10_weighted_rms_of_blocks

    for curve in ("Z", "A"):
        source = frame._raw_blocks()
        assert source is not None
        result = log10_weighted_rms_of_blocks(source, _SR, curve)
        assert np.isfinite(result).all()
        np.testing.assert_allclose(result, log10_weighted_rms(frame.data[np.newaxis], _SR, curve), rtol=1e-13)


def test_silence_and_missing_values(tmp_path: Path) -> None:
    samples = np.zeros((10 * _BLOCK, 2))
    samples[5 * _BLOCK, 1] = np.nan
    sf.write(tmp_path / "a.wav", samples, _SR, subtype="DOUBLE")
    frame = wd.read(tmp_path / "a.wav")
    whole = frame.cache()

    for reduce in (lambda f: f.rms, lambda f: f.leq("A"), lambda f: f.a_weighting().welch(n_fft=512).data):
        np.testing.assert_array_equal(reduce(frame), reduce(whole))


def test_peak_memory_does_not_grow_with_the_length(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_blocks, "_BLOCK_ELEMENTS", 2**16)
    monkeypatch.setattr(spectral, "_WELCH_RUN_ELEMENTS", 2**16)

    def peak(n_samples: int) -> int:
        frame = wd.read(_write(tmp_path / f"{n_samples}.wav", n_samples))
        tracemalloc.start()
        try:
            _ = frame.rms, frame.a_weighting().rms, frame.leq("A"), frame.welch(n_fft=512).data
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    peak(2**17)  # imports
    short, long = peak(2**18), peak(2**21)

    assert long < 1.2 * short
    assert long < 2**21 * 2 * 8 / 4


def test_an_operation_without_a_block_kernel_says_so(tmp_path: Path) -> None:
    source = wd.read(_write(tmp_path / "long.wav", 10 * _BLOCK))._raw_blocks()
    assert source is not None
    operation = LowPassFilter(_SR, 1000)

    assert not operation._takes_blocks(source.shape)
    with pytest.raises(NotImplementedError, match="LowPassFilter needs the whole recording at once"):
        operation.process_blocks(source).compute()


@pytest.mark.parametrize("operation_class", [AWeighting, _RecipeAWeightingV1])
def test_each_weighting_version_filters_blocks_as_the_whole(operation_class: type[AWeighting]) -> None:
    samples = np.random.default_rng(0).standard_normal((2, 3 * _BLOCK))
    operation = operation_class(_SR)

    blocks = list(operation.filter_blocks(np.split(samples, 3, axis=1)))

    np.testing.assert_array_equal(np.concatenate(blocks, axis=1), operation._process(samples))
