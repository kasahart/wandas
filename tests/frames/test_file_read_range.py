"""A time selection that directly follows a file decodes only the selected samples."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

import wandas as wd
from wandas.frames.channel import ChannelFrame
from wandas.io.readers import SoundFileReader, supported_formats

_SR = 1000
_N = 20 * _SR


@pytest.fixture
def decoded(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, int]]:
    """Record (channels, start, frames) of every read."""
    reads: list[tuple[int, int, int]] = []
    original = SoundFileReader.get_data

    def record(path: Any, channels: list[int], start_idx: int, frames: int, **kwargs: Any) -> Any:
        reads.append((len(channels), start_idx, frames))
        return original(path, channels, start_idx, frames, **kwargs)

    monkeypatch.setattr(SoundFileReader, "get_data", staticmethod(record))
    return reads


def _write(path: Path, subtype: str | None = None) -> Path:
    samples = np.random.default_rng(0).uniform(-0.5, 0.5, size=(_N, 3))
    sf.write(path, samples, _SR, subtype=subtype)
    return path


def _calibrated(frame: ChannelFrame) -> ChannelFrame:
    return frame.with_calibration([2.0, 3.0, 4.0])


@pytest.mark.parametrize(
    ("select", "expected"),
    [
        pytest.param(lambda f: f.trim(5, 7), (3, 5000, 2000), id="trim"),
        pytest.param(lambda f: f.trim(18, 99), (3, 18000, 2000), id="trim-past-the-end"),
        pytest.param(lambda f: f[1, 100:200], (1, 100, 100), id="index"),
        pytest.param(lambda f: f[[2, 0], -50:], (2, 19950, 50), id="index-from-the-end"),
        pytest.param(lambda f: f["ch1"].trim(5, 7), (1, 5000, 2000), id="channel-then-trim"),
        pytest.param(lambda f: _calibrated(f).trim(5, 7), (3, 5000, 2000), id="calibration-then-trim"),
        pytest.param(lambda f: f.with_label("x").trim(0, 1), (3, 0, 1000), id="label-then-trim"),
    ],
)
def test_time_selection_after_a_file_decodes_only_its_range(
    tmp_path: Path,
    decoded: list[tuple[int, int, int]],
    select: Callable[[ChannelFrame], ChannelFrame],
    expected: tuple[int, int, int],
) -> None:
    frame = wd.read(_write(tmp_path / "long.wav"))
    whole = select(frame.cache())
    decoded.clear()

    part = select(frame)

    assert decoded == []
    np.testing.assert_array_equal(part.data, whole.data)
    assert decoded == [expected]
    assert part.labels == whole.labels
    assert part.operation_history == [
        entry for entry in whole.operation_history if entry not in frame.operation_history
    ]
    np.testing.assert_array_equal(part.source_time_offset, whole.source_time_offset)


@pytest.mark.parametrize(
    ("name", "subtype"),
    [("a.wav", "PCM_24"), ("a.wav", "FLOAT"), ("a.wav", "ULAW"), ("a.flac", "PCM_16"), ("a.aiff", "PCM_16")],
)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_range_has_the_values_of_the_whole_read(
    tmp_path: Path, decoded: list[tuple[int, int, int]], name: str, subtype: str, dtype: str
) -> None:
    frame = wd.read(_write(tmp_path / name, subtype), start=1.0, dtype=dtype)
    whole = frame.data

    part = frame.trim(3.217, 4.5).data

    np.testing.assert_array_equal(part, whole[:, 3217:4500])
    assert part.dtype == whole.dtype
    assert decoded[-1] == (3, 4217, 1283)


@pytest.mark.parametrize("name", ["a.ogg", "a.mp3"])
def test_lossy_files_are_decoded_from_the_start(tmp_path: Path, decoded: list[tuple[int, int, int]], name: str) -> None:
    if Path(name).suffix not in supported_formats():
        pytest.skip(f"this libsndfile does not read {name}")
    path = tmp_path / name
    sf.write(path, np.random.default_rng(0).uniform(-0.5, 0.5, size=(5 * 16000, 1)), 16000)
    frame = wd.read(path)
    whole = frame.data

    np.testing.assert_array_equal(frame.trim(2, 3).data, whole[32000:48000])
    assert decoded[-1] == (1, 0, frame.n_samples)


def test_processed_samples_are_selected_from_the_result(tmp_path: Path, decoded: list[tuple[int, int, int]]) -> None:
    frame = wd.read(_write(tmp_path / "long.wav"))

    filtered = frame.low_pass_filter(100)
    np.testing.assert_array_equal(filtered.trim(5, 7).data, filtered.data[:, 5000:7000])

    assert set(decoded) == {(3, 0, _N)}


def test_adjacent_trims_after_a_trim_and_an_empty_range(tmp_path: Path) -> None:
    frame = wd.read(_write(tmp_path / "long.wav"))
    whole = frame.data

    np.testing.assert_array_equal(frame.trim(5, 9).trim(1, 2).data, whole[:, 6000:7000])
    assert frame.trim(30, 40).data.shape == (3, 0)


def test_reading_from_memory_does_not_write_the_content_to_the_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    content = _write(tmp_path / "a.wav").read_bytes()
    with caplog.at_level("DEBUG"):
        values = wd.read(content, file_type=".wav").trim(5, 7).data

    assert values.shape == (3, 2000)
    assert max(len(record.getMessage()) for record in caplog.records) < 1000


def test_processed_frames_let_go_of_the_file(tmp_path: Path) -> None:
    frame = wd.read(_write(tmp_path / "a.wav"))

    assert frame.with_label("x")._pending_read is not None
    assert frame.low_pass_filter(100)._pending_read is None
