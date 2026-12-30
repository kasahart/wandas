"""Power average of the spectra of several recordings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from dask.array.core import Array as DaArray

import wandas as wd
from wandas.pipeline import RecipePlan
from wandas.utils.frame_dataset import ChannelFrameDataset

_SR = 8000
_BIN = 125  # 1000 Hz at n_fft=1000


def _tone(amplitude: float, seconds: float = 2.0) -> np.ndarray:
    return amplitude * np.sin(2 * np.pi * 1000 * np.arange(int(seconds * _SR)) / _SR)


def _write(path: Path, *channels: np.ndarray, rate: int = _SR) -> str:
    sf.write(path, np.stack(channels, axis=1), rate, subtype="DOUBLE")
    return str(path)


def test_average_is_the_root_mean_square_across_recordings_per_channel(tmp_path: Path) -> None:
    paths = [
        _write(tmp_path / f"{index}.wav", _tone(left), _tone(right))
        for index, (left, right) in enumerate([(0.1, 0.3), (0.1, 0.3), (0.7, 0.3)])
    ]
    average = wd.from_files(paths, dtype="float64").average_spectrum(n_fft=1000)

    # sqrt((0.01 + 0.01 + 0.49) / 3), not the amplitude mean 0.3
    np.testing.assert_allclose(average.data[:, _BIN], [np.sqrt(0.17), 0.3], rtol=1e-6)
    assert (average.n_fft, average.window, average.sampling_rate) == (1000, "hann", _SR)


def test_recordings_weigh_the_same_whatever_their_length(tmp_path: Path) -> None:
    paths = [_write(tmp_path / "long.wav", _tone(0.1, 8)), _write(tmp_path / "short.wav", _tone(0.7, 1))]
    average = wd.from_files(paths, dtype="float64").average_spectrum(n_fft=1000)

    np.testing.assert_allclose(average.data[_BIN], 0.5, rtol=1e-6)


def test_one_recording_gives_its_own_welch_spectrum(tmp_path: Path) -> None:
    path = _write(tmp_path / "a.wav", np.random.default_rng(0).normal(size=_SR) * 0.1)
    settings: dict[str, Any] = {"n_fft": 512, "hop_length": 256, "win_length": 400, "window": "hamming"}
    average = wd.from_files([path], dtype="float64").average_spectrum(**settings)
    own = wd.read(path, dtype="float64").welch(**settings)

    np.testing.assert_allclose(average.data, own.data, rtol=1e-12)
    assert average.win_length == 400


def test_result_is_lazy_and_keeps_shared_metadata_and_the_calibrated_level(tmp_path: Path) -> None:
    paths = [_write(tmp_path / f"{index}.wav", _tone(0.1)) for index in range(3)]
    table = pd.DataFrame({"audio": paths, "condition": ["x", "x", "y"], "take": [1, 2, 1]})
    calibration = wd.ChannelCalibration(factor=10.0, unit="Pa")
    dataset = wd.from_table(table, path_column="audio", dtype="float64").apply(
        lambda frame: frame.with_calibration([calibration])
    )
    assert isinstance(dataset, ChannelFrameDataset)
    average = dataset.select(condition="x").average_spectrum(n_fft=1000)

    assert isinstance(average._data, DaArray)
    assert average.metadata == {"condition": "x"}
    assert average.channels[0].unit == "Pa"
    np.testing.assert_allclose(average.data[_BIN], 1.0, rtol=1e-6)
    np.testing.assert_allclose(average.dB[_BIN], 20 * np.log10(1 / 2e-5), atol=1e-4)


def test_history_lists_every_recording_and_recipe_extraction_says_why_not(tmp_path: Path) -> None:
    paths = [_write(tmp_path / f"{index}.wav", _tone(0.1)) for index in range(2)]
    average = wd.from_files(paths).average_spectrum(n_fft=1000)

    operations = [record["operation"] for record in average.operation_history]
    assert operations == ["wandas.audio.welch", "wandas.audio.welch", "wandas.dataset.average_spectrum"]
    with pytest.raises(ValueError, match="no fixed number of inputs"):
        RecipePlan.from_frame(average)


def test_a_recording_that_failed_to_load_is_an_error_not_a_smaller_average(tmp_path: Path) -> None:
    paths = [_write(tmp_path / "a.wav", _tone(0.1)), str(tmp_path / "missing.wav")]
    with pytest.raises(ValueError, match=r"1 of 2 failed: .*missing\.wav"):
        wd.from_files(paths).average_spectrum()


def test_empty_dataset_is_an_error() -> None:
    with pytest.raises(ValueError, match="there are no recordings"):
        wd.from_files([]).average_spectrum()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda frame: frame.resampling(4000), "differ in sampling rate"),
        (lambda frame: frame.rename_channels({0: "mic"}), "differ in channels"),
        (lambda frame: frame.with_calibration([wd.ChannelCalibration(unit="Pa")]), "differ in channels"),
    ],
)
def test_recordings_measured_differently_are_not_averaged(tmp_path: Path, change, message: str) -> None:
    paths = [_write(tmp_path / f"{index}.wav", _tone(0.1)) for index in range(2)]
    dataset = wd.from_files(paths).apply(lambda f: change(f) if f.metadata["_source_file"] == paths[1] else f)
    assert isinstance(dataset, ChannelFrameDataset)
    with pytest.raises(ValueError, match=message):
        dataset.average_spectrum(n_fft=1000)


def test_a_recording_shorter_than_the_window_is_named(tmp_path: Path) -> None:
    # welch() accepts 900 samples for a 1000-sample window by shortening the window.
    paths = [_write(tmp_path / "long.wav", _tone(0.1)), _write(tmp_path / "short.wav", _tone(0.1, 900 / _SR))]
    with pytest.raises(ValueError, match=r"900 samples in .*short\.wav"):
        wd.from_files(paths).average_spectrum(n_fft=1000)


def test_shared_annotations_are_kept_including_arrays(tmp_path: Path) -> None:
    paths = [_write(tmp_path / f"{index}.wav", _tone(0.1)) for index in range(2)]

    def annotate(frame: wd.ChannelFrame) -> wd.ChannelFrame:
        take = Path(frame.metadata["_source_file"]).stem
        frame = frame.with_metadata({"positions": np.array([1.0, 2.0]), "takes": np.array([int(take), 9])})
        return frame.with_channel_extra(0, {"sensor": "A1", "take": take})

    dataset = wd.from_files(paths).apply(annotate)
    assert isinstance(dataset, ChannelFrameDataset)
    average = dataset.average_spectrum(n_fft=1000)

    assert list(average.metadata) == ["positions"]
    np.testing.assert_array_equal(average.metadata["positions"], [1.0, 2.0])
    assert dict(average.channels[0].extra) == {"sensor": "A1"}
