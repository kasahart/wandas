"""repr() and info() describe every built-in Frame from metadata, without computing samples."""

from pathlib import Path

import dask
import numpy as np
import pytest

import wandas as wd
from tests.builtin_frame_cases import BUILTIN_FRAME_CASES, BuiltinFrameCase


@pytest.fixture
def no_compute():
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("samples were computed")

    with dask.config.set(scheduler=refuse):
        yield


@pytest.mark.parametrize("case", BUILTIN_FRAME_CASES, ids=lambda case: case.id)
def test_repr_and_info_use_metadata_only(
    case: BuiltinFrameCase, no_compute: None, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = case.factory()

    text = repr(frame)
    assert text.startswith(f"{case.id}(channels=[")
    assert "\n" not in text
    assert frame.labels[0] in text
    assert text.endswith(f"sampling_rate={frame.sampling_rate:.10g} Hz, shape={frame.shape})")

    frame.info()
    printed = capsys.readouterr().out
    assert printed.startswith(f"{case.id} Information:")
    assert f"Channels: {frame.n_channels}" in printed


def test_repr_names_units_and_shortens_a_wide_frame() -> None:
    frame = wd.from_numpy(np.zeros((2, 8)), 48000, ch_labels=["left", "right"], ch_units=["Pa", ""])
    assert repr(frame) == "ChannelFrame(channels=[left [Pa], right], sampling_rate=48000 Hz, shape=(2, 8))"

    wide = wd.from_numpy(np.zeros((64, 8)), 25600.5)
    assert repr(wide) == (
        "ChannelFrame(channels=[ch0, ch1, ch2, ch3, ... 64 in total], sampling_rate=25600.5 Hz, shape=(64, 8))"
    )


def test_dataset_repr_counts_files_without_loading_them(tmp_path: Path) -> None:
    for name in ("a.wav", "b.wav"):
        wd.from_numpy(np.zeros(8), 8000).to_wav(tmp_path / name)
    dataset = wd.from_folder(str(tmp_path))

    assert repr(dataset) == f"ChannelFrameDataset(files=2, loaded=0, folder={str(tmp_path)!r})"
    _ = dataset[0]
    assert "files=2, loaded=1" in repr(dataset)
    assert repr(dataset.stft()).startswith("SpectrogramFrameDataset(files=2, loaded=0")
    assert repr(dataset.sample(n=1, seed=0)).startswith("ChannelFrameDataset(files=1, loaded=0")


def test_dataset_repr_does_not_count_a_file_that_failed_to_load(tmp_path: Path) -> None:
    (tmp_path / "broken.wav").write_bytes(b"not a wav")
    dataset = wd.from_folder(str(tmp_path))

    assert dataset[0] is None
    assert "files=1, loaded=0" in repr(dataset)


def test_repr_quotes_labels_that_would_break_the_list() -> None:
    frame = wd.from_numpy(np.zeros((3, 8)), 8000, ch_labels=["a, b", "c\nd", "e"])

    assert "channels=['a, b', 'c\\nd', e]" in repr(frame)
