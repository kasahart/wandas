"""The record of inputs, settings used and versions behind a Frame."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import soundfile as sf

import wandas as wd
from tests.io_helpers import mock_urlopen_stream
from wandas.pipeline import RecipePlan

_SR = 8000


@pytest.fixture
def wav(tmp_path: Path) -> Path:
    path = tmp_path / "a.wav"
    sf.write(path, np.random.default_rng(0).normal(size=(_SR, 2)) * 0.1, _SR)
    return path


def test_omitted_settings_are_marked_and_the_used_values_are_numbers(wav: Path) -> None:
    step = wd.read(wav).welch(n_fft=1024).provenance()["steps"][-1]

    assert step["operation"] == "wandas.audio.welch"
    assert step["settings"]["n_fft"] == {"value": 1024}
    assert step["settings"]["window"] == {"value": "hann", "default": True}
    assert step["settings"]["hop_length"] == {"value": None, "default": True}
    (used,) = step["computed_with"]
    assert used["settings"]["hop_length"] == 256
    assert used["settings"]["win_length"] == 1024


def test_input_is_described_as_it_was_read_and_hashed_only_on_request(wav: Path) -> None:
    frame = wd.read(wav, channel=1, start=0.25, end=0.75)
    (source,) = frame.welch().provenance()["inputs"]

    assert (source["kind"], source["file"]) == ("file", str(wav.resolve()))
    assert source["read"]["channels"] == [1]
    assert (source["read"]["start_sample"], source["read"]["n_samples"]) == (2000, 4000)
    assert source["channels"][0]["unit"] == "FS"
    assert "sha256" not in source
    (hashed,) = frame.provenance(hash_files=True)["inputs"]
    assert hashed["sha256"] == hashlib.sha256(wav.read_bytes()).hexdigest()


def test_in_memory_bytes_named_like_a_file_are_not_hashed_from_disk(wav: Path) -> None:
    frame = wd.read(wav.read_bytes(), file_type="wav", source_name=str(wav))
    (source,) = frame.provenance(hash_files=True)["inputs"]

    assert source["kind"] == "memory"
    assert "sha256" not in source


def test_array_input_is_described_with_the_labels_and_units_it_was_given() -> None:
    record = wd.from_numpy(np.zeros((2, 100)), _SR, ch_labels=["L", "R"], ch_units="Pa").provenance()

    assert record["inputs"][0]["kind"] == "memory"
    assert [(channel["label"], channel["unit"]) for channel in record["inputs"][0]["channels"]] == [
        ("L", "Pa"),
        ("R", "Pa"),
    ]
    assert record["inputs"][0]["channels"] == record["result"]["channels"]


def test_settings_that_json_cannot_hold_stay_readable(wav: Path) -> None:
    frame = wd.read(wav)

    def scale(data: np.ndarray, gain: np.ndarray, check: Any) -> np.ndarray:
        return data * gain

    settings = [
        frame.normalize().provenance()["steps"][-1]["settings"]["norm"],
        (frame * cast(Any, np.float32(0.5))).provenance()["steps"][-1]["settings"]["operand"],
        cast(wd.ChannelFrame, np.abs(frame)).provenance()["steps"][-1]["settings"].get("operand"),
    ]
    assert settings == [{"value": "inf", "default": True}, {"value": 0.5}, None]
    applied = frame.apply(scale, gain=np.array([0.5]), check=len).provenance()
    json.dumps(applied, allow_nan=False)
    (used,) = applied["steps"][-1]["computed_with"]
    assert used["settings"]["gain"] == {"array": [1], "dtype": "float64"}
    assert used["settings"]["check"] == {"not_recorded": "len"}


def test_only_arguments_that_were_left_out_are_marked_as_defaults(wav: Path) -> None:
    frame = wd.read(wav)
    array = np.ones((2, _SR))

    def settings(result: Any) -> dict[str, Any]:
        return result.provenance()["steps"][-1]["settings"]

    # The Frame method runs with reverse=True, which the order of the inputs records.
    reversed_call = np.arctan2(array, frame)
    assert settings(reversed_call) == {"ufunc": {"value": "arctan2"}}
    assert cast(Any, reversed_call).provenance()["steps"][-1]["inputs"] == ["array", "input 1"]
    assert settings(frame.welch(window="hann"))["window"] == {"value": "hann"}


def test_url_input_keeps_the_url_that_was_read(wav: Path) -> None:
    url = "https://example.com/a.wav"
    with mock_urlopen_stream(wav.read_bytes()):
        frame = wd.read(url, source_name="motor.wav")

    (source,) = frame.provenance(hash_files=True)["inputs"]
    assert (source["kind"], source["file"]) == ("url", url)


def test_missing_input_file_is_an_error_when_hashing(wav: Path) -> None:
    frame = wd.read(wav)
    wav.unlink()

    frame.provenance()
    with pytest.raises(FileNotFoundError):
        frame.provenance(hash_files=True)


def test_steps_name_the_inputs_they_took_and_shared_sources_appear_once(wav: Path) -> None:
    frame = wd.read(wav)
    record = (frame.low_pass_filter(1000) + frame).provenance()

    assert [source["id"] for source in record["inputs"]] == ["input 1"]
    assert [(step["id"], step["inputs"]) for step in record["steps"]] == [
        ("step 1", ["input 1"]),
        ("step 2", ["step 1", "input 1"]),
    ]


def test_calibration_appears_as_a_step_and_in_the_result(wav: Path) -> None:
    calibrated = wd.read(wav).with_calibration([wd.ChannelCalibration(factor=2.0, unit="Pa")] * 2)
    record = calibrated.provenance()

    assert record["inputs"][0]["channels"][0]["factor"] == 1.0
    assert record["result"]["channels"][0] == {
        "label": "ch0",
        "level": "amplitude",
        "factor": 2.0,
        "unit": "Pa",
        "ref": 2e-5,
    }
    assert record["steps"][0]["operation"] == "wandas.channel.with_calibration"


def test_wdf_input_lists_its_saved_steps_without_guessing_defaults(wav: Path, tmp_path: Path) -> None:
    saved = tmp_path / "saved.wdf"
    wd.read(wav).high_pass_filter(100).save(saved)
    (source,) = wd.load(saved).provenance()["inputs"]

    assert (source["kind"], source["file"]) == ("wdf", str(saved.resolve()))
    assert source["earlier_steps"] == [
        {"operation": "wandas.audio.highpass_filter", "version": 2, "params": {"cutoff": 100}}
    ]


def test_record_is_strict_json_states_versions_and_does_not_compute(monkeypatch: pytest.MonkeyPatch, wav: Path) -> None:
    result = wd.read(wav).high_pass_filter(100).stft()
    monkeypatch.setattr("dask.array.core.Array.compute", lambda *_, **__: pytest.fail("computed the samples"))
    record = json.loads(json.dumps(result.provenance(), allow_nan=False))

    assert set(record["environment"]) == {"python", "wandas", "numpy", "scipy"}
    assert record["environment"]["numpy"] == np.__version__


def test_replayed_recipe_gives_the_same_steps_and_the_recipe_is_unchanged(wav: Path) -> None:
    result = wd.read(wav).high_pass_filter(100).welch()
    plan = RecipePlan.from_frame(result, input_names=("signal",))
    before = plan.to_dict()
    result.provenance()

    assert RecipePlan.from_frame(result, input_names=("signal",)).to_dict() == before
    assert plan.apply({"signal": wd.read(wav)}).provenance()["steps"] == result.provenance()["steps"]


def test_dataset_average_lists_every_recording(wav: Path, tmp_path: Path) -> None:
    other = tmp_path / "b.wav"
    other.write_bytes(wav.read_bytes())
    record = wd.from_files([wav, other]).average_spectrum(n_fft=1024).provenance()

    assert [Path(source["file"]).name for source in record["inputs"]] == ["a.wav", "b.wav"]
    assert record["steps"][-1]["inputs"] == ["step 1", "step 2"]
