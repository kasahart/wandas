"""Public CSV selection and fractional-rate regression contracts."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import dask.array as da
import numpy as np
import pytest

import wandas as wd
from wandas.io.readers import CSVFileReader

_CSV = b"time,left,right\n0,10,20\n0.1,11,21\n0.2,12,22\n"


@pytest.mark.parametrize(
    "channels",
    [pytest.param([1], id="single-channel"), pytest.param([1, 0], id="reordered-channels")],
)
@pytest.mark.parametrize(
    "explicit_labels",
    [pytest.param(False, id="inferred-labels"), pytest.param(True, id="explicit-labels")],
)
def test_csv_selection_aligns_values_and_labels(channels: list[int], explicit_labels: bool) -> None:
    labels = [f"selected_{i}" for i in channels] if explicit_labels else None
    with patch.object(CSVFileReader, "get_data", wraps=CSVFileReader.get_data) as read_data:
        frame = wd.read(_CSV, file_type="csv", channel=channels, ch_labels=labels)
        read_data.assert_not_called()
        assert isinstance(frame._data, da.Array)
        assert frame.labels == (labels if labels is not None else [["left", "right"][i] for i in channels])
        np.testing.assert_array_equal(frame._compute(), np.array([[10, 11, 12], [20, 21, 22]])[channels])
        read_data.assert_called_once()


@pytest.mark.parametrize("step", [0.4, 2.0, 0.01, 1 / 48000])
def test_csv_retains_fractional_and_integer_sampling_rates(step: float) -> None:
    csv = ("time,value\n" + "\n".join(f"{i * step:.17g},{i}" for i in range(6))).encode()
    frame = wd.read(csv, file_type="csv")
    assert frame.sampling_rate == pytest.approx(1 / step)
    np.testing.assert_allclose(frame.time, np.arange(6) * step)
    np.testing.assert_array_equal(frame.data, np.arange(6))


@pytest.mark.parametrize(
    ("label", "per_second"),
    [
        ("time", 1),
        ("time[s]", 1),
        ("Time (sec)", 1),
        ("items", 1),
        ("forms", 1),
        ("RMS", 1),
        ("status", 1),
        ("time_rms", 1),
        ("s.ms", 1),
        ("ss,ms", 1),
        ("Time (sec.msec)", 1),
        ("s. usec", 1),
        ("Time (s.ms)", 1),
        ("hh:mm:ss.ms", 1),
        ("\u6642\u9593(\u79d2.ms)", 1),
        ("\u79d2.\u30df\u30ea\u79d2", 1),
        ("time[ms]", 1e3),
        ("Time (ms)", 1e3),
        ("t_ms", 1e3),
        ("ms", 1e3),
        ("Milliseconds", 1e3),
        ("time_msecs", 1e3),
        ("Time (millisec)", 1e3),
        ("millis", 1e3),
        ("Time ( ms ):", 1e3),
        ("time.ms", 1e3),
        ("time..ms.", 1e3),
        ("\u6642\u9593\uff08ms\uff09", 1e3),  # full-width brackets
        ("\u6642\u9593ms", 1e3),
        ("\u6642\u9593\u3010ms\u3011", 1e3),
        ("\u6642\u9593 [\u30df\u30ea\u79d2]", 1e3),
        ("\u6642\u9593\uff3b\u30de\u30a4\u30af\u30ed\u79d2\uff3d", 1e6),
        ("usecs", 1e6),
        ("time_microsecs", 1e6),
        ("time_micros", 1e6),
        ("time[us]", 1e6),
        ("Time (\u00b5s)", 1e6),
        ("t/\u03bcs", 1e6),
    ],
)
def test_csv_time_unit_in_the_label_sets_rate_and_offset(label: str, per_second: float) -> None:
    seconds = 0.25 + np.arange(50) / 1000
    rows = "\n".join(f"{second * per_second:.10g},{i}" for i, second in enumerate(seconds))
    frame = wd.read(f'"{label}",a\n{rows}\n'.encode(), file_type="csv")
    assert frame.sampling_rate == pytest.approx(1000, rel=1e-9)
    np.testing.assert_allclose(frame.source_time_offset, 0.25)
    np.testing.assert_array_equal(frame.data, np.arange(50))


def _printed_times(rate: float, decimals: int, samples: int, start: float = 0.0) -> bytes:
    rows = "\n".join(f"{start + i / rate:.{decimals}f},{i}" for i in range(samples))
    return f"time,value\n{rows}\n".encode()


@pytest.mark.parametrize("start", [0.0, 1.2345])
@pytest.mark.parametrize(
    ("rate", "decimals", "samples"),
    [
        (48_000.0, 5, 4_800),
        (44_100.0, 6, 4_410),
        (44_100.0, 5, 441),  # 44100.58 Hz fits best; 44100 Hz is the only whole rate that fits.
        (8_000.0, 4, 800),  # Every fourth time lies halfway between two printed ones.
        (96_000.0, 5, 96_000),
        (44_100.5, 9, 44_100),
    ],
)
def test_csv_rate_has_the_fewest_decimals_that_give_the_printed_times(
    rate: float, decimals: int, samples: int, start: float
) -> None:
    csv = _printed_times(rate, decimals, samples, start)
    assert wd.read(csv, file_type="csv").sampling_rate == rate


def test_csv_with_rounded_times_joins_a_frame_of_the_nominal_rate() -> None:
    frame = wd.read(_printed_times(48_000, 5, 4_800), file_type="csv")
    np.testing.assert_array_equal((frame + wd.from_numpy(np.ones(4_800), 48_000)).data, np.arange(4_800) + 1)


def test_csv_rate_that_the_printed_times_contradict_is_not_taken() -> None:
    # 44100.5 Hz drifts 11 us from 44100 Hz in a second, more than 6 decimals can hide.
    assert wd.read(_printed_times(44_100.5, 6, 44_100), file_type="csv").sampling_rate == 44_100.5


@pytest.mark.parametrize(
    ("rate", "decimals", "samples", "start"),
    [
        (3.000001, 9, 7, 0.0),  # The last time is 0.7 us from that of 3 Hz.
        (22_050.3, 7, 1_000, 1.7e9),  # float64 keeps about 6 decimals of a Unix time, but 7 are printed.
        (48_000.5, 9, 1_500, 1.0e9),
    ],
)
def test_csv_rate_is_not_rounded_beyond_the_digits(rate: float, decimals: int, samples: int, start: float) -> None:
    times = np.array([float(f"{start + i / rate:.{decimals}f}") for i in range(samples)])
    frame = wd.read(_printed_times(rate, decimals, samples, start), file_type="csv")
    duration = times[-1] - times[0]
    # pandas parses some times one float64 spacing off, depending on its version.
    parsing = 2 * np.spacing(times[-1]) / duration
    assert frame.sampling_rate == pytest.approx((samples - 1) / duration, rel=1e-8 + parsing)
    assert frame.sampling_rate != round(rate)


def test_csv_rate_that_needs_more_than_11_decimals_is_that_of_the_mean_interval() -> None:
    times = np.round(np.arange(2_000) * 86_400.37)
    frame = wd.read(_printed_times(1 / 86_400.37, 0, 2_000), file_type="csv")
    assert frame.sampling_rate == pytest.approx(1_999 / times[-1], rel=1e-12)


def test_csv_times_that_differ_by_the_float64_resolution_are_read() -> None:
    # The rate only shows that such a file is still accepted; the times say little about it.
    frame = wd.read(b"time,a\n1700000000.0,1\n1700000000.00000025,2\n", file_type="csv")
    assert frame.sampling_rate == pytest.approx(2**22)


def test_csv_unix_times_with_microseconds_give_the_nominal_rate() -> None:
    assert wd.read(_printed_times(48_000, 6, 4_800, 1.7e9), file_type="csv").sampling_rate == 48_000


def test_csv_equal_intervals_from_a_large_start_time_give_the_exact_rate() -> None:
    assert wd.read(_printed_times(8_000, 6, 21, 48.519), file_type="csv").sampling_rate == 8_000


def test_csv_equal_intervals_keep_their_own_rate() -> None:
    # 2 Hz would also print as 0.0, 0.4 with one decimal, but nothing shows that the times are rounded.
    assert wd.read(b"time,a\n0,1\n0.4,2\n", file_type="csv").sampling_rate == pytest.approx(2.5)


def test_csv_times_that_jitter_beyond_their_digits_keep_the_mean_rate() -> None:
    times = np.arange(1_000) / 1_000 + 1e-5 * np.random.default_rng(0).normal(size=1_000)
    rows = "\n".join(f"{time:.9f},0" for time in times)
    frame = wd.read(f"time,a\n{rows}\n".encode(), file_type="csv")
    assert frame.sampling_rate == pytest.approx(1 / np.mean(np.diff(np.round(times, 9))), rel=1e-12)


def test_csv_fractional_rate_partial_read_retains_source_time() -> None:
    csv = b"time,value\n10,1\n10.4,2\n10.8,3\n11.2,4\n11.6,5\n12,6\n"
    frame = wd.read(csv, file_type="csv", start=0.8, end=1.6)
    assert frame.sampling_rate == pytest.approx(2.5)
    np.testing.assert_array_equal(frame.data, [3, 4])
    np.testing.assert_allclose(frame.source_time, [[10.8, 11.2]])


@pytest.mark.parametrize(
    ("text", "options", "expected"),
    [
        pytest.param("time;a\n0.0;1\n0.1;2\n", {}, ["'time;a'", "'0.0;1'", "delimiter=';'"], id="semicolon"),
        pytest.param("time\ta\n0.0\t1\n0.1\t2\n", {}, ["delimiter='\\t'"], id="tab"),
        pytest.param("time;a\n0,0;1,5\n0,1;2,5\n", {}, ["delimiter=';'"], id="semicolon-with-decimal-comma"),
        pytest.param(
            "time;a\n0,0;1,5\n0,1;2,5\n", {"delimiter": ";"}, ["'0,0' contains a decimal comma"], id="decimal-comma"
        ),
        pytest.param(
            "time,a\n12:00:01,1\nlater,2\n", {}, ["'12:00:01' is not a number, and not every"], id="half-clock"
        ),
        pytest.param("time,a\ns,Pa\n0.0,1\n0.1,2\n", {}, ["row of units", "header=1"], id="units-row"),
        pytest.param("time,a\ns,Pa\n0.0,1\n0.1,2\n", {"header": None}, ["header=1"], id="units-row-no-header"),
        pytest.param("a,b\n0.3,1\n0.1,2\n", {}, ["'a'", "[0.3, 0.1]", "time_column=", "from_numpy"], id="no-time"),
        pytest.param("event,a\nstart,1\n,2\n,3\n", {}, ["'start' is not a number"], id="text-above-empty-cells"),
        pytest.param(
            "time,a\ns,Pa\n,1\n0.0,2\n0.1,3\n", {}, ["1 row(s)", "header=1"], id="units-row-above-an-empty-cell"
        ),
        pytest.param(
            "time,a\n,left\ns,Pa\n0.0,2\n0.1,3\n", {}, ["2 row(s)", "header=2"], id="empty-cell-above-the-units"
        ),
        pytest.param("time,a\n0.0,1\nx,2\n0.2,3\n", {}, ["'x' is not a number"], id="text-between-numbers"),
        pytest.param('time,a\n"1,000.0",1\n"1,000.1",2\n', {}, ["thousands separator"], id="thousands-separator"),
        pytest.param("time,a\n0,1\n0,2\n", {}, ["do not increase at data row 2"], id="repeated-time"),
        pytest.param("time,a\n1,1\n0,2\n", {}, ["do not increase at data row 2"], id="decreasing-time"),
        pytest.param("time,a\n0.1,1\n,2\n0.3,1\n", {}, ["data row 2 "], id="empty-cell"),
        pytest.param("label,a\nfoo,1\nbar,2\n", {}, ["'foo' is not a number", "time_column="], id="text"),
        pytest.param("time,a\n0,1\n", {}, ["1 data row(s)"], id="one-row"),
        pytest.param("time,a\n", {}, ["0 data row(s)"], id="no-rows"),
    ],
)
def test_csv_without_a_rate_names_the_cause_and_the_remedy(
    text: str, options: dict[str, Any], expected: list[str]
) -> None:
    with pytest.raises(ValueError, match="Cannot derive a sampling rate from the CSV time column") as error:
        wd.read(text.encode(), file_type="csv", **options)
    for part in expected:
        assert part in str(error.value)


@pytest.mark.parametrize(
    "stamps",
    [
        pytest.param(["2026-12-28 23:59:59.8", "2026-12-29 00:00:00", "2026-12-29 00:00:00.2"], id="iso"),
        pytest.param(["2026/12/28 10:00:00.0", "2026/12/28 10:00:00.2", "2026/12/28 10:00:00.4"], id="slashes"),
        pytest.param(["31/01/2026 23:59:59.8", "01/02/2026 00:00:00.0", "01/02/2026 00:00:00.2"], id="day-first"),
        pytest.param(
            ["2026/01/09 23:59:59.8", "2026/01/10 0:00:00.0", "2026/01/10 0:00:00.2"], id="early-in-the-month"
        ),
        pytest.param(["2026/01/09 11:59:59.8 PM", "2026/01/10", "2026/01/10 12:00:00.2 AM"], id="bare-midnight"),
        pytest.param(
            ["2026-03-29T01:59:59.8+01:00", "2026-03-29T03:00:00+02:00", "2026-03-29T01:00:00.2Z"], id="offsets"
        ),
        pytest.param(["10:00:00", "10:00:00.2", "10:00:00.4"], id="clock"),
    ],
)
@pytest.mark.parametrize("label", ["time", "time[ms]"])
def test_csv_dates_and_clock_times_count_from_the_first_row(stamps: list[str], label: str) -> None:
    rows = "".join(f"{stamp},{i}\n" for i, stamp in enumerate(stamps))
    frame = wd.read(f"{label},a\n{rows}".encode(), file_type="csv")
    assert frame.sampling_rate == pytest.approx(5)
    np.testing.assert_array_equal(frame.source_time_offset, 0)
    np.testing.assert_array_equal(frame.data, [0, 1, 2])


@pytest.mark.parametrize(
    "days", [["12/11/2026", "12/12/2026", "12/13/2026"], ["11.12.2026", "12.12.2026", "13.12.2026"]]
)
def test_csv_one_day_above_12_settles_the_order_for_the_column(days: list[str]) -> None:
    rows = "".join(f"{day},{i}\n" for i, day in enumerate(days))
    assert wd.read(f"day,a\n{rows}".encode(), file_type="csv").sampling_rate == pytest.approx(1 / 86_400)


@pytest.mark.parametrize(
    "stamps",
    [
        pytest.param(["00:01.0", "00:01.5"], id="minutes-and-seconds"),
        pytest.param(["26/01/09", "26/01/10"], id="two-digit-year"),
        pytest.param(["2026-02-30", "2026-02-31"], id="no-such-day"),
        pytest.param(["13:00:00 PM", "13:00:01 PM"], id="no-such-hour"),
        pytest.param(["10:00:00", "2026-01-09 10:00:01"], id="date-in-some-rows"),
        pytest.param(["2026-01-09 10:00:00", "2026-01-09 10:00:01Z"], id="offset-in-some-rows"),
        pytest.param(["2026-01-09", "10-01-2026"], id="mixed-date-order"),
    ],
)
def test_csv_times_that_read_several_ways_are_not_guessed(stamps: list[str]) -> None:
    rows = "".join(f"{stamp},{i}\n" for i, stamp in enumerate(stamps))
    with pytest.raises(ValueError, match="a year of four digits[\\s\\S]*need seconds"):
        wd.read(f"time,a\n{rows}".encode(), file_type="csv")


def test_csv_clock_times_across_midnight_ask_for_the_date() -> None:
    with pytest.raises(ValueError, match="midnight need their dates"):
        wd.read(b"time,a\n23:59:59,1\n00:00:00,2\n", file_type="csv")


def test_csv_encoding_without_its_byte_order_mark_names_the_argument() -> None:
    with pytest.raises(ValueError, match="Cannot decode the CSV text"):
        wd.read(b"time,a\n0,1\n1,2\n", file_type="csv", encoding="utf-16")


def test_csv_dates_that_read_two_ways_are_refused() -> None:
    with pytest.raises(ValueError, match="Ambiguous dates"):
        wd.read(b"day,a\n09/01/2026,1\n10/01/2026,2\n11/01/2026,3\n", file_type="csv")


@pytest.mark.parametrize("read", [wd.read, wd.ChannelFrame.read_csv])
def test_csv_encoding_reads_names_and_a_wrong_one_names_the_argument(tmp_path: Path, read: Any) -> None:
    path = tmp_path / "logger.csv"
    path.write_bytes("時間[ms],音圧\n0,1\n1,2\n".encode("cp932"))
    with pytest.raises(ValueError, match=r"Cannot decode the CSV text[\s\S]*encoding='?.*cp932"):
        read(path)

    frame = read(path, encoding="cp932", ch_units="Pa")
    assert frame.sampling_rate == 1000
    assert (frame.channels[0].label, frame.channels[0].unit, frame.channels[0].ref) == ("音圧", "Pa", 2e-5)
    np.testing.assert_array_equal(frame.data, [1, 2])


def test_csv_units_belong_to_the_selected_channels() -> None:
    frame = wd.read(_CSV, file_type="csv", channel=[1, 0], ch_units=["Pa", "m/s^2"])
    assert [(channel.label, channel.unit) for channel in frame.channels] == [("right", "Pa"), ("left", "m/s^2")]
    with pytest.raises(ValueError, match="Number of channel units"):
        wd.read(_CSV, file_type="csv", ch_units=["Pa"])


def test_units_for_an_audio_file_point_to_calibration(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    wd.from_numpy(np.zeros(100), 8000).to_wav(path)
    with pytest.raises(ValueError, match="with_calibration"):
        wd.read(path, ch_units="Pa")


def test_csv_header_remedy_for_a_units_row_reads_the_file() -> None:
    frame = wd.read(b"time,a\ns,Pa\n0.0,1\n0.1,2\n", file_type="csv", header=1)
    assert frame.sampling_rate == pytest.approx(10)
    np.testing.assert_array_equal(frame.data, [1, 2])


def test_file_type_overrides_the_suffix_of_a_local_file(tmp_path: Path) -> None:
    path = tmp_path / "log.txt"
    path.write_text("time;a\n0.0;1\n0.1;2\n")
    with pytest.raises(ValueError, match="No suitable file reader found") as error:
        wd.read(path)
    assert ".csv" in str(error.value) and ".wav" in str(error.value)

    frame = wd.read(path, file_type="csv", delimiter=";")
    assert frame.labels == ["a"]
    np.testing.assert_array_equal(frame.data, [1, 2])
