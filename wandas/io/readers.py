import io
import logging
import math
import re
import tempfile
import unicodedata
import weakref
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, ClassVar, Literal, TypedDict, cast

import numpy as np
import soundfile as sf
from numpy.typing import ArrayLike

from wandas.utils.optional_imports import require_pandas
from wandas.utils.types import NDArrayReal

from .constants import MAX_URL_DOWNLOAD_BYTES, URL_DOWNLOAD_CHUNK_SIZE

logger = logging.getLogger(__name__)


@dataclass
class DownloadedTemporaryFile:
    """Temporary file created for streamed URL downloads."""

    path: Path
    temp_dir: tempfile.TemporaryDirectory[str]

    def __post_init__(self) -> None:
        self._finalizer = weakref.finalize(
            self,
            tempfile.TemporaryDirectory.cleanup,
            self.temp_dir,
        )

    def __enter__(self) -> "DownloadedTemporaryFile":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        if self._finalizer.alive:
            self._finalizer()


class CSVFileInfoParams(TypedDict, total=False):
    """Type definition for CSV file reader parameters in ``get_file_info``.

    Attributes:
        delimiter (str): Delimiter character. Defaults to `","`.
        header (Optional[int]): Row number to use as header. Defaults to 0
            (first row); use ``None`` if there is no header.
        time_column (Union[int, str]): Index or name of the time column.
            Defaults to 0.
        encoding (Optional[str]): Text encoding. Defaults to ``None``, UTF-8.
    """

    delimiter: str
    header: int | None
    time_column: int | str
    encoding: str | None


class CSVGetDataParams(TypedDict, total=False):
    """Type definition for CSV file reader parameters in ``get_data``.

    Attributes:
        delimiter (str): Delimiter character. Defaults to `","`.
        header (Optional[int]): Row number to use as header. Defaults to 0
            (first row); use ``None`` if there is no header.
        time_column (Union[int, str]): Index or name of the time column.
            Defaults to 0.
        encoding (Optional[str]): Text encoding. Defaults to ``None``, UTF-8.
    """

    delimiter: str
    header: int | None
    time_column: int | str
    encoding: str | None


class FileReader(ABC):
    """Base class for external data readers.

    Implementations return real channel-first arrays. Audio readers must apply
    full-scale decoding before returning values.
    """

    # Class attribute for supported file extensions
    supported_extensions: ClassVar[list[str]] = []

    @classmethod
    @abstractmethod
    def get_file_info(
        cls,
        path: str | Path | bytes | bytearray | memoryview | BinaryIO,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Get basic information about the audio file.

        Args:
            path: Path to the file.
            **kwargs: Additional parameters specific to the file reader.

        Returns:
            Dictionary containing file information including:
                - samplerate: Sampling rate in Hz
                - channels: Number of channels
                - frames: Total number of frames
                - format: File format
                - duration: Duration in seconds
        """
        # pragma: no cover

    @classmethod
    @abstractmethod
    def get_data(
        cls,
        path: str | Path | bytes | bytearray | memoryview | BinaryIO,
        channels: list[int],
        start_idx: int,
        frames: int,
        **kwargs: Any,
    ) -> ArrayLike:
        """Read audio data from the file.

        Args:
            path: Path to the file.
            channels: List of channel indices to read.
            start_idx: Starting frame index.
            frames: Number of frames to read.
            **kwargs: Additional parameters specific to the file reader.

        Returns:
            Array of shape (channels, frames) containing the audio data.
        """
        # pragma: no cover

    @classmethod
    def _normalize_supported_extensions(cls) -> list[str]:
        """Return normalized reader extensions in lowercase dot form."""
        normalized_extensions: list[str] = []
        for extension in cls.supported_extensions:
            normalized_extension = _normalize_extension(extension)
            if normalized_extension is not None:
                normalized_extensions.append(normalized_extension)
        return normalized_extensions

    @classmethod
    def can_read(cls, path: str | Path) -> bool:
        """Check if this reader can handle the file based on extension."""
        ext = _normalize_extension(Path(path).suffix)
        if ext is None:
            return False
        return ext in cls._normalize_supported_extensions()


# Suffix -> (libsndfile container, required subtype). A system libsndfile may lack a container
# or codec (MP3 needs mpg123, Opus needs libopus), so only those it reports are advertised.
_SOUNDFILE_EXTENSIONS: dict[str, tuple[str, str | None]] = {
    ".wav": ("WAV", None),
    ".flac": ("FLAC", None),
    ".ogg": ("OGG", None),
    ".oga": ("OGG", None),
    ".opus": ("OGG", "OPUS"),
    ".aiff": ("AIFF", None),
    ".aif": ("AIFF", None),
    ".snd": ("AU", None),
    ".au": ("AU", None),
    ".caf": ("CAF", None),
    ".w64": ("W64", None),
    ".rf64": ("RF64", None),
    ".mp3": ("MP3", "MPEG_LAYER_III"),
}


def _soundfile_extensions() -> list[str]:
    """Return the suffixes the loaded libsndfile can decode."""
    formats = sf.available_formats()
    return [
        extension
        for extension, (container, subtype) in _SOUNDFILE_EXTENSIONS.items()
        if container in formats and (subtype is None or subtype in sf.available_subtypes(container))
    ]


# Frames decoded per block by SoundFileReader.get_data.
_SOUNDFILE_READ_BLOCK_FRAMES = 65536


class SoundFileReader(FileReader):
    """Audio file reader using SoundFile library."""

    # libsndfile detects the container from the header, so these suffixes only route files here.
    supported_extensions: ClassVar[list[str]] = _soundfile_extensions()

    @classmethod
    def get_file_info(
        cls,
        path: str | Path | bytes | bytearray | memoryview | BinaryIO,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Get basic information about the audio file."""
        info = sf.info(_prepare_file_source(path))
        return {
            "samplerate": info.samplerate,
            "channels": info.channels,
            "frames": info.frames,
            "format": info.format,
            "subtype": info.subtype,
            "duration": info.frames / info.samplerate,
            # The decoder contract is canonical full-scale float. Represent
            # that measurement domain through existing channel unit/ref
            # metadata rather than inferring it from identity calibration.
            "unit": "FS",
        }

    @classmethod
    def get_data(
        cls,
        path: str | Path | bytes | bytearray | memoryview | BinaryIO,
        channels: list[int],
        start_idx: int,
        frames: int,
        **kwargs: Any,
    ) -> ArrayLike:
        """Read full-scale audio data from the file.

        Args:
            path: Path, bytes or binary stream of the audio file.
            channels: Channel indices to read.
            start_idx: First frame to read.
            frames: Number of frames, or a negative value for all remaining frames.
            **kwargs: ``dtype`` selects the decoded dtype, ``float32`` or ``float64``
                (the default). Other keys are ignored.
        """
        dtype = np.dtype(kwargs.get("dtype", np.float64))
        logger.debug(f"Reading {frames} frames from {source_text(path)} starting at {start_idx}")

        with sf.SoundFile(_prepare_file_source(path)) as f:
            if start_idx > 0:
                f.seek(start_idx)
            if f.seekable():
                # Clamp before allocating, as SoundFile.read does when it allocates.
                remaining = max(f.frames - f.tell(), 0)
                frames = remaining if frames < 0 else min(frames, remaining)
            # Decode in fixed-size blocks and copy only the requested channels,
            # so peak memory is the selected output plus one all-channel block
            # instead of the whole file in every channel.
            result = np.empty((len(channels), frames), dtype=dtype)
            block = np.empty((min(frames, _SOUNDFILE_READ_BLOCK_FRAMES), f.channels), dtype=dtype)
            filled = 0
            while filled < frames:
                # soundfile 0.14 types dtype as its four names; it checks the value at runtime.
                dtype_name = cast(Literal["float64", "float32", "int32", "int16"], dtype.name)
                read = f.read(frames=min(frames - filled, len(block)), dtype=dtype_name, always_2d=True, out=block)
                if len(read) == 0:
                    break
                result[:, filled : filled + len(read)] = read[:, channels].T
                filled += len(read)
            if filled < frames:
                result = result[:, :filled]

        _shape = result.shape
        logger.debug(f"File read complete, returning data with shape {_shape}")
        return result


def _resolve_csv_time_column(columns: list[Any], time_column: int | str) -> int:
    """Resolve one CSV time column to an unambiguous position."""
    available = list(columns)
    if isinstance(time_column, str):
        matches = [index for index, label in enumerate(available) if label == time_column]
        if len(matches) == 1:
            return matches[0]
    elif type(time_column) is int:
        index = time_column + len(available) if time_column < 0 else time_column
        if 0 <= index < len(available):
            return index
    raise ValueError(
        "Invalid CSV time column\n"
        f"  Got: {time_column!r}\n"
        f"  Available columns: {available!r}\n"
        "Use one unique column label or an in-range integer index."
    )


# A single dropped sample moves some time about half an interval off a uniform
# grid, so larger deviations are rejected unless the printed precision of the
# times explains them.
_CSV_MAX_GRID_DEVIATION = 0.25
_GRID_SEARCH_TOLERANCE = 1e-6


def _uniform_grid_deviation(relative: NDArrayReal, index: NDArrayReal, interval: float) -> float:
    """Return the largest distance of the times from the best-placed uniform grid of this interval.

    ``relative`` counts from the first time: these offsets are exact and independent of the origin.
    """
    residual = relative - interval * index
    return float(np.max(residual) - np.min(residual)) / 2


def _best_uniform_grid(time_values: NDArrayReal) -> tuple[float, float]:
    """Return the interval of the best-fitting uniform grid and the largest distance of the times from it.

    The grid minimises that distance (a minimax line fit), so times rounded from
    a uniform grid to a decimal step stay within half that step.
    """
    index = np.arange(len(time_values), dtype=np.float64)
    relative = time_values - time_values[0]

    def half_range(slope: float) -> float:
        return _uniform_grid_deviation(relative, index, slope)

    slope = float(relative[-1]) / index[-1]
    # The optimal slope differs from this one by at most 2 * deviation / (n - 1);
    # twice that radius keeps the bound safe.
    radius = 4 * half_range(slope) / index[-1]
    # Golden-section search on the convex half range; 48 steps shrink the interval
    # by 1e-10, so the result exceeds the minimum by far less than
    # _GRID_SEARCH_TOLERANCE of an interval.
    ratio = (np.sqrt(5.0) - 1) / 2
    low, high = slope - radius, slope + radius
    left, right = high - ratio * (high - low), low + ratio * (high - low)
    left_value, right_value = half_range(left), half_range(right)
    for _ in range(48):
        if left_value <= right_value:
            high, right, right_value = right, left, left_value
            left = high - ratio * (high - low)
            left_value = half_range(left)
        else:
            low, left, left_value = left, right, right_value
            right = low + ratio * (high - low)
            right_value = half_range(right)
    deviation, interval = min((left_value, left), (right_value, right), (half_range(slope), slope))
    return interval, deviation


def _printed_time_step(time_values: NDArrayReal, float_tolerance: float) -> float | None:
    """Return the decimal step that all times are multiples of, or None below float64 resolution."""
    for decimals in range(16):
        if np.all(np.abs(time_values - np.round(time_values, decimals)) <= float_tolerance):
            return 10.0**-decimals
    return None


def _printed_rounding_allowance(intervals: NDArrayReal, step: float | None) -> float:
    """Return half the printed time step when rounding explains the jitter, else 0.0.

    Uniform times rounded to a decimal step produce intervals of two adjacent
    multiples of that step. When the shorter interval is one step, a single
    dropped sample in otherwise exact times produces the same pair (1 and 2
    steps), so the longer interval must then occur at least twice; such a short
    rounded file whose 2-step interval occurs only once gets no allowance.
    """
    if step is None:
        return 0.0
    values, counts = np.unique(np.round(intervals / step), return_counts=True)
    if len(values) == 2 and values[1] - values[0] == 1 and (values[0] != 1 or counts[1] >= 2):
        return 0.5 * step
    return 0.0


def _rate_to_printed_digits(
    time_values: NDArrayReal, step: float, best_grid: tuple[float, float] | None, per_second: float
) -> float | None:
    """Return the rate with the fewest decimals that gives the printed times, or None.

    Whole hertz come first: 48 kHz times printed with 5 decimals fit 48000 Hz as well as the
    47999.996 Hz of their mean interval. Of several such rates, the one nearest to the middle
    of all rates that fit is taken. ``best_grid`` is None for equal intervals, which show no
    rounding: their own rate is kept.
    """
    decimals = round(-math.log10(step))
    resolution = float(np.spacing(np.max(np.abs(time_values))))
    if step < 4 * resolution or np.any(np.abs(time_values - np.round(time_values, decimals)) > resolution):
        return None  # The step is only the float64 resolution of large times, not their last digit.
    if best_grid is None:
        steps = round(float(time_values[-1] - time_values[0]) / step)
        return per_second * 10**decimals * (len(time_values) - 1) / steps if steps > 0 else None
    best_interval, deviation = best_grid
    # The small share covers how exactly the best grid was found.
    allowed = 0.5 * step * (1 + 1e-6) + 2 * resolution
    if deviation > allowed:
        return None  # The times jitter by more than their last digit.
    relative = time_values - time_values[0]
    index = np.arange(len(time_values), dtype=np.float64)

    def fits(interval: float) -> bool:
        return _uniform_grid_deviation(relative, index, interval) <= allowed

    # The deviation is convex in the interval, so the intervals that fit have no gaps. None lies
    # farther out than this, because the last time alone would then miss the grid.
    limits = []
    for outside in (-4 * allowed / index[-1], 4 * allowed / index[-1]):
        inside = 0.0
        for _ in range(12):  # Rough limits do: they only place the middle, and every rate is checked.
            middle = (inside + outside) / 2
            if fits(best_interval + middle):
                inside = middle
            else:
                outside = middle
        limits.append(inside)
    rate = per_second / (best_interval + sum(limits) / 2)
    for decimals in range(12):
        # If any rate with these decimals fits, one of the two around the middle does.
        scaled = rate * 10**decimals
        for units in sorted((math.floor(scaled), math.ceil(scaled)), key=lambda units: abs(units - scaled)):
            candidate = round(units / 10**decimals, decimals)
            if candidate > 0 and fits(per_second / candidate):
                return candidate
    return None


# A unit counts at the end of the label, on its own or after a separator or Japanese text:
# "ms", "time[ms]", "Time ( us )", "t_ms". The label is NFKC-normalized first, which turns
# full-width brackets into ASCII ones and the micro sign into the Greek letter mu.
_CSV_UNIT_START = r"(?:^|[\s_\[(/,.\u3010-]|[\u3040-\u30ff\u4e00-\u9fff])"
_CSV_UNIT_END = r"[\s\]).:\u3011]*$"
_CSV_UNIT_NAMES = {
    1e3: r"(?:ms|millis|(?:m|milli)sec(?:ond)?s?|\u30df\u30ea\u79d2)",
    1e6: r"(?:[u\u03bc]s|micros|(?:[u\u03bc]|micro)sec(?:ond)?s?|\u30de\u30a4\u30af\u30ed\u79d2)",
}
# "s.ms" and "hh:mm:ss.ms" describe the digits of a time in seconds.
_CSV_SECONDS_WITH_FRACTION = (
    rf"(?:(?:^|[^a-z])(?:ss?|sec(?:ond)?s?)|\u79d2)[.,]\s*(?:{'|'.join(_CSV_UNIT_NAMES.values())}){_CSV_UNIT_END}"
)


def _csv_time_steps_per_second(label: object) -> float:
    """Return how many units of the time column make a second, read from its label; 1 unless it names ms or µs."""
    text = unicodedata.normalize("NFKC", str(label)).strip().lower()
    if re.search(_CSV_SECONDS_WITH_FRACTION, text):
        return 1.0
    for per_second, names in _CSV_UNIT_NAMES.items():
        if re.search(_CSV_UNIT_START + names + _CSV_UNIT_END, text):
            return per_second
    return 1.0


_CSV_DELIMITERS = (",", ";", "\t", "|")


def _read_csv_table(pd: Any, path: Any, options: Mapping[str, Any]) -> Any:
    """Parse the table with the ``delimiter``, ``header`` and ``encoding`` of a reader call."""
    encoding: str | None = options.get("encoding")
    try:
        return pd.read_csv(
            _prepare_file_source(path),
            delimiter=options.get("delimiter", ","),
            header=options.get("header", 0),
            encoding=encoding,
        )
    except UnicodeError as error:
        raise ValueError(
            "Cannot decode the CSV text\n"
            f"  Encoding: {encoding or 'utf-8 (the default)'}\n"
            f"  Reason: {error}\n"
            "Pass the encoding of the file with encoding=, for example 'cp932' for Shift_JIS files\n"
            "written on Japanese Windows, or 'cp1252' for Western Windows."
        ) from error


# A year has four digits and a clock time without a date has its seconds: "26/01/09" and "10:30" read several ways.
_CSV_DATE = r"(?P<first>\d{4}|\d{1,2})(?P<mark>[-/.])(?P<second>\d{1,2})(?P=mark)(?P<third>\d{4}|\d{1,2})"
_CSV_CLOCK = r"(?P<hour>\d{1,2}):(?P<minute>[0-5]\d)(?::(?P<whole>[0-5]\d)(?:[.,](?P<fraction>\d{1,9}))?)?"
_CSV_STAMP = re.compile(
    rf"^(?:{_CSV_DATE}(?:[T\s]+|$))?(?:{_CSV_CLOCK}\s*(?P<half>[ap]m)?\s*(?P<offset>z|[+-]\d{{2}}:?\d{{2}})?)?$",
    re.IGNORECASE,
)


def _clock_nanoseconds(parts: Any) -> Any:
    """Return the time of day of each row in ns, in UTC where the row has an offset; a missing part is 0."""

    def number(name: str) -> Any:
        return parts[name].fillna("0").astype("int64")

    hour = number("hour")
    if parts["half"].notna().any():
        half = parts["half"].str.lower()
        hour = hour.where(half.isna(), hour % 12 + 12 * (half == "pm"))
    minutes = hour * 60 + number("minute")
    if parts["offset"].notna().any():
        offset = parts["offset"].str.replace(":", "").str.lower().replace("z", "+0000")
        ahead = offset.str[1:3].astype("int64") * 60 + offset.str[3:].astype("int64")
        minutes = minutes - ahead.where(offset.str[0] == "+", -ahead)
    fraction = parts["fraction"].fillna("").str.ljust(9, "0").astype("int64")
    return (minutes * 60 + number("whole")) * 10**9 + fraction


def _elapsed_seconds(pd: Any, series: Any) -> NDArrayReal | None:
    """Return the seconds since the first of the dates or clock times, or ``None`` when some value is neither."""
    parts = series.astype(str).str.strip().str.extract(_CSV_STAMP)
    given = parts.notna()
    dated = given["first"]
    hour = parts["hour"].fillna("0").astype("int64")
    if not (
        (dated | given["whole"]).all()
        and hour.between(1, 12).where(given["half"], hour < 24).all()
        and dated.nunique() == 1
        and given["offset"].nunique() == 1
    ):
        return None

    clock = _clock_nanoseconds(parts)
    if not dated.any():
        return cast(NDArrayReal, ((clock - clock.iloc[0]) / 1e9).to_numpy(dtype=np.float64))

    year_first = parts["first"].str.len() == 4
    year_last = parts["third"].str.len() == 4
    if (year_first & ~year_last).all():
        orders = [("first", "second", "third")]
    elif (year_last & ~year_first).all():
        # "09/01/2026" is a day in September or in January, so read the whole column both ways.
        orders = [("third", "first", "second"), ("third", "second", "first")]
    else:
        return None
    readings = []
    for year, month, day in orders:
        dates = pd.to_datetime(
            pd.DataFrame({"year": parts[year], "month": parts[month], "day": parts[day]}), errors="coerce"
        )
        if not dates.isna().any():
            days = (dates - dates.iloc[0]).dt.days
            readings.append(((days * 86_400 * 10**9 + clock - clock.iloc[0]) / 1e9).to_numpy(dtype=np.float64))
    increasing = [elapsed for elapsed in readings if np.all(np.diff(elapsed) > 0)]
    if len(increasing) == 2 and not np.array_equal(*increasing):
        raise ValueError(
            "Ambiguous dates in the CSV time column\n"
            f"  First values: {series.head(3).tolist()!r}\n"
            "The day and the month can be read either way, which gives different intervals.\n"
            "Write the dates as year-month-day before reading."
        )
    return next(iter(increasing or readings), None)


def _is_number(value: object) -> bool:
    try:
        float(cast(Any, value))
    except (TypeError, ValueError):
        return False
    return True


def _csv_time_values(
    pd: Any, df: Any, time_index: int, delimiter: str, header: int | None
) -> tuple[NDArrayReal, float]:
    """Return the time column as increasing float64 values and how many of its steps make a second.

    Dates and clock times become seconds since the first row. Raises with the likely remedy.
    """
    label = df.columns.tolist()[time_index]
    series = df.iloc[:, time_index]

    def error(reason: str, remedy: str) -> ValueError:
        return ValueError(
            "Cannot derive a sampling rate from the CSV time column\n"
            f"  Time column: {label!r}\n"
            f"  First values: {series.head(3).tolist()!r}\n"
            f"  Reason: {reason}\n"
            f"{remedy}"
        )

    if df.shape[1] == 1:
        # The header names every column even when decimal commas split the rows further.
        text = f"{label}\n{series.iloc[0] if len(series) else ''}"
        found = next((mark for mark in _CSV_DELIMITERS if mark != delimiter and mark in text), None)
        if found is not None:
            raise error(
                f"the file was read as one column, which contains {found!r}",
                f"Pass delimiter={found!r} if that character separates the columns.",
            )
    if len(series) < 2:
        raise error(f"the file has {len(series)} data row(s)", "At least two rows are needed to measure the interval.")

    per_second = _csv_time_steps_per_second(label)
    times: NDArrayReal | None = None
    try:
        times = np.asarray(series.values, dtype=np.float64)
    except (TypeError, ValueError):
        values = series.tolist()
        first_bad = next((value for value in values if not _is_number(value)), values[0])
        # An empty cell converts to NaN: it is no text, but no evidence that the numbers start there either.
        filled = [(row, _is_number(value)) for row, value in enumerate(values) if not pd.isna(value)]
        text_rows = [row for row, is_number in filled if not is_number]
        number_rows = [row for row, is_number in filled if is_number]
        if isinstance(first_bad, str) and any(_is_number(first_bad.replace(",", mark)) for mark in (".", "")):
            raise error(
                f"{first_bad!r} contains a decimal comma or a thousands separator",
                "Write the numbers with a decimal point and without thousands separators before reading.",
            ) from None
        if text_rows and number_rows and text_rows[-1] < number_rows[0]:
            numeric_from = text_rows[-1] + 1
            # ``header`` counts rows from the top of the file, and header=None has no label row.
            last_text_row = numeric_from - 1 if header is None else header + numeric_from
            raise error(
                f"{numeric_from} row(s) above the numbers are not numeric, for example a row of units",
                f"Pass header={last_text_row} to take the labels from the last of them, or remove them.",
            ) from None
        times = _elapsed_seconds(pd, series)
        per_second = 1.0
        if times is None:
            raise error(
                f"{first_bad!r} is not a number, and not every value is a date or a clock time",
                "Select the column that holds the time with time_column=. Dates need a year of four digits,\n"
                "as in 2026-01-09 10:00, and clock times without a date need seconds, as in 10:00:00.",
            ) from None

    if not np.all(np.isfinite(times)):
        raise error(
            f"data row {int(np.argmin(np.isfinite(times))) + 1} (the first is 1) is empty or not finite",
            "Remove the rows without a time, or select another column with time_column=.",
        )
    if not np.all(np.diff(times) > 0):
        raise error(
            f"the values do not increase at data row {int(np.argmin(np.diff(times) > 0)) + 2} (the first is 1)",
            "Select the column that holds the time with time_column=. Clock times that pass\n"
            "midnight need their dates. If the file has no time column, read the table\n"
            "yourself and use wandas.from_numpy(data, sampling_rate).",
        )
    return times, per_second


class CSVFileReader(FileReader):
    """CSV file reader for time series data.

    Metadata inspection eagerly parses the complete table to determine its exact
    shape and sampling rate. Sample values in the public Frame remain Dask-backed,
    and ``get_data()`` parses the table again when that graph is computed.
    The times are in seconds unless the label of the time column ends in the unit
    ms or µs, as in ``time[ms]``. Dates and clock times count from the first row.
    The rate is the one with the fewest decimals, whole hertz first, that gives
    the times to their printed digits: 48 kHz times printed with 5 decimals read
    as 48000 Hz, not as the 47999.996 Hz of their mean interval. Equal intervals,
    and times that jitter by more than their last digit, give the rate of the
    mean interval, corrected only for integer-near floating-point roundoff.
    A time column that gives no rate raises ``ValueError`` with its
    first values and the likely remedy. Increasing times that deviate
    by more than a quarter of the mean interval from the uniform grid starting
    at the first time raise ``ValueError``. When the times show the pattern of
    rounding to a decimal step, they are instead compared with their
    best-fitting uniform grid and may deviate by up to half that step, so times
    printed with few decimals are accepted. When the printed intervals are one
    and two steps, the two-step interval must occur at least twice for the times
    to count as rounded, because a single one marks a dropped sample in exact
    times; a short rounded file with only one (for example 20 rows of 96 kHz
    times printed with 5 decimals) is rejected. Both limits add a few float64
    spacings at the times' magnitude. When that step or float64 resolution
    approaches an interval, some dropped samples match a rounded grid of a
    slightly lower rate and go undetected; for example, a 1 kHz logger with
    millisecond times and two evenly spaced missing rows reads as about 998 Hz.
    """

    # CSV supported formats
    supported_extensions: ClassVar[list[str]] = [".csv"]

    @classmethod
    def get_file_info(
        cls,
        path: str | Path | bytes | bytearray | memoryview | BinaryIO,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Get basic information about the CSV file.

        Args:
            path: Union[str, Path]. Path to the CSV file.
            **kwargs: Any. Additional parameters for CSV reading. Supported parameters:

                - delimiter : str, default=","
                Delimiter character.
                - header : Optional[int], default=0
                Row number to use as header. Set to None if no header.
                - time_column : Union[int, str], default=0
                Index or name of the time column.
                - encoding : Optional[str], default=None
                Text encoding of the file. None means UTF-8.

        Returns:
            dict[str, Any]: Dictionary containing file information including:
                - samplerate: Estimated sampling rate in Hz
                - channels: Number of data channels (excluding time column)
                - frames: Total number of frames
                - format: "CSV"
                - duration: Duration in seconds
                - ch_labels: List of channel labels

        Raises:
            ValueError: If the time column is missing or gives no uniform sampling
                rate. The message names the column, its first values and the
                likely remedy.

        Notes:
            This method accepts CSV-specific parameters through kwargs.
            See CSVFileInfoParams for supported parameter types.
        """
        # Extract parameters with defaults
        delimiter: str = kwargs.get("delimiter", ",")
        header: int | None = kwargs.get("header", 0)
        time_column: int | str = kwargs.get("time_column", 0)

        # Parse the complete table because exact frame count and sampling rate are
        # required before the public Dask array can be constructed.
        pd = require_pandas("CSV file reading")
        df = _read_csv_table(pd, path, kwargs)
        time_index = _resolve_csv_time_column(df.columns.tolist(), time_column)

        # Estimate sampling rate from the selected time column.
        time_values, per_second = _csv_time_values(pd, df, time_index, delimiter, header)
        time_start = float(time_values[0])
        intervals = np.diff(time_values)
        mean_interval = float(np.mean(intervals))
        float_tolerance = 4 * float(np.spacing(np.max(np.abs(time_values))))
        printed_step = _printed_time_step(time_values, float_tolerance)
        rounding_allowance = _printed_rounding_allowance(intervals, printed_step)
        shows_rounding = printed_step is not None and np.ptp(np.round(intervals / printed_step)) > 0
        best_grid = _best_uniform_grid(time_values) if shows_rounding else None
        if rounding_allowance > 0 and best_grid is not None:
            # Rounded times: accept exactly what rounding a uniform grid produces.
            grid_deviation = best_grid[1]
            allowed_deviation = (
                max(_CSV_MAX_GRID_DEVIATION * mean_interval, rounding_allowance)
                + float_tolerance
                + _GRID_SEARCH_TOLERANCE * mean_interval
            )
        else:
            # Exact times: anchor the grid at the first time, which keeps a
            # dropped sample detectable even in a file of a few rows.
            grid = time_start + mean_interval * np.arange(len(time_values))
            grid_deviation = float(np.max(np.abs(time_values - grid)))
            allowed_deviation = _CSV_MAX_GRID_DEVIATION * mean_interval + float_tolerance
        estimated_sr = float(per_second / mean_interval)
        if printed_step is not None:
            printed_rate = _rate_to_printed_digits(time_values, printed_step, best_grid, per_second)
            estimated_sr = printed_rate or estimated_sr
        # Otherwise correct only integer-near roundoff; fractional rates are valid.
        nearest_integer = round(estimated_sr)
        if nearest_integer > 0 and np.isclose(estimated_sr, nearest_integer, rtol=1e-12, atol=0):
            estimated_sr = float(nearest_integer)

        if grid_deviation > allowed_deviation:
            raise ValueError(
                "Irregular CSV time column\n"
                f"  Got: a time value {grid_deviation / mean_interval:.3g} sample intervals away from a uniform grid\n"
                f"  Expected: at most {allowed_deviation / mean_interval:.3g} intervals (a quarter interval, or\n"
                "    half the printed time step when the times are rounded, plus float64 resolution)\n"
                "Wandas Frames assume a constant sampling rate, so irregular times would be\n"
                "relabelled silently. Resample the data to a uniform time grid before loading,\n"
                "or write the times with more decimals if they were rounded when saved."
            )

        channel_labels = [str(column) for index, column in enumerate(df.columns) if index != time_index]
        frames = df.shape[0]
        duration = frames / estimated_sr

        # Return file info
        return {
            "samplerate": estimated_sr,
            "channels": len(channel_labels),
            "frames": frames,
            "format": "CSV",
            "duration": duration,
            "ch_labels": channel_labels,
            "time_start": time_start / per_second,
        }

    @classmethod
    def get_data(
        cls,
        path: str | Path | bytes | bytearray | memoryview | BinaryIO,
        channels: list[int],
        start_idx: int,
        frames: int,
        **kwargs: Any,
    ) -> ArrayLike:
        """Read data from the CSV file.

        Args:
            path: Union[str, Path]. Path to the CSV file.
            channels: list[int]. List of channel indices to read.
            start_idx: int. Starting frame index.
            frames: int. Number of frames to read.
            **kwargs: Any. Additional parameters for CSV reading. Supported parameters:

                - delimiter : str, default=","
                Delimiter character.
                - header : Optional[int], default=0
                Row number to use as header.
                - time_column : Union[int, str], default=0
                Index or name of the time column.
                - encoding : Optional[str], default=None
                Text encoding of the file. None means UTF-8.

        Returns:
            ArrayLike: Array of shape (channels, frames) containing the data.

        Notes:
            This method accepts CSV-specific parameters through kwargs.
            See CSVGetDataParams for supported parameter types.
        """
        # Extract parameters with defaults
        time_column: int | str = kwargs.get("time_column", 0)

        logger.debug(f"Reading CSV data from {source_text(path)} starting at {start_idx}")

        # Read the CSV file
        pd = require_pandas("CSV file reading")
        df = _read_csv_table(pd, path, kwargs)
        time_index = _resolve_csv_time_column(df.columns.tolist(), time_column)

        # Remove time column
        df = df.iloc[:, [index for index in range(df.shape[1]) if index != time_index]]

        # Select requested channels - adjust indices to account for time column removal
        if channels:
            try:
                data_df = df.iloc[:, channels]
            except IndexError as e:
                raise ValueError(f"Requested channels {channels} out of range") from e
        else:
            data_df = df

        # Handle start_idx and frames for partial reading
        end_idx = start_idx + frames if frames > 0 else None
        data_df = data_df.iloc[start_idx:end_idx]

        # Convert to numpy array and transpose to (channels, samples) format
        try:
            result = data_df.to_numpy(dtype=np.float64).T
        except (AttributeError, TypeError, ValueError) as exc:
            non_numeric = [
                str(column) for column in data_df.columns if not pd.api.types.is_numeric_dtype(data_df[column])
            ]
            if not non_numeric:
                raise ValueError("Unexpected data type after reading file") from exc
            raise ValueError(
                "CSV data channels must be numeric\n"
                f"  Non-numeric channels: {non_numeric!r}\n"
                "Convert every channel column to real numeric values before reading."
            ) from exc

        _shape = result.shape
        logger.debug(f"CSV read complete, returning data with shape {_shape}")
        return result


# Registry of available file readers
_file_readers = [SoundFileReader(), CSVFileReader()]


def _normalize_extension(file_type: str | None) -> str | None:
    if not file_type:
        return None
    ext = file_type.lower()
    if not ext.startswith("."):
        ext = f".{ext}"
    return ext


def _get_validated_content_length_or_none(
    response: Any,
    *,
    url: str,
    resource_name: str,
) -> int | None:
    headers = getattr(response, "headers", {})
    raw_value = headers.get("Content-Length") if hasattr(headers, "get") else None
    if raw_value in (None, ""):
        return None

    try:
        content_length = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise OSError(
            f"Invalid Content-Length for {resource_name} download\n"
            f"  URL: {url}\n"
            f"  Content-Length: {raw_value!r}\n"
            f"Use a valid URL or download the file locally before loading."
        ) from exc

    if content_length < 0:
        raise OSError(
            f"Invalid Content-Length for {resource_name} download\n"
            f"  URL: {url}\n"
            f"  Content-Length: {content_length}\n"
            f"Use a valid URL or download the file locally before loading."
        )
    return content_length


def download_url_to_temporary_file(
    url: str,
    *,
    timeout: float,
    suffix: str | None = None,
    resource_name: str = "file",
    max_bytes: int | None = None,
    chunk_size: int | None = None,
) -> DownloadedTemporaryFile:
    import urllib.error
    import urllib.request

    effective_max_bytes = MAX_URL_DOWNLOAD_BYTES if max_bytes is None else max_bytes
    effective_chunk_size = URL_DOWNLOAD_CHUNK_SIZE if chunk_size is None else chunk_size
    if effective_max_bytes <= 0:
        raise ValueError(
            f"Download size limit must be greater than zero\n"
            f"  Resource: {resource_name}\n"
            f"  URL: {url}\n"
            f"  Got: {effective_max_bytes} bytes\n"
            f"Provide a positive max_bytes value."
        )
    if effective_chunk_size <= 0:
        raise ValueError(
            f"Download chunk size must be greater than zero\n"
            f"  Resource: {resource_name}\n"
            f"  URL: {url}\n"
            f"  Got: {effective_chunk_size} bytes\n"
            f"Provide a positive chunk_size value."
        )
    normalized_suffix = _normalize_extension(suffix) or ""
    downloaded_bytes = 0
    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    downloaded_file: DownloadedTemporaryFile | None = None

    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            content_length = _get_validated_content_length_or_none(
                response,
                url=url,
                resource_name=resource_name,
            )
            if content_length is not None and content_length > effective_max_bytes:
                raise OSError(
                    f"Declared size of {resource_name} exceeds download limit\n"
                    f"  URL: {url}\n"
                    f"  Declared size: {content_length} bytes\n"
                    f"  Limit: {effective_max_bytes} bytes\n"
                    f"Use a smaller file or download it locally before loading."
                )

            temp_dir = tempfile.TemporaryDirectory()
            temp_path = Path(temp_dir.name) / f"download{normalized_suffix}"
            downloaded_file = DownloadedTemporaryFile(path=temp_path, temp_dir=temp_dir)
            with temp_path.open("wb") as temp_file:
                while True:
                    remaining_bytes = effective_max_bytes - downloaded_bytes
                    read_size = min(effective_chunk_size, remaining_bytes + 1)
                    chunk = response.read(read_size)
                    if not chunk:
                        break
                    next_downloaded_bytes = downloaded_bytes + len(chunk)
                    if next_downloaded_bytes > effective_max_bytes:
                        raise OSError(
                            f"Streaming {resource_name} would exceed size limit\n"
                            f"  URL: {url}\n"
                            f"  Attempted size: {next_downloaded_bytes} bytes\n"
                            f"  Limit: {effective_max_bytes} bytes\n"
                            f"Use a smaller file or download it locally before loading."
                        )
                    downloaded_bytes = next_downloaded_bytes
                    temp_file.write(chunk)
            return downloaded_file
    except urllib.error.URLError as exc:
        if downloaded_file is not None:
            downloaded_file.cleanup()
        elif temp_dir is not None:
            temp_dir.cleanup()
        raise OSError(
            f"Failed to download {resource_name} from URL\n"
            f"  URL: {url}\n"
            f"  Error: {exc}\n"
            f"Verify the URL is accessible and try again."
        ) from exc
    except Exception:
        if downloaded_file is not None:
            downloaded_file.cleanup()
        elif temp_dir is not None:
            temp_dir.cleanup()
        raise


def supported_formats() -> list[str]:
    """Return file extensions supported by the registered readers."""
    extensions: set[str] = set()
    for reader in _file_readers:
        extensions.update(reader.__class__._normalize_supported_extensions())
    return sorted(extensions)


def source_text(source: object) -> str:
    """Name a source for messages; the content of in-memory data is not written out."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return f"<{type(source).__name__}, {memoryview(source).nbytes} bytes>"
    return str(source)


def _prepare_file_source(
    source: str | Path | bytes | bytearray | memoryview | BinaryIO,
) -> str | BinaryIO:
    if isinstance(source, (bytes, bytearray, memoryview)):
        return io.BytesIO(bytes(source))
    if hasattr(source, "read"):
        file_obj = cast(BinaryIO, source)
        try:
            file_obj.seek(0)
        except Exception:
            # Some file-like objects are not seekable or may reject seek(0).
            # In that case, continue using the current position without failing.
            logger.debug(
                "Could not seek to start of file-like object; continuing from current position",
                exc_info=True,
            )
        return file_obj
    return str(source)


def get_file_reader(
    path: str | Path | bytes | bytearray | memoryview | BinaryIO,
    *,
    file_type: str | None = None,
) -> FileReader:
    """Return the registered reader selected by an explicit type or path suffix.

    ``file_type`` is case-insensitive and may include or omit the leading dot.
    This lower-level registry boundary does not guess a format from file
    contents. The public :func:`wandas.read` entry point owns the additional
    name-based inference and anonymous-WAV compatibility default.

    Raises:
        ValueError: If neither a type nor suffix is available, or if the
            normalized extension has no registered reader.
    """
    path_str = source_text(path)
    ext = _normalize_extension(file_type)
    if ext is None and isinstance(path, (str, Path)):
        ext = Path(path).suffix.lower()
    if not ext:
        raise ValueError(
            "File type is required when the extension is missing\n"
            "  Cannot determine format without an extension\n"
            "  Provide file_type like '.wav' or '.csv'"
        )

    # Try each reader in order
    for reader in _file_readers:
        if ext in reader.__class__._normalize_supported_extensions():
            logger.debug(f"Using {reader.__class__.__name__} for {path_str}")
            return reader

    # If no reader found, raise error
    raise ValueError(
        f"No suitable file reader found for {path_str}\n"
        f"  Format: {ext}\n"
        f"  Supported formats: {', '.join(supported_formats())}\n"
        "Pass file_type= when the file holds one of these formats under another extension."
    )


def register_file_reader(reader_class: type) -> None:
    """Register a new file reader."""
    reader = reader_class()
    _file_readers.append(reader)
    logger.debug(f"Registered new file reader: {reader_class.__name__}")
