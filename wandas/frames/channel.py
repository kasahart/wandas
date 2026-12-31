import inspect
import logging
import numbers
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import wraps
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, ParamSpec, TypeVar, cast

import dask.array as da
import numpy as np
import numpy.typing as npt
from dask.array.core import Array as DaArray
from dask.array.core import concatenate

from wandas.pipeline.decorators import OperationCapture, recipe_operation
from wandas.processing._blocks import SampleBlocks, is_long, rms_of_blocks
from wandas.processing.base import AudioOperation
from wandas.processing.calibration import _derive_absolute_calibration_factors
from wandas.processing.filters import AWeighting
from wandas.processing.semantic import InputBinding, independent_semantic_lineage, thaw_params
from wandas.processing.trigger import TriggerSlope, find_level_crossings
from wandas.utils.dask_helpers import da_from_array as _da_from_array
from wandas.utils.optional_imports import require_pandas
from wandas.utils.types import NDArrayReal
from wandas.utils.util import _normalize_sampling_rate

from ..core.base_frame import BaseFrame
from ..core.default_dtype import resolve_dtype
from ..core.metadata import ChannelCalibration, ChannelMetadata, _normalize_channel_label
from ..io.readers import (
    DownloadedTemporaryFile,
    SoundFileReader,
    download_url_to_temporary_file,
    get_file_reader,
    source_text,
)
from ._file_read import CalibratedBlocks, FileRead, WeightedBlocks, decodes_ranges_exactly
from .mixins import ChannelProcessingMixin, ChannelTransformMixin

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from wandas.frames.segments import ChannelFrameSegments

logger = logging.getLogger(__name__)

S = TypeVar("S", bound="BaseFrame[Any]")
CF = TypeVar("CF", bound="ChannelFrame")
P = ParamSpec("P")
R = TypeVar("R")


def _align_to_length(arr: DaArray, target_len: int, align: str, source_len: int) -> DaArray:
    """Pad or truncate *arr* along axis=1 to *target_len* samples.

    Raises ``ValueError`` when *align* is ``"strict"`` and lengths differ.
    """
    if arr.shape[1] == target_len:
        return arr
    if align not in ("pad", "truncate"):
        raise ValueError(
            f"Data length mismatch\n"
            f"  Existing frame: {target_len} samples\n"
            f"  Channel to add: {source_len} samples\n"
            f"Use align='pad' or align='truncate' to handle "
            f"length differences."
        )
    # Both modes: truncate if longer, pad if shorter
    arr = arr[:, :target_len]
    diff = target_len - arr.shape[1]
    if diff > 0:
        pad = _da_from_array(
            np.zeros((arr.shape[0], diff), dtype=arr.dtype),
            chunks=(1, -1),
        )
        return concatenate([arr, pad], axis=1)
    return arr


def _channel_input_patterns(input_role: str) -> tuple[tuple[InputBinding, ...], ...]:
    """Return Frame-or-array binding patterns for one channel operation input."""
    return (
        (InputBinding("base", "frame"), InputBinding(input_role, "frame")),
        (InputBinding("base", "frame"), InputBinding(input_role, "array")),
    )


_MIX_INPUT_PATTERNS = _channel_input_patterns("other")
_ADD_CHANNEL_BINDINGS = (InputBinding("frame", "frame"), InputBinding("array", "array"))
_CONCAT_FRAME_BINDINGS = (InputBinding("frame", "frame"), InputBinding("other", "frame"))

_WITH_CALIBRATION_BINDINGS = (InputBinding("frame", "frame"),)


def _capture_with_calibration(args: tuple[Any, ...], params: Mapping[str, Any]) -> OperationCapture:
    """Capture calibration intent by stable channel ID after call-time resolution."""
    receiver = cast("ChannelFrame", args[0])
    updates = receiver._resolve_calibration_updates(params["values"])
    snapshots = {receiver._channel_id_at(index): calibration.to_dict() for index, calibration in updates}
    return OperationCapture(
        _WITH_CALIBRATION_BINDINGS,
        (receiver.lineage,),
        {"calibrations": snapshots},
    )


def _capture_segment(args: tuple[Any, ...], params: Mapping[str, Any]) -> OperationCapture:
    """Record ``segment()`` with its event times as a list of floats."""
    captured = dict(params)
    if "times" in captured:
        times = np.atleast_1d(np.asarray(captured["times"], dtype=float))
        captured["times"] = [float(value) for value in times.reshape(-1)] if times.ndim == 1 else captured["times"]
    return OperationCapture((InputBinding("frame", "frame"),), (args[0].lineage,), captured)


def _decode_with_calibration_recipe(params: Mapping[str, Any]) -> dict[str, ChannelCalibration]:
    """Decode the stable-ID calibration shape owned by this operation."""
    if set(params) != {"calibrations"} or not isinstance(params["calibrations"], Mapping):
        raise ValueError("with_calibration Recipe params must contain a calibrations mapping")
    calibrations = cast(Mapping[Any, Any], params["calibrations"])
    if not calibrations:
        raise ValueError("with_calibration Recipe calibrations must not be empty")
    decoded: dict[str, ChannelCalibration] = {}
    for channel_id, value in calibrations.items():
        if not isinstance(channel_id, str) or not channel_id:
            raise ValueError("with_calibration Recipe channel IDs must be non-empty strings")
        decoded[channel_id] = ChannelCalibration.from_dict(value)
    return decoded


def _validate_with_calibration_recipe(params: Mapping[str, Any]) -> None:
    """Validate the stable-ID calibration shape decoded from a Recipe."""
    _decode_with_calibration_recipe(params)


def _apply_with_calibration_recipe(inputs: tuple[Any, ...], params: Mapping[str, Any]) -> Any:
    """Replay a resolved calibration update without reinterpreting indices."""
    return inputs[0]._with_calibration_by_id(_decode_with_calibration_recipe(params))


def _capture_channel_input(argument_name: str) -> Any:
    """Build semantic capture for a ChannelFrame-or-array public argument."""

    def capture(args: tuple[Any, ...], params: Mapping[str, Any]) -> OperationCapture:
        """Capture ordered base and channel-input bindings with immutable params."""
        base = cast("ChannelFrame", args[0])
        other = params[argument_name]
        call_params = {key: value for key, value in params.items() if key != argument_name}
        offset = call_params.get("source_time_offset")
        if isinstance(offset, np.ndarray):
            call_params["source_time_offset"] = offset.tolist()
        if isinstance(other, ChannelFrame):
            binding = InputBinding(argument_name, "frame")
            parent = other.lineage
        elif isinstance(other, np.ndarray | DaArray):
            binding = InputBinding(argument_name, "array")
            parent = None
        else:
            raise TypeError(f"{argument_name} must be a ChannelFrame, NumPy array, or Dask array")
        return OperationCapture(
            (InputBinding("base", "frame"), binding),
            (base.lineage, parent),
            call_params,
        )

    return capture


def _mix_recipe(inputs: tuple[Any, ...], params: Mapping[str, Any]) -> Any:
    """Replay mixing through :meth:`ChannelFrame.mix`."""
    return inputs[0].mix(inputs[1], **dict(params))


def _add_channel_recipe(inputs: tuple[Any, ...], params: Mapping[str, Any]) -> Any:
    """Replay channel insertion through :meth:`ChannelFrame.add_channel`."""
    return inputs[0].add_channel(inputs[1], **dict(params))


def _concat_frame_recipe(inputs: tuple[Any, ...], params: Mapping[str, Any]) -> Any:
    """Replay channel concatenation through :meth:`ChannelFrame.concat_frame`."""
    return inputs[0].concat_frame(inputs[1], **dict(params))


def _capture_add_channel(args: tuple[Any, ...], params: Mapping[str, Any]) -> OperationCapture:
    """Capture the array-only add_channel v2 contract."""
    data = params["data"]
    call_params = _normalize_channel_operation_params(
        {key: value for key, value in params.items() if key != "data"},
        label_name="label",
        allow_source_time_offset=True,
    )
    if isinstance(data, ChannelFrame):
        raise TypeError(
            "add_channel() no longer accepts ChannelFrame input; use concat_frame(other, label_prefix=...) instead"
        )
    if not isinstance(data, np.ndarray | DaArray):
        raise TypeError("add_channel() data must be a NumPy array or Dask array")
    base = cast("ChannelFrame", args[0])
    return OperationCapture(_ADD_CHANNEL_BINDINGS, (base.lineage, None), call_params)


def _capture_concat_frame(args: tuple[Any, ...], params: Mapping[str, Any]) -> OperationCapture:
    """Capture the Frame-only concat_frame v1 contract."""
    other = params["other"]
    call_params = _normalize_channel_operation_params(
        {key: value for key, value in params.items() if key != "other"},
        label_name="label_prefix",
        allow_source_time_offset=False,
    )
    if not isinstance(other, ChannelFrame):
        raise TypeError("concat_frame() other must be a ChannelFrame")
    base = cast("ChannelFrame", args[0])
    return OperationCapture(_CONCAT_FRAME_BINDINGS, (base.lineage, other.lineage), call_params)


def _normalize_single_source_time_offset(value: object) -> float:
    """Return the canonical float for one channel's offset."""
    if value is None:
        return 0.0
    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise ValueError("source_time_offset must be a scalar or a 1D array")
        if value.size != 1:
            raise ValueError("source_time_offset length must match number of channels")
        item = cast(Any, value)[0]
    elif isinstance(value, Sequence) and not isinstance(value, str | bytes):
        if len(value) != 1:
            raise ValueError("source_time_offset length must match number of channels")
        item = value[0]
    else:
        item = value
    if not isinstance(item, numbers.Real) or isinstance(item, bool | np.bool_):
        raise TypeError("source_time_offset must be a finite numeric value")
    try:
        normalized = float(item)
    except (OverflowError, ValueError) as exc:
        raise ValueError("source_time_offset must be representable as a finite float") from exc
    if not np.isfinite(normalized):
        raise ValueError("source_time_offset must be finite")
    return normalized


def _normalize_add_channel_call(method: Callable[P, R]) -> Callable[P, R]:
    """Snapshot caller-owned offset input before semantic capture and execution."""
    signature = inspect.signature(method)

    @wraps(method)
    def normalized_call(*args: P.args, **kwargs: P.kwargs) -> R:
        bound = signature.bind(*args, **kwargs)
        if "source_time_offset" in bound.arguments:
            bound.arguments["source_time_offset"] = _normalize_single_source_time_offset(
                bound.arguments["source_time_offset"]
            )
        return method(*bound.args, **bound.kwargs)

    return normalized_call


def _normalize_channel_operation_params(
    params: Mapping[str, Any],
    *,
    label_name: str,
    allow_source_time_offset: bool,
) -> dict[str, Any]:
    """Validate channel parameters and return their operation-owned normal form."""
    normalized = dict(params)
    allowed = {label_name, "align", "suffix_on_dup"}
    if allow_source_time_offset:
        allowed.add("source_time_offset")
    unknown = set(normalized) - allowed
    if unknown:
        raise ValueError(f"Unknown channel Recipe params: {sorted(unknown)!r}")
    label = normalized.get(label_name)
    if label is not None and not isinstance(label, str):
        raise TypeError(f"{label_name} must be a string or None")
    align = normalized.get("align", "strict")
    if align not in {"strict", "pad", "truncate"}:
        raise ValueError("align must be 'strict', 'pad', or 'truncate'")
    suffix = normalized.get("suffix_on_dup")
    if suffix is not None and not isinstance(suffix, str):
        raise TypeError("suffix_on_dup must be a string or None")
    if allow_source_time_offset and "source_time_offset" in normalized:
        normalized["source_time_offset"] = _normalize_single_source_time_offset(normalized["source_time_offset"])
    return normalized


def _validate_add_channel_recipe(params: Mapping[str, Any]) -> None:
    """Validate add_channel v2 persisted parameters."""
    _normalize_channel_operation_params(params, label_name="label", allow_source_time_offset=True)


def _validate_concat_frame_recipe(params: Mapping[str, Any]) -> None:
    """Validate concat_frame v1 persisted parameters."""
    _normalize_channel_operation_params(params, label_name="label_prefix", allow_source_time_offset=False)


def _resolve_channels(channel: int | list[int] | None, n_channels: int) -> list[int]:
    """Normalise a channel specification into a validated list of indices."""
    if channel is None:
        return list(range(n_channels))
    if isinstance(channel, int):
        if channel < 0 or channel >= n_channels:
            raise ValueError(f"Channel specification is out of range: {channel} (valid range: 0-{n_channels - 1})")
        return [channel]
    if isinstance(channel, (list, tuple)):
        for ch in channel:
            if ch < 0 or ch >= n_channels:
                raise ValueError(f"Channel specification is out of range: {ch} (valid range: 0-{n_channels - 1})")
        return list(channel)
    raise TypeError("channel must be int, list, or None")


def _download_url(
    url: str,
    file_type: str | None,
    source_name: str | None,
    timeout: float,
) -> tuple[Path, DownloadedTemporaryFile, str | None, str | None]:
    """Download *url* to a temporary file and return path metadata."""
    import urllib.parse
    from pathlib import PurePosixPath

    url_path_part = urllib.parse.urlparse(url).path
    url_ext = PurePosixPath(url_path_part).suffix.lower() or None
    normalized_file_type = file_type.lower() if file_type is not None else url_ext
    if normalized_file_type is not None and not normalized_file_type.startswith("."):
        normalized_file_type = f".{normalized_file_type}"
    downloaded_file = download_url_to_temporary_file(
        url,
        timeout=timeout,
        suffix=normalized_file_type,
        resource_name="audio",
    )
    if source_name is None:
        source_name = url
    return downloaded_file.path, downloaded_file, normalized_file_type, source_name


def _is_file_like(obj: object) -> bool:
    """Return True if *obj* looks like a readable file-like object (not a path)."""
    return hasattr(obj, "read") and not isinstance(obj, (str, Path))


def _resolve_source(
    path: str | Path | bytes | bytearray | memoryview | BinaryIO,
    file_type: str | None,
) -> tuple[Any, Path | None, Any, str | None]:
    """Resolve *path* into ``(source_obj, path_obj, reader, normalized_file_type)``.

    Handles in-memory buffers, file-like objects, and filesystem paths.
    """

    is_in_memory = isinstance(path, (bytes, bytearray, memoryview)) or _is_file_like(path)
    if is_in_memory and file_type is None:
        raise ValueError(
            "File type is required when the extension is missing\n"
            "  Cannot determine format without an extension\n"
            "  Provide file_type like '.wav' or '.csv'"
        )

    normalized_file_type: str | None = None
    if file_type is not None:
        normalized_file_type = file_type.lower()
        if not normalized_file_type.startswith("."):
            normalized_file_type = f".{normalized_file_type}"

    if is_in_memory:
        if _is_file_like(path):
            file_obj = cast(BinaryIO, path)
            if hasattr(file_obj, "seek"):
                try:
                    file_obj.seek(0)
                except Exception as exc:
                    logger.debug(
                        "Failed to rewind file-like object before read: %r",
                        exc,
                    )
            source: bytes = file_obj.read()
        else:
            source = bytes(cast(bytes | bytearray | memoryview, path))
        reader = get_file_reader(normalized_file_type or "", file_type=normalized_file_type)
        return source, None, reader, normalized_file_type

    path_obj = Path(cast(str | Path, path))
    if not path_obj.exists():
        raise FileNotFoundError(
            f"Audio file not found\n"
            f"  Path: {path_obj.absolute()}\n"
            f"  Current directory: {Path.cwd()}\n"
            f"Please check:\n"
            f"  - File path is correct\n"
            f"  - File exists at the specified location\n"
            f"  - You have read permissions for the file"
        )
    reader = get_file_reader(path_obj, file_type=normalized_file_type)
    return path_obj, path_obj, reader, normalized_file_type or path_obj.suffix.lower()


class ChannelFrame(BaseFrame[NDArrayReal], ChannelProcessingMixin, ChannelTransformMixin):
    """Channel-based data frame for handling audio signals and time series data.

    This frame represents channel-based data such as audio signals and time series data,
    with each channel containing data samples in the time domain.
    """

    _xarray_dim_suffix = ("channel", "time")
    # The file read that produced the array of this name, until the samples are processed.
    # It only lets a time selection decode less; the values never depend on it.
    _pending_read: tuple[str, FileRead] | None = None
    # The same for samples that are a file read after a filter that can run block by block.
    _pending_blocks: tuple[str, SampleBlocks] | None = None

    def __init__(
        self,
        data: DaArray,
        sampling_rate: float,
        label: str | None = None,
        metadata: dict[str, Any] | None = None,
        channel_metadata: Sequence[ChannelMetadata | dict[str, Any]] | None = None,
        channel_ids: list[str] | None = None,
        previous: "BaseFrame[Any] | None" = None,
        source_time_offset: float | Sequence[float] | NDArrayReal = 0.0,
        lineage: Any | None = None,
        operation_history_prefix: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        """Initialize a ChannelFrame.

        Args:
            data: Dask array containing channel data.
                Shape should be (n_channels, n_samples).
            sampling_rate: The sampling rate of the data in Hz.
                Must be a positive value.
            label: A label for the frame.
            metadata: Optional metadata dictionary.
            lineage: Runtime operation lineage for this frame. This is the
                provenance source for executable replay and derived history
                views.
            channel_metadata: Metadata for each channel.
            previous: Immediate receiver Frame for process-local data comparison.
                For multi-input operations, follows only the left/base receiver.
                Not persisted in WDF.
            operation_history_prefix: Display history restored at a persistence boundary.

        Raises:
            ValueError: If data has more than 2 dimensions, or if
                sampling_rate is not positive.
        """
        # Validate and reshape data
        if data.ndim == 1:
            data = da.reshape(data, (1, -1))
        elif data.ndim > 2:
            raise ValueError(
                f"Invalid data shape for ChannelFrame\n"
                f"  Got: {data.shape} ({data.ndim}D)\n"
                f"  Expected: 1D (samples,) or 2D (channels, samples)\n"
                f"If you have a 1D array, it will be automatically reshaped to\n"
                f"  (1, n_samples).\n"
                f"For higher-dimensional data, reshape it before creating\n"
                f"  ChannelFrame:\n"
                f"  Example: data.reshape(n_channels, -1)"
            )
        super().__init__(
            data=data,
            sampling_rate=sampling_rate,
            label=label,
            metadata=metadata,
            channel_metadata=channel_metadata,
            channel_ids=channel_ids,
            source_time_offset=source_time_offset,
            lineage=lineage,
            operation_history_prefix=operation_history_prefix,
            previous=previous,
        )

    def _current_read(self) -> FileRead | None:
        """Return the file read behind this Frame's samples, or None once they are processed."""
        if self._pending_read is None or self._pending_read[0] != self._data.name:
            return None
        return self._pending_read[1]

    def _carry_state_to(self, derived: BaseFrame[Any]) -> None:
        """Keep the pending read while the derived Frame has the same samples."""
        if not isinstance(derived, ChannelFrame):
            return
        read, blocks = self._pending_read, self._pending_blocks
        if read is not None and read[0] == derived._data.name:
            derived._pending_read = read
        if blocks is not None and blocks[0] == derived._data.name:
            derived._pending_blocks = blocks

    def _raw_blocks(self) -> SampleBlocks | None:
        """Return the uncalibrated samples in blocks, or None when they do not come straight from a file."""
        if self._pending_blocks is not None and self._pending_blocks[0] == self._data.name:
            return self._pending_blocks[1]
        return self._current_read()

    def _calibrated_blocks(self) -> SampleBlocks | None:
        """Return the samples of ``_effective_data`` in blocks, or None."""
        source = self._raw_blocks()
        factors = tuple(channel.calibration.factor for channel in self.channels)
        if source is None or all(factor == 1.0 for factor in factors):
            return source
        return CalibratedBlocks(source, factors)

    def _reduce(self, operation: AudioOperation[Any, Any]) -> DaArray:
        """Apply a reduction over time, reading a long file block by block when the operation can."""
        source = self._calibrated_blocks()
        if source is not None and is_long(source) and operation._takes_blocks(source.shape):
            return operation.process_blocks(source)
        return operation.process(self._effective_data)

    def _keep_blocks_weighted(self, weighted: BaseFrame[Any], operation: AWeighting) -> None:
        """Let ``weighted``, this Frame after ``operation``, still be read block by block."""
        source = self._calibrated_blocks()
        if source is not None and isinstance(weighted, ChannelFrame):
            weighted._pending_blocks = (weighted._data.name, WeightedBlocks(source, operation))

    def _select_channels(self: CF, indices: list[int], lineage: Any) -> CF:
        """Select channels, so that a later time selection still decodes only its range."""
        result = super()._select_channels(indices, lineage)
        read = self._current_read()
        if read is not None:
            result._pending_read = (result._data.name, read.select(indices))
        elif (blocks := self._raw_blocks()) is not None:
            result._pending_blocks = (result._data.name, blocks.select(indices))
        return result

    def _select_data(self, indices: list[int], axis_selectors: tuple[slice, ...]) -> DaArray:
        """Select samples, decoding only the selected range when they come straight from a file."""
        read = self._current_read()
        if read is not None and axis_selectors:
            start, stop, _ = axis_selectors[0].indices(read.frames)
            if stop - start < read.frames:
                return read.select(indices, start, stop).to_dask()
        return super()._select_data(indices, axis_selectors)

    def _set_channel_labels(self, ch_labels: list[str]) -> None:
        """Overwrite channel labels after construction.

        Raises ``ValueError`` if the list length does not match ``n_channels``.
        """
        if len(ch_labels) != self.n_channels:
            raise ValueError("Number of channel labels does not match the number of channels")
        labels = [_normalize_channel_label(label) for label in ch_labels]
        for i, lbl in enumerate(labels):
            self._set_channel_coord_value("channel_label", i, lbl)

    def _set_channel_units(self, ch_units: list[str]) -> None:
        """Overwrite channel units after construction.

        Raises ``ValueError`` if the list length does not match ``n_channels``.
        """
        if len(ch_units) != self.n_channels:
            raise ValueError("Number of channel units does not match the number of channels")
        for i, unit in enumerate(ch_units):
            self._set_channel_calibration(i, self.channels[i].calibration.with_unit(unit))

    def _finalize_channel_update(
        self: CF,
        new_data: DaArray,
        new_chmeta: Sequence[ChannelMetadata | dict[str, Any]],
        channel_ids: list[str],
        source_time_offset: float | Sequence[float] | NDArrayReal | None = None,
        lineage: Any | None = None,
    ) -> CF:
        """Return an immutable channel update of the same Frame class."""
        offsets = self.source_time_offset if source_time_offset is None else source_time_offset
        return self._create_new_instance(
            new_data,
            channel_metadata=list(new_chmeta),
            channel_ids=channel_ids,
            source_time_offset=offsets,
            lineage=self.lineage if lineage is None else lineage,
        )

    @property
    def time(self) -> NDArrayReal:
        """Get time array for the signal.

        The time array represents the start time of each sample, calculated as
        sample_index / sampling_rate. This provides a uniform, evenly-spaced
        time axis that is consistent across all frame types in wandas.

        For frames resulting from windowed analysis operations (e.g., FFT,
        loudness, roughness), each time point corresponds to the start of
        the analysis window, not the center. This differs from some libraries
        (e.g., MoSQITo) which use window center times, but does not affect
        the calculated values themselves.

        Returns:
            Array of time points in seconds, starting from 0.0.

        Examples:
            >>> import wandas as wd
            >>> signal = wd.read("audio.wav")
            >>> time = signal.time
            >>> print(f"Duration: {time[-1]:.3f}s")
            >>> print(f"Time step: {time[1] - time[0]:.6f}s")
        """
        return np.arange(self.n_samples) / self.sampling_rate

    @property
    def source_time(self) -> NDArrayReal:
        """Get sample times relative to the original source timeline."""
        return self.source_time_offset[:, None] + self.time[None, :]

    @property
    def n_samples(self) -> int:
        """Returns the number of samples."""
        n: int = self._data.shape[-1]
        return n

    @property
    def duration(self) -> float:
        """Returns the duration in seconds."""
        return self.n_samples / self.sampling_rate

    def _resolve_calibration_updates(
        self,
        values: Sequence[float | ChannelCalibration] | Mapping[str | int, float | ChannelCalibration] | NDArrayReal,
    ) -> list[tuple[int, ChannelCalibration]]:
        """Resolve public list/dict intent against the current channel order."""

        def calibration_value(value: object, index: int) -> ChannelCalibration:
            if isinstance(value, ChannelCalibration):
                return value
            if isinstance(value, numbers.Real) and not isinstance(value, bool | np.bool_):
                return self.channels[index].calibration.with_factor(float(value))
            raise TypeError(
                "Invalid channel calibration value\n"
                f"  Channel: {self.channels[index].label!r} (index {index})\n"
                f"  Got: {type(value).__name__} ({value!r})\n"
                "  Expected: a positive factor or ChannelCalibration\n"
                "Pass a numeric factor to preserve unit/ref, or a complete typed value."
            )

        if isinstance(values, Mapping):
            if not values:
                raise ValueError(
                    "Empty calibration update\n"
                    "  Got: no channel entries\n"
                    "  Expected: at least one label or index\n"
                    "Pass a non-empty mapping, or a full list in channel order."
                )
            updates: list[tuple[int, ChannelCalibration]] = []
            resolved: set[int] = set()
            indices_by_label: dict[str, list[int]] = {}
            for index, label in enumerate(self.labels):
                indices_by_label.setdefault(label, []).append(index)
            for key, value in values.items():
                if isinstance(key, bool | np.bool_):
                    raise TypeError(
                        "Invalid calibration channel reference\n"
                        f"  Got: bool ({key!r})\n"
                        "  Expected: a channel label or integer index\n"
                        "Use the label string or its call-time position."
                    )
                if isinstance(key, numbers.Integral):
                    index = int(key)
                    index = index + self.n_channels if index < 0 else index
                    if not 0 <= index < self.n_channels:
                        raise IndexError(
                            "Calibration channel index out of range\n"
                            f"  Got: {key}\n"
                            f"  Expected: {-self.n_channels} <= index < {self.n_channels}\n"
                            "Use an index from the frame's current channel order."
                        )
                elif isinstance(key, str):
                    matches = indices_by_label.get(key, [])
                    if not matches:
                        raise KeyError(
                            "Unknown calibration channel label\n"
                            f"  Got: {key!r}\n"
                            f"  Available: {self.labels!r}\n"
                            "Use an exact current channel label."
                        )
                    if len(matches) > 1:
                        raise ValueError(
                            "Ambiguous calibration channel label\n"
                            f"  Got: {key!r} matches indices {matches}\n"
                            "  Expected: one uniquely identified channel\n"
                            "Rename duplicate labels or use integer indices."
                        )
                    index = matches[0]
                else:
                    raise TypeError(
                        "Invalid calibration channel reference\n"
                        f"  Got: {type(key).__name__} ({key!r})\n"
                        "  Expected: a channel label or integer index\n"
                        "Use strings and integers as mapping keys."
                    )
                if index in resolved:
                    raise ValueError(
                        "Duplicate calibration channel reference\n"
                        f"  Got: more than one entry resolves to index {index}\n"
                        "  Expected: each channel at most once per call\n"
                        "Remove the duplicate label/index entry."
                    )
                resolved.add(index)
                updates.append((index, calibration_value(value, index)))
            return updates

        if isinstance(values, np.ndarray):
            if values.ndim != 1:
                raise ValueError(
                    "Invalid calibration array shape\n"
                    f"  Got: {values.shape}\n"
                    "  Expected: one dimension with one value per channel\n"
                    "Flatten the coefficient column before configuring the frame."
                )
            sequence_values: Sequence[Any] = values.tolist()
        elif isinstance(values, Sequence) and not isinstance(values, str | bytes):
            sequence_values = values
        else:
            raise TypeError(
                "Invalid calibration values\n"
                f"  Got: {type(values).__name__}\n"
                "  Expected: an exact-length sequence, 1-D NumPy array, or a label/index mapping\n"
                "Pass [factor0, factor1] or {'channel': factor}."
            )
        if len(sequence_values) != self.n_channels:
            raise ValueError(
                "Calibration list length mismatch\n"
                f"  Got: {len(sequence_values)} values\n"
                f"  Expected: {self.n_channels} values in current channel order\n"
                "Provide one value per channel, or use a mapping for a partial update."
            )
        return [(index, calibration_value(value, index)) for index, value in enumerate(sequence_values)]

    def _with_calibration_by_id(
        self,
        calibrations: Mapping[str, ChannelCalibration],
    ) -> "ChannelFrame":
        """Apply already-resolved stable-ID updates under semantic capture."""
        lineage = self._required_semantic_lineage()
        available_ids = self._channel_ids
        available_id_set = set(available_ids)
        for channel_id in calibrations:
            if channel_id not in available_id_set:
                raise KeyError(
                    "Calibration Recipe channel is not present\n"
                    f"  Got stable ID: {channel_id!r}\n"
                    f"  Available IDs: {available_ids!r}\n"
                    "Replay the Recipe on a frame with the same channel identities."
                )
        metadata = self._borrowed_channel_metadata_descriptors(calibrations=calibrations)
        return self._create_new_instance(
            data=self._data,
            channel_metadata=metadata,
            channel_ids=available_ids,
            lineage=lineage,
        )

    @recipe_operation(
        "wandas.channel.with_calibration",
        bindings=_WITH_CALIBRATION_BINDINGS,
        capture=_capture_with_calibration,
        handler=_apply_with_calibration_recipe,
        validate_params=_validate_with_calibration_recipe,
    )
    def with_calibration(
        self,
        values: Sequence[float | ChannelCalibration] | Mapping[str | int, float | ChannelCalibration] | NDArrayReal,
    ) -> "ChannelFrame":
        """Return a frame configured with replacement per-channel calibrations.

        A sequence or one-dimensional NumPy array fully replaces factors in current
        channel order. A mapping partially updates labels and/or call-time indices.
        Numeric values replace only the factor; :class:`ChannelCalibration` replaces
        factor, unit, and ref. Stored samples stay raw and multiplication remains lazy.
        """
        lineage = self._required_semantic_lineage()
        operation = lineage.operation
        if (
            operation is not None
            and operation.operation_id == "wandas.channel.with_calibration"
            and operation.version == 1
        ):
            return cast("ChannelFrame", _apply_with_calibration_recipe((self,), thaw_params(operation.params)))
        updates = self._resolve_calibration_updates(values)
        calibrations = {self._channel_id_at(index): calibration for index, calibration in updates}
        return self._with_calibration_by_id(calibrations)

    def derive_calibration(
        self,
        *,
        target_rms: float | None = None,
        target_level: float | None = None,
        unit: str,
    ) -> dict[str, ChannelCalibration]:
        """Derive absolute per-channel calibration from this reference event.

        Exactly one known physical scalar is broadcast to every channel. The
        frame is not changed and no operation is added to its history.
        ``target_rms`` is a linear value in ``unit``. ``target_level`` is an
        amplitude level using ``20 * log10(target_rms / ref)`` and the default
        reference for ``unit``; for ``unit="Pa"`` that reference is ``2e-5 Pa``.
        The derived calibrations describe amplitude quantities (level kind
        ``"amplitude"``), since a calibration event is a measured amplitude.
        """
        labels = self.labels
        if any(not label for label in labels) or len(set(labels)) != len(labels):
            raise ValueError("Calibration derivation requires unique non-empty channel labels")
        domain = ChannelCalibration(factor=1.0, unit=unit)
        factors = _derive_absolute_calibration_factors(
            self.rms,
            [channel.calibration.factor for channel in self.channels],
            target_rms=target_rms,
            target_level=target_level,
            ref=domain.ref,
        )
        return {
            label: ChannelCalibration(factor=factor, unit=domain.unit, ref=domain.ref)
            for label, factor in zip(labels, factors, strict=True)
        }

    @property
    def _float_data(self) -> DaArray:
        """Return data cast to float64 if not already floating-point.

        Prevents integer overflow when squaring (e.g. int16 samples).
        """
        data = self._effective_data
        if not np.issubdtype(data.dtype, np.floating):
            return data.astype(np.float64)
        return data

    @property
    def rms(self) -> NDArrayReal:
        """Calculate one linear RMS amplitude for each channel.

        This is a scalar reduction: it computes one value per channel and
        triggers immediate computation of the underlying Dask graph.  The
        result is a plain NumPy array and does **not** produce a new frame,
        so no runtime lineage or operation history view entry is created.
        Per-channel calibration factors are applied before the reduction, so
        each result uses that channel's physical unit. A calibrated ``Pa``
        channel therefore returns RMS pressure in Pa. This property never
        performs logarithmic conversion and must not be labeled dB or dB SPL.

        The RMS is defined as::

            rms[i] = sqrt(mean(x[i] ** 2))

        where ``x[i]`` is the sample array for channel ``i``.

        When the samples come straight from a long WAV, AIFF or FLAC file, also
        after :meth:`a_weighting`, they are read block by block, so peak memory
        does not grow with the length.

        Returns:
            NDArrayReal of shape ``(n_channels,)`` containing the RMS value
                for each channel in its calibrated linear unit.

        Examples:
            >>> import wandas as wd
            >>> cf = wd.read("audio.wav")
            >>> rms_values = cf.rms
            >>> print(f"RMS values: {rms_values}")
            >>> # Select channels with RMS > threshold
            >>> active_channels = cf[cf.rms > 0.5]
        """
        # Compute RMS per channel.  axis=1 is the sample axis for data of
        # shape (channels, samples).  .compute() materialises the Dask graph
        # and np.array() ensures the result is a concrete NumPy ndarray.
        source = self._calibrated_blocks()
        if source is not None and is_long(source):
            return rms_of_blocks(source)
        data = self._float_data
        rms_values = da.sqrt((data**2).mean(axis=1))
        return np.array(rms_values.compute())

    @property
    def crest_factor(self) -> NDArrayReal:
        """Calculate the crest factor (peak-to-RMS ratio) for each channel.

        This is a scalar reduction: it computes one value per channel and
        triggers immediate computation of the underlying Dask graph.  The
        result is a plain NumPy array and does **not** produce a new frame,
        so no runtime lineage or operation history view entry is created.

        The crest factor is defined as::

            crest_factor[i] = max(|x[i]|) / sqrt(mean(x[i] ** 2))

        where ``x[i]`` is the sample array for channel ``i``.

        For a pure sine wave the theoretical continuous-time crest factor is
        sqrt(2) ≈ 1.414; in discrete-time this implementation typically
        yields a value close to this, and exactly equal only when the sampled
        waveform contains its true peaks. Channels with zero RMS (all-zero
        signals) return 1.0 (defined by convention; no division by zero is
        performed).

        Returns:
            NDArrayReal of shape ``(n_channels,)`` containing the crest factor
                for each channel.  All-zero channels yield 1.0.

        Examples:
            >>> import wandas as wd
            >>> cf = wd.read("audio.wav")
            >>> cf_values = cf.crest_factor
            >>> print(f"Crest factors: {cf_values}")
            >>> # Select channels with crest factor above threshold
            >>> impulsive_channels = cf[cf.crest_factor > 3.0]
        """
        data = self._float_data
        peak = da.max(da.abs(data), axis=1)
        rms_vals = da.sqrt((data**2).mean(axis=1))
        # Use a safe denominator so the division never sees a zero RMS value,
        # then replace the result for zero-RMS channels with 1.0 by convention.
        safe_rms = da.where(rms_vals == 0, 1.0, rms_vals)
        crest = da.where(rms_vals != 0, peak / safe_rms, 1.0)
        return np.array(crest.compute())

    @property
    def peak(self) -> NDArrayReal:
        """Calculate the peak absolute amplitude of each channel.

        This is a scalar reduction like :attr:`rms`: it computes immediately and
        returns a NumPy array, not a Frame, so no lineage entry is created.
        Calibration is applied first, so each value is in that channel's
        physical unit.

        The peak is defined as::

            peak[i] = max(|x[i]|)

        Returns:
            NDArrayReal of shape ``(n_channels,)`` containing the peak
                absolute amplitude for each channel.

        Examples:
            >>> import wandas as wd
            >>> cf = wd.read("audio.wav")
            >>> peaks = cf.peak
        """
        return np.array(da.max(da.abs(self._float_data), axis=1).compute())

    @property
    def kurtosis(self) -> NDArrayReal:
        """Calculate the kurtosis (Pearson definition) of each channel.

        This is a scalar reduction like :attr:`rms`: it computes immediately and
        returns a NumPy array, not a Frame, so no lineage entry is created.
        Kurtosis measures how impulsive a signal is: Gaussian noise gives 3,
        a sine gives 1.5, and impacts or clicks raise it well above 3. It does
        not depend on the amplitude scale, so calibration does not change it.

        The kurtosis is defined as::

            m_k[i] = mean((x[i] - mean(x[i])) ** k)
            kurtosis[i] = m_4[i] / m_2[i] ** 2

        It is computed with ``dask.array.stats.kurtosis(..., fisher=False)``,
        the Dask counterpart of ``scipy.stats.kurtosis``. Subtract 3 for the
        excess (Fisher) kurtosis. Kurtosis is undefined for a channel without
        variance (a constant or a single sample); wandas passes on Dask's
        result there unchanged, which is not a meaningful value: Dask returns
        0 when the deviations are exactly zero, and rounding of the mean can
        leave tiny deviations that give a finite value such as 1. Check
        :attr:`rms` of the AC part or :meth:`remove_dc` first when a channel
        may be a pure offset.

        Returns:
            NDArrayReal of shape ``(n_channels,)`` containing the kurtosis for
                each channel.

        Examples:
            >>> import wandas as wd
            >>> cf = wd.read("bearing.wav")
            >>> impulsive = cf[cf.kurtosis > 4.0]
        """
        from dask.array import stats

        return np.array(stats.kurtosis(self._float_data, axis=1, fisher=False).compute())

    def leq(self, freq_weighting: Literal["A", "C", "Z"] | None = "Z") -> NDArrayReal:
        """Calculate the equivalent continuous level of each channel.

        This is a scalar reduction like :attr:`rms`: it computes immediately and
        returns a NumPy array, not a Frame, so no lineage entry is created and
        it is not a Recipe step. Each channel is frequency weighted with the
        same curves as :meth:`sound_level`, and the level is
        ``channels[i].level_reference.to_level(rms(weighted x[i]))``, i.e.
        ``20 * log10(rms / ref)`` with the ratio floored at ``1e-12``
        (-240 dB; :meth:`sound_level` floors its series at -200 dB instead).
        Calibration is applied first, so a Pa channel with the 20 µPa
        reference gives dB SPL (``leq("A")`` is L_Aeq) and an uncalibrated
        channel gives dB re 1 input unit.

        Like :attr:`rms`, a long file is read block by block.

        Args:
            freq_weighting: ``"A"``, ``"C"``, or flat ``"Z"`` (default).
                ``None`` is treated as ``"Z"``.

        Returns:
            NDArrayReal of shape ``(n_channels,)`` in dB re each channel's
                level reference.

        Raises:
            ValueError: If ``freq_weighting`` is not one of the curves above.

        Examples:
            >>> import wandas as wd
            >>> cf = wd.read("noise.wav").with_calibration({0: wd.ChannelCalibration(0.42, "Pa")})
            >>> laeq = cf.leq("A")
        """
        from wandas.core.metadata import _require_amplitude_channels
        from wandas.processing.temporal import (
            equivalent_level_db,
            log10_weighted_rms,
            log10_weighted_rms_of_blocks,
            normalize_freq_weighting,
        )

        _require_amplitude_channels(self.channels, "leq")
        curve = normalize_freq_weighting(freq_weighting)
        # Reduce the raw samples and apply calibration in the log domain, so
        # neither squaring nor the calibration factor can overflow.
        source = self._raw_blocks()
        if source is not None and is_long(source):
            log10_rms = log10_weighted_rms_of_blocks(source, self.sampling_rate, curve)
        else:
            log10_rms = da.map_blocks(
                log10_weighted_rms, self._data, self.sampling_rate, curve, drop_axis=1, dtype=np.float64
            ).compute()
        return equivalent_level_db(
            np.asarray(log10_rms),
            np.array([channel.calibration.factor for channel in self.channels], dtype=np.float64),
            np.array([channel.level_reference.reference_value for channel in self.channels], dtype=np.float64),
        )

    def percentile_levels(
        self,
        n: float | Sequence[float],
        freq_weighting: Literal["A", "C", "Z"] | None = "Z",
        time_weighting: Literal["Fast", "Slow"] = "Fast",
    ) -> NDArrayReal:
        """Calculate the levels exceeded ``n`` percent of the time (L_N).

        This is a scalar reduction like :attr:`rms`: it computes immediately and
        returns a NumPy array, not a Frame. The time-weighted level is
        ``sound_level(freq_weighting, time_weighting, dB=True)``, and L_N is
        ``numpy.percentile(level, 100 - n)`` over every sample of each
        channel, so ``n=5`` gives the level exceeded 5 % of the time and
        ``n=95`` the background level. The level starts from silence at the
        first sample, as :meth:`sound_level` does, so trim the first few time
        constants when they matter. Values of ``n`` go to NumPy as they are.
        The whole level series is computed in memory as float64 (one value
        per input sample), so very long recordings need that much memory.
        The series is floored at -200 dB like :meth:`sound_level`.

        Args:
            n: One percentage or a sequence of percentages in [0, 100].
            freq_weighting: ``"A"``, ``"C"``, or flat ``"Z"`` (default).
            time_weighting: ``"Fast"`` (125 ms, default) or ``"Slow"`` (1 s).

        Returns:
            NDArrayReal of shape ``(n_channels,)`` for one percentage, or
                ``(n_channels, len(n))`` for a sequence, in the dB unit of
                :meth:`sound_level`.

        Raises:
            ValueError: If the weightings are invalid, or NumPy rejects ``n``.

        Examples:
            >>> import wandas as wd
            >>> cf = wd.read("noise.wav")
            >>> l5, l50, l95 = cf.percentile_levels([5, 50, 95], freq_weighting="A")[0]
        """
        from wandas.processing.temporal import percentile_levels

        level = self.sound_level(freq_weighting=freq_weighting, time_weighting=time_weighting, dB=True)
        return percentile_levels(np.asarray(level._effective_data.compute()), cast(Any, n))

    def _find_trigger_times(
        self,
        threshold: float,
        channel: int | str,
        slope: TriggerSlope,
        holdoff: float,
    ) -> NDArrayReal:
        """Return the times in seconds where one channel crosses a trigger level."""
        if not (np.isfinite(holdoff) and holdoff >= 0):
            raise ValueError(f"Trigger holdoff must be finite and non-negative\n  Got: {holdoff} s")
        (index,) = self._channel_indices(channel)
        signal = np.asarray(self._effective_data[index].compute())
        indices = find_level_crossings(
            signal,
            threshold,
            slope=slope,
            holdoff=int(round(holdoff * self.sampling_rate)),
        )
        return indices / self.sampling_rate

    @recipe_operation("wandas.audio.trigger")
    def trigger(
        self,
        threshold: float,
        duration: float,
        pre: float = 0.0,
        channel: int | str = 0,
        slope: TriggerSlope = "rising",
        holdoff: float | None = None,
    ) -> "ChannelFrameSegments":
        """Cut out every event where one channel crosses a trigger level.

        For transient measurements such as impact hammer tests: each time the
        trigger channel crosses ``threshold``, every channel is cut out from
        ``pre`` seconds before the crossing, for ``duration`` seconds. Only the
        trigger channel is computed to find the events; the segments stay lazy.

        The level is compared with the calibrated channel data, so
        ``threshold`` is in that channel's physical unit (for example N for a
        calibrated force channel). A rising trigger fires at the first sample
        that reaches the threshold after a sample below it, and a falling
        trigger at the first sample that reaches it after a sample above it.
        The crossing sample is usually after the start of the pulse, so give
        ``pre`` to keep the rise in the segment; ``plot()`` on the result shows
        whether it is kept. To trigger on a dB level, detect on a level Frame
        such as ``cf.rms_trend(dB=True)`` and pass its
        ``trigger(...).trigger_times`` to :meth:`segment` of this Frame.

        A Recipe saved from a result of these segments (for example with
        ``RecipePlan.from_frame(hits.drop([2]).transfer_function())``)
        records these trigger conditions, not the detected times, so
        replaying it detects the events of its own input again.

        Args:
            threshold: Trigger level in the trigger channel's physical unit.
            duration: Segment length in seconds, including ``pre``.
            pre: Pre-trigger time in seconds kept before each event. Default
                is 0.0.
            channel: Index or label of the trigger channel. Default is 0.
            slope: ``"rising"`` (default) or ``"falling"``.
            holdoff: Minimum time in seconds between two triggers. Crossings
                within ``holdoff`` after an accepted trigger, such as ringing
                or a double hit, are ignored. ``None`` (default) uses
                ``duration - pre``, counted in samples as in :meth:`segment`,
                so a new trigger is accepted only after the previous segment
                has ended.

        Returns:
            ChannelFrameSegments with one segment per event, as returned by
                :meth:`segment`, whose default input channel for
                ``transfer_function()`` and ``coherence()`` is the trigger
                channel.

        Raises:
            IndexError: If ``channel`` is an out-of-range index.
            KeyError: If ``channel`` is an unknown label.
            ValueError: If ``slope`` is unknown, ``holdoff`` is negative or not
                finite, or for invalid segment arguments as in :meth:`segment`.

        Examples:
            >>> import wandas as wd
            >>> hits = (
            ...     wd.read("hammer_test.wav")
            ...     .high_pass_filter(5)
            ...     .trigger(10.0, duration=1.0, pre=0.01, channel="force")
            ... )
            >>> hits.plot()
            >>> frf = hits.drop([2]).transfer_function()
        """
        length, pre_samples = self._segment_window(duration, pre)
        if holdoff is None:
            holdoff = max(length - pre_samples, 0) / self.sampling_rate
        (index,) = self._channel_indices(channel)
        index %= self.n_channels
        times = self._find_trigger_times(threshold, channel=index, slope=slope, holdoff=holdoff)
        return self._cut_segments(times, length, pre_samples, trigger_channel=index)

    def _segment_window(self, duration: float, pre: float) -> tuple[int, int]:
        """Validate a segment window and return its length and pre-trigger in samples."""
        if not (np.isfinite(duration) and np.isfinite(pre)):
            raise ValueError(
                f"Segment duration and pre-trigger time must be finite\n  Got: duration={duration}, pre={pre}"
            )
        if pre < 0:
            raise ValueError(f"Pre-trigger time must be non-negative\n  Got: {pre} s")
        length = int(round(duration * self.sampling_rate))
        if length < 1:
            raise ValueError(
                "Segment duration is shorter than one sample\n"
                f"  Got: {duration} s at {self.sampling_rate} Hz\n"
                f"  Expected: at least {1 / self.sampling_rate} s"
            )
        pre_samples = int(round(pre * self.sampling_rate))
        if pre_samples >= length:
            raise ValueError(
                "Pre-trigger time must be shorter than the segment duration, so the event is inside the segment\n"
                f"  Got: pre={pre} s, duration={duration} s"
            )
        return length, pre_samples

    @recipe_operation("wandas.audio.segment", capture=_capture_segment)
    def segment(
        self,
        times: float | Sequence[float] | NDArrayReal,
        duration: float,
        pre: float = 0.0,
    ) -> "ChannelFrameSegments":
        """Cut fixed-length segments of all channels around the given times.

        Use this when the event times come from elsewhere, such as a log or a
        detection on another Frame; :meth:`trigger` finds them from a level.
        Each segment starts ``pre`` seconds before its time and lasts
        ``duration`` seconds. Every segment is a lazy time slice of this Frame
        with the same contract as :meth:`trim`: channel labels, calibration,
        metadata and channel IDs are preserved, and ``source_time_offset``
        advances to the first sample of the segment, which records where the
        event lies on the original recording. No data is computed.

        Each segment's event ID is the position of its time in ``times``.
        Times whose segment would start before the first sample or end after
        the last one are skipped with a ``UserWarning``, so every segment has
        exactly ``round(duration * sampling_rate)`` samples and the IDs of the
        kept segments may have gaps.

        Args:
            times: Event times in seconds from the start of this Frame.
            duration: Segment length in seconds, including ``pre``.
            pre: Pre-trigger time in seconds kept before each event. Default
                is 0.0.

        Returns:
            ChannelFrameSegments with one segment per kept event, in the order
                of ``times``. It has no trigger channel, so give ``input`` to
                ``transfer_function()`` and ``coherence()``.

        Raises:
            ValueError: If ``times`` is not 1-D, any argument is not finite,
                ``duration`` is shorter than one sample, or ``pre`` is negative
                or not shorter than ``duration``.

        Examples:
            >>> import wandas as wd
            >>> cf = wd.read("hammer_test.wav")
            >>> hits = cf.segment([0.5, 1.7, 2.9], duration=1.0, pre=0.01)
            >>> frf = hits.transfer_function(input="force", output="accel")
        """
        event_times = np.atleast_1d(np.asarray(times, dtype=float))
        if event_times.ndim != 1:
            raise ValueError(f"Segment times must be 1-D\n  Got: shape {event_times.shape}")
        if not np.all(np.isfinite(event_times)):
            raise ValueError(f"Segment times must be finite\n  Got: {event_times.tolist()}")
        length, pre_samples = self._segment_window(duration, pre)
        return self._cut_segments(event_times, length, pre_samples, trigger_channel=None)

    def _cut_segments(
        self,
        event_times: NDArrayReal,
        length: int,
        pre_samples: int,
        trigger_channel: int | None,
    ) -> "ChannelFrameSegments":
        """Slice every event that fits inside this Frame into segments."""
        from wandas.frames.pairwise import _caller_stacklevel
        from wandas.frames.segments import ChannelFrameSegments

        lineage = self._required_semantic_lineage()
        segments: list[ChannelFrame] = []
        event_ids: list[int] = []
        kept_times: list[float] = []
        skipped: list[float] = []
        # Each segment is a time slice of this Frame with its own lineage; the
        # collection carries the trigger or segment call.
        with independent_semantic_lineage():
            for event, event_time in enumerate(event_times):
                start = int(round(event_time * self.sampling_rate)) - pre_samples
                if start < 0 or start + length > self.n_samples:
                    skipped.append(float(event_time))
                    continue
                segments.append(self[:, start : start + length])
                event_ids.append(event)
                kept_times.append(float(event_time))
        if skipped:
            warnings.warn(
                f"Skipped {len(skipped)} segment(s) that do not fit inside the signal: times {skipped} s",
                UserWarning,
                stacklevel=_caller_stacklevel(),
            )
        return ChannelFrameSegments(
            segments,
            event_ids,
            kept_times,
            pre=pre_samples / self.sampling_rate,
            trigger_channel=trigger_channel,
            lineage=lineage,
        )

    def info(self) -> None:
        """Display comprehensive information about the ChannelFrame.

        This method prints a summary of the frame's properties including:
        - Number of channels
        - Sampling rate
        - Duration
        - Number of samples
        - Channel labels

        This is a convenience method to view all key properties at once,
        similar to pandas DataFrame.info().

        Examples:
            >>> import wandas as wd
            >>> cf = wd.read("audio.wav")
            >>> cf.info()
            Channels: 2
            Sampling rate: 44100 Hz
            Duration: 1.0 s
            Samples: 44100
            Channel labels: ['ch0', 'ch1']
        """
        print("ChannelFrame Information:")
        print(f"  Channels: {self.n_channels}")
        print(f"  Sampling rate: {self.sampling_rate} Hz")
        print(f"  Duration: {self.duration:.1f} s")
        print(f"  Samples: {self.n_samples}")
        print(f"  Channel labels: {self.labels}")
        self._print_operation_history()

    def _apply_operation_impl(self: S, operation_name: str, **params: Any) -> S:
        """Construct and lazily apply one named processing operation."""
        logger.debug(f"Applying operation={operation_name} with params={params} (lazy)")
        from ..processing import create_operation

        operation = create_operation(operation_name, self.sampling_rate, **params)
        return self._apply_operation_instance(operation, operation_name=operation_name)

    @recipe_operation(
        "wandas.audio.mix",
        binding_patterns=_MIX_INPUT_PATTERNS,
        capture=_capture_channel_input("other"),
        handler=_mix_recipe,
    )
    def mix(
        self,
        other: "ChannelFrame | NDArrayReal | DaArray",
        *,
        align: Literal["strict", "pad", "truncate"] = "strict",
        snr_db: float | None = None,
    ) -> "ChannelFrame":
        """Mix another signal lazily by array index.

        The base frame owns output length, channels, metadata, labels, and
        ``source_time_offset``. ``pad`` accepts only a shorter other signal;
        ``truncate`` accepts only a longer one.

        Args:
            other: A ChannelFrame or one-/two-dimensional NumPy or Dask array. A
                single channel broadcasts across the base channels; otherwise channel
                counts must match.
            align: Length policy. ``"strict"`` requires equal sample counts,
                ``"pad"`` zero-pads a shorter input, and ``"truncate"`` cuts a longer
                input to the base length.
            snr_db: Optional signal-to-noise ratio in decibels used to scale ``other``
                before addition. ``None`` performs direct addition.

        Returns:
            A new lazy ChannelFrame with the base frame's structure and metadata.

        Raises:
            TypeError: If ``other`` or ``snr_db`` has an unsupported type.
            ValueError: If sampling rates, dimensions, channel counts, lengths, or
                ``align`` do not satisfy the selected contract.

        Notes:
            Source-time offsets describe provenance and do not shift array positions.
            Signals from different source-time regions can therefore be mixed directly.
        """
        if align not in {"strict", "pad", "truncate"}:
            raise ValueError("align must be 'strict', 'pad', or 'truncate'")
        if snr_db is not None and not isinstance(snr_db, int | float | np.number):
            raise TypeError("snr_db must be numeric or None")

        if isinstance(other, ChannelFrame):
            if self.sampling_rate != other.sampling_rate:
                raise ValueError(
                    f"Sampling rate mismatch: {self.sampling_rate} Hz != {other.sampling_rate} Hz; resample first"
                )
            other_data = other._effective_data
        elif isinstance(other, np.ndarray):
            if other.ndim not in {1, 2}:
                raise ValueError("mix array input must be 1-D or channel-first 2-D")
            other_data = _da_from_array(other[None, :] if other.ndim == 1 else other, chunks=(1, -1))
        elif isinstance(other, DaArray):
            if other.ndim not in {1, 2}:
                raise ValueError("mix array input must be 1-D or channel-first 2-D")
            other_data = other[None, :] if other.ndim == 1 else other
        else:
            raise TypeError("mix requires a ChannelFrame, NumPy array, or Dask array; scalars are invalid")

        other_channels, other_samples = other_data.shape
        if other_channels not in {1, self.n_channels}:
            raise ValueError(
                f"mix channel count must match the base or be mono: base={self.n_channels}, other={other_channels}"
            )
        if align == "strict" and other_samples != self.n_samples:
            raise ValueError(f"strict mix requires equal lengths: base={self.n_samples}, other={other_samples}")
        if align == "pad":
            if other_samples >= self.n_samples:
                raise ValueError("pad mix requires the other signal to be shorter than the base")
            padding = da.zeros((other_channels, self.n_samples - other_samples), dtype=other_data.dtype)
            other_data = concatenate((other_data, padding), axis=1)
        if align == "truncate":
            if other_samples <= self.n_samples:
                raise ValueError("truncate mix requires the other signal to be longer than the base")
            other_data = other_data[:, : self.n_samples]

        if snr_db is None:
            result_data = self._effective_data + other_data
        else:
            from wandas.processing import create_operation

            operation = create_operation("add_with_snr", self.sampling_rate, snr=float(snr_db))
            result_data = operation.process(self._effective_data, other_data)

        return self._create_new_instance(
            data=result_data,
            channel_metadata=self._metadata_after_analysis(),
            lineage=self._required_semantic_lineage(),
        )

    def plot(
        self,
        plot_type: str = "waveform",
        ax: "Axes | None" = None,
        title: str | None = None,
        overlay: bool = False,
        xlabel: str | None = None,
        ylabel: str | None = None,
        alpha: float = 1.0,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> "Axes | Iterator[Axes]":
        """Plot the frame data.

        Args:
            plot_type: Type of plot. Default is "waveform".
            ax: Optional matplotlib axes for plotting.
            title: Title for the plot. If None, uses the frame label.
            overlay: Whether to overlay all channels on a single plot (True)
                or create separate subplots for each channel (False).
            xlabel: Label for the x-axis. If None, uses default based on plot type.
            ylabel: Label for the y-axis. If None, uses default based on plot type.
            alpha: Transparency level for the plot lines (0.0 to 1.0).
            xlim: Limits for the x-axis as (min, max) tuple.
            ylim: Limits for the y-axis as (min, max) tuple.
            **kwargs: Additional matplotlib Line2D parameters
                (e.g., color, linewidth, linestyle) or their short names (c, lw, ls).
                These are passed to the underlying matplotlib plot functions.
                The waveform plot also accepts ``max_points``, the points drawn
                per line. Longer spans are drawn as the minimum, middle and
                maximum sample of equal sample bins, so peaks stay visible, and
                the visible span is reduced again from the full samples whenever
                the axes is drawn with new x-limits or size, so zooming in shows
                the original samples. The default ``"auto"`` uses one bin per
                horizontal pixel of the axes, which looks the same as every
                sample at any figure size or dpi, and draws every sample for a
                line with markers or a non-solid linestyle (also when they come
                from rcParams) and on a nonlinear x- or y-axis; an integer of at least 5 fixes the budget, and
                ``None`` draws every sample.

        Returns:
            Single Axes object or iterator of Axes objects.

        Examples:
            >>> import wandas as wd
            >>> cf = wd.read("audio.wav")
            >>> # Basic plot
            >>> cf.plot()
            >>> # Overlay all channels
            >>> cf.plot(overlay=True, alpha=0.7)
            >>> # Custom styling
            >>> cf.plot(title="My Signal", ylabel="Voltage [V]", color="red")
            >>> # Draw every sample instead of the envelope fitted to the axes
            >>> cf.plot(max_points=None)
        """
        logger.debug(f"Plotting audio with plot_type={plot_type} (will compute now)")

        # Get plot strategy
        from ..visualization.plotting import create_operation

        plot_strategy = create_operation(plot_type)

        # Build kwargs for plot strategy
        plot_kwargs = {
            "title": title,
            "overlay": overlay,
            **kwargs,
        }
        if xlabel is not None:
            plot_kwargs["xlabel"] = xlabel
        if ylabel is not None:
            plot_kwargs["ylabel"] = ylabel
        if alpha != 1.0:
            plot_kwargs["alpha"] = alpha
        if xlim is not None:
            plot_kwargs["xlim"] = xlim
        if ylim is not None:
            plot_kwargs["ylim"] = ylim

        # Execute plot
        _ax = plot_strategy.plot(self, ax=ax, **plot_kwargs)

        logger.debug("Plot rendering complete")

        return _ax

    def rms_plot(
        self,
        ax: "Axes | None" = None,
        title: str | None = None,
        overlay: bool = True,
        Aw: bool = False,  # noqa: N803
        **kwargs: Any,
    ) -> "Axes | Iterator[Axes]":
        """Plot a windowed RMS amplitude level in decibels.

        ``rms_plot()`` calls :meth:`rms_trend` with ``dB=True``. It is not a
        plot of the linear :attr:`rms` scalar. Values use
        ``20 * log10(window_rms / channel_ref)``; ``Aw=True`` applies the
        implemented digital A-weighting filter before the RMS calculation.
        The implementation has not been validated as a conforming sound-level
        meter.

        Args:
            ax: Optional matplotlib axes for plotting.
            title: Title for the plot.
            overlay: Whether to overlay the plot on the existing axis.
            Aw: Apply the implemented A-frequency-weighting filter.
            **kwargs: Additional arguments passed to the plot() method.
                Accepts the same arguments as plot() including xlabel, ylabel,
                alpha, xlim, ylim, and matplotlib Line2D parameters.

        Returns:
            Single Axes object or iterator of Axes objects.

        Examples:
            >>> cf = wd.read("audio.wav")
            >>> # Basic RMS plot
            >>> cf.rms_plot()
            >>> # With A-weighting
            >>> cf.rms_plot(Aw=True)
            >>> # Custom styling
            >>> cf.rms_plot(ylabel="RMS level [dB re channel reference]", alpha=0.8, color="blue")
        """
        kwargs = kwargs or {}
        weighting = "A-weighted RMS level" if Aw else "RMS level"
        explicit_ylabel = "ylabel" in kwargs
        ylabel = kwargs.pop("ylabel", weighting)
        kwargs["_append_channel_units"] = not explicit_ylabel
        rms_ch: ChannelFrame = self.rms_trend(Aw=Aw, dB=True)
        return rms_ch.plot(ax=ax, ylabel=ylabel, title=title, overlay=overlay, **kwargs)

    def describe(
        self,
        normalize: bool = True,
        is_close: bool = True,
        *,
        fmin: float = 0,
        fmax: float | None = None,
        cmap: str = "jet",
        vmin: float | None = None,
        vmax: float | None = None,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        Aw: bool = False,  # noqa: N803
        waveform: dict[str, Any] | None = None,
        spectral: dict[str, Any] | None = None,
        image_save: str | Path | None = None,
        **kwargs: Any,
    ) -> "list[Figure] | None":
        """Display visual and audio representation of the frame.

        This method creates a comprehensive visualization with three plots:
        1. Time-domain waveform (top)
        2. Spectrogram (bottom-left)
        3. Frequency spectrum via Welch method (bottom-right)

        Args:
            normalize: Whether to normalize the audio data for playback.
                Default: True
            is_close: Whether to close the figure after displaying.
                Default: True. In a notebook (Jupyter, VS Code, Colab or
                marimo) with IPython, each figure is shown with its audio
                player. In a PyScript page whose running code has an output
                element, each figure and its audio player are added to that
                element with ``pyscript.display()``. Elsewhere, such as a
                plain script or the terminal
                IPython shell, or without IPython, the figures are shown with
                ``matplotlib.pyplot.show()`` (which also shows any other open
                figures) and no audio. In Matplotlib interactive mode the
                figures are left open instead of being closed.
            fmin: Minimum frequency to display in the spectrogram (Hz).
                Default: 0
            fmax: Maximum frequency to display in the spectrogram (Hz).
                Default: Nyquist frequency (sampling_rate / 2)
            cmap: Colormap for the spectrogram.
                Default: 'jet'
            vmin: Minimum value for spectrogram color scale (dB).
                Auto-calculated if None.
            vmax: Maximum value for spectrogram color scale (dB).
                Auto-calculated if None.
            xlim: Time axis limits (seconds) for all time-based plots.
                Format: (start_time, end_time)
            ylim: Frequency axis limits (Hz) for frequency-based plots.
                Format: (min_freq, max_freq)
            Aw: Apply A-weighting to the frequency analysis.
                Default: False
            waveform: Additional configuration dict for waveform subplot.
                Can include 'xlabel', 'ylabel', 'xlim', 'ylim'.
            spectral: Additional configuration dict for spectral subplot.
                Can include 'xlabel', 'ylabel', 'xlim', 'ylim'.
            image_save: Path to save the figure as an image file. If provided,
                the figure will be saved before closing. File format is determined
                from the extension (e.g., '.png', '.jpg', '.pdf'). For multi-channel
                frames, the channel index is appended to the filename stem
                (e.g., 'output_0.png', 'output_1.png'). Default: None.
            **kwargs: Deprecated parameters for backward compatibility only.
                - axis_config: Old configuration format (use waveform/spectral instead)
                - cbar_config: Old colorbar configuration (use vmin/vmax instead)

        Returns:
            None (default). When `is_close=False`, returns a list of matplotlib Figure
                objects created for each channel. The list length equals the number of
                channels in the frame.

        Examples:
            >>> cf = wd.read("audio.wav")
            >>> # Basic usage
            >>> cf.describe()
            >>>
            >>> # Custom frequency range
            >>> cf.describe(fmin=100, fmax=5000)
            >>>
            >>> # Custom color scale
            >>> cf.describe(vmin=-80, vmax=-20, cmap="viridis")
            >>>
            >>> # A-weighted analysis
            >>> cf.describe(Aw=True)
            >>>
            >>> # Custom time range
            >>> cf.describe(xlim=(0, 5))  # Show first 5 seconds
            >>>
            >>> # Custom waveform subplot settings
            >>> cf.describe(waveform={"ylabel": "Custom Label"})
            >>>
            >>> # Save the figure to a file
            >>> cf.describe(image_save="output.png")
            >>>
            >>> # Get Figure objects for further manipulation (is_close=False)
            >>> figures = cf.describe(is_close=False)
            >>> fig = figures[0]
            >>> fig.savefig("custom_output.png")  # Custom save with modifications
        """
        from wandas.visualization.describe import describe_frame

        return describe_frame(
            self,
            normalize=normalize,
            is_close=is_close,
            fmin=fmin,
            fmax=fmax,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            xlim=xlim,
            ylim=ylim,
            Aw=Aw,
            waveform=waveform,
            spectral=spectral,
            image_save=image_save,
            **kwargs,
        )

    @classmethod
    def from_numpy(
        cls: type[CF],
        data: NDArrayReal,
        sampling_rate: float,
        label: str | None = None,
        metadata: dict[str, Any] | None = None,
        ch_labels: list[str] | None = None,
        ch_units: list[str] | str | None = None,
    ) -> CF:
        """Create a ChannelFrame from a NumPy array.

        Args:
            data: NumPy array containing channel data.
            sampling_rate: The sampling rate in Hz.
            label: A label for the frame.
            metadata: Optional metadata dictionary.
            ch_labels: Labels for each channel.
            ch_units: Units for each channel.

        Returns:
            A new ChannelFrame containing the NumPy data.
        """
        if data.ndim == 1:
            data = data.reshape(1, -1)
        elif data.ndim > 2:
            raise ValueError(f"Data must be 1-dimensional or 2-dimensional. Shape: {data.shape}")

        # Convert NumPy array to dask array. Use channel-wise chunks so
        # the 0th axis (channels) is chunked per-channel and the sample
        # axis remains un-chunked by default.
        dask_data = _da_from_array(data, chunks=(1, -1))
        cf = cls(
            data=dask_data,
            sampling_rate=sampling_rate,
            label=label or "numpy_data",
            metadata=metadata,
        )
        if ch_labels is not None:
            cf._set_channel_labels(ch_labels)
        if ch_units is not None:
            if isinstance(ch_units, str):
                ch_units = [ch_units] * cf.n_channels
            cf._set_channel_units(ch_units)
        cf._note_source("memory")

        return cf

    @classmethod
    def from_ndarray(
        cls: type[CF],
        array: NDArrayReal,
        sampling_rate: float,
        labels: list[str] | None = None,
        unit: list[str] | str | None = None,
        frame_label: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CF:
        """Create a ChannelFrame from a NumPy array.

        This method is deprecated. Use from_numpy instead.

        Args:
            array: Signal data. Each row corresponds to a channel.
            sampling_rate: Sampling rate (Hz).
            labels: Labels for each channel.
            unit: Unit of the signal.
            frame_label: Label for the frame.
            metadata: Optional metadata dictionary.

        Returns:
            A new ChannelFrame containing the data.
        """
        warnings.warn(
            "from_ndarray is deprecated. Use from_numpy instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return cls.from_numpy(
            data=array,
            sampling_rate=sampling_rate,
            label=frame_label,
            metadata=metadata,
            ch_labels=labels,
            ch_units=unit,
        )

    @classmethod
    def from_file(
        cls: type[CF],
        path: str | Path | bytes | bytearray | memoryview | BinaryIO,
        channel: int | list[int] | None = None,
        start: float | None = None,
        end: float | None = None,
        # NOTE: chunk_size removed — chunking is handled internally as
        # channel-wise (1, -1). This simplifies the API and prevents
        # users from accidentally breaking channel-wise parallelism.
        ch_labels: list[str] | None = None,
        # CSV-specific parameters
        time_column: int | str = 0,
        delimiter: str = ",",
        header: int | None = 0,
        file_type: str | None = None,
        source_name: str | None = None,
        timeout: float = 10.0,
        dtype: npt.DTypeLike | None = None,
        encoding: str | None = None,
        ch_units: list[str] | str | None = None,
    ) -> CF:
        """Create a ChannelFrame from an audio file or URL.

        Note:
            The `chunk_size` parameter has been removed. ChannelFrame uses
            channel-wise chunking by default (chunks=(1, -1)). Use `.rechunk(...)`
            on the returned frame for custom sample-axis chunking.

            Audio sample decoding is deferred through the returned Dask array.
            CSV metadata inspection synchronously parses the complete table to
            determine shape and sampling rate; the sample table is parsed again
            when the Dask data is computed.

        Args:
            path: Path to the audio file, in-memory bytes/stream, or an HTTP/HTTPS
                URL. When a URL is given it is streamed into a temporary file
                before processing, subject to the maximum download size
                enforced by `wandas.io.readers.MAX_URL_DOWNLOAD_BYTES`.
                Oversized URL downloads fail before loading completes. The file
                extension is inferred from the URL path; supply `file_type`
                explicitly when the URL has no recognisable extension. If you
                need to allow larger URL downloads, increase
                `wandas.io.readers.MAX_URL_DOWNLOAD_BYTES` before calling this
                method.
            channel: Channel(s) to load. None loads all channels.
            start: Start time in seconds.
            end: End time in seconds.
            ch_labels: Labels for each channel.
            time_column: For CSV files, index or name of the time column.
                Its values are seconds unless the name ends in the unit ms or µs,
                as in ``time[ms]``.
                Default is 0 (first column).
            delimiter: For CSV files, delimiter character. Default is ",".
            header: For CSV files, row number to use as header.
                Default is 0 (first row). Set to None if no header.
            file_type: File extension (e.g. ".wav", ".csv") for in-memory data, or
                for a path or URL whose own extension is missing or different.
            source_name: Optional source name for in-memory data. Used in metadata.
            timeout: Timeout in seconds for HTTP/HTTPS URL downloads. Default is
                10.0 seconds. Has no effect for local files or in-memory data.
            dtype: ``"float32"`` or ``"float64"``. ``None`` uses
                :func:`wandas.get_default_dtype` at the time of this call. Audio
                files are decoded directly into this dtype; other readers' values
                are converted to it.
            encoding: Text encoding of a CSV file, for example ``"cp932"``.
                ``None`` means UTF-8.
            ch_units: For CSV files, unit of the loaded channels: one for all or
                one for each.

        Returns:
            A new ChannelFrame containing the loaded data. SoundFile-backed
                audio channels use the explicit linear unit ``FS`` and
                reference 1. CSV channels remain generic.

        Raises:
            ValueError: If channel specification is invalid or file cannot be read.
                Error message includes absolute path, current directory, and
                troubleshooting suggestions.

        Examples:
            >>> import wandas as wd
            >>> # Load WAV file as full-scale float64 audio
            >>> cf = wd.read("audio.wav")
            >>> # Decode as float32 to halve the memory
            >>> cf = wd.read("audio.wav", dtype="float32")
            >>> # Load specific channels
            >>> cf = wd.read("audio.wav", channel=[0, 2])
            >>> # Load CSV file
            >>> cf = wd.read("data.csv", time_column=0, delimiter=",", header=0)
            >>> # Load from a URL
            >>> cf = wd.read("https://example.com/audio.wav")
        """
        data_dtype = resolve_dtype(dtype)
        download_owner: DownloadedTemporaryFile | None = None
        downloaded_from_url = False
        requested_url: str | None = None

        # Validate optional CSV dependencies before starting a remote download.
        if isinstance(path, str) and path.lower().startswith(("http://", "https://")):
            url_file_type = file_type
            if url_file_type is None:
                from pathlib import PurePosixPath
                from urllib.parse import urlparse

                url_file_type = PurePosixPath(urlparse(path).path).suffix.lower() or None
            if url_file_type is not None and url_file_type.lower().lstrip(".") == "csv":
                require_pandas("CSV file reading")

            requested_url = path
            path, download_owner, file_type, source_name = _download_url(path, file_type, source_name, timeout)
            downloaded_from_url = True

        try:
            source_obj, path_obj, reader, normalized_file_type = _resolve_source(path, file_type)
            if ch_units is not None and normalized_file_type != ".csv":
                raise ValueError(
                    f"ch_units applies to CSV files only\n  Format: {normalized_file_type}\n"
                    "The samples of an audio file are a share of full scale, not a physical quantity.\n"
                    "Use read(...).with_calibration(...) to give them a unit."
                )
        except Exception:
            if download_owner is not None:
                download_owner.cleanup()
            raise

        # Build kwargs for reader
        reader_kwargs: dict[str, Any] = {}
        if normalized_file_type == ".csv":
            reader_kwargs["time_column"] = time_column
            reader_kwargs["delimiter"] = delimiter
            reader_kwargs["header"] = header
            reader_kwargs["encoding"] = encoding
        data_kwargs = dict(reader_kwargs)
        if isinstance(reader, SoundFileReader):
            data_kwargs["dtype"] = data_dtype

        try:
            info = reader.get_file_info(source_obj, **reader_kwargs)
            sr = _normalize_sampling_rate(info["samplerate"])
        except Exception:
            if download_owner is not None:
                download_owner.cleanup()
            raise
        n_channels = info["channels"]
        n_frames = info["frames"]
        source_time_start = float(info.get("time_start", 0.0))

        logger.debug(f"File info: sr={sr}, channels={n_channels}, frames={n_frames}")

        # Channel selection processing
        try:
            channels_to_load = _resolve_channels(channel, n_channels)
            if ch_labels is None and info.get("ch_labels") is not None:
                ch_labels = [info["ch_labels"][index] for index in channels_to_load]
        except Exception:
            if download_owner is not None:
                download_owner.cleanup()
            raise

        # Index calculation
        start_idx = 0 if start is None else max(0, int(start * sr))
        end_idx = n_frames if end is None else min(n_frames, int(end * sr))
        frames_to_read = end_idx - start_idx

        logger.debug(
            f"Setting up lazy load from file={source_text(path)}, frames={frames_to_read}, "
            f"start_idx={start_idx}, end_idx={end_idx}"
        )

        file_read = FileRead(
            reader=reader,
            source=source_obj,
            channels=tuple(channels_to_load),
            start=start_idx,
            frames=frames_to_read,
            dtype=data_dtype,
            options=data_kwargs,
            owner=download_owner,
        )
        try:
            dask_array = file_read.to_dask()
        except Exception:
            if download_owner is not None:
                download_owner.cleanup()
            raise

        logger.debug("ChannelFrame setup complete - actual file reading will occur on compute()")

        if source_name is not None:
            try:
                if source_name.lower().startswith(("http://", "https://")):
                    from pathlib import PurePosixPath
                    from urllib.parse import urlparse

                    frame_label = PurePosixPath(urlparse(source_name).path).stem
                else:
                    frame_label = Path(source_name).stem
            except (TypeError, ValueError, OSError):
                logger.debug(
                    "Using raw source_name as frame label because Path(source_name) failed; source_name=%r",
                    source_name,
                )
                frame_label = source_name
        elif path_obj is not None:
            frame_label = path_obj.stem
        else:
            frame_label = None
        source_file: str | None = None
        if downloaded_from_url and source_name is not None:
            source_file = source_name
        elif path_obj is not None:
            source_file = str(path_obj.resolve())
        elif source_name is not None:
            source_file = source_name

        try:
            channel_metadata = None
            if info.get("unit") == "FS":
                channel_metadata = [
                    ChannelMetadata(
                        label=f"ch{index}",
                        calibration=ChannelCalibration(unit="FS", ref=1.0),
                    )
                    for index, _ in enumerate(channels_to_load)
                ]
            cf = cls(
                data=dask_array,
                sampling_rate=sr,
                label=frame_label,
                metadata={"_source_file": source_file} if source_file is not None else None,
                channel_metadata=channel_metadata,
                source_time_offset=source_time_start + start_idx / sr,
            )
            if decodes_ranges_exactly(reader, info):
                cf._pending_read = (cf._data.name, file_read)
            if ch_labels is not None:
                cf._set_channel_labels(ch_labels)
            if ch_units is not None:
                cf._set_channel_units([ch_units] * cf.n_channels if isinstance(ch_units, str) else ch_units)
            cf._note_source(
                "url" if downloaded_from_url else "file" if path_obj is not None else "memory",
                file=requested_url if downloaded_from_url else source_file,
                read={
                    "channels": list(channels_to_load),
                    "start_sample": start_idx,
                    "n_samples": frames_to_read,
                    **{name: str(value) if name == "dtype" else value for name, value in data_kwargs.items()},
                },
            )
        except Exception:
            if download_owner is not None:
                download_owner.cleanup()
            raise
        return cf

    @classmethod
    def read_wav(
        cls: type[CF],
        filename: str | Path | bytes | bytearray | memoryview | BinaryIO,
        labels: list[str] | None = None,
    ) -> CF:
        """Utility method to read a WAV file.

        Args:
            filename: Path to the WAV file or in-memory bytes/stream.
            labels: Labels to set for each channel.

        Returns:
            A new ChannelFrame containing the data (lazy loading).
        """
        is_in_memory = isinstance(filename, (bytes, bytearray, memoryview)) or _is_file_like(filename)
        source_name: str | None = None
        if is_in_memory and _is_file_like(filename):
            source_name = getattr(filename, "name", None)
        cf = cls.from_file(
            filename,
            ch_labels=labels,
            file_type=".wav" if is_in_memory else None,
            source_name=source_name,
        )
        return cf

    @classmethod
    def read_csv(
        cls: type[CF],
        filename: str,
        time_column: int | str = 0,
        labels: list[str] | None = None,
        delimiter: str = ",",
        header: int | None = 0,
        encoding: str | None = None,
        ch_units: list[str] | str | None = None,
    ) -> CF:
        """Utility method to read a CSV file.

        Args:
            filename: Path to the CSV file.
            time_column: Index or name of the time column.
                Its values are seconds unless the name ends in the unit ms or µs,
                as in ``time[ms]``.
            labels: Labels to set for each channel.
            delimiter: Delimiter character.
            header: Row number to use as header.
            encoding: Text encoding of the file, such as ``"cp932"``.
                By default the file is read as UTF-8.
            ch_units: Unit for all channels, or one unit for each channel.

        Returns:
            A new ChannelFrame containing Dask-backed sample data. CSV metadata
                inspection occurs synchronously before the Frame is returned.

        Examples:
            >>> # Read CSV with default settings
            >>> cf = wd.read("data.csv")
            >>> # Read CSV with custom delimiter
            >>> cf = wd.read("data.csv", delimiter=";")
            >>> # Read CSV without header
            >>> cf = wd.read("data.csv", header=None)
        """
        cf = cls.from_file(
            filename,
            ch_labels=labels,
            time_column=time_column,
            delimiter=delimiter,
            header=header,
            encoding=encoding,
            ch_units=ch_units,
        )
        return cf

    def to_wav(self, path: str | PathLike[str] | BinaryIO, format: str | None = None) -> None:
        """Save the audio data to a WAV file.

        Args:
            path: Destination path or writable binary stream, such as BytesIO.
            format: Required for streams. Paths infer the format from their extension.

        Raises:
            ValueError: If a stream is supplied without an explicit format.
        """
        from wandas.io.wav_io import write_wav

        write_wav(path, self, format=format)

    @classmethod
    def load(cls, path: str | Path) -> "ChannelFrame":
        """Load a ChannelFrame from a WDF (Wandas Data File) file.

        This loads data saved with the save() method, preserving all channel data,
        metadata, labels, and units.

        Args:
            path: Path to the WDF file

        Returns:
            A new ChannelFrame with all data and metadata loaded

        Raises:
            FileNotFoundError: If the file doesn't exist

        Examples:
            >>> import wandas as wd
            >>> cf = wd.load("audio_analysis.wdf")
        """
        from ..io.wdf_io import load as wdf_load

        loaded = wdf_load(path)
        if not isinstance(loaded, ChannelFrame):
            raise TypeError(
                "ChannelFrame.load() received a different typed WDF Frame\n"
                f"  Got: {type(loaded).__name__}\n"
                "  Expected: ChannelFrame\n"
                "Use wd.load() when the stored Frame type is not known in advance."
            )
        return loaded

    @_normalize_add_channel_call
    @recipe_operation(
        "wandas.channel.add_channel",
        version=2,
        bindings=_ADD_CHANNEL_BINDINGS,
        capture=_capture_add_channel,
        handler=_add_channel_recipe,
        validate_params=_validate_add_channel_recipe,
    )
    def add_channel(
        self: CF,
        data: "np.ndarray[Any, Any] | DaArray",
        label: str | None = None,
        align: Literal["strict", "pad", "truncate"] = "strict",
        suffix_on_dup: str | None = None,
        source_time_offset: float | Sequence[float] | NDArrayReal | None = None,
    ) -> CF:
        """Add a new channel to the frame.

        Args:
            data: NumPy or Dask data for exactly one channel. The accepted shapes
                are ``(samples,)`` and ``(1, samples)``.
            label: Label for the new channel. If None, generates a default label.
            align: How to handle length mismatches:
                - "strict": Raise error if lengths don't match
                - "pad": Pad shorter data with zeros
                - "truncate": Truncate longer data to match
            suffix_on_dup: Suffix to add to duplicate labels. If None, raises error.
            source_time_offset: Offset in seconds for the new channel. Accepts
                a finite real scalar or a one-item 1-D sequence/NumPy array.
                If None, the new channel uses 0.0. Accepted forms are normalized
                to a built-in float before execution and Recipe capture.

        Returns:
            A new ChannelFrame.

        Raises:
            ValueError: If data length doesn't match and align="strict",
                or if label is duplicate and suffix_on_dup is None.
            TypeError: If data is not a NumPy or Dask array. Pass another
                ChannelFrame to :meth:`concat_frame` instead.

        Examples:
            >>> cf = wd.read("audio.wav")
            >>> # Add a numpy array as a new channel
            >>> new_data = np.sin(2 * np.pi * 440 * cf.time)
            >>> cf_new = cf.add_channel(new_data, label="sine_440Hz")
            >>> # Concatenate another ChannelFrame's channels
            >>> cf2 = wd.read("audio2.wav")
            >>> cf_combined = cf.concat_frame(cf2)
        """
        normalized_params = _normalize_channel_operation_params(
            {
                "label": label,
                "align": align,
                "suffix_on_dup": suffix_on_dup,
                "source_time_offset": source_time_offset,
            },
            label_name="label",
            allow_source_time_offset=True,
        )
        source_time_offset = cast(float, normalized_params["source_time_offset"])
        if isinstance(data, ChannelFrame):
            raise TypeError(
                "add_channel() no longer accepts ChannelFrame input; use concat_frame(other, label_prefix=...) instead"
            )
        if isinstance(data, np.ndarray):
            if data.ndim == 1:
                data = data[None, :]
            elif data.ndim != 2 or data.shape[0] != 1:
                raise ValueError("Raw add_channel input must be 1-D or shaped (1, samples)")
            arr = _da_from_array(data, chunks=(1, -1))
        elif isinstance(data, DaArray):
            if data.ndim == 1:
                arr = data[None, :]
            elif data.ndim == 2 and data.shape[0] == 1:
                arr = data
            else:
                raise ValueError("Raw add_channel input must be 1-D or shaped (1, samples)")
        else:
            raise TypeError("add_channel() data must be a NumPy array or Dask array")
        arr = _align_to_length(arr, self.n_samples, align, arr.shape[1])
        labels = self.labels
        new_label = label or f"ch{len(labels)}"
        if new_label in labels:
            if suffix_on_dup:
                new_label += suffix_on_dup
            else:
                raise ValueError(
                    f"Duplicate channel label\n"
                    f"  Label: '{new_label}'\n"
                    f"  Existing labels: {labels}\n"
                    f"Use suffix_on_dup parameter to automatically "
                    f"rename duplicates."
                )
        new_data = concatenate([self._data, arr], axis=0)

        new_ids = [*self._channel_ids, self._next_channel_id()]
        new_chmeta = [*self._borrowed_channel_metadata_descriptors(), ChannelMetadata(label=new_label)]
        new_channel_offsets = np.asarray([source_time_offset], dtype=float)
        new_offsets = np.concatenate([self.source_time_offset, new_channel_offsets])
        return self._finalize_channel_update(
            new_data,
            new_chmeta,
            new_ids,
            new_offsets,
            lineage=self._required_semantic_lineage(),
        )

    @recipe_operation(
        "wandas.channel.concat_frame",
        bindings=_CONCAT_FRAME_BINDINGS,
        capture=_capture_concat_frame,
        handler=_concat_frame_recipe,
        validate_params=_validate_concat_frame_recipe,
    )
    def concat_frame(
        self: CF,
        other: "ChannelFrame",
        label_prefix: str | None = None,
        align: Literal["strict", "pad", "truncate"] = "strict",
        suffix_on_dup: str | None = None,
    ) -> CF:
        """Concatenate all channels from another frame along the channel axis.

        The result preserves ``other`` channel metadata, calibration, and
        source-time offsets. Neither input frame is changed.

        Args:
            other: ChannelFrame whose channels are appended in their current order.
            label_prefix: Optional prefix for appended labels, producing
                ``"{label_prefix}_{original_label}"``.
            align: ``"strict"`` rejects sample-length differences; ``"pad"`` and
                ``"truncate"`` align the appended data to this frame's length.
            suffix_on_dup: Suffix for duplicate labels. If None, duplicates raise.

        Returns:
            A new lazy ChannelFrame containing both channel collections.

        Raises:
            TypeError: If other is not a ChannelFrame.
            ValueError: If sampling rates, lengths, or labels are incompatible.
        """
        _normalize_channel_operation_params(
            {
                "label_prefix": label_prefix,
                "align": align,
                "suffix_on_dup": suffix_on_dup,
            },
            label_name="label_prefix",
            allow_source_time_offset=False,
        )
        if not isinstance(other, ChannelFrame):
            raise TypeError("concat_frame() other must be a ChannelFrame")
        if self.sampling_rate != other.sampling_rate:
            raise ValueError("sampling_rate mismatch")
        arr = _align_to_length(other._data, self.n_samples, align, other.n_samples)
        labels = self.labels
        new_labels: list[str] = []
        new_metadata_list = other._borrowed_channel_metadata_descriptors()
        for descriptor, chmeta in zip(new_metadata_list, other.channels, strict=True):
            new_label = f"{label_prefix}_{chmeta.label}" if label_prefix is not None else chmeta.label
            if new_label in labels or new_label in new_labels:
                if suffix_on_dup:
                    new_label += suffix_on_dup
                else:
                    raise ValueError(
                        f"Duplicate channel label\n"
                        f"  Label: '{new_label}'\n"
                        f"  Existing labels: {labels + new_labels}\n"
                        f"Use suffix_on_dup parameter to automatically "
                        f"rename duplicates."
                    )
            new_labels.append(new_label)
            descriptor["label"] = new_label
        new_data = concatenate([self._data, arr], axis=0)
        new_chmeta = self._borrowed_channel_metadata_descriptors() + new_metadata_list
        new_ids = self._channel_ids.copy()
        for _ in new_metadata_list:
            new_ids.append(self._next_channel_id(new_ids))
        new_offsets = np.concatenate([self.source_time_offset, other.source_time_offset])
        return self._finalize_channel_update(
            new_data,
            new_chmeta,
            new_ids,
            new_offsets,
            lineage=self._required_semantic_lineage(),
        )

    @recipe_operation("wandas.channel.remove_channel")
    def remove_channel(self: CF, key: int | str) -> CF:
        """Return a new frame without one channel.

        Args:
            key: Zero-based channel index or exact channel label to remove.

        Returns:
            A lazy ChannelFrame preserving the remaining channels' metadata, stable
                channel identifiers, source-time offsets, and semantic lineage.

        Raises:
            IndexError: If an integer index is outside the channel range.
            KeyError: If a string label does not exist.
        """
        if isinstance(key, int):
            if not (0 <= key < self.n_channels):
                raise IndexError(f"index {key} out of range")
            idx = key
        else:
            labels = self.labels
            if key not in labels:
                raise KeyError(f"label {key} not found")
            idx = labels.index(key)
        keep_indices = [i for i in range(self.n_channels) if i != idx]
        new_data = self._data[keep_indices, :]
        new_chmeta = self._borrowed_channel_metadata_descriptors(keep_indices)
        new_ids = [self._channel_ids[i] for i in keep_indices]
        return self._finalize_channel_update(
            new_data,
            new_chmeta,
            new_ids,
            self.source_time_offset[keep_indices],
            lineage=self._required_semantic_lineage(),
        )

    def _get_dataframe_index(self) -> "pd.Index[Any]":
        """Get time index for DataFrame."""
        pd = require_pandas("ChannelFrame.to_dataframe")
        return pd.Index(self.time, name="time")
