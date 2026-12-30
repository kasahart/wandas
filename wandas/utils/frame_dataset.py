import importlib
import logging
import random
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar, cast, overload

import numpy.typing as npt

from wandas.core.default_dtype import resolve_dtype
from wandas.frames._dataset_inputs import _RESERVED_METADATA_KEYS, _file_items, _InputItems, _table_items
from wandas.frames._frame_time import TimeReference, TimeValue
from wandas.frames.channel import ChannelFrame
from wandas.frames.spectral import SpectralFrame, _power_average
from wandas.frames.spectrogram import SpectrogramFrame
from wandas.io.readers import supported_formats
from wandas.processing.trigger import TriggerSlope

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

FrameType = ChannelFrame | SpectrogramFrame
F = TypeVar("F", bound=FrameType)
F_out = TypeVar("F_out", bound=FrameType)
MetadataResolver = Callable[[Path], Mapping[str, object]]
_TRIGGER_METADATA_KEYS = frozenset({"trigger_index", "trigger_time"})


def _progress(iterable: range, *, desc: str) -> Any:
    try:
        tqdm_auto = importlib.import_module("tqdm.auto")
    except ModuleNotFoundError as exc:
        if exc.name != "tqdm":
            raise
        return iterable
    return tqdm_auto.tqdm(iterable, desc=desc)


@dataclass
class LazyFrame(Generic[F]):
    """
    A class that encapsulates a frame and its loading state.

    Attributes:
        file_path: File path associated with the frame
        frame: Loaded frame object (None if not loaded)
        is_loaded: Flag indicating if the frame is loaded
        load_attempted: Flag indicating if loading was attempted (for error detection)
    """

    file_path: Path
    metadata: dict[str, object] = field(default_factory=dict)
    frame: F | None = None
    is_loaded: bool = False
    load_attempted: bool = False

    def ensure_loaded(self, loader: Callable[[Path], F | None]) -> F | None:
        """
        Ensures the frame is loaded, loading it if necessary.

        Args:
            loader: Function to load a frame from a file path

        Returns:
            The loaded frame, or None if loading failed
        """
        # Return the current frame if already loaded
        if self.is_loaded:
            return self.frame

        # Attempt to load if not loaded yet
        try:
            self.load_attempted = True
            self.frame = loader(self.file_path)
            self.is_loaded = True
            return self.frame
        except Exception as e:
            logger.error(f"Failed to load file {self.file_path}: {e!s}")
            self.is_loaded = True  # Loading was attempted
            self.frame = None
            return None

    def reset(self) -> None:
        """
        Reset the frame state.
        """
        self.frame = None
        self.is_loaded = False
        self.load_attempted = False


class FrameDataset(Generic[F], ABC):
    """
    Abstract collection of lazily loaded Frames.

    File discovery does not create Frames. Integer access creates and caches the
    requested Frame, while its Dask-backed sample data remains lazy until a Frame
    materialization API such as ``frame.data`` is used. A load or transform failure
    is cached as an attempted item and represented by ``None``; exceptions are also
    logged.

    Dataset transforms create a new dataset and leave the source dataset unchanged.
    ``apply()``, ``resample()``, ``trim()``, and ``normalize()`` preserve the dataset
    subtype; ``stft()`` intentionally returns ``SpectrogramFrameDataset``. Discovered
    file metadata is deep-copied into derived datasets and attached to each
    successfully loaded or transformed Frame.

    ``get_metadata()`` returns current summary state. It does not expose a
    processing-history or lineage API for the dataset.
    """

    def __init__(
        self,
        folder_path: str | None,
        sampling_rate: int | None = None,
        signal_length: int | None = None,
        file_extensions: list[str] | None = None,
        lazy_loading: bool = True,
        recursive: bool = False,
        source_dataset: "FrameDataset[Any] | None" = None,
        transform: Callable[[Any], F | None] | None = None,
        metadata_resolver: MetadataResolver | None = None,
        path_metadata: bool = False,
        *,
        _items: _InputItems | None = None,
    ):
        if path_metadata and metadata_resolver is not None:
            raise ValueError(
                "path_metadata=True cannot be combined with metadata_resolver; "
                "disable one metadata source to avoid ambiguous precedence"
            )
        self.folder_path = Path(folder_path) if folder_path is not None else None
        if source_dataset is None and _items is None and self.folder_path is None:
            raise ValueError("folder_path is required for folder discovery")
        if source_dataset is None and _items is None and self.folder_path is not None and not self.folder_path.exists():
            raise FileNotFoundError(f"Folder does not exist: {self.folder_path}")

        self.sampling_rate = sampling_rate
        self.signal_length = signal_length
        self.file_extensions = file_extensions or [".wav"]
        self._recursive = recursive
        self._lazy_loading = lazy_loading
        self._metadata_resolver = metadata_resolver
        self._path_metadata = path_metadata

        # Changed to a list of LazyFrame
        self._lazy_frames: list[LazyFrame[F]] = []

        self._source_dataset = source_dataset
        self._transform = transform

        if self._source_dataset is not None:
            self._initialize_from_source()
        elif _items is not None:
            self._initialize_items(_items)
            if not self._lazy_loading:
                self._load_all_files()
        else:
            self._initialize_from_folder()

    def _initialize_from_source(self) -> None:
        """Initialize from a source dataset."""
        if self._source_dataset is None:
            return

        self._lazy_frames = [
            LazyFrame(lazy_frame.file_path, metadata=deepcopy(lazy_frame.metadata))
            for lazy_frame in self._source_frames()
        ]

        # Inherit other properties
        self.sampling_rate = self.sampling_rate or self._source_dataset.sampling_rate
        self.signal_length = self.signal_length or self._source_dataset.signal_length
        self.file_extensions = self.file_extensions or self._source_dataset.file_extensions
        self._recursive = self._source_dataset._recursive
        self._path_metadata = self._source_dataset._path_metadata
        self.folder_path = self._source_dataset.folder_path

    def _source_frames(self) -> Iterable[LazyFrame[F]]:
        """Return source items to snapshot; subsets restrict this before copying."""
        assert self._source_dataset is not None
        return self._source_dataset._lazy_frames

    def _initialize_from_folder(self) -> None:
        """Initialize from a folder."""
        self._initialize_items(self._discover_files())
        if not self._lazy_loading:
            self._load_all_files()

    def _initialize_items(self, items: Iterable[tuple[Path, Mapping[str, object]]]) -> None:
        """Snapshot per-item metadata without opening audio sources."""
        self._lazy_frames = [LazyFrame(path, metadata=deepcopy(dict(metadata))) for path, metadata in items]

    def _discover_files(self) -> Iterable[tuple[Path, Mapping[str, object]]]:
        """Discover sorted unique folder paths and resolve their metadata."""
        assert self.folder_path is not None
        file_paths = []
        for ext in self.file_extensions:
            pattern = f"**/*{ext}" if self._recursive else f"*{ext}"
            file_paths.extend(sorted(p for p in self.folder_path.glob(pattern) if p.is_file()))

        # Remove duplicates and sort
        file_paths = sorted(set(file_paths))

        return ((file_path, self._resolve_metadata(file_path)) for file_path in file_paths)

    def _resolve_metadata(self, file_path: Path) -> dict[str, object]:
        """Resolve and validate metadata for one discovered file."""
        if not self._path_metadata and self._metadata_resolver is None:
            return {}
        assert self.folder_path is not None
        relative_path = file_path.relative_to(self.folder_path)
        if self._path_metadata:
            return self._resolve_path_metadata(relative_path)
        assert self._metadata_resolver is not None
        display_path = relative_path.as_posix()
        try:
            resolved = self._metadata_resolver(relative_path)
        except Exception as exc:
            raise RuntimeError(f"Metadata resolver failed for {display_path}: {exc}") from exc
        if not isinstance(resolved, Mapping):
            raise TypeError(
                f"Metadata resolver must return a mapping for {display_path}; got {type(resolved).__name__}"
            )
        invalid_keys = [key for key in resolved if not isinstance(key, str)]
        if invalid_keys:
            raise TypeError(f"Metadata keys must be strings for {display_path}; got {invalid_keys!r}")
        reserved_keys = _RESERVED_METADATA_KEYS.intersection(resolved)
        if reserved_keys:
            names = ", ".join(sorted(reserved_keys))
            raise ValueError(f"Metadata resolver cannot set reserved key(s) for {display_path}: {names}")
        return dict(resolved)

    @staticmethod
    def _resolve_path_metadata(relative_path: Path) -> dict[str, object]:
        """Infer AWS Glue-style metadata from relative parent segments."""
        metadata: dict[str, object] = {}
        for index, segment in enumerate(relative_path.parent.parts):
            hive_key, separator, hive_value = segment.partition("=")
            if separator and hive_key:
                key, value = hive_key, hive_value
                if key in _RESERVED_METADATA_KEYS:
                    raise ValueError(
                        f"Path metadata cannot set reserved key {key!r} for {relative_path}; "
                        "rename the Hive partition key"
                    )
                if key.startswith("partition_") and key.removeprefix("partition_").isdigit():
                    raise ValueError(
                        f"Hive path metadata key {key!r} uses the generated partition namespace "
                        f"for {relative_path}; rename the Hive partition key"
                    )
            else:
                key, value = f"partition_{index}", segment
            if key in metadata:
                raise ValueError(
                    f"Duplicate path metadata key {key!r} for {relative_path}; "
                    "rename the Hive partition key or directory segment"
                )
            metadata[key] = value
        return metadata

    @staticmethod
    def _attach_metadata(frame: F | None, metadata: Mapping[str, object]) -> F | None:
        """Return a new frame carrying a deep copy of file metadata."""
        if frame is None or not metadata:
            return frame
        merged = deepcopy(dict(frame.metadata))
        merged.update(deepcopy(dict(metadata)))
        return frame._create_new_instance(frame._data, metadata=merged, previous=frame.previous)

    def _load_all_files(self) -> None:
        """Load all files."""
        for i in _progress(range(len(self._lazy_frames)), desc="Loading/transforming"):
            try:
                self._ensure_loaded(i)
            except Exception as e:
                filepath = self._lazy_frames[i].file_path
                logger.warning(f"Failed to load/transform index {i} ({filepath}): {e!s}")
        self._lazy_loading = False

    @abstractmethod
    def _load_file(self, file_path: Path) -> F | None:
        """Abstract method to load a frame from a file."""

    def _load_from_source(self, index: int) -> F | None:
        """Load a frame from the source dataset and transform it if necessary."""
        if self._source_dataset is None or self._transform is None:
            return None

        source_frame = self._source_dataset._ensure_loaded(index)
        if source_frame is None:
            return None

        try:
            return self._transform(source_frame)
        except Exception as e:
            msg = f"Failed to transform index {index}: {e!s}"
            logger.warning(msg)
            # Also emit to the root logger to improve capture reliability
            # in test runners and across different logging configurations
            logging.getLogger().warning(msg)
            return None

    def _ensure_loaded(self, index: int) -> F | None:
        """Load and cache one item, returning ``None`` after a load or transform failure."""
        if not (0 <= index < len(self._lazy_frames)):
            raise IndexError(f"Index {index} is out of range (0-{len(self._lazy_frames) - 1})")

        lazy_frame = self._lazy_frames[index]

        # Return if already loaded
        if lazy_frame.is_loaded:
            return lazy_frame.frame

        try:
            # Convert from source dataset
            if self._transform is not None and self._source_dataset is not None:
                lazy_frame.load_attempted = True
                frame = self._load_from_source(index)
                frame = self._attach_metadata(frame, lazy_frame.metadata)
                lazy_frame.frame = frame
                lazy_frame.is_loaded = True
                return frame
            # Load directly from file
            frame = lazy_frame.ensure_loaded(self._load_file)
            frame = self._attach_metadata(frame, lazy_frame.metadata)
            lazy_frame.frame = frame
            return frame
        except Exception as e:
            f_path = lazy_frame.file_path
            logger.error(f"Failed to load or initialize index {index} ({f_path}): {e!s}")
            lazy_frame.frame = None
            lazy_frame.is_loaded = True
            lazy_frame.load_attempted = True
            return None

    def _get_file_paths(self) -> list[Path]:
        """Get a list of file paths."""
        return [lazy_frame.file_path for lazy_frame in self._lazy_frames]

    def __repr__(self) -> str:
        """Return one line of the current state without loading a Frame."""
        # is_loaded is also True after a failed attempt, which leaves no Frame.
        loaded = sum(1 for lazy_frame in self._lazy_frames if lazy_frame.frame is not None)
        folder = f", folder={str(self.folder_path)!r}" if self.folder_path is not None else ""
        rate = f", sampling_rate={self.sampling_rate:.10g} Hz" if self.sampling_rate is not None else ""
        return f"{self._public_type_name()}(files={len(self)}, loaded={loaded}{folder}{rate})"

    def _public_type_name(self) -> str:
        """Return the class name to show to users."""
        return type(self).__name__

    def __len__(self) -> int:
        """Return the number of files in the dataset."""
        return len(self._lazy_frames)

    def get_by_label(self, label: str) -> F | None:
        """
        Get a frame by its label (filename).

        Deprecated since 0.2.0. Use ``get_all_by_label()`` instead. The
        first-match behavior is planned for removal no earlier than version
        0.7.0.

        Args:
            label (str): Filename (label) to search for, such as
                ``"sample_1.wav"``.

        Returns:
            F | None: Matching frame, or ``None`` when no frame is found.

        Examples:
            >>> frame = dataset.get_by_label("sample_1.wav")
            >>> if frame:
            ...     print(frame.label)
        """
        warnings.warn(
            "FrameDataset.get_by_label() is deprecated since 0.2.0 and is planned "
            "for removal no earlier than 0.7.0; use get_all_by_label() to obtain "
            "all matches.",
            DeprecationWarning,
            stacklevel=2,
        )
        all_matches = self.get_all_by_label(label)
        if len(all_matches) > 0:
            return all_matches[0]
        return None

    def get_all_by_label(self, label: str) -> list[F]:
        """
        Get all frames matching the given label (filename).

        Args:
            label: str. The filename (label) to search for (e.g., 'sample_1.wav').

        Returns:
            list[F]: A list of frames matching the label.
                If none are found, returns an empty list.

        Notes:
            - Search is performed against the filename portion only (i.e. Path.name).
            - Each matched frame will be loaded (triggering lazy load) via `_ensure_loaded`.
        """
        matches: list[F] = []
        for i, lazy_frame in enumerate(self._lazy_frames):
            if lazy_frame.file_path.name == label:
                loaded = self._ensure_loaded(i)
                if loaded is not None:
                    matches.append(loaded)
        return matches

    @overload
    def __getitem__(self, key: int) -> F | None: ...

    @overload
    def __getitem__(self, key: str) -> list[F]: ...

    def __getitem__(self, key: int | str) -> F | None | list[F]:
        """
        Get the frame by index (int) or label (str).

        Args:
            key: int or str. Index (int) or filename/label (str).

        Returns:
            F | None or list[F]: If ``key`` is an int, returns the cached Frame or ``None`` when loading
                or transformation failed. If ``key`` is a str, returns all successfully
                loaded matching Frames; the list is empty when no match loads.

        Raises:
            IndexError: If an integer index is outside ``0 <= key < len(dataset)``. Negative
                indexing is not supported.
            TypeError: If ``key`` is neither an integer nor a string.

        Notes:
            A ``None`` result is cached as an attempted item and is not retried
            automatically. Exceptions are also logged. Frame creation may inspect a file
            header, but sample values remain Dask-lazy until a Frame materialization API
            is used.

        Examples:
            >>> frame = dataset[0]  # by index
            >>> frames = dataset["sample_1.wav"]  # list of matches by filename
        """
        if isinstance(key, int):
            return self._ensure_loaded(key)
        if isinstance(key, str):
            # pandas-like behaviour: return all matches for the label as a list
            return self.get_all_by_label(key)
        raise TypeError(f"Invalid key type: {type(key)}. Must be int or str.")

    @overload
    def apply(self, func: Callable[[F], F_out | None]) -> "FrameDataset[F_out]": ...

    @overload
    def apply(self, func: Callable[[F], Any | None]) -> "FrameDataset[Any]": ...

    def apply(self, func: Callable[[F], Any | None]) -> "FrameDataset[Any]":
        """Create a lazy transformed dataset without changing this dataset.

        The returned dataset has the same runtime dataset subtype. The callable runs
        once per item when that item is first accessed. Returning ``None`` or raising
        an exception represents a failed/filtered item as ``None``; exceptions are
        logged and do not abort access to other items.

        Discovered file metadata is deep-copied to the derived dataset and attached
        to every successfully transformed Frame. The metadata attached at discovery
        takes precedence over same-named keys returned by ``func``.
        """
        new_dataset = type(self)(
            folder_path=str(self.folder_path) if self.folder_path is not None else None,
            lazy_loading=True,
            source_dataset=self,
            transform=func,
            sampling_rate=self.sampling_rate,
            signal_length=self.signal_length,
            file_extensions=self.file_extensions,
            recursive=self._recursive,
        )
        return cast("FrameDataset[Any]", new_dataset)

    def save(self, output_folder: str, filename_prefix: str = "") -> None:
        """Unsupported: dataset-level persistence is not implemented.

        Saving individual Frames is supported through the Frame API. This method is
        retained only to fail explicitly and must not be used as a persistence path.

        Raises:
            NotImplementedError: Always raised because ``FrameDataset.save()`` is unsupported.
        """
        raise NotImplementedError("The save method is not currently implemented.")

    def sample(
        self,
        n: int | None = None,
        ratio: float | None = None,
        seed: int | None = None,
    ) -> "FrameDataset[F]":
        """Return a lazy random subset without loading Frames.

        When both ``n`` and ``ratio`` are omitted, the requested size is
        ``max(1, min(10, int(len(self) * 0.1)))`` and is then capped at
        ``len(self)``. An empty dataset therefore returns an empty subset. When
        ``ratio`` is provided, the requested size is
        ``max(1, int(len(self) * ratio))``; an explicit ``n`` takes precedence over
        ``ratio``. Explicit sizes are also clamped to the inclusive range from one
        to the dataset length for non-empty datasets.

        Sampling preserves file metadata and lazy Frame loading. ``seed`` makes the
        selected file indices reproducible without reseeding Python's global
        ``random`` state; without ``seed`` the global state is used.
        """
        rng = random.Random(seed) if seed is not None else random

        total = len(self._lazy_frames)
        if total == 0:
            return _SampledFrameDataset(self, [])

        # Determine sample size
        if n is None:
            if ratio is None:
                n = max(1, min(10, int(total * 0.1)))
            else:
                n = max(1, int(total * ratio))
        else:
            n = max(1, n)

        n = min(n, total)

        # Randomly select indices
        sampled_indices = sorted(rng.sample(range(total), n))

        return _SampledFrameDataset(self, sampled_indices)

    def select(self, **criteria: object) -> "FrameDataset[F]":
        """Select files by exact-match resolver metadata without loading frames."""
        known_keys = {key for lazy_frame in self._lazy_frames for key in lazy_frame.metadata}
        unknown_keys = set(criteria).difference(known_keys)
        if unknown_keys:
            names = ", ".join(sorted(unknown_keys))
            raise KeyError(f"Unknown file metadata key(s): {names}")
        selected_indices = [
            index
            for index, lazy_frame in enumerate(self._lazy_frames)
            if all(key in lazy_frame.metadata and lazy_frame.metadata[key] == value for key, value in criteria.items())
        ]
        if isinstance(self, _SubsetFrameDataset):
            return _SubsetFrameDataset(self, selected_indices)
        subset = _SubsetFrameDataset(self, selected_indices)
        return cast(
            "FrameDataset[F]",
            type(self)(
                folder_path=str(self.folder_path) if self.folder_path is not None else None,
                lazy_loading=True,
                source_dataset=subset,
                transform=lambda frame: frame,
                sampling_rate=self.sampling_rate,
                signal_length=self.signal_length,
                file_extensions=self.file_extensions,
                recursive=self._recursive,
            ),
        )

    def get_metadata(self) -> dict[str, Any]:
        """Return current dataset configuration and load-summary state.

        This call does not load any Frames. ``loaded_count`` counts items whose Frame
        load or transform has been attempted, including failed items cached as
        ``None``. ``has_transform`` reports whether this dataset has one lazy
        transform from a source dataset. The result is a summary, not a dataset
        processing history or Frame lineage.
        """
        actual_sr: int | float | None = self.sampling_rate
        frame_type_name = "Unknown"

        # Count loaded frames
        loaded_count = sum(1 for lazy_frame in self._lazy_frames if lazy_frame.is_loaded)

        # Get metadata from the first frame (if possible)
        first_frame: F | None = None
        if len(self._lazy_frames) > 0:
            try:
                if self._lazy_frames[0].is_loaded:
                    first_frame = self._lazy_frames[0].frame

                if first_frame:
                    actual_sr = getattr(first_frame, "sampling_rate", self.sampling_rate)
                    frame_type_name = type(first_frame).__name__
            except Exception as e:
                logger.warning(f"Error accessing the first frame during metadata retrieval: {e}")

        return {
            "folder_path": str(self.folder_path) if self.folder_path is not None else None,
            "file_count": len(self._lazy_frames),
            "loaded_count": loaded_count,
            "target_sampling_rate": self.sampling_rate,
            "actual_sampling_rate": actual_sr,
            "signal_length": self.signal_length,
            "file_extensions": self.file_extensions,
            "lazy_loading": self._lazy_loading,
            "recursive": self._recursive,
            "path_metadata": self._path_metadata,
            "frame_type": frame_type_name,
            "has_transform": self._transform is not None,
            "is_sampled": isinstance(self, _SampledFrameDataset),
        }


class _SubsetFrameDataset(FrameDataset[F]):
    """
    A class representing a subset of a dataset.
    Contains only the indices selected from the original dataset.
    """

    def __init__(
        self,
        original_dataset: "FrameDataset[F]",
        sampled_indices: list[int],
    ):
        """
        Initialize a sampled dataset.

        Args:
            original_dataset: The original dataset
            sampled_indices: List of selected indices
        """
        # Set the mapping before base initialization snapshots source metadata.
        self._original_dataset = original_dataset
        self._original_indices = sampled_indices
        try:
            super().__init__(
                folder_path=str(original_dataset.folder_path) if original_dataset.folder_path is not None else None,
                lazy_loading=True,
                sampling_rate=original_dataset.sampling_rate,
                signal_length=original_dataset.signal_length,
                file_extensions=original_dataset.file_extensions,
                recursive=original_dataset._recursive,
                source_dataset=original_dataset,
            )
        except IndexError as e:
            logger.error("Sampled indices are out of range for the original dataset")
            logger.error(f"  Original dataset file count: {len(original_dataset)}")
            logger.error(f"  Sampled indices: {sampled_indices}")
            raise IndexError(
                "Indices are out of range for the original dataset. Original dataset count: "
                f"{len(original_dataset)}, indices: {sampled_indices}"
            ) from e

    def _source_frames(self) -> Iterable[LazyFrame[F]]:
        """Snapshot only selected items, preserving their order and duplicates."""
        return (self._original_dataset._lazy_frames[index] for index in self._original_indices)

    def _load_file(self, file_path: Path) -> F | None:
        """This class does not load directly from files but from the original dataset."""
        raise NotImplementedError("_SampledFrameDataset does not load files directly.")

    def _ensure_loaded(self, index: int) -> F | None:
        """
        Load the frame corresponding to the index in the sampled dataset.
        Get the frame from the original dataset.
        """
        # Check index range
        if not (0 <= index < len(self._lazy_frames)):
            raise IndexError(f"Index {index} is out of range for the sampled dataset (0-{len(self._lazy_frames) - 1})")

        lazy_frame = self._lazy_frames[index]

        # Return from cache if already loaded
        if lazy_frame.is_loaded:
            return lazy_frame.frame

        # Index in the original dataset
        original_index = self._original_indices[index]

        try:
            # Get frame from the original dataset
            frame = self._original_dataset[original_index]

            # Update LazyFrame
            lazy_frame.frame = frame
            lazy_frame.is_loaded = True
            lazy_frame.load_attempted = True

            return frame

        except Exception as e:
            logger.error(
                f"Error loading frame in sampled dataset (index {index}, original index {original_index}): {e!s}"
            )
            lazy_frame.frame = None
            lazy_frame.is_loaded = True
            lazy_frame.load_attempted = True
            return None

    @overload
    def apply(self, func: Callable[[F], F_out | None]) -> "FrameDataset[F_out]": ...

    @overload
    def apply(self, func: Callable[[F], Any | None]) -> "FrameDataset[Any]": ...

    def apply(self, func: Callable[[F], Any | None]) -> "FrameDataset[Any]":
        """
        Apply a function to the entire sampled dataset.
        Added as a new transformation to the original dataset, maintaining sampling.
        """
        # Apply transformation to the original dataset
        transformed_dataset = self._original_dataset.apply(func)

        # Create a new sampled dataset with the same sampling indices
        return type(self)(transformed_dataset, self._original_indices)

    def _public_type_name(self) -> str:
        """Return the class name of the dataset that this subset was taken from."""
        return self._original_dataset._public_type_name()


class _SampledFrameDataset(_SubsetFrameDataset[F]):
    """A subset produced by :meth:`FrameDataset.sample`."""


class ChannelFrameDataset(FrameDataset[ChannelFrame]):
    """
    Dataset class for handling audio files as ChannelFrames in a folder.
    """

    def __init__(
        self,
        folder_path: str | None,
        sampling_rate: int | None = None,
        signal_length: int | None = None,
        file_extensions: list[str] | None = None,
        lazy_loading: bool = True,
        recursive: bool = False,
        source_dataset: "FrameDataset[Any] | None" = None,
        transform: Callable[[Any], ChannelFrame | None] | None = None,
        metadata_resolver: MetadataResolver | None = None,
        path_metadata: bool = False,
        *,
        dtype: npt.DTypeLike | None = None,
        _items: _InputItems | None = None,
    ):
        _file_extensions = file_extensions if file_extensions is not None else supported_formats()
        # Fixed at construction so every item, and every derived dataset, reads the same dtype.
        if dtype is None and isinstance(source_dataset, ChannelFrameDataset):
            self._dtype = source_dataset._dtype
        else:
            self._dtype = resolve_dtype(dtype)

        super().__init__(
            folder_path=folder_path,
            sampling_rate=sampling_rate,
            signal_length=signal_length,
            file_extensions=_file_extensions,
            lazy_loading=lazy_loading,
            recursive=recursive,
            source_dataset=source_dataset,
            transform=transform,
            metadata_resolver=metadata_resolver,
            path_metadata=path_metadata,
            _items=_items,
        )

    def _load_file(self, file_path: Path) -> ChannelFrame | None:
        """Load an audio file and return a ChannelFrame."""
        try:
            frame = ChannelFrame.from_file(file_path, dtype=self._dtype)
            if self.sampling_rate and frame.sampling_rate != self.sampling_rate:
                logger.info(
                    f"Resampling file {file_path.name} ({frame.sampling_rate} Hz) to "
                    f"dataset rate ({self.sampling_rate} Hz)."
                )
                frame = frame.resampling(target_sr=self.sampling_rate)
            return frame
        except Exception as e:
            logger.error(f"Failed to load or initialize file {file_path}: {e!s}")
            return None

    def select(self, **criteria: object) -> "ChannelFrameDataset":
        """Select files while preserving ChannelFrameDataset processing methods."""
        return cast(ChannelFrameDataset, super().select(**criteria))

    def resample(self, target_sr: int) -> "ChannelFrameDataset":
        """Resample all frames in the dataset."""

        def _resample_func(frame: ChannelFrame) -> ChannelFrame | None:
            if frame is None:
                return None
            try:
                return frame.resampling(target_sr=target_sr)
            except Exception as e:
                logger.warning(f"Resampling error (target_sr={target_sr}): {e}")
                return None

        new_dataset = self.apply(_resample_func)
        return cast(ChannelFrameDataset, new_dataset)

    def trim(
        self,
        start: TimeValue | None = None,
        end: TimeValue | None = None,
        *,
        reference: TimeReference = "local",
    ) -> "ChannelFrameDataset":
        """Trim all frames in the dataset with :meth:`ChannelFrame.trim`."""

        def _trim_func(frame: ChannelFrame) -> ChannelFrame | None:
            if frame is None:
                return None
            try:
                return frame.trim(start=start, end=end, reference=reference)
            except Exception as e:
                logger.warning(f"Trimming error (start={start}, end={end}): {e}")
                return None

        new_dataset = self.apply(_trim_func)
        return cast(ChannelFrameDataset, new_dataset)

    def normalize(self, **kwargs: Any) -> "ChannelFrameDataset":
        """Normalize all frames in the dataset."""

        def _normalize_func(frame: ChannelFrame) -> ChannelFrame | None:
            if frame is None:
                return None
            try:
                return frame.normalize(**kwargs)
            except Exception as e:
                logger.warning(f"Normalization error ({kwargs}): {e}")
                return None

        new_dataset = self.apply(_normalize_func)
        return cast(ChannelFrameDataset, new_dataset)

    def trigger(
        self,
        threshold: float,
        duration: float,
        pre: float = 0.0,
        channel: int | str = 0,
        slope: TriggerSlope = "rising",
        holdoff: float | None = None,
    ) -> "ChannelFrameDataset":
        """Cut out trigger events across every recording into one dataset of hits.

        Runs :meth:`ChannelFrame.trigger` with the same arguments on each
        recording, in dataset order, and returns one item per detected event.
        Unlike other dataset transforms this is not lazy per item: the number
        of hits is known only after detection, so this call loads every
        recording and computes its trigger channel. The segments themselves
        stay lazy time slices, as with :meth:`ChannelFrame.trigger`.

        Each hit carries the metadata of its source item plus
        ``trigger_index`` (the event ID within its recording, as in
        ``ChannelFrameSegments.event_ids``) and ``trigger_time`` (the event
        time in seconds from the start of that recording in this dataset), so
        ``select()`` can pick hits by recording attributes or by event. The
        Frame metadata, such as ``_source_file``, is kept as well.

        A recording that failed to load or transform (cached as ``None``)
        contributes no hits and is reported in one ``UserWarning``. Events
        that do not fit inside their recording are skipped as in
        :meth:`ChannelFrame.trigger`, and that warning names the recording. Errors raised by the
        trigger of a loaded recording, such as an unknown channel label, are
        not hidden and propagate after the failing item is logged.

        Args:
            threshold: Trigger level in the trigger channel's physical unit.
            duration: Segment length in seconds, including ``pre``.
            pre: Pre-trigger time in seconds kept before each event. Default
                is 0.0.
            channel: Index or label of the trigger channel. Default is 0.
            slope: ``"rising"`` (default) or ``"falling"``.
            holdoff: Minimum time in seconds between two triggers in one
                recording; ``None`` (default) uses ``duration - pre``.

        Returns:
            ChannelFrameDataset with one loaded item per hit, ordered by
                recording and then by event.

        Raises:
            ValueError: If the source item metadata already uses
                ``trigger_index`` or ``trigger_time``, or for invalid trigger
                arguments as in :meth:`ChannelFrame.trigger`.
            IndexError: If ``channel`` is an out-of-range index.
            KeyError: If ``channel`` is an unknown label.

        Examples:
            >>> import wandas as wd
            >>> hits = wd.from_table("runs.csv", path_column="audio").trigger(
            ...     10.0, duration=1.0, pre=0.01, channel="force"
            ... )
            >>> point_a = hits.select(point="A")
        """
        clashing = sorted(
            {key for lazy_frame in self._lazy_frames for key in lazy_frame.metadata}.intersection(
                _TRIGGER_METADATA_KEYS
            )
        )
        if clashing:
            raise ValueError(
                f"Item metadata already uses key(s) {', '.join(clashing)}, which trigger() sets for each hit; "
                "rename those metadata columns"
            )
        items: list[tuple[Path, Mapping[str, object]]] = []
        hits: list[ChannelFrame] = []
        failed: list[int] = []
        for index in _progress(range(len(self._lazy_frames)), desc="Triggering"):
            lazy_frame = self._lazy_frames[index]
            frame = self._ensure_loaded(index)
            if frame is None:
                failed.append(index)
                continue
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    segments = frame.trigger(
                        threshold, duration, pre=pre, channel=channel, slope=slope, holdoff=holdoff
                    )
            except Exception as e:
                logger.error(f"Trigger failed for index {index} ({lazy_frame.file_path}): {e!s}")
                raise
            for caught_warning in caught:
                # Name the recording, since several recordings can skip events.
                warnings.warn(
                    f"Recording index {index} ({lazy_frame.file_path}): {caught_warning.message}",
                    caught_warning.category,
                    stacklevel=2,
                )
            for event_id, event_time, segment in zip(
                segments.event_ids.tolist(), segments.trigger_times.tolist(), segments, strict=True
            ):
                metadata = {**lazy_frame.metadata, "trigger_index": event_id, "trigger_time": event_time}
                items.append((lazy_frame.file_path, metadata))
                hits.append(segment)
        if failed:
            warnings.warn(
                f"Skipped {len(failed)} recording(s) that failed to load or transform: indices {failed}",
                UserWarning,
                stacklevel=2,
            )
        result = ChannelFrameDataset(
            folder_path=None,
            sampling_rate=self.sampling_rate,
            file_extensions=self.file_extensions,
            dtype=self._dtype,
            _items=items,
        )
        result.folder_path = self.folder_path
        for lazy_frame, hit in zip(result._lazy_frames, hits, strict=True):
            lazy_frame.frame = self._attach_metadata(hit, lazy_frame.metadata)
            lazy_frame.is_loaded = True
            lazy_frame.load_attempted = True
        return result

    def average_spectrum(
        self,
        n_fft: int = 2048,
        hop_length: int | None = None,
        win_length: int | None = None,
        window: str = "hann",
    ) -> SpectralFrame:
        """Average the spectra of every recording into one spectrum, by power.

        Each recording is analysed with :meth:`ChannelFrame.welch` and the
        squared amplitudes are averaged across the recordings, frequency by
        frequency and channel by channel: ``sqrt(mean(amplitude ** 2))``.
        Averaging the amplitudes or the decibel values instead reads lower
        whenever the recordings differ in level.

        Every recording has the same weight, whatever its length, and a
        recording listed twice counts twice. This call opens every recording;
        the samples are read and transformed only when the result is computed.

        Args:
            n_fft: Number of FFT points. Default is 2048.
            hop_length: Number of samples between segments. Default is
                ``win_length // 4``.
            win_length: Window length. Default is ``n_fft``.
            window: Window type. Default is ``"hann"``.

        Returns:
            A lazy SpectralFrame in the same peak-amplitude scale as
                :meth:`ChannelFrame.welch`. It keeps the metadata entries that
                every recording shares. It cannot be extracted as a Recipe,
                because a Recipe has a fixed number of inputs.

        Raises:
            ValueError: If the dataset is empty, a recording failed to load or
                transform, a recording is shorter than the window, or the
                recordings differ in sampling rate, channel
                labels, units, dB references or level kinds.

        Examples:
            >>> import wandas as wd
            >>> runs = wd.from_table("runs.csv", path_column="audio")
            >>> before = runs.select(condition="before").average_spectrum()
            >>> after = runs.select(condition="after").average_spectrum()
        """
        frames = [self._ensure_loaded(index) for index in _progress(range(len(self._lazy_frames)), desc="Opening")]
        failed = [str(self._lazy_frames[index].file_path) for index, frame in enumerate(frames) if frame is None]
        if failed:
            raise ValueError(
                "Cannot average the spectra: some recordings failed to load or transform\n"
                f"  Got: {len(failed)} of {len(frames)} failed: {', '.join(failed)}\n"
                "Fix these files or build the dataset without them, so the average covers what you expect."
            )
        names = [str(lazy_frame.file_path) for lazy_frame in self._lazy_frames]
        window_samples = n_fft if win_length is None else win_length
        spectra: list[SpectralFrame] = []
        for frame, name in zip(cast("list[ChannelFrame]", frames), names, strict=True):
            if frame.n_samples < window_samples:
                # welch() would analyse it with a shorter window, so its frequency resolution would differ.
                raise ValueError(
                    "Cannot average the spectra: a recording is shorter than the analysis window\n"
                    f"  Got: {frame.n_samples} samples in {name}\n"
                    f"  Expected: at least {window_samples} samples\n"
                    "Use a smaller n_fft (or win_length) or build the dataset without it."
                )
            spectra.append(frame.welch(n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=window))
        return _power_average(spectra, names=names)

    def stft(
        self,
        n_fft: int = 2048,
        hop_length: int | None = None,
        win_length: int | None = None,
        window: str = "hann",
        *,
        allow_sparse: bool = False,
        detrend: Literal["constant", "linear"] | None = None,
    ) -> "SpectrogramFrameDataset":
        """Apply lazy STFT to all frames, optionally allowing gaps between windows.

        `allow_sparse` and `detrend` are forwarded to each ChannelFrame.
        Invalid values raise TypeError or ValueError before item loading. Per-item
        analysis failures retain the dataset's cached None behavior.
        """
        from wandas.processing.spectral import validate_stft_recipe_params

        validate_stft_recipe_params({"allow_sparse": allow_sparse, "detrend": detrend})

        def _stft_func(frame: ChannelFrame) -> SpectrogramFrame | None:
            if frame is None:
                return None
            try:
                return frame.stft(
                    n_fft=n_fft,
                    hop_length=hop_length,
                    win_length=win_length,
                    window=window,
                    allow_sparse=allow_sparse,
                    detrend=detrend,
                )
            except Exception as e:
                logger.warning(f"STFT error (n_fft={n_fft}, hop={hop_length}): {e}")
                return None

        new_dataset = SpectrogramFrameDataset(
            folder_path=str(self.folder_path) if self.folder_path is not None else None,
            lazy_loading=True,
            source_dataset=self,
            transform=_stft_func,
            sampling_rate=self.sampling_rate,
        )
        return new_dataset

    @classmethod
    def from_files(
        cls,
        paths: Iterable[str | Path],
        *,
        base_dir: str | Path | None = None,
        dtype: npt.DTypeLike | None = None,
    ) -> "ChannelFrameDataset":
        """Create a lazy dataset from a finite collection of local paths.

        Input order and duplicate paths are preserved without directory discovery.
        Relative paths are fixed against ``base_dir`` or the construction-time
        working directory. No source existence check, header read, or PCM read
        occurs during construction. Each item has its own Frame/failure cache.
        Missing or broken sources return a cached ``None`` on item access; deferred
        sample-read errors still raise when the returned Frame is materialized.
        For sampled-signal CSV sources, metadata inspection parses the complete
        table on item access to infer shape/rate; failures then cache ``None``.
        Its Dask sample graph parses the CSV again during materialization.
        Keep source files available until that deferred computation completes.

        Args:
            paths: Finite iterable of local strings or Paths, not a single path.
            base_dir: Relative source path base; defaults to the current directory.
            dtype: ``"float32"`` or ``"float64"`` for the samples of every item.
                ``None`` uses :func:`wandas.get_default_dtype` at construction.

        Returns:
            ChannelFrameDataset with one item per supplied path and no folder origin.

        Raises:
            TypeError: Input is not a path collection or contains unsupported values.
            ValueError: A path is empty, contains null characters, or is a URL.

        Examples:
            >>> dataset = ChannelFrameDataset.from_files(["a.wav", "../other/a.wav"])
            >>> len(dataset)
            2
        """
        return cls(folder_path=None, dtype=dtype, _items=_file_items(paths, base_dir))

    @classmethod
    def from_table(
        cls,
        table: "pd.DataFrame | str | Path",
        *,
        path_column: str,
        base_dir: str | Path | None = None,
        metadata_columns: Sequence[str] | None = None,
        dtype: npt.DTypeLike | None = None,
    ) -> "ChannelFrameDataset":
        """Create a lazy dataset from a DataFrame or UTF-8 comma-separated catalog.

        Each row is an independent observation, including repeated source paths.
        Input order is preserved; DataFrame index values are not implicit IDs.
        The explicitly selected path column supplies local audio paths. CSV source
        paths default to the catalog's parent; DataFrame paths default to the
        construction-time working directory. ``base_dir`` overrides only the audio
        path base, not the CSV catalog location. Paths remain fixed after cwd changes.

        CSV metadata stays string-valued, including empty strings and numeric-looking
        identifiers. DataFrame string, real numeric, and boolean scalars retain their
        basic types; NumPy scalars become Python scalars (floating values use
        Python float precision/range) and missing values become
        ``None``. Datetimes, complex/object values, and infinities require explicit
        conversion or exclusion. This restriction does not apply to general Frame
        metadata. Selected metadata is snapshotted and retained through transforms.

        Construction and selection do not open audio files. Invalid schema or path
        cells fail at construction; missing/broken audio remains in the dataset and
        fails on access under the existing cached ``None`` contract. Later Dask read
        failures raise at materialization. Sampled-signal CSV sources are an
        exception to header-only inspection: item access parses the full signal
        table for shape/rate, then its Dask sample graph parses it again later.
        A failure in the first parse is cached as ``None`` on access.
        Keep files available until computation finishes; this API does not manage
        their lifetime or verify their contents.

        Args:
            table: pandas DataFrame or local UTF-8/BOM comma-separated CSV catalog.
            path_column: Required audio-location column; never inferred.
            base_dir: Optional base for relative audio paths.
            metadata_columns: Columns to attach; defaults to all except path_column.
            dtype: ``"float32"`` or ``"float64"`` for the samples of every item.
                ``None`` uses :func:`wandas.get_default_dtype` at construction.

        Returns:
            ChannelFrameDataset with one independently cached item per row.

        Raises:
            TypeError: Unsupported table, path cell, or selected metadata value.
            ValueError: Invalid columns, reserved _source_file metadata, malformed
                CSV rows, empty paths, URLs, or non-finite metadata.
            OSError: The CSV catalog cannot be read.
            UnicodeError: The CSV catalog is not valid UTF-8.

        Examples:
            >>> import pandas as pd
            >>> table = pd.DataFrame({"audio": ["a.wav", "a.wav"], "trial": [1, 2]})
            >>> dataset = ChannelFrameDataset.from_table(table, path_column="audio")
            >>> len(dataset.select(trial=2))
            1
        """
        return cls(
            folder_path=None,
            dtype=dtype,
            _items=_table_items(table, path_column, base_dir, metadata_columns),
        )

    @classmethod
    def from_folder(
        cls,
        folder_path: str,
        sampling_rate: int | None = None,
        file_extensions: list[str] | None = None,
        recursive: bool = False,
        lazy_loading: bool = True,
        metadata_resolver: MetadataResolver | None = None,
        path_metadata: bool = False,
        *,
        dtype: npt.DTypeLike | None = None,
    ) -> "ChannelFrameDataset":
        """Create a dataset, optionally inferring metadata from parent paths.

        ``dtype`` (``"float32"`` or ``"float64"``) applies to every item; ``None``
        uses :func:`wandas.get_default_dtype` at construction.
        """
        extensions = file_extensions if file_extensions is not None else supported_formats()

        return cls(
            folder_path,
            sampling_rate=sampling_rate,
            file_extensions=extensions,
            lazy_loading=lazy_loading,
            recursive=recursive,
            metadata_resolver=metadata_resolver,
            path_metadata=path_metadata,
            dtype=dtype,
        )


class SpectrogramFrameDataset(FrameDataset[SpectrogramFrame]):
    """
    Dataset class for handling spectrogram data as SpectrogramFrames.
    Expected to be generated mainly as a result of ChannelFrameDataset.stft().
    """

    def __init__(
        self,
        folder_path: str | None,
        sampling_rate: int | None = None,
        signal_length: int | None = None,
        file_extensions: list[str] | None = None,
        lazy_loading: bool = True,
        recursive: bool = False,
        source_dataset: "FrameDataset[Any] | None" = None,
        transform: Callable[[Any], SpectrogramFrame | None] | None = None,
    ):
        super().__init__(
            folder_path=folder_path,
            sampling_rate=sampling_rate,
            signal_length=signal_length,
            file_extensions=file_extensions,
            lazy_loading=lazy_loading,
            recursive=recursive,
            source_dataset=source_dataset,
            transform=transform,
        )

    def _load_file(self, file_path: Path) -> SpectrogramFrame | None:
        """Direct loading from files is not currently supported."""
        logger.warning(
            "No method defined for directly loading SpectrogramFrames. Normally "
            "created from ChannelFrameDataset.stft()."
        )
        raise NotImplementedError("No method defined for directly loading SpectrogramFrames")

    def plot(self, index: int, **kwargs: Any) -> None:
        """Plot the spectrogram at the specified index."""
        try:
            frame = self._ensure_loaded(index)

            if frame is None:
                logger.warning(f"Cannot plot index {index} as it failed to load/transform.")
                return

            plot_method = getattr(frame, "plot", None)
            if callable(plot_method):
                plot_method(**kwargs)
            else:
                logger.warning(
                    f"Frame (index {index}, type {type(frame).__name__}) does not have a plot method implemented."
                )
        except Exception as e:
            logger.error(f"An error occurred while plotting index {index}: {e}")
