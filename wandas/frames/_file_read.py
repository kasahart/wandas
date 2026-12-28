"""A pending read of a time range of an audio file, which a time selection can narrow."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import dask
import dask.array as da
import numpy as np
from dask.array.core import Array as DaArray

from wandas.io.readers import DownloadedTemporaryFile, FileReader, SoundFileReader
from wandas.utils.types import NDArrayReal

logger = logging.getLogger(__name__)

# Encodings where every sample stands alone, or the codec is lossless and seeks to the sample, so a
# range decodes to the same values as the whole file. Lossy codecs such as MP3 depend on earlier frames.
_SEEKABLE_SUBTYPES = frozenset({"PCM_S8", "PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE", "ULAW", "ALAW"})


def decodes_ranges_exactly(reader: FileReader, info: dict[str, Any]) -> bool:
    """Return whether reading a range gives exactly the samples of a whole read, at a lower cost."""
    return type(reader) is SoundFileReader and info.get("subtype") in _SEEKABLE_SUBTYPES


@dataclass(frozen=True)
class FileRead:
    """The arguments of one ``FileReader.get_data`` call.

    ``owner`` keeps a streamed download alive until the read has run.
    """

    reader: FileReader
    source: Any
    channels: tuple[int, ...]
    start: int
    frames: int
    dtype: np.dtype[Any]
    options: dict[str, Any] = field(default_factory=dict)
    owner: DownloadedTemporaryFile | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the result, channels first."""
        return len(self.channels), self.frames

    def select(self, rows: Sequence[int], start: int = 0, stop: int | None = None) -> FileRead:
        """Return the read of the given rows and sample range of this read's result."""
        stop = self.frames if stop is None else stop
        return replace(
            self,
            channels=tuple(self.channels[row] for row in rows),
            start=self.start + start,
            frames=max(stop - start, 0),
        )

    def decode(self) -> NDArrayReal:
        """Decode the samples. Dask calls this when the graph runs."""
        logger.debug(">>> EXECUTING DELAYED LOAD <<<")
        out = self.reader.get_data(self.source, list(self.channels), self.start, self.frames, **self.options)
        if not isinstance(out, np.ndarray):
            raise ValueError("Unexpected data type after reading file")
        if out.shape != self.shape:
            raise ValueError(
                f"Reader returned an unexpected channel-first shape\n  Got: {out.shape}\n  Expected: {self.shape}"
            )
        if not np.issubdtype(out.dtype, np.number) or np.issubdtype(out.dtype, np.complexfloating):
            raise TypeError("Readers must return a real channel-first numeric array")
        return np.asarray(out, dtype=self.dtype)

    def to_dask(self) -> DaArray:
        """Return the result as a lazy array with one chunk per channel, decoded in one task."""
        delayed = dask.delayed(self.decode)()
        return da.from_delayed(delayed, shape=self.shape, dtype=self.dtype).rechunk((1, -1))
