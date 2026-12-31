"""Samples handed over in consecutive time blocks, so that a reduction of a long recording needs one block at a time.

A kernel that takes blocks gives the values of the same kernel on the whole recording. It never defines a
second algorithm: filters that run once from start to end carry their state to the next block, and averages
add up. Filters that also run backwards do not qualify.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import Any, Protocol

import numpy as np
import scipy

from wandas.utils.types import NDArrayReal

# Samples of all channels in one block: 8 MiB in float64, 22 s of one channel at 48 kHz.
_BLOCK_ELEMENTS = 2**20
_MIN_BLOCK_SAMPLES = 2**14


class SampleBlocks(Protocol):
    """Channel-first samples that can be read from start to end in blocks, as often as needed."""

    @property
    def shape(self) -> tuple[int, int]:
        """Channels and samples of the whole recording."""
        ...

    @property
    def dtype(self) -> np.dtype[Any]:
        """Dtype of every block."""
        ...

    def select(self, rows: Sequence[int]) -> SampleBlocks:
        """Return the given channels."""
        ...

    def blocks(self, block_samples: int) -> Iterator[NDArrayReal]:
        """Yield consecutive blocks of ``block_samples`` samples; the last one can be shorter."""
        ...


def block_samples(n_channels: int) -> int:
    """Return the block length in samples for a channel count."""
    return max(_MIN_BLOCK_SAMPLES, _BLOCK_ELEMENTS // max(n_channels, 1))


def is_long(source: SampleBlocks) -> bool:
    """Return whether ``source`` has more than one block. A shorter recording is read at once."""
    return source.shape[1] > block_samples(source.shape[0])


def iter_blocks(source: SampleBlocks) -> Iterator[NDArrayReal]:
    """Yield the blocks of ``source`` in the default length."""
    return source.blocks(block_samples(source.shape[0]))


def iter_ranges(blocks: Iterable[NDArrayReal], ranges: Iterable[tuple[int, int]]) -> Iterator[NDArrayReal]:
    """Yield the samples of each ``(start, stop)`` range. Starts and stops must increase; ranges can overlap."""
    iterator = iter(blocks)
    held: list[NDArrayReal] = []
    held_start = held_stop = 0
    for start, stop in ranges:
        while held_stop < stop:
            block = next(iterator)
            held.append(block)
            held_stop += block.shape[-1]
            while held and held_start + held[0].shape[-1] <= start:
                held_start += held.pop(0).shape[-1]
        joined = held[0] if len(held) == 1 else np.concatenate(held, axis=-1)
        held, held_start = [joined[..., start - held_start :]], start
        yield held[0][..., : stop - start]


def sosfilt_blocks(sos: NDArrayReal, blocks: Iterable[NDArrayReal]) -> Iterator[NDArrayReal]:
    """Yield ``sosfilt(sos, whole)`` block by block, carrying the filter state. The samples are identical."""
    state: NDArrayReal | None = None
    for block in blocks:
        if state is None:
            state = np.zeros((sos.shape[0], *block.shape[:-1], 2))
        filtered, state = scipy.signal.sosfilt(sos, block, zi=state)
        yield filtered


def rms_of_blocks(source: SampleBlocks) -> NDArrayReal:
    """Return the RMS of each channel, in the dtype of the samples."""
    total = np.zeros(source.shape[0], dtype=np.float64)
    for block in iter_blocks(source):
        total += np.sum(block**2, axis=-1, dtype=np.float64)
    return np.asarray(np.sqrt(total / source.shape[1]), dtype=source.dtype)
