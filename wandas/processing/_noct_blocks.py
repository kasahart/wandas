"""MoSQITo's ``noct_spectrum`` on a recording that is read block by block.

Each band is what MoSQITo's ``_n_oct_time_filter`` computes: ``scipy.signal.decimate`` when the band lies far
below the sampling rate, then a Butterworth band-pass that runs once from start to end, then the RMS. The
band-pass carries its state to the next block. ``decimate`` runs its filter forwards and backwards; the backward
pass over a block starts far enough after it that where it started has died away.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy

from wandas.processing._blocks import SampleBlocks, iter_blocks
from wandas.utils.types import NDArrayReal

# Share of the state at the start of the backward pass that may be left in a result.
_SETTLED = 1e-20
# Up to this factor, float32 levels from blocks and from the whole recording agree within 1e-4 dB.
_MAX_FLOAT32_FACTOR = 20


def _decimation_factor(center: float, sampling_rate: float) -> int:
    """Return the factor MoSQITo decimates by before filtering the band, 1 for none."""
    if center >= sampling_rate / 200:
        return 1
    factor = 2
    while center < sampling_rate / factor / 200:
        factor += 1
    return factor


def _anti_alias_sos(factor: int, dtype: np.dtype[Any]) -> NDArrayReal:
    """Return the filter of ``scipy.signal.decimate``, which SciPy rounds to the dtype of the samples."""
    return np.asarray(scipy.signal.cheby1(8, 0.05, 0.8 / factor, output="sos"), dtype=dtype)


def _settling_samples(sos: NDArrayReal) -> int | None:
    """Return after how many samples the filter has forgotten its state, or None if it never does."""
    radius = max(float(np.abs(np.roots(section[3:].astype(np.float64))).max()) for section in sos)
    return math.ceil(math.log(_SETTLED) / math.log(radius)) if radius < 1 else None


def decimates_as_whole(centers: Sequence[float], sampling_rate: float, dtype: np.dtype[Any]) -> bool:
    """Return whether decimating in blocks gives the levels of decimating the whole recording.

    Float64 samples agree within 1e-10 dB. SciPy decimates float32 samples in float32, where the rounding errors of
    a backward pass depend on where it started, and they grow with the factor.
    """
    factors = {_decimation_factor(center, sampling_rate) for center in centers} - {1}
    if dtype == np.float32 and max(factors, default=1) > _MAX_FLOAT32_FACTOR:
        return False
    return all(_settling_samples(_anti_alias_sos(factor, dtype)) for factor in factors)


class _Decimator:
    """``scipy.signal.decimate(x, factor)`` on consecutive blocks of ``x``."""

    def __init__(self, factor: int, dtype: np.dtype[Any]) -> None:
        self._factor = factor
        self._sos = _anti_alias_sos(factor, dtype)
        settling = _settling_samples(self._sos)
        assert settling is not None
        self._settling = settling
        self._rest = scipy.signal.sosfilt_zi(self._sos)[:, np.newaxis, :]
        # sosfiltfilt extends both ends by an odd reflection of this many samples.
        n_taps = 2 * len(self._sos) + 1 - min((self._sos[:, 2] == 0).sum(), (self._sos[:, 5] == 0).sum())
        self._edge = 3 * int(n_taps)
        self._state: NDArrayReal | None = None
        self._last: NDArrayReal | None = None  # The latest input samples, for the reflection at the end.
        self._forward: NDArrayReal | None = None  # Forward-filtered samples whose backward pass is still open.
        self._next_kept = 0  # Index in _forward of the next sample that decimation keeps.

    def push(self, block: NDArrayReal) -> NDArrayReal:
        """Take the next block and return the decimated samples that are settled."""
        if self._last is None:
            # The first block is longer than the edge: see block_samples().
            first = block[:, :1]
            extension = 2 * first - block[:, self._edge : 0 : -1]
            self._state = self._rest * extension[:, :1]
            _, self._state = scipy.signal.sosfilt(self._sos, extension, zi=self._state)
            self._last = block[:, :0]
            self._forward = block[:, :0]
        assert self._forward is not None
        filtered, self._state = scipy.signal.sosfilt(self._sos, block, zi=self._state)
        self._last = np.concatenate([self._last, block[:, -self._edge - 1 :]], axis=1)[:, -self._edge - 1 :]
        self._forward = np.concatenate([self._forward, filtered], axis=1)
        return self._emit(self._forward.shape[1] - self._settling, np.zeros_like(self._state))

    def finish(self) -> NDArrayReal:
        """Return the remaining decimated samples."""
        assert self._last is not None and self._forward is not None
        extension = 2 * self._last[:, -1:] - self._last[:, -2::-1]
        filtered, _ = scipy.signal.sosfilt(self._sos, extension, zi=self._state)
        n_open = self._forward.shape[1]
        self._forward = np.concatenate([self._forward, filtered], axis=1)
        return self._emit(n_open, self._rest * filtered[:, -1:])

    def _emit(self, n_settled: int, backward_state: NDArrayReal) -> NDArrayReal:
        """Filter the open samples backwards and return the kept ones among the first ``n_settled``."""
        assert self._forward is not None
        if n_settled <= self._next_kept:
            return self._forward[:, :0]
        backward, _ = scipy.signal.sosfilt(self._sos, self._forward[:, ::-1], zi=backward_state)
        kept: NDArrayReal = backward[:, ::-1][:, self._next_kept : n_settled : self._factor]
        self._next_kept += kept.shape[1] * self._factor - n_settled
        self._forward = self._forward[:, n_settled:]
        return kept


class _BandEnergy:
    """Energy of consecutive blocks after the band-pass of one band."""

    def __init__(self, center: float, edge_ratio: float, sampling_rate: float, n_channels: int) -> None:
        normalized = center / (sampling_rate / 2)
        edges = (normalized / edge_ratio, normalized * edge_ratio)
        self._sos = scipy.signal.butter(3, edges, "bandpass", output="sos")
        self._state = np.zeros((len(self._sos), n_channels, 2))
        self._energy = np.zeros(n_channels)
        self._n_samples = 0

    def push(self, block: NDArrayReal) -> None:
        if block.shape[-1] == 0:
            return  # The decimator had no settled samples yet, and SciPy takes no empty block.
        filtered, self._state = scipy.signal.sosfilt(self._sos, block, zi=self._state)
        self._energy += np.sum(filtered**2, axis=-1)
        self._n_samples += block.shape[-1]

    def rms(self) -> NDArrayReal:
        return np.asarray(np.sqrt(self._energy / self._n_samples))


def noct_rms_of_blocks(
    source: SampleBlocks, sampling_rate: float, centers: Sequence[float], edge_ratio: float
) -> NDArrayReal:
    """Return the RMS of each band, shaped ``(channels, bands)``."""
    factors = [_decimation_factor(center, sampling_rate) for center in centers]
    bands = [
        _BandEnergy(center, edge_ratio, sampling_rate / factor, source.shape[0])
        for center, factor in zip(centers, factors, strict=True)
    ]
    # Bands with the same factor share the decimated samples.
    decimators = {factor: _Decimator(factor, source.dtype) for factor in set(factors) - {1}}

    def feed(factor: int, samples: NDArrayReal) -> None:
        for band, band_factor in zip(bands, factors, strict=True):
            if band_factor == factor:
                band.push(samples)

    for block in iter_blocks(source):
        if 1 in factors:
            feed(1, block)
        for factor, decimator in decimators.items():
            feed(factor, decimator.push(block))
    for factor, decimator in decimators.items():
        feed(factor, decimator.finish())
    return np.stack([band.rms() for band in bands], axis=1)
