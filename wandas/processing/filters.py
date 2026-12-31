import logging
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np
import scipy
import scipy.integrate
from numpy.typing import ArrayLike

from wandas.processing._blocks import sosfilt_blocks
from wandas.processing.base import (
    AudioOperation,
    ChannelIndependentAudioOperation,
    _register_module_operations,
    precision_real_dtype,
)
from wandas.processing.weighting import A_weight, _apply_weighting, _weighting_sos
from wandas.utils.types import NDArrayReal

logger = logging.getLogger(__name__)


def _validate_cutoff(cutoff: float, sampling_rate: float, label: str = "Cutoff") -> None:
    """Validate a single cutoff frequency against the Nyquist limit.

    Args:
        cutoff: float. Cutoff frequency in Hz.
        sampling_rate: float. Sampling rate in Hz.
        label: str. Human-readable name for error messages (e.g. "Lower cutoff").

    Raises:
        ValueError: If cutoff is not in the open interval (0, Nyquist).
    """
    nyquist = sampling_rate / 2
    if cutoff <= 0 or cutoff >= nyquist:
        raise ValueError(
            f"{label} frequency out of valid range\n"
            f"  Got: {cutoff} Hz\n"
            f"  Valid range: 0 < cutoff < {nyquist} Hz (Nyquist frequency)\n"
            f"The Nyquist frequency is half the sampling rate\n"
            f"  ({sampling_rate} Hz).\n"
            f"Filters cannot work above this limit due to aliasing.\n"
            f"Solutions:\n"
            f"  - Use a cutoff frequency below {nyquist} Hz\n"
            f"  - Or resample above {cutoff * 2} Hz first\n"
            f"    using resampling()"
        )


class _ButterworthFilter(ChannelIndependentAudioOperation[NDArrayReal, NDArrayReal]):
    """Shared base for the zero-phase Butterworth filters.

    It takes a single cutoff (high-pass/low-pass); the filters of a band replace the cutoff with two.
    """

    _btype: str  # SciPy filter type — set by subclasses
    _display: str  # set by subclasses
    _sos: NDArrayReal

    def __init__(self, sampling_rate: float, cutoff: float, order: int = 4):
        super().__init__(sampling_rate, cutoff=cutoff, order=order)

    @property
    def cutoff(self) -> float:
        """Cutoff frequency captured at operation construction time."""
        return self._config_value("cutoff")

    @property
    def order(self) -> int:
        """Filter order captured at operation construction time."""
        return self._config_value("order")

    def validate_params(self) -> None:
        _validate_cutoff(self.cutoff, self.sampling_rate, "Cutoff")

    def _normalized_cutoff(self) -> float | list[float]:
        return self.cutoff / (0.5 * self.sampling_rate)

    def _setup_processor(self) -> None:
        self._sos = scipy.signal.butter(self.order, self._normalized_cutoff(), btype=self._btype, output="sos")
        logger.debug(f"{self._display} filter sections calculated: sos={self._sos}")

    def _transfer_function(self) -> tuple[NDArrayReal, NDArrayReal]:
        # Designed directly so the coefficients keep their minimal length
        # (sos2tf would carry the zero padding of an odd-order section).
        b, a = scipy.signal.butter(self.order, self._normalized_cutoff(), btype=self._btype)
        return b, a

    @property
    def sos(self) -> NDArrayReal:
        """Return a defensive copy of the second-order sections used for filtering."""
        return self._sos.copy()

    def magnitude_response(self, frequencies: ArrayLike) -> NDArrayReal:
        """Return the gain this filter applies at the given frequencies.

        The filter runs forward and backward over :attr:`sos`, so the gain is that of
        both passes: 0.5 (-6.02 dB) at a cutoff, not the 0.707 (-3.01 dB) of one pass.
        It is the gain of a steady tone; at the ends of a recording the two passes
        also leave transients.

        Args:
            frequencies: Frequencies in Hz, each from 0 to the Nyquist frequency.

        Returns:
            Linear amplitude gain (1 = unchanged, 0 = removed) in float64, one value per
            frequency, in the shape of ``frequencies``. In decibels:
            ``wandas.utils.util.amplitude_to_db(gain, ref=1.0)``.

        Raises:
            ValueError: If a frequency is negative, above the Nyquist frequency or not finite.

        Examples:
            >>> operation = LowPassFilter(48_000, cutoff=1_000)
            >>> gain = operation.magnitude_response([100, 1_000])  # about 1 and 0.5
        """
        requested = np.asarray(frequencies, dtype=np.float64)
        nyquist = self.sampling_rate / 2
        outside = ~((requested >= 0) & (requested <= nyquist))
        if outside.any():
            raise ValueError(
                f"Frequency out of valid range\n"
                f"  Got: {requested[outside].flat[0]} Hz\n"
                f"  Valid range: 0 <= frequency <= {nyquist} Hz (Nyquist frequency)\n"
                f"A digital filter has no response of its own above half the sampling rate.\n"
                f"Pass frequencies within this range"
            )
        _, one_pass = scipy.signal.freqz_sos(self._sos, worN=requested.ravel(), fs=self.sampling_rate)
        gain: NDArrayReal = np.asarray(np.square(np.abs(one_pass)).reshape(requested.shape))
        return gain

    @property
    def b(self) -> NDArrayReal:
        """Return the numerator of the equivalent transfer function.

        Filtering uses :attr:`sos`; the expanded polynomial can be numerically
        inaccurate for high orders or low normalized cutoffs.
        """
        return self._transfer_function()[0]

    @property
    def a(self) -> NDArrayReal:
        """Return the denominator of the equivalent transfer function.

        Filtering uses :attr:`sos`; the expanded polynomial can be numerically
        inaccurate for high orders or low normalized cutoffs.
        """
        return self._transfer_function()[1]

    _keeps_input_precision = True

    def calculate_output_dtype(self, input_dtype: np.dtype[Any], *input_dtypes: np.dtype[Any]) -> np.dtype[Any]:
        return precision_real_dtype(input_dtype)

    def _process(self, x: NDArrayReal) -> NDArrayReal:
        logger.debug(f"Applying {self._display} filter to array with shape: {x.shape}")
        result: NDArrayReal = scipy.signal.sosfiltfilt(self._sos, x, axis=-1)
        logger.debug(f"Filter applied, returning result with shape: {result.shape}")
        return result


class HighPassFilter(_ButterworthFilter):
    """High-pass filter operation

    ``magnitude_response(frequencies)`` returns the gain it applies, forward and
    backward passes together: 0.5 (-6.02 dB) at a cutoff.
    """

    name = "highpass_filter"
    _btype = "high"
    _display = "hpf"


class LowPassFilter(_ButterworthFilter):
    """Low-pass filter operation

    ``magnitude_response(frequencies)`` returns the gain it applies, forward and
    backward passes together: 0.5 (-6.02 dB) at a cutoff.
    """

    name = "lowpass_filter"
    _btype = "low"
    _display = "lpf"


class _TwoCutoffButterworthFilter(_ButterworthFilter):
    """Shared base for the Butterworth filters of a band (band-pass/band-stop)."""

    _kind: str  # "bandpass" or "bandstop" — names the filter in error messages
    _band_effect: str  # what the filter does to the frequencies between the cutoffs

    def __init__(
        self,
        sampling_rate: float,
        low_cutoff: float,
        high_cutoff: float,
        order: int = 4,
    ):
        """
        Initialize the filter of a band

        Args:
            sampling_rate: float. Sampling rate (Hz)
            low_cutoff: float. Lower cutoff frequency (Hz). Must be between 0 and Nyquist frequency.
            high_cutoff: float. Higher cutoff frequency (Hz). Must be between 0 and Nyquist frequency
                and greater than low_cutoff.
            order: int, optional. Order of the Butterworth prototype, default is 4.
                The resulting filter has order ``2 * order``, and because it
                is applied forward and backward the magnitude response is squared.

        Raises:
            ValueError: If either cutoff frequency is not within valid range (0 < cutoff < Nyquist),
                or if low_cutoff >= high_cutoff
        """
        # Skip single-cutoff _ButterworthFilter.__init__
        AudioOperation.__init__(self, sampling_rate, low_cutoff=low_cutoff, high_cutoff=high_cutoff, order=order)

    @property
    def low_cutoff(self) -> float:
        """Lower cutoff frequency captured at operation construction time."""
        return self._config_value("low_cutoff")

    @property
    def high_cutoff(self) -> float:
        """Higher cutoff frequency captured at operation construction time."""
        return self._config_value("high_cutoff")

    def validate_params(self) -> None:
        """Validate parameters"""
        low_cutoff = self.low_cutoff
        high_cutoff = self.high_cutoff
        _validate_cutoff(low_cutoff, self.sampling_rate, "Lower cutoff")
        _validate_cutoff(high_cutoff, self.sampling_rate, "Higher cutoff")
        if low_cutoff >= high_cutoff:
            raise ValueError(
                f"Invalid {self._kind} filter cutoff frequencies\n"
                f"  Lower cutoff: {low_cutoff} Hz\n"
                f"  Higher cutoff: {high_cutoff} Hz\n"
                f"  Problem: Lower cutoff must be less than higher cutoff\n"
                f"A {self._kind} filter {self._band_effect} frequencies between low and high\n"
                f"  cutoffs.\n"
                f"Ensure low_cutoff < high_cutoff\n"
                f"  (e.g., low_cutoff=100, high_cutoff=1000)"
            )

    def _normalized_cutoff(self) -> float | list[float]:
        nyquist = 0.5 * self.sampling_rate
        return [self.low_cutoff / nyquist, self.high_cutoff / nyquist]


class BandPassFilter(_TwoCutoffButterworthFilter):
    """Band-pass filter operation

    ``magnitude_response(frequencies)`` returns the gain it applies, forward and
    backward passes together: 0.5 (-6.02 dB) at a cutoff.
    """

    name = "bandpass_filter"
    _btype = "band"
    _display = "bpf"
    _kind = "bandpass"
    _band_effect = "passes"


class BandStopFilter(_TwoCutoffButterworthFilter):
    """Band-stop filter operation

    ``magnitude_response(frequencies)`` returns the gain it applies, forward and
    backward passes together: 0.5 (-6.02 dB) at a cutoff.
    """

    name = "bandstop_filter"
    _btype = "bandstop"
    _display = "bsf"
    _kind = "bandstop"
    _band_effect = "removes"


def _released_filtfilt(operation: _ButterworthFilter, x: NDArrayReal) -> NDArrayReal:
    """Apply the released Recipe v1 transfer-function ``filtfilt`` kernel."""
    b, a = operation._transfer_function()
    result: NDArrayReal = scipy.signal.filtfilt(b, a, x, axis=1)
    return result


class _RecipeHighPassFilterV1(HighPassFilter):
    """Released Recipe v1 high-pass numerics retained for exact replay."""

    name = "_recipe_highpass_filter_v1"

    def _process(self, x: NDArrayReal) -> NDArrayReal:
        return _released_filtfilt(self, x)


class _RecipeLowPassFilterV1(LowPassFilter):
    """Released Recipe v1 low-pass numerics retained for exact replay."""

    name = "_recipe_lowpass_filter_v1"

    def _process(self, x: NDArrayReal) -> NDArrayReal:
        return _released_filtfilt(self, x)


class _RecipeBandPassFilterV1(BandPassFilter):
    """Released Recipe v1 band-pass numerics retained for exact replay."""

    name = "_recipe_bandpass_filter_v1"

    def _process(self, x: NDArrayReal) -> NDArrayReal:
        return _released_filtfilt(self, x)


class AWeighting(ChannelIndependentAudioOperation[NDArrayReal, NDArrayReal]):
    """Apply the implemented digital A-frequency-weighting curve.

    The output is a linear waveform. This operation does not calculate RMS,
    convert to dB, or establish sound-level-meter conformance.
    """

    name = "a_weighting"
    _display = "Aw"

    def __init__(self, sampling_rate: float):
        """
        Initialize A-weighting filter

        Args:
            sampling_rate: float. Sampling rate (Hz)
        """
        super().__init__(sampling_rate)

    _keeps_input_precision = True

    def calculate_output_dtype(self, input_dtype: np.dtype[Any], *input_dtypes: np.dtype[Any]) -> np.dtype[Any]:
        return precision_real_dtype(input_dtype)

    def _process(self, x: NDArrayReal) -> NDArrayReal:
        """Create processor function for A-weighting filter"""
        logger.debug(f"Applying A-weighting to array with shape: {x.shape}")
        result = A_weight(x, self.sampling_rate)

        # Handle case where A_weight returns a tuple
        if isinstance(result, tuple):
            # Use the first element of the tuple
            result = result[0]

        logger.debug(f"A-weighting applied, returning result with shape: {result.shape}")
        return np.array(result)

    def filter_blocks(self, blocks: Iterable[NDArrayReal]) -> Iterator[NDArrayReal]:
        """Return the samples that :meth:`process` gives for the whole recording, block by block."""
        return sosfilt_blocks(_weighting_sos(self.sampling_rate, "A"), blocks)


class _RecipeAWeightingV1(AWeighting):
    """Released Recipe v1 A-weighting, replayed with the bilinear-only filter."""

    name = "_recipe_a_weighting_v1"

    def _process(self, x: NDArrayReal) -> NDArrayReal:
        return _apply_weighting(x, self.sampling_rate, "A", bilinear=True)

    def filter_blocks(self, blocks: Iterable[NDArrayReal]) -> Iterator[NDArrayReal]:
        """Return the samples of the released filter, block by block."""
        return sosfilt_blocks(_weighting_sos(self.sampling_rate, "A", bilinear=True), blocks)


class Integrate(ChannelIndependentAudioOperation[NDArrayReal, NDArrayReal]):
    """Time integration with the trapezoidal rule.

    Each channel is integrated with ``scipy.integrate.cumulative_trapezoid``,
    starting from 0 at the first sample, ``order`` times. A DC offset or
    low-frequency noise in the input grows into a drift in the result, so a
    high-pass filter is usually applied afterwards.
    """

    name = "integrate"
    _display = "int"

    def __init__(self, sampling_rate: float, order: int = 1):
        """
        Initialize integration

        Args:
            sampling_rate: float. Sampling rate (Hz)
            order: int, optional. Number of integrations, at least 1. Default is 1.

        Raises:
            ValueError: If ``order`` is not an integer of at least 1.
        """
        super().__init__(sampling_rate, order=order)

    @property
    def order(self) -> int:
        """Number of integrations captured at operation construction time."""
        return self._config_value("order")

    def validate_params(self) -> None:
        order = self.order
        if isinstance(order, bool) or not isinstance(order, int | np.integer) or order < 1:
            raise ValueError(f"Invalid integration order\n  Got: {order!r}\n  Expected: an integer of at least 1")

    _keeps_input_precision = True

    def calculate_output_dtype(self, input_dtype: np.dtype[Any], *input_dtypes: np.dtype[Any]) -> np.dtype[Any]:
        return precision_real_dtype(input_dtype)

    def _process(self, x: NDArrayReal) -> NDArrayReal:
        # Integer samples would overflow when SciPy adds neighbours, so cast first.
        result: NDArrayReal = x.astype(precision_real_dtype(x.dtype), copy=False)
        for _ in range(int(self.order)):
            result = scipy.integrate.cumulative_trapezoid(result, dx=1.0 / self.sampling_rate, axis=-1, initial=0)
        return result.astype(precision_real_dtype(x.dtype), copy=False)


_register_module_operations(__name__)
