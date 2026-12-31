import logging
import math
import numbers
import warnings
from fractions import Fraction
from typing import Any, cast

import numpy as np
import scipy
from numpy.lib.stride_tricks import sliding_window_view

from wandas.processing._blocks import SampleBlocks, iter_blocks
from wandas.processing.base import (
    AudioOperation,
    ChannelIndependentAudioOperation,
    _register_module_operations,
    precision_real_dtype,
)
from wandas.processing.weighting import A_weight, _apply_weighting, _weighting_sos, frequency_weight
from wandas.utils import validate_sampling_rate
from wandas.utils.types import NDArrayReal
from wandas.utils.util import DB_FLOOR

logger = logging.getLogger(__name__)
MIN_SOUND_LEVEL_POWER_RATIO = 1e-20
_LEVEL_FILTER_SAFE_MIN_EXPONENT = -256
_LEVEL_FILTER_SAFE_MAX_EXPONENT = 256
_LEVEL_FILTER_PREFIX_ATOL_DB = 1e-9
_LEVEL_FILTER_SAFE_MIN_ABS = math.ldexp(1.0, _LEVEL_FILTER_SAFE_MIN_EXPONENT - 1)
_LEVEL_FILTER_SAFE_MAX_ABS = math.ldexp(1.0, _LEVEL_FILTER_SAFE_MAX_EXPONENT)


def _reference_floor_requires_log_power(
    reference: NDArrayReal,
    amplitude_scale: NDArrayReal | float = 1.0,
) -> bool:
    """Return whether float64 subnormal power can occur above the dB floor.

    The linear fast path has full precision only for normal float64 powers. It is
    safe to quantize or discard smaller powers only when they are already at or
    below the reference-relative output floor. Compare ``ref**2 * floor`` with
    the least normal float64 in an extended-precision logarithmic domain so the
    check never forms a potentially underflowing squared reference. When raw
    samples and a separate calibration scale are supplied, the equivalent raw
    power floor is ``(ref / scale)**2 * floor``.
    """
    reference_extended = np.asarray(reference, dtype=np.longdouble)
    scale_extended = np.asarray(amplitude_scale, dtype=np.longdouble)
    min_normal = np.longdouble(np.finfo(np.float64).tiny)
    with np.errstate(divide="ignore", invalid="ignore"):
        absolute_floor_log = 2.0 * (np.log(reference_extended) - np.log(scale_extended)) + np.log(
            np.longdouble(MIN_SOUND_LEVEL_POWER_RATIO)
        )
        min_normal_log = np.log(min_normal)
    return bool(np.any(absolute_floor_log <= min_normal_log))


def _validated_calibration_scale(
    calibration_scale: list[float] | float | NDArrayReal,
    *,
    operation_label: str,
) -> tuple[float, ...]:
    """Return an immutable positive finite internal amplitude scale."""
    scale_array = np.atleast_1d(np.array(calibration_scale, dtype=float, copy=True))
    if scale_array.size == 0 or np.any(~np.isfinite(scale_array)) or np.any(scale_array <= 0):
        raise ValueError(
            f"Invalid {operation_label} calibration scale\n"
            f"  Got: {scale_array.tolist()}\n"
            "  Expected: Positive finite scale values\n"
            "Provide one shared scale or one scale per channel."
        )
    return tuple(float(value) for value in scale_array)


def _calibration_scale_values(
    calibration_scale: tuple[float, ...],
    n_channels: int,
) -> NDArrayReal:
    """Return one internal calibration scale for each channel."""
    scale_config = np.asarray(calibration_scale, dtype=np.float64)
    if scale_config.size == 1:
        scale = np.repeat(scale_config, n_channels)
    elif scale_config.size == n_channels:
        scale = scale_config
    else:
        raise ValueError(
            "Calibration scale count mismatch\n"
            f"  Got: {scale_config.size} scale values for {n_channels} channels\n"
            "  Expected: One shared scale or one scale per channel\n"
            "Provide a scalar scale or a list matching the number of channels."
        )
    return np.asarray(scale, dtype=np.float64)


def _level_filter_first_unsafe_samples(x: NDArrayReal) -> np.ndarray[Any, np.dtype[np.intp]]:
    """Return the first sample that needs scaled SOS state, or ``-1``.

    Detecting the transition per sample keeps every preceding sample on the
    released SciPy filter path. Appending a later extreme value therefore
    cannot retroactively change how an already-safe prefix was evaluated.
    """
    source = np.asarray(x, dtype=np.float64)
    first_unsafe = np.full(source.shape[0], -1, dtype=np.intp)
    if source.shape[0] == 0:
        return first_unsafe
    for channel_index, channel in enumerate(source.reshape(source.shape[0], -1)):
        magnitude = np.abs(channel)
        finite = np.isfinite(magnitude)
        unsafe = finite & (
            ((magnitude > 0.0) & (magnitude < _LEVEL_FILTER_SAFE_MIN_ABS)) | (magnitude >= _LEVEL_FILTER_SAFE_MAX_ABS)
        )
        unsafe_samples = np.flatnonzero(unsafe)
        if unsafe_samples.size:
            first_unsafe[channel_index] = unsafe_samples[0]
    return first_unsafe


def _level_filter_scaled_channels(x: NDArrayReal) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """Return channels that eventually need the scaled-state weighting path."""
    return _level_filter_first_unsafe_samples(x) >= 0


def _scaled_product(value: tuple[float, int], coefficient: float) -> tuple[float, int]:
    """Multiply a scaled float by one finite filter coefficient."""
    mantissa, exponent = value
    if mantissa == 0.0 or coefficient == 0.0:
        return 0.0, 0
    coefficient_mantissa, coefficient_exponent = math.frexp(coefficient)
    product_mantissa, product_exponent = math.frexp(mantissa * coefficient_mantissa)
    return product_mantissa, exponent + coefficient_exponent + product_exponent


def _scaled_sum(*values: tuple[float, int]) -> tuple[float, int]:
    """Add scaled floats without materializing their absolute magnitudes."""
    nonzero = tuple(value for value in values if value[0] != 0.0)
    if not nonzero:
        return 0.0, 0
    common_exponent = max(exponent for _, exponent in nonzero)
    aligned = (math.ldexp(mantissa, exponent - common_exponent) for mantissa, exponent in nonzero)
    total = math.fsum(aligned)
    if total == 0.0:
        return 0.0, 0
    mantissa, exponent = math.frexp(total)
    return mantissa, common_exponent + exponent


def _scaled_sos_log_amplitude(
    signal: NDArrayReal,
    sos: NDArrayReal,
    *,
    initial_state: NDArrayReal | None = None,
) -> NDArrayReal:
    """Filter one channel causally and return log absolute amplitude.

    Each direct-form-II transposed state is represented by a signed float64
    mantissa and an integer base-2 exponent. State rescaling is therefore exact,
    never emits an overflowing linear array, and depends only on the processed
    prefix. A future unsafe suffix cannot change a shared safe prefix beyond
    ``_LEVEL_FILTER_PREFIX_ATOL_DB`` (and the hybrid path keeps it bit-exact).
    Scaled-state rounding can be amplified in dB near filter cancellation, so
    agreement with a separately filtered normal-scale signal is validated by
    representative regression sweeps rather than exposed as a universal dB
    tolerance. The exceptional path is used only for channels containing finite
    samples outside the normal weighting range.
    """
    samples = np.asarray(signal, dtype=np.float64).reshape(-1)
    sections = np.asarray(sos, dtype=np.float64)
    if initial_state is None:
        state_mantissas = np.zeros((sections.shape[0], 2), dtype=np.float64)
        state_exponents = np.zeros((sections.shape[0], 2), dtype=np.int64)
        poisoned = False
    else:
        linear_state = np.asarray(initial_state, dtype=np.float64)
        state_mantissas, state_exponents = np.frexp(linear_state)
        state_exponents = np.asarray(state_exponents, dtype=np.int64)
        poisoned = bool(np.any(~np.isfinite(linear_state)))
    log_amplitude = np.empty(samples.shape, dtype=np.float64)
    log_two = math.log(2.0)

    for sample_index, sample in enumerate(samples):
        if poisoned:
            log_amplitude[sample_index] = np.nan
            continue
        if not np.isfinite(sample):
            log_amplitude[sample_index] = np.nan if np.isnan(sample) else np.inf
            poisoned = True
            continue

        current = math.frexp(float(sample))
        for section_index, (b0, b1, b2, a0, a1, a2) in enumerate(sections):
            if a0 != 1.0:
                b0, b1, b2, a1, a2 = b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0
            state0 = (
                float(state_mantissas[section_index, 0]),
                int(state_exponents[section_index, 0]),
            )
            state1 = (
                float(state_mantissas[section_index, 1]),
                int(state_exponents[section_index, 1]),
            )
            output = _scaled_sum(_scaled_product(current, float(b0)), state0)
            next_state0 = _scaled_sum(
                _scaled_product(current, float(b1)),
                _scaled_product(output, float(-a1)),
                state1,
            )
            next_state1 = _scaled_sum(
                _scaled_product(current, float(b2)),
                _scaled_product(output, float(-a2)),
            )
            state_mantissas[section_index] = (next_state0[0], next_state1[0])
            state_exponents[section_index] = (next_state0[1], next_state1[1])
            current = output

        mantissa, exponent = current
        if mantissa == 0.0:
            log_amplitude[sample_index] = -np.inf
        else:
            log_amplitude[sample_index] = math.log(abs(mantissa)) + exponent * log_two
    return log_amplitude


def _frequency_weight_log_amplitude(
    x: NDArrayReal,
    sampling_rate: float,
    *,
    curve: str,
    first_unsafe_samples: np.ndarray[Any, np.dtype[np.intp]],
    bilinear: bool = False,
) -> NDArrayReal:
    """Return frequency-weighted log amplitude without a dangerous unscale.

    Each exceptional channel stays on SciPy ``sosfilt`` through the last safe
    prefix sample. Its final direct-form-II transposed state is then converted
    exactly with ``frexp`` and only the unsafe suffix enters the scaled-state
    recurrence. ``bilinear`` selects the released filter for Recipe replay.
    """
    source = np.asarray(x, dtype=np.float64)
    result = np.empty(source.shape, dtype=np.float64)
    unsafe_samples = np.asarray(first_unsafe_samples, dtype=np.intp)
    safe_channels = unsafe_samples < 0
    if np.any(safe_channels):
        weighted = _apply_weighting(source[safe_channels], sampling_rate, curve, bilinear=bilinear)
        with np.errstate(divide="ignore", invalid="ignore"):
            result[safe_channels] = np.log(np.abs(weighted))
    if np.any(~safe_channels):
        sos = _weighting_sos(sampling_rate, curve, bilinear=bilinear)
        zero_state = np.zeros((sos.shape[0], 2), dtype=np.float64)
        for channel_index in np.flatnonzero(~safe_channels):
            unsafe_sample = int(unsafe_samples[channel_index])
            if unsafe_sample:
                weighted_prefix, final_state = scipy.signal.sosfilt(
                    sos,
                    source[channel_index, :unsafe_sample],
                    zi=zero_state,
                )
                with np.errstate(divide="ignore", invalid="ignore"):
                    result[channel_index, :unsafe_sample] = np.log(np.abs(weighted_prefix))
            else:
                final_state = zero_state
            result[channel_index, unsafe_sample:] = _scaled_sos_log_amplitude(
                source[channel_index, unsafe_sample:],
                sos,
                initial_state=final_state,
            )
    return result


def _bounded_db_from_log_ratio(
    log_ratio: NDArrayReal,
    *,
    scale: float,
    ratio_floor: float,
) -> NDArrayReal:
    """Convert a natural-log ratio to bounded dB without forming the ratio."""
    level = np.array(log_ratio, copy=True)
    np.multiply(level, scale / np.log(10.0), out=level)
    np.maximum(level, scale * np.log10(ratio_floor), out=level)
    return level


def _requires_scaled_square(
    x: NDArrayReal,
    *,
    accumulation_terms: int = 1,
    minimum_power_scale: float = 1.0,
) -> bool:
    """Return whether finite samples need a scaled/logarithmic square path.

    The check is O(channels * samples) and uses transient boolean comparisons,
    released before numerical output allocation. Non-finite values use the
    stable path as well so their state transitions remain explicit.
    ``accumulation_terms`` conservatively reserves headroom for a positive sum
    such as one RMS window. ``minimum_power_scale`` is the smallest multiplier
    applied to one squared sample before it contributes to the output, such as
    ``1 / frame_length`` for an RMS mean or ``1 - alpha`` for the first sample
    of an exponential power recurrence.
    """
    if x.size == 0:
        return False
    dtype = np.dtype(np.float64)
    min_normal = np.finfo(dtype).tiny
    lower = np.nextafter(
        np.sqrt(min_normal / minimum_power_scale),
        dtype.type(np.inf),
    )
    upper = np.nextafter(
        np.sqrt(np.finfo(dtype).max / accumulation_terms),
        dtype.type(0.0),
    )
    if np.any(~np.isfinite(x)):
        return True
    if np.any((x > upper) | (x < -upper)):
        return True
    return bool(np.any(((x > 0) & (x < lower)) | ((x < 0) & (x > -lower))))


MAX_RESAMPLING_FACTOR = 1_000_000  # Only for the replay of Recipes saved before version 3.


def _centered_frame_count(n_samples: int, frame_length: int, hop_length: int) -> int:
    padded_length = n_samples + 2 * (frame_length // 2)
    if padded_length < frame_length:
        raise ValueError(f"Input is too short (n={padded_length}) for frame_length={frame_length}")
    return 1 + ((padded_length - frame_length) // hop_length)


def _centered_frames(y: NDArrayReal, frame_length: int, hop_length: int) -> NDArrayReal:
    """Return the centered, zero-padded sliding-window view used by RMS."""
    pad = frame_length // 2
    pad_width = [(0, 0)] * (y.ndim - 1) + [(pad, pad)]
    y_padded = np.pad(y, pad_width, mode="constant")
    n_frames = _centered_frame_count(y.shape[-1], frame_length, hop_length)
    return np.lib.stride_tricks.as_strided(
        y_padded,
        shape=y_padded.shape[:-1] + (frame_length, n_frames),
        strides=y_padded.strides[:-1] + (y_padded.strides[-1], y_padded.strides[-1] * hop_length),
    )


def _frame_rms(y: NDArrayReal, frame_length: int, hop_length: int) -> NDArrayReal:
    frames = _centered_frames(y, frame_length, hop_length)
    frames_float = frames.astype(float, copy=False)
    return np.sqrt(np.mean(frames_float**2, axis=-2))


def _frame_log_rms(y: NDArrayReal, frame_length: int, hop_length: int) -> NDArrayReal:
    """Return natural-log RMS without squaring samples at their original scale.

    Normal-range samples use the released framed square after a range check.
    Extreme/non-finite samples use one full framed-size floating buffer and
    normalize each channel/frame before the in-place square. Zero, NaN, and
    infinite frames retain the corresponding ``-inf``, ``nan``, and ``+inf``
    log states.
    """
    if not _requires_scaled_square(
        y,
        accumulation_terms=frame_length,
        minimum_power_scale=1.0 / frame_length,
    ):
        rms = _frame_rms(y, frame_length, hop_length)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(rms)

    frames = _centered_frames(y, frame_length, hop_length)
    frames_float = frames.astype(float, copy=False)
    normalized = np.empty(frames_float.shape, dtype=float)
    np.absolute(frames_float, out=normalized)
    frame_scale = np.max(normalized, axis=-2)
    safe_scale = np.where(np.isfinite(frame_scale) & (frame_scale > 0), frame_scale, 1.0)
    np.divide(frames_float, safe_scale[..., np.newaxis, :], out=normalized)
    np.square(normalized, out=normalized)
    mean_normalized_power = np.mean(normalized, axis=-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(safe_scale) + 0.5 * np.log(mean_normalized_power)


def _frame_log_rms_from_log_amplitude(
    log_amplitude: NDArrayReal,
    frame_length: int,
    hop_length: int,
) -> NDArrayReal:
    """Return framed log RMS from sample-wise log absolute amplitudes."""
    pad = frame_length // 2
    padded = np.pad(
        np.asarray(log_amplitude, dtype=np.float64),
        [(0, 0)] * (log_amplitude.ndim - 1) + [(pad, pad)],
        mode="constant",
        constant_values=-np.inf,
    )
    n_frames = _centered_frame_count(log_amplitude.shape[-1], frame_length, hop_length)
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=padded.shape[:-1] + (frame_length, n_frames),
        strides=padded.strides[:-1] + (padded.strides[-1], padded.strides[-1] * hop_length),
    )
    with np.errstate(invalid="ignore"):
        # As a plain ufunc: ty misses the overload of NumPy 2.5's typed reduce that this call matches.
        log_power_sum = cast(np.ufunc, np.logaddexp).reduce(2.0 * frames, axis=-2)
    return 0.5 * (log_power_sum - np.log(float(frame_length)))


def _exponential_power_from_log_amplitude(log_amplitude: NDArrayReal, alpha: float) -> NDArrayReal:
    """Return log exponential power from sample-wise log amplitude."""
    log_power = np.array(log_amplitude, dtype=np.float64, copy=True)
    log_power *= 2.0
    if alpha == 0.0 or log_power.shape[-1] == 0:
        return log_power

    log_alpha = np.log(alpha)
    log_power += np.log1p(-alpha)
    decay = np.arange(log_power.shape[-1], dtype=np.float64) * log_alpha
    log_power -= decay
    with np.errstate(invalid="ignore"):
        np.logaddexp.accumulate(log_power, axis=-1, out=log_power)
    log_power += decay
    return log_power


def _exponential_power_log(x: NDArrayReal, alpha: float) -> NDArrayReal:
    """Return natural-log first-order exponential power in linear time.

    For ``p[n] = (1 - alpha) * x[n] ** 2 + alpha * p[n - 1]``, the recurrence
    is evaluated with a cumulative ``logaddexp`` after removing the geometric
    decay. The implementation is O(channels * samples) and owns one full-size
    float64 output buffer plus one time-axis vector; it never forms ``x ** 2``.
    """
    log_amplitude = np.empty(x.shape, dtype=np.float64)
    np.absolute(x, out=log_amplitude)
    with np.errstate(divide="ignore", invalid="ignore"):
        np.log(log_amplitude, out=log_amplitude)
    return _exponential_power_from_log_amplitude(log_amplitude, alpha)


def _resampling_fraction(source_sr: float, target_sr: float) -> Fraction:
    return Fraction(str(target_sr)) / Fraction(str(source_sr))


def _ceil_resampled_length(n_samples: int, ratio: Fraction) -> int:
    return (n_samples * ratio.numerator + ratio.denominator - 1) // ratio.denominator


def _simplest_fraction_between(low: Fraction, high: Fraction) -> Fraction:
    """Return the fraction with the smallest denominator in the interval of positive numbers."""
    whole = math.ceil(low)
    if whole <= high:
        return Fraction(whole)
    whole -= 1
    return whole + 1 / _simplest_fraction_between(1 / (high - whole), 1 / (low - whole))


def _resampling_ratio(source_sr: float, target_sr: float) -> tuple[int, int]:
    """Return the ratio of the rates, taken to 8 significant digits when it is not a simple one.

    More digits than that say nothing about a real clock, and following them makes the filter
    needlessly long (#805).
    """
    ratio = _resampling_fraction(source_sr, target_sr)
    if max(ratio.numerator, ratio.denominator) > _MAX_WHOLE_FILTER_FACTOR:
        ratio = _simplest_fraction_between(ratio * (1 - _RATIO_TOLERANCE), ratio * (1 + _RATIO_TOLERANCE))
    return ratio.numerator, ratio.denominator


# Half length of the filter in samples of the slower rate, and its -6 dB point relative to the
# slower Nyquist frequency. Together with a Kaiser window of beta 10 they keep 0.90 of that
# frequency within 0.1 dB and put what folds back from 1.05 of it below -100 dB (#775).
_RESAMPLING_HALF_LENGTH = 74
_RESAMPLING_CUTOFF = 0.9565
_RESAMPLING_KAISER_BETA = 10.0
# Ratios up to this factor, which covers all whole-hertz rates up to it, are exact. resample_poly
# needs the whole filter at the raised rate, about 450 MB while it is computed at this factor.
_MAX_WHOLE_FILTER_FACTOR = 65_536
# Relative change of a longer ratio: 36 microseconds in an hour, 1/20 of what a recorder with a
# precise clock (0.2 ppm) is off. Rates that are almost equal have no simple ratio within it; their
# weights are read from a table of the filter (#805).
_RATIO_TOLERANCE = Fraction(1, 10**8)
# Table rows per sample of the slower rate. Cubic interpolation between them is exact to rounding.
_RESAMPLING_TABLE_PHASES = 4096
_RESAMPLING_BLOCK_WEIGHTS = 80_000


def _anti_alias_filter(up: int, down: int, dtype: np.dtype[Any]) -> NDArrayReal:
    """Return the linear-phase low-pass filter that ``resample_poly`` applies at the raised rate."""
    factor = max(up, down)
    taps = scipy.signal.firwin(
        2 * _RESAMPLING_HALF_LENGTH * factor + 1,
        _RESAMPLING_CUTOFF / factor,
        window=("kaiser", _RESAMPLING_KAISER_BETA),
    )
    # resample_poly computes in the precision of the filter.
    return taps.astype(dtype, copy=False)


def _anti_alias_filter_at(position: NDArrayReal) -> NDArrayReal:
    """Return the filter, before normalization, at positions in samples of the slower rate.

    Past the ends of the filter, where the Kaiser window stops, the smooth continuation of the
    window is returned, so that values can be interpolated right up to the ends.
    """
    inside = 1.0 - (position / _RESAMPLING_HALF_LENGTH) ** 2
    argument = _RESAMPLING_KAISER_BETA * np.sqrt(np.abs(inside))
    window = np.where(inside >= 0, scipy.special.i0(argument), scipy.special.j0(argument))
    return np.sinc(_RESAMPLING_CUTOFF * position) * window


def _filter_table_saves_memory(up: int, down: int) -> bool:
    """Whether the whole filter is large and the table over it is clearly smaller.

    Both sizes are per sample of the filter's length at the slower rate. The table has three rows more
    than its phases, and each row is as long as the input samples under the filter, so lowering the
    rate by a large whole number, such as 51200 to 0.5 Hz, gains nothing from it.
    """
    whole = max(up, down)
    slowness = max(1.0, down / up)
    table = (math.ceil(_RESAMPLING_TABLE_PHASES / slowness) + 3) * slowness
    return whole > _MAX_WHOLE_FILTER_FACTOR and 2 * table < whole


def _resample_with_filter_table(x: NDArrayReal, up: int, down: int) -> NDArrayReal:
    """Return what ``resample_poly`` returns with ``_anti_alias_filter``, without the whole filter.

    Output sample ``k`` lies ``k * down / up`` input samples after the start. Its weights depend only
    on the fractional part of that position, so they are interpolated in a table over this part.
    """
    n_samples = x.shape[-1]
    n_output = _ceil_resampled_length(n_samples, Fraction(up, down))
    slowness = max(1.0, down / up)  # Input samples per sample of the slower rate.
    half = math.ceil(_RESAMPLING_HALF_LENGTH * slowness) + 1
    offsets = np.arange(1 - half, half + 1, dtype=np.int64)  # The default is int32 on Windows with NumPy 1.

    # Rows for the fractional positions -1/phases, 0, ..., 1 + 1/phases: a cubic needs both neighbours.
    phases = math.ceil(_RESAMPLING_TABLE_PHASES / slowness)
    fractions = np.arange(-1, phases + 2) / phases
    table = _anti_alias_filter_at((fractions[:, np.newaxis] - offsets) / slowness)
    # firwin divides by the sum of the taps, which is this sum with a finer step in the middle.
    grid = np.arange(-_RESAMPLING_HALF_LENGTH * _RESAMPLING_TABLE_PHASES, 1) / _RESAMPLING_TABLE_PHASES
    values = _anti_alias_filter_at(grid)
    area = (2.0 * values.sum() - values[0] - values[-1]) / _RESAMPLING_TABLE_PHASES + values[0] / max(up, down)
    table = table / (area * slowness)

    # Only the outermost weights can lie past the ends of the filter.
    margin = half - math.floor(_RESAMPLING_HALF_LENGTH * slowness) + 1
    edges = np.r_[: min(margin, half), max(2 * half - margin, half) : 2 * half]
    reach = _RESAMPLING_HALF_LENGTH * max(up, down)

    channels = x.reshape(math.prod(x.shape[:-1]), n_samples)
    padded = np.pad(channels, ((0, 0), (half, half + 1)))
    result = np.empty((channels.shape[0], n_output), dtype=np.float64)
    block = max(1, _RESAMPLING_BLOCK_WEIGHTS // (2 * half))
    for start in range(0, n_output, block):
        steps = np.arange(start, min(start + block, n_output), dtype=np.int64) * down
        whole, remainder = np.divmod(steps, up)
        row, rest = np.divmod(remainder * phases, up)
        t = (rest / up)[:, np.newaxis]
        weights = table[row] * (-t * (t - 1) * (t - 2) / 6)
        weights += table[row + 1] * ((t + 1) * (t - 1) * (t - 2) / 2)
        weights += table[row + 2] * (-(t + 1) * t * (t - 2) / 2)
        weights += table[row + 3] * ((t + 1) * t * (t - 1) / 6)
        weights[:, edges] *= np.abs(remainder[:, np.newaxis] - offsets[edges] * up) <= reach
        for channel, output in zip(padded, result):
            samples = sliding_window_view(channel, 2 * half)[whole + 1]
            np.einsum("kt,kt->k", weights, samples, out=output[start : start + len(steps)])
    return result.reshape((*x.shape[:-1], n_output))


class ReSampling(ChannelIndependentAudioOperation[NDArrayReal, NDArrayReal]):
    """Polyphase resampling with a linear-phase anti-aliasing filter.

    The filter keeps frequencies up to 0.90 of the lower Nyquist frequency within 0.1 dB and
    weakens those from 1.05 of it by more than 80 dB. Between the two lies the slope, with
    about -3 dB at 0.95. The result keeps its alignment in time.
    """

    name = "resampling"
    _display = "rs"

    def __init__(self, sampling_rate: float, target_sr: float):
        """
        Initialize a resampling operation.

        Args:
            sampling_rate (float): Source sampling rate in Hz.
            target_sr (float): Target sampling rate in Hz.

        Raises:
            ValueError: If ``sampling_rate`` or ``target_sr`` is not positive.
        """
        validate_sampling_rate(sampling_rate, "source sampling rate")
        validate_sampling_rate(target_sr, "target sampling rate")
        super().__init__(sampling_rate, target_sr=target_sr)

    @property
    def target_sr(self) -> float:
        """Target sampling rate captured at operation construction time."""
        return self._config_value("target_sr")

    def get_metadata_updates(self) -> dict[str, Any]:
        """
        Update sampling rate to target sampling rate.

        Returns:
            dict: Metadata updates with the new sampling rate.

        Notes:
            Resampling always produces output at ``target_sr``, regardless of the
            input sampling rate.
        """
        return {"sampling_rate": self.target_sr}

    def calculate_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        """
        Calculate the output data shape after the operation.

        Args:
            input_shape (tuple[int, ...]): Input data shape.

        Returns:
            tuple[int, ...]: Output data shape.
        """
        # Calculate length after resampling using exact decimal sampling-rate ratio.
        ratio = _resampling_fraction(self.sampling_rate, self.target_sr)
        n_samples = _ceil_resampled_length(input_shape[-1], ratio)
        return (*input_shape[:-1], n_samples)

    @staticmethod
    def _output_dtype(input_dtype: np.dtype[Any]) -> np.dtype[Any]:
        dtype = np.dtype(input_dtype)
        if dtype.kind == "f":
            return dtype
        return np.dtype(np.float64)

    def _process(self, x: NDArrayReal) -> NDArrayReal:
        """Create processor function for resampling operation"""
        logger.debug(f"Applying resampling to array with shape: {x.shape}")
        up, down = _resampling_ratio(self.sampling_rate, self.target_sr)
        target_len = self.calculate_output_shape(x.shape)[-1]
        # The length follows the exact ratio. Where the rounded one gives a shorter result, silence
        # after the end, which the filter assumes anyway, makes up for it.
        needed = (target_len - 1) * down // up + 1
        if needed > x.shape[-1] > 0:
            x = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, needed - x.shape[-1])])
        result = self._resample_poly(x, up, down)[..., :target_len]
        logger.debug(f"Resampling applied, returning result with shape: {result.shape}")
        return result

    def _resample_poly(self, x: NDArrayReal, up: int, down: int) -> NDArrayReal:
        dtype = self._output_dtype(x.dtype)
        if up == down:
            return x.astype(dtype)  # resample_poly would return integers unconverted.
        if _filter_table_saves_memory(up, down):
            return _resample_with_filter_table(x, up, down).astype(dtype, copy=False)
        window = _anti_alias_filter(up, down, dtype)
        return scipy.signal.resample_poly(x, up, down, axis=-1, window=window)

    def calculate_output_dtype(self, input_dtype: np.dtype[Any], *input_dtypes: np.dtype[Any]) -> np.dtype[Any]:
        """Return resampling output dtype metadata."""
        return self._output_dtype(input_dtype)


class _RecipeReSamplingV2(ReSampling):
    """Replay Recipe v2, which followed the ratio of the rates to a factor of 1,000,000."""

    def _process(self, x: NDArrayReal) -> NDArrayReal:
        ratio = _resampling_fraction(self.sampling_rate, self.target_sr).limit_denominator(MAX_RESAMPLING_FACTOR)
        target_len = self.calculate_output_shape(x.shape)[-1]
        if _ceil_resampled_length(x.shape[-1], ratio) == target_len:
            return self._resample_poly(x, ratio.numerator, ratio.denominator)
        result: NDArrayReal = scipy.signal.resample(x, target_len, axis=-1)
        return result

    def _resample_poly(self, x: NDArrayReal, up: int, down: int) -> NDArrayReal:
        window = _anti_alias_filter(up, down, self._output_dtype(x.dtype))
        return scipy.signal.resample_poly(x, up, down, axis=-1, window=window)


class _RecipeReSamplingV1(_RecipeReSamplingV2):
    """Replay Recipe v1, which used the default filter of ``resample_poly``."""

    def _resample_poly(self, x: NDArrayReal, up: int, down: int) -> NDArrayReal:
        return scipy.signal.resample_poly(x, up, down, axis=-1)


class Trim(AudioOperation[NDArrayReal, NDArrayReal]):
    """Deprecated array-level trimming operation.

    Use :meth:`wandas.frames.channel.ChannelFrame.trim` for structural
    time-range selection.
    """

    name = "trim"
    _display = "trim"

    def __init__(
        self,
        sampling_rate: float,
        start: float,
        end: float,
    ) -> None:
        warnings.warn(
            "wandas.processing.Trim is deprecated; use Frame.trim() for structural time-range selection",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(sampling_rate, start=start, end=end)

    @property
    def start(self) -> float:
        """Start time captured at operation construction time."""
        return self._config_value("start")

    @property
    def end(self) -> float:
        """End time captured at operation construction time."""
        return self._config_value("end")

    @property
    def start_sample(self) -> int:
        """Start sample index derived from the captured start time."""
        return int(self.start * self.sampling_rate)

    @property
    def end_sample(self) -> int:
        """End sample index derived from the captured end time."""
        return int(self.end * self.sampling_rate)

    def calculate_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Return the legacy array-slice output shape."""
        start_sample, end_sample, _ = slice(self.start_sample, self.end_sample).indices(input_shape[-1])
        n_samples = max(0, end_sample - start_sample)
        return (*input_shape[:-1], n_samples)

    def _process(self, x: NDArrayReal) -> NDArrayReal:
        """Apply the legacy array-level slice."""
        return x[..., self.start_sample : self.end_sample]


class FixLength(AudioOperation[NDArrayReal, NDArrayReal]):
    """Operation to adjust signal length to a specified length."""

    name = "fix_length"
    _display = "fix"

    def __init__(
        self,
        sampling_rate: float,
        length: int | None = None,
        duration: float | None = None,
    ):
        """Initialize an operation that pads or truncates a signal.

        Args:
            sampling_rate: Input sampling rate in Hz.
            length: Target number of samples. Provide either ``length`` or
                ``duration``.
            duration: Target duration in seconds. It is converted to samples
                using ``sampling_rate``.

        Raises:
            ValueError: If neither ``length`` nor ``duration`` is provided.
        """
        if length is None:
            if duration is None:
                raise ValueError("Either length or duration must be provided.")
            length = int(duration * sampling_rate)
        super().__init__(sampling_rate, target_length=length)

    @property
    def target_length(self) -> int:
        """Target length captured at operation construction time."""
        return self._config_value("target_length")

    def calculate_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Return the input shape with its sample axis set to target length.

        Args:
            input_shape: Input array shape with samples on the last axis.

        Returns:
            Shape with the same leading dimensions and ``target_length`` as
                the final dimension.
        """
        return (*input_shape[:-1], self.target_length)

    def _process(self, x: NDArrayReal) -> NDArrayReal:
        """Create processor function for padding operation"""
        logger.debug(f"Applying padding to array with shape: {x.shape}")
        # Apply padding
        pad_width = self.target_length - x.shape[-1]
        if pad_width > 0:
            result = np.pad(x, ((0, 0), (0, pad_width)), mode="constant")
        else:
            result = x[..., : self.target_length]
        logger.debug(f"Padding applied, returning result with shape: {result.shape}")
        return result


class RmsTrend(AudioOperation[NDArrayReal, NDArrayReal]):
    """Windowed linear RMS or reference-relative RMS amplitude level.

    The operation accepts arrays shaped ``(channels, samples)`` and returns
    ``(channels, frames)`` using centered, zero-padded windows. ``dB=False``
    returns RMS in the input unit. ``dB=True`` returns
    ``20 * log10(max(RMS / ref, 1e-12))``, bounded below by -240 dB, with one
    scalar reference shared across channels or one reference per channel.
    Applying ``Aw`` changes the frequency weighting before RMS; it does not
    establish instrument conformance. The operation is lazy when used through
    a Frame and preserves the input dtype contract by returning floating data.
    """

    name = "rms_trend"
    _display = "RMS"
    _validate_reference_count = True
    # True only in the private replay of the released Recipe version.
    _bilinear_weighting = False
    _calibration_scale: tuple[float, ...]

    def __init__(
        self,
        sampling_rate: float,
        frame_length: int = 2048,
        hop_length: int = 512,
        ref: list[float] | float = 1.0,
        dB: bool = False,
        Aw: bool = False,
        *,
        _calibration_scale: list[float] | float | NDArrayReal = 1.0,
    ) -> None:
        """Initialize a centered windowed RMS operation.

        Args:
            sampling_rate: Input sampling rate in Hz.
            frame_length: Window length in samples. Defaults to 2048.
            hop_length: Distance between output frames in samples. Defaults to
                512. The output sampling rate is ``sampling_rate / hop_length``.
            ref: Positive finite amplitude reference, either one scalar or one
                value per channel. For Pa input, ``2e-5`` produces dB SPL.
            dB: If True, return reference-relative amplitude level instead of
                linear RMS amplitude.
            Aw: If True, apply the implemented digital A-weighting filter before
                RMS calculation.
            _calibration_scale: Positive internal amplitude scale supplied by
                calibrated Frame execution. It is not a public recipe
                parameter.

        Raises:
            ValueError: If the sampling or window parameters are invalid, or if
                a reference or calibration scale is not finite and positive.
        """
        ref_array = np.array(ref if isinstance(ref, list) else [ref], dtype=float)
        if ref_array.size == 0 or np.any(~np.isfinite(ref_array)) or np.any(ref_array <= 0):
            raise ValueError(
                "Invalid RMS level reference\n"
                f"  Got: {ref_array.tolist()}\n"
                "  Expected: Positive finite reference values\n"
                "Reference-relative dB output requires a positive finite amplitude reference."
            )
        calibration_scale = _validated_calibration_scale(
            _calibration_scale,
            operation_label="RMS level",
        )
        super().__init__(
            sampling_rate,
            frame_length=frame_length,
            hop_length=hop_length,
            dB=dB,
            Aw=Aw,
            ref=ref_array,
        )
        object.__setattr__(self, "_calibration_scale", calibration_scale)

    @property
    def frame_length(self) -> int:
        """Frame length captured at operation construction time."""
        return self._config_value("frame_length")

    @property
    def hop_length(self) -> int:
        """Hop length captured at operation construction time."""
        return self._config_value("hop_length")

    @property
    def dB(self) -> bool:  # noqa: N802
        """Whether output is converted to decibels."""
        return self._config_value("dB")

    @property
    def Aw(self) -> bool:  # noqa: N802
        """Whether A-weighting is applied before RMS calculation."""
        return self._config_value("Aw")

    @property
    def ref(self) -> NDArrayReal:
        """Reference values captured at operation construction time."""
        return self._config_value("ref")

    def _reference_values(self, n_channels: int) -> NDArrayReal:
        """Return one validated reference value for each channel."""
        ref_config = self._config["ref"]
        if ref_config.size == 1:
            ref = np.repeat(ref_config, n_channels)
        elif ref_config.size == n_channels:
            ref = ref_config
        else:
            raise ValueError(
                "Reference count mismatch\n"
                f"  Got: {ref_config.size} reference values for {n_channels} channels\n"
                "  Expected: One shared reference or one reference per channel\n"
                "Provide ref as a scalar or a list matching the number of channels."
            )
        return np.asarray(ref, dtype=np.float64)

    def _calibration_scale_values(self, n_channels: int) -> NDArrayReal:
        """Return one validated internal amplitude scale for each channel."""
        return _calibration_scale_values(self._calibration_scale, n_channels)

    def get_metadata_updates(self) -> dict[str, Any]:
        """Return metadata updates for the frame-rate change.

        Returns:
            A mapping containing ``sampling_rate`` set to
                ``sampling_rate / hop_length``. The returned value describes the
                window centers, not the original sample rate.
        """
        new_sr = self.sampling_rate / self.hop_length
        return {"sampling_rate": new_sr}

    def calculate_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Calculate the centered, zero-padded output shape.

        Args:
            input_shape: Input shape whose last dimension contains samples;
                the usual Frame shape is ``(channels, samples)``.

        Returns:
            The input leading dimensions followed by the number of centered
                windows, so a two-dimensional input returns ``(channels, frames)``.

        Raises:
            ValueError: If dB output uses a reference or calibration scale that
                cannot be broadcast to the input channel count.
        """
        if self.dB and self._validate_reference_count:
            self._reference_values(input_shape[0])
            self._calibration_scale_values(input_shape[0])
        n_frames = _centered_frame_count(
            input_shape[-1],
            self.frame_length,
            self.hop_length,
        )
        return (*input_shape[:-1], n_frames)

    _keeps_input_precision = True

    def _process(self, x: NDArrayReal) -> NDArrayReal:
        """Create processor function for RMS calculation"""
        logger.debug(f"Applying RMS to array with shape: {x.shape}")

        weighted_log_amplitude: NDArrayReal | None = None
        if self.Aw:
            # Apply A-weighting
            weighting_input = x
            if self.dB:
                weighting_input = np.asarray(x, dtype=np.float64)
                first_unsafe_samples = _level_filter_first_unsafe_samples(weighting_input)
                if np.any(first_unsafe_samples >= 0):
                    weighted_log_amplitude = _frequency_weight_log_amplitude(
                        weighting_input,
                        self.sampling_rate,
                        curve="A",
                        first_unsafe_samples=first_unsafe_samples,
                        bilinear=self._bilinear_weighting,
                    )
            if weighted_log_amplitude is None:
                _x = (
                    _apply_weighting(weighting_input, self.sampling_rate, "A", bilinear=True)
                    if self._bilinear_weighting
                    else A_weight(weighting_input, self.sampling_rate)
                )
                if isinstance(_x, np.ndarray):
                    x = _x
                elif isinstance(_x, tuple):
                    x = _x[0]
                else:
                    raise ValueError("A_weighting returned an unexpected type.")

        if self.dB:
            references = self._reference_values(x.shape[0])
            calibration_scale = self._calibration_scale_values(x.shape[0])
            if weighted_log_amplitude is None:
                log_rms = _frame_log_rms(
                    x,
                    frame_length=self.frame_length,
                    hop_length=self.hop_length,
                )
            else:
                log_rms = _frame_log_rms_from_log_amplitude(
                    weighted_log_amplitude,
                    frame_length=self.frame_length,
                    hop_length=self.hop_length,
                )
            with np.errstate(divide="ignore", invalid="ignore"):
                np.add(
                    log_rms,
                    np.log(calibration_scale)[..., np.newaxis],
                    out=log_rms,
                )
                np.subtract(
                    log_rms,
                    np.log(references)[..., np.newaxis],
                    out=log_rms,
                )
            result = _bounded_db_from_log_ratio(
                log_rms,
                scale=20.0,
                ratio_floor=DB_FLOOR,
            )
        else:
            # Preserve the released linear RMS path exactly. Numerical scaling
            # belongs only to the versioned dB contract.
            result = _frame_rms(
                x,
                frame_length=self.frame_length,
                hop_length=self.hop_length,
            )
        logger.debug(f"RMS applied, returning result with shape: {result.shape}")
        return result

    def calculate_output_dtype(self, input_dtype: np.dtype[Any], *input_dtypes: np.dtype[Any]) -> np.dtype[Any]:
        """Return RMS trend output dtype metadata."""
        return precision_real_dtype(input_dtype)


def normalize_freq_weighting(freq_weighting: str | None) -> str:
    """Return ``"A"``, ``"C"`` or ``"Z"`` for a frequency-weighting name (``None`` is ``"Z"``)."""
    normalized = "Z" if freq_weighting is None else str(freq_weighting).upper()
    if normalized not in {"A", "C", "Z"}:
        raise ValueError(
            "Invalid frequency weighting\n"
            f"  Got: {freq_weighting!r}\n"
            "  Expected: 'A', 'C', or 'Z'\n"
            "Choose one of the implemented frequency-weighting curves."
        )
    return normalized


def log10_weighted_rms(x: NDArrayReal, sampling_rate: float, freq_weighting: str) -> NDArrayReal:
    """Return ``log10(rms(weighted x))`` for each row of ``x``.

    Every row is divided by its peak before weighting and squaring, and the
    peak is added back in the log domain, so finite input of any magnitude
    gives a finite result. A zero row gives ``-inf``.
    """
    values = np.asarray(x, dtype=np.float64)
    peak = np.max(np.abs(values), axis=-1, keepdims=True)
    safe_peak = np.where(peak > 0, peak, 1.0)
    scaled: NDArrayReal = np.asarray(values / safe_peak, dtype=np.float64)
    if freq_weighting != "Z":
        scaled = np.asarray(frequency_weight(scaled, sampling_rate, curve=freq_weighting), dtype=np.float64)
    with np.errstate(divide="ignore"):
        result: NDArrayReal = np.log10(safe_peak[..., 0]) + 0.5 * np.log10(np.mean(scaled * scaled, axis=-1))
    return result


def log10_weighted_rms_of_blocks(source: SampleBlocks, sampling_rate: float, freq_weighting: str) -> NDArrayReal:
    """Return :func:`log10_weighted_rms` of the whole recording, read block by block.

    The samples are divided by the largest peak so far. When a block raises it, the
    filter state and the energy so far are brought to the new scale, so the last
    scale is the peak of the whole recording.
    """
    n_channels, n_samples = source.shape
    sos = None if freq_weighting == "Z" else _weighting_sos(sampling_rate, freq_weighting)
    state = np.zeros((0 if sos is None else sos.shape[0], n_channels, 2))
    peak = np.zeros(n_channels)
    energy = np.zeros(n_channels)
    for block in iter_blocks(source):
        values = np.asarray(block, dtype=np.float64)
        new_peak = np.maximum(peak, np.max(np.abs(values), axis=-1))
        safe_peak = np.where(new_peak > 0, new_peak, 1.0)
        ratio = np.where(new_peak > 0, peak / safe_peak, 1.0)
        state *= ratio[:, np.newaxis]
        energy *= ratio**2
        peak = new_peak
        scaled = values / safe_peak[:, np.newaxis]
        if sos is not None:
            scaled, state = scipy.signal.sosfilt(sos, scaled, zi=state)
        energy += np.sum(scaled * scaled, axis=-1)
    with np.errstate(divide="ignore"):
        result: NDArrayReal = np.log10(np.where(peak > 0, peak, 1.0)) + 0.5 * np.log10(energy / n_samples)
    return result


def equivalent_level_db(
    log10_rms: NDArrayReal,
    calibration_scale: NDArrayReal,
    reference: NDArrayReal,
) -> NDArrayReal:
    """Return ``20 * log10(scale * rms / ref)`` from a log10 raw RMS, floored at ``DB_FLOOR`` (-240 dB)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.asarray(log10_rms, dtype=np.float64) + np.log10(calibration_scale) - np.log10(reference)
    return np.asarray(20.0 * np.maximum(log_ratio, math.log10(DB_FLOOR)), dtype=np.float64)


def percentile_levels(levels: NDArrayReal, n: float | NDArrayReal) -> NDArrayReal:
    """Return the levels exceeded ``n`` percent of the time along the last axis.

    ``n`` goes to ``numpy.percentile`` as ``100 - n``. The result has shape
    ``levels.shape[:-1]`` for a scalar ``n``, or ``levels.shape[:-1] + (len(n),)``.
    """
    percentages = 100.0 - np.asarray(n, dtype=np.float64)
    result = np.asarray(np.percentile(np.asarray(levels, dtype=np.float64), percentages, axis=-1), dtype=np.float64)
    return np.moveaxis(result, 0, -1) if np.ndim(n) else result


class SoundLevel(AudioOperation[NDArrayReal, NDArrayReal]):
    """Frequency- and exponentially time-weighted RMS or level.

    The operation applies A, C, or flat Z frequency weighting, smooths squared
    samples with a 125 ms (Fast) or 1 s (Slow) first-order exponential filter,
    and returns either the square root (linear RMS) or
    ``10 * log10(max(smoothed_power / ref**2, 1e-20))``, bounded below by
    -200 dB. The result is dB SPL only for pressure in Pa with ``ref=2e-5``.
    The implementation is not a claim of complete IEC/JIS sound-level-meter
    conformance. Input and output arrays have the same ``(channels, samples)``
    shape; Frame execution remains lazy and preserves the input sampling rate.
    """

    name = "sound_level"
    _calibration_scale: tuple[float, ...]
    # True only in the private replay of the released Recipe version.
    _bilinear_weighting = False

    def __init__(
        self,
        sampling_rate: float,
        ref: list[float] | float | NDArrayReal = 1.0,
        freq_weighting: str | None = "Z",
        time_weighting: str = "Fast",
        dB: bool = False,
        *,
        _calibration_scale: list[float] | float | NDArrayReal = 1.0,
    ) -> None:
        """Initialize a frequency- and time-weighted level operation.

        Args:
            sampling_rate: Input sampling rate in Hz.
            ref: Positive finite amplitude reference, either one scalar or one
                value per channel. For Pa input, ``2e-5`` produces dB SPL.
            freq_weighting: Implemented frequency curve: ``"A"``, ``"C"``, or
                flat ``"Z"``. ``None`` is treated as ``"Z"``.
            time_weighting: Exponential time constant: ``"Fast"`` (125 ms) or
                ``"Slow"`` (1 s). The short forms ``"F"`` and ``"S"`` are
                accepted too.
            dB: If True, return ``10 * log10`` of smoothed power relative to
                ``ref**2``; otherwise return linear weighted RMS in the input
                unit.
            _calibration_scale: Positive internal amplitude scale supplied by
                calibrated Frame execution. It is not a public recipe
                parameter.

        Raises:
            ValueError: If the sampling rate, reference, calibration scale,
                frequency curve, or time weighting is invalid.
        """
        validate_sampling_rate(sampling_rate)
        ref_array = np.atleast_1d(np.array(ref, dtype=float, copy=True))
        if ref_array.size == 0 or np.any(~np.isfinite(ref_array)) or np.any(ref_array <= 0):
            raise ValueError(
                "Invalid sound level reference\n"
                f"  Got: {ref_array.tolist()}\n"
                "  Expected: Positive finite reference values\n"
                "Reference-relative dB output requires a positive finite amplitude reference."
            )
        calibration_scale = _validated_calibration_scale(
            _calibration_scale,
            operation_label="sound level",
        )
        normalized_freq_weighting = self._normalize_freq_weighting(freq_weighting)
        normalized_time_weighting = self._normalize_time_weighting(time_weighting)
        super().__init__(
            sampling_rate,
            ref=ref_array,
            freq_weighting=normalized_freq_weighting,
            time_weighting=normalized_time_weighting,
            dB=dB,
        )
        object.__setattr__(self, "_calibration_scale", calibration_scale)

    @staticmethod
    def _normalize_freq_weighting(freq_weighting: str | None) -> str:
        return normalize_freq_weighting(freq_weighting)

    @staticmethod
    def _normalize_time_weighting(time_weighting: str) -> str:
        normalized = str(time_weighting).strip().upper()
        if normalized in {"F", "FAST"}:
            return "Fast"
        if normalized in {"S", "SLOW"}:
            return "Slow"
        raise ValueError(
            "Invalid time weighting\n"
            f"  Got: {time_weighting!r}\n"
            "  Expected: 'Fast' or 'Slow'\n"
            "Choose one of the implemented exponential time constants."
        )

    @property
    def ref(self) -> NDArrayReal:
        """Reference values captured at operation construction time."""
        return self._config_value("ref")

    @property
    def freq_weighting(self) -> str:
        """Frequency weighting captured at operation construction time."""
        return self._config_value("freq_weighting")

    @property
    def time_weighting(self) -> str:
        """Time weighting captured at operation construction time."""
        return self._config_value("time_weighting")

    @property
    def dB(self) -> bool:  # noqa: N802
        """Whether output is converted to decibels."""
        return self._config_value("dB")

    @property
    def time_constant(self) -> float:
        """Return the RC time constant in seconds."""
        return 0.125 if self.time_weighting == "Fast" else 1.0

    @staticmethod
    def _output_dtype(
        input_dtype: np.dtype[Any],
    ) -> np.dtype[np.float32] | np.dtype[np.float64]:
        """Return the floating output dtype for the given input dtype."""
        if np.dtype(input_dtype) == np.dtype(np.float32):
            return np.dtype(np.float32)
        return np.dtype(np.float64)

    def get_display_name(self) -> str:
        """Get display name for the operation for use in channel labels."""
        freq_weighting = self.freq_weighting
        time_weighting = self.time_weighting
        if self.dB:
            return f"L{freq_weighting}{time_weighting[0]}"
        return f"{freq_weighting}{time_weighting[0]}RMS"

    def _reference_values(self, n_channels: int) -> NDArrayReal:
        """Return one validated reference value for each channel."""
        ref_config = self._config["ref"]
        if ref_config.size == 1:
            ref = np.repeat(ref_config, n_channels)
        elif ref_config.size == n_channels:
            ref = ref_config
        else:
            raise ValueError(
                "Reference count mismatch\n"
                f"  Got: {ref_config.size} reference values for {n_channels} channels\n"
                "  Expected: One shared reference or one reference per channel\n"
                "Provide ref as a scalar or a list matching the number of channels."
            )
        return np.asarray(ref, dtype=np.float64)

    def _calibration_scale_values(self, n_channels: int) -> NDArrayReal:
        """Return one validated internal amplitude scale for each channel."""
        return _calibration_scale_values(self._calibration_scale, n_channels)

    def calculate_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Validate channel-wise configuration and preserve input shape.

        Args:
            input_shape: Input shape, normally ``(channels, samples)``.

        Returns:
            The unchanged input shape. ``sound_level`` is sample-wise and keeps
                the input sampling rate.

        Raises:
            ValueError: If a per-channel reference or calibration scale cannot
                be broadcast to the input channel count.
        """
        if self.dB:
            self._reference_values(input_shape[0])
            self._calibration_scale_values(input_shape[0])
        return input_shape

    def _process(self, x: NDArrayReal) -> NDArrayReal:
        """Create processor function for sound level calculation."""
        logger.debug(
            "Applying sound level to array with shape %s using %s/%s weighting",
            x.shape,
            self.freq_weighting,
            self.time_weighting,
        )
        output_dtype = self._output_dtype(x.dtype)
        weighted_input = x if x.dtype == np.float64 else np.asarray(x, dtype=np.float64)
        weighted = weighted_input
        freq_weighting = self.freq_weighting
        weighted_log_amplitude: NDArrayReal | None = None
        if freq_weighting == "Z":
            weighted = weighted_input
        else:
            if self.dB:
                first_unsafe_samples = _level_filter_first_unsafe_samples(weighted_input)
                if np.any(first_unsafe_samples >= 0):
                    weighted_log_amplitude = _frequency_weight_log_amplitude(
                        weighted_input,
                        self.sampling_rate,
                        curve=freq_weighting,
                        first_unsafe_samples=first_unsafe_samples,
                        bilinear=self._bilinear_weighting,
                    )
                else:
                    weighted = _apply_weighting(
                        weighted_input, self.sampling_rate, freq_weighting, bilinear=self._bilinear_weighting
                    )
            else:
                weighted = _apply_weighting(
                    weighted_input, self.sampling_rate, freq_weighting, bilinear=self._bilinear_weighting
                )
        alpha = np.asarray(np.exp(-1.0 / (self.sampling_rate * self.time_constant)), dtype=np.float64).item()
        if self.dB:
            references = self._reference_values(weighted_input.shape[0])
            calibration_scale = self._calibration_scale_values(weighted_input.shape[0])
            if weighted_log_amplitude is not None:
                log_smoothed_power = _exponential_power_from_log_amplitude(weighted_log_amplitude, alpha)
            elif _reference_floor_requires_log_power(
                references,
                calibration_scale,
            ) or _requires_scaled_square(
                weighted,
                minimum_power_scale=1.0 - alpha,
            ):
                log_smoothed_power = _exponential_power_log(weighted, alpha)
            else:
                squared = np.square(weighted)
                log_smoothed_power = scipy.signal.lfilter([1.0 - alpha], [1.0, -alpha], squared, axis=-1)
                del squared
                with np.errstate(divide="ignore", invalid="ignore"):
                    np.log(log_smoothed_power, out=log_smoothed_power)
            with np.errstate(divide="ignore", invalid="ignore"):
                np.add(
                    log_smoothed_power,
                    2.0 * np.log(calibration_scale[:, np.newaxis]),
                    out=log_smoothed_power,
                )
                np.subtract(
                    log_smoothed_power,
                    2.0 * np.log(references[:, np.newaxis]),
                    out=log_smoothed_power,
                )
            result = _bounded_db_from_log_ratio(
                log_smoothed_power,
                scale=10.0,
                ratio_floor=MIN_SOUND_LEVEL_POWER_RATIO,
            )
        else:
            # Preserve the released linear RMS path exactly. Numerical scaling
            # belongs only to the versioned dB contract.
            squared = np.square(weighted)
            smoothed = scipy.signal.lfilter([1.0 - alpha], [1.0, -alpha], squared, axis=-1)
            result = np.sqrt(smoothed)
        logger.debug(f"Sound level applied, returning result with shape: {result.shape}")
        return np.asarray(result, dtype=output_dtype)

    def calculate_output_dtype(self, input_dtype: np.dtype[Any], *input_dtypes: np.dtype[Any]) -> np.dtype[Any]:
        """Return sound level output dtype metadata."""
        return self._output_dtype(input_dtype)


class _RecipeRmsTrendV2(RmsTrend):
    """Released Recipe v2 RMS trend, replayed with the bilinear-only A filter."""

    name = "_recipe_rms_trend_v2"
    _bilinear_weighting = True


class _RecipeSoundLevelV2(SoundLevel):
    """Released Recipe v2 sound level, replayed with the bilinear-only filters."""

    name = "_recipe_sound_level_v2"
    _bilinear_weighting = True


class CrossCorrelation(AudioOperation[NDArrayReal, NDArrayReal]):
    """Normalized cross-correlation of every output/input channel pair.

    Row ``output * n_channels + input`` is
    ``scipy.signal.correlate(x[output], x[input], mode="full")`` divided by
    ``sqrt(sum(x[output]**2) * sum(x[input]**2))``, a coefficient in [-1, 1].
    Lag ``k`` (``scipy.signal.correlation_lags``) is positive when the output
    lags the input. ``max_lag`` keeps only lags within ``+-max_lag`` seconds
    (a value within rounding of a whole sample keeps that sample);
    the correlation itself always uses the whole signals. A channel with zero
    energy gives NaN rows. The signals are not mean-removed.
    """

    name = "cross_correlation"
    _display = "xcorr"
    _keeps_input_precision = True

    def __init__(self, sampling_rate: float, max_lag: float | None = None) -> None:
        if isinstance(max_lag, numbers.Real) and not isinstance(max_lag, bool):
            max_lag = float(max_lag)
        super().__init__(sampling_rate, max_lag=max_lag)

    def validate_params(self) -> None:
        max_lag = self._config_value("max_lag")
        if max_lag is None:
            return
        if isinstance(max_lag, bool) or not isinstance(max_lag, numbers.Real) or not math.isfinite(max_lag):
            raise TypeError(
                "Invalid max_lag\n"
                f"  Got: {max_lag!r}\n"
                "  Expected: a finite number of seconds or None\n"
                "Pass the largest lag to keep, in seconds."
            )
        if max_lag < 0:
            raise ValueError(
                "Invalid max_lag\n"
                f"  Got: {max_lag}\n"
                "  Expected: zero or more seconds\n"
                "Pass the largest lag to keep as a non-negative number of seconds."
            )

    def max_lag_samples(self, n_samples: int) -> int:
        """Return the largest kept lag in samples for an input of ``n_samples``."""
        full = max(int(n_samples) - 1, 0)
        max_lag = self._config_value("max_lag")
        if max_lag is None:
            return full
        samples = max_lag * self.sampling_rate
        nearest = round(samples)
        # A max_lag on an exact sample (e.g. 27 / 48000) must not lose that
        # lag to floating-point rounding below the integer.
        if math.isclose(samples, nearest, rel_tol=1e-9, abs_tol=1e-9):
            return min(full, int(nearest))
        return min(full, int(math.floor(samples)))

    def calculate_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        n_channels = input_shape[0]
        return (n_channels * n_channels, 2 * self.max_lag_samples(input_shape[-1]) + 1)

    def calculate_output_dtype(self, input_dtype: np.dtype[Any], *input_dtypes: np.dtype[Any]) -> np.dtype[Any]:
        return precision_real_dtype(input_dtype)

    def _process(self, x: NDArrayReal) -> NDArrayReal:
        values = np.asarray(x, dtype=np.float64)
        n_channels, n_samples = values.shape
        k = self.max_lag_samples(n_samples)
        kept = slice(n_samples - 1 - k, n_samples + k)
        # The coefficient is scale-invariant per channel, so dividing each
        # channel by its peak keeps tiny or huge amplitudes from under- or
        # overflowing in the energy and correlation sums.
        if n_samples:
            with np.errstate(invalid="ignore"):
                peak = np.max(np.abs(values), axis=-1, keepdims=True)
            scalable = np.isfinite(peak) & (peak > 0.0)
            values = np.divide(values, peak, out=values.copy(), where=scalable)
        energy = np.sum(values * values, axis=-1)
        rows = []
        for output in range(n_channels):
            for input_ in range(n_channels):
                correlation = scipy.signal.correlate(values[output], values[input_], mode="full")[kept]
                with np.errstate(divide="ignore", invalid="ignore"):
                    rows.append(correlation / (np.sqrt(energy[output]) * np.sqrt(energy[input_])))
        result: NDArrayReal = np.stack(rows)
        return result


_register_module_operations(__name__)
