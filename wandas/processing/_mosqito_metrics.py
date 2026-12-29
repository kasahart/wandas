"""The one place where wandas calls MoSQITo's sound-quality metrics.

Each metric below has the same three steps, so that a wrong value can be traced
to MoSQITo or to wandas:

1. *before*: wandas corrects what it passes to MoSQITo.
2. *MoSQITo*: a ``*_mosqito`` function calls the library and changes nothing.
3. *after*: wandas corrects what MoSQITo returned.

The metric returns a :class:`MosqitoRun`, which keeps the values on both sides of
step 2. To find where a value goes wrong, call the metric on one channel and
compare ``passed`` and ``returned`` with ``result``. A metric without a
correction passes the channel on and takes its result out of ``returned``.

Each correction is one function whose docstring says what MoSQITo gets wrong and
when the correction can go. ``tests/processing/test_mosqito_metrics.py`` checks
that MoSQITo still needs it, so a MoSQITo release that fixes the problem fails
that test and names the function to remove.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from wandas.processing.temporal import ReSampling
from wandas.utils.optional_imports import require_mosqito_sq_metric
from wandas.utils.types import NDArrayReal


@dataclass(frozen=True)
class MosqitoRun:
    """One MoSQITo call: what went in, what came back, and what wandas makes of it."""

    passed: NDArrayReal
    """Signal given to MoSQITo, after the corrections before the call."""
    passed_rate: float
    """Sampling rate given to MoSQITo with ``passed``."""
    returned: Any
    """MoSQITo's return value, unchanged."""
    result: Any
    """Value wandas uses, after the corrections that follow the call."""


_ZWICKER_RATE = 48000.0  # the only rate MoSQITo's time-varying loudness filters accept
_QUIETEST_SHARPNESS_SONE = 0.1  # MoSQITo's own limit in sharpness_din_from_loudness


# --- MoSQITo, called as it is -------------------------------------------------


def ensure_available(metric: str, feature: str) -> None:
    """Raise ``ImportError`` naming *feature* when MoSQITo cannot provide *metric*."""
    require_mosqito_sq_metric(metric, feature)


def loudness_zwtv_mosqito(*args: Any, **kwargs: Any) -> Any:
    return require_mosqito_sq_metric("loudness_zwtv", "loudness_zwtv")(*args, **kwargs)


def loudness_zwst_mosqito(*args: Any, **kwargs: Any) -> Any:
    return require_mosqito_sq_metric("loudness_zwst", "loudness_zwst")(*args, **kwargs)


def roughness_dw_mosqito(*args: Any, **kwargs: Any) -> Any:
    return require_mosqito_sq_metric("roughness_dw", "roughness_dw")(*args, **kwargs)


def sharpness_din_tv_mosqito(*args: Any, **kwargs: Any) -> Any:
    return require_mosqito_sq_metric("sharpness_din_tv", "sharpness_din_tv")(*args, **kwargs)


def sharpness_din_from_loudness_mosqito(*args: Any, **kwargs: Any) -> Any:
    return require_mosqito_sq_metric("sharpness_din_from_loudness", "sharpness_din_st")(*args, **kwargs)


# --- Corrections before the call ----------------------------------------------


def lay_windows_end_to_end(channel: NDArrayReal, window: int, hop: int) -> NDArrayReal:
    """Return the windows of *channel*, *hop* samples apart, laid end to end.

    Problem (#744): MoSQITo 1.2.1 uses the overlap length as the step between
    windows, so ``roughness_dw`` is right only for overlaps 0 and 0.5. With the
    windows cut here MoSQITo is always asked for ``overlap=0``. It analyses each
    window on its own, so the values are those of the windows in place, and they
    stay right with a MoSQITo that corrects the step.

    Remove when: MoSQITo steps by ``window * (1 - overlap)``.
    """
    if channel.size < window:
        return channel
    windows = np.lib.stride_tricks.sliding_window_view(channel, window)
    return windows[::hop].reshape(-1)


def lower_rate_to_48k(
    channel: NDArrayReal, sampling_rate: float, *, resampling: type[ReSampling] = ReSampling
) -> tuple[NDArrayReal, float]:
    """Return *channel* and its rate, resampled to 48 kHz when the rate is higher.

    Problem (#748): MoSQITo 1.2.1 resamples to 48 kHz only from below, and its
    time-varying loudness refuses any other rate. The resampling is the one of
    ``ChannelFrame.resampling(48000)``, so both give the same result. MoSQITo's
    own (an FFT of the whole signal) treats the recording as a loop and lets a
    loud end leak into the start. Released Recipes replay with another
    *resampling*, the filter that they were saved with (#775).

    Remove when: MoSQITo's ``loudness_zwtv`` accepts rates above 48 kHz and a
    loud end no longer changes the start.
    """
    if sampling_rate <= _ZWICKER_RATE:
        return channel, sampling_rate
    return resampling(sampling_rate, _ZWICKER_RATE)._process(channel), _ZWICKER_RATE


# --- Corrections after the call ------------------------------------------------


def zero_sharpness_when_too_quiet(sharpness: float, loudness: float, channel: NDArrayReal) -> float:
    """Return 0 acum for a loudness below 0.1 sone, as ``sharpness_din_tv`` does.

    Problem (#749): sharpness divides by the loudness. MoSQITo 1.2.1 sets the
    result to 0 below 0.1 sone, but skips that step for a single value, so a
    silent channel gives NaN (and one at the hearing threshold can give inf).
    A channel that contains NaN also has no loudness; it keeps MoSQITo's NaN.

    Remove when: ``sharpness_din_st`` returns 0 for silence.
    """
    if loudness < _QUIETEST_SHARPNESS_SONE and not np.isnan(channel).any():
        return 0.0
    return sharpness


# --- Metrics: before, MoSQITo, after ------------------------------------------


def loudness_zwtv(
    channel: NDArrayReal, sampling_rate: float, *, field_type: str, resampling: type[ReSampling] = ReSampling
) -> MosqitoRun:
    """Time-varying loudness of one channel in sone."""
    passed, passed_rate = lower_rate_to_48k(channel, sampling_rate, resampling=resampling)
    returned = loudness_zwtv_mosqito(passed, passed_rate, field_type=field_type)
    return MosqitoRun(passed, passed_rate, returned, result=returned[0])


def loudness_zwst(channel: NDArrayReal, sampling_rate: float, *, field_type: str) -> MosqitoRun:
    """Steady-state loudness of one channel in sone; no correction."""
    returned = loudness_zwst_mosqito(channel, sampling_rate, field_type=field_type)
    return MosqitoRun(channel, sampling_rate, returned, result=float(returned[0]))


def time_varying_length(n_samples: int, sampling_rate: float) -> int:
    """Number of values ``loudness_zwtv`` and ``sharpness_din_tv`` return for *n_samples* (#752).

    MoSQITo keeps the first of every 96 samples at 48 kHz (2 ms), so a last step
    that is not full counts too. Below 48 kHz it resamples to a length rounded
    down; above, :func:`lower_rate_to_48k` rounds up.
    """
    if sampling_rate < _ZWICKER_RATE:
        n_samples = int(_ZWICKER_RATE * n_samples / sampling_rate)
    elif sampling_rate > _ZWICKER_RATE:
        n_samples = ReSampling(sampling_rate, _ZWICKER_RATE).calculate_output_shape((n_samples,))[-1]
    return -(-n_samples // 96)


def roughness_dw(channel: NDArrayReal, sampling_rate: float, *, window: int, hop: int) -> MosqitoRun:
    """Roughness of one channel; ``result`` is (asper over time, asper/Bark by band and time)."""
    passed = lay_windows_end_to_end(channel, window, hop)
    returned = roughness_dw_mosqito(passed, sampling_rate, overlap=0)
    return MosqitoRun(passed, sampling_rate, returned, result=(np.asarray(returned[0]), returned[1]))


def roughness_dw_bark_axis(sampling_rate: float) -> Any:
    """Bark axis that ``roughness_dw`` uses, read from a MoSQITo run on 200 ms of silence."""
    return roughness_dw_mosqito(np.zeros(int(sampling_rate * 0.2)), sampling_rate, overlap=0)[2]


def sharpness_din_tv(
    channel: NDArrayReal,
    sampling_rate: float,
    *,
    weighting: str,
    field_type: str,
    resampling: type[ReSampling] = ReSampling,
) -> MosqitoRun:
    """Time-varying sharpness of one channel in acum."""
    passed, passed_rate = lower_rate_to_48k(channel, sampling_rate, resampling=resampling)
    returned = sharpness_din_tv_mosqito(passed, passed_rate, weighting=weighting, field_type=field_type, skip=0)
    return MosqitoRun(passed, passed_rate, returned, result=returned[0])


def sharpness_din_st(channel: NDArrayReal, sampling_rate: float, *, weighting: str, field_type: str) -> MosqitoRun:
    """Steady-state sharpness of one channel in acum; ``returned`` is (sone, sone/Bark, acum).

    Makes the two calls that MoSQITo's ``sharpness_din_st`` consists of, because
    that function does not return the loudness that the correction needs.
    """
    loudness, specific_loudness, _ = loudness_zwst_mosqito(channel, sampling_rate, field_type=field_type)
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpness = sharpness_din_from_loudness_mosqito(loudness, specific_loudness, weighting=weighting)
    result = zero_sharpness_when_too_quiet(float(sharpness), float(loudness), channel)
    return MosqitoRun(channel, sampling_rate, (loudness, specific_loudness, sharpness), result=result)
