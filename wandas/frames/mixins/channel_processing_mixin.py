"""Module providing mixins related to signal processing."""

import logging
import numbers
import warnings
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal, SupportsFloat, SupportsIndex, TypeAlias, TypeVar, cast, overload

from wandas.core.metadata import (
    _REF_UNSET,
    ChannelCalibration,
    ChannelMetadata,
    _format_level_unit,
    _require_amplitude_channels,
    _warn_from_caller,
)
from wandas.frames._frame_time import TimeReference, TimeValue, _local_time_range, _nearest_sample
from wandas.frames.roughness import RoughnessFrame
from wandas.pipeline.decorators import OperationCapture, recipe_operation
from wandas.processing import create_operation
from wandas.processing.semantic import InputBinding, LineageNode

from .protocols import BaseFrameProtocol, ProcessingFrameProtocol, T_Processing

T_OutputFrame = TypeVar("T_OutputFrame")
HpssIntLike: TypeAlias = SupportsIndex
HpssFloatLike: TypeAlias = SupportsFloat
HpssKernelSize: TypeAlias = HpssIntLike | tuple[HpssIntLike, HpssIntLike] | list[HpssIntLike]
HpssMargin: TypeAlias = HpssFloatLike | tuple[HpssFloatLike, HpssFloatLike] | list[HpssFloatLike]

if TYPE_CHECKING:
    from wandas.core.base_frame import BaseFrame
    from wandas.utils.types import NDArrayReal
logger = logging.getLogger(__name__)

_RUNTIME_APPLY_ARGUMENTS = {
    "func",
    "output_shape_func",
    "output_frame_class",
    "output_frame_kwargs",
    "dask_pure",
}


_INTEGRATION_UNIT_CHAIN = ("m/s^2", "m/s", "m")


def _integrated_unit(channel: ChannelMetadata, order: object) -> str:
    """Move an SI motion unit along acceleration -> velocity -> displacement."""
    if channel.unit in _INTEGRATION_UNIT_CHAIN and isinstance(order, numbers.Integral) and not isinstance(order, bool):
        position = _INTEGRATION_UNIT_CHAIN.index(channel.unit) + int(order)
        if 0 <= position < len(_INTEGRATION_UNIT_CHAIN):
            return _INTEGRATION_UNIT_CHAIN[position]
    raise ValueError(
        "Cannot infer the unit of the integrated signal\n"
        f"  Channel: {channel.label!r} in {channel.unit!r}, order {order!r}\n"
        f"  Inferred chain: {' -> '.join(_INTEGRATION_UNIT_CHAIN)}\n"
        "Pass unit= with the unit of the result."
    )


# Units of the time-varying psychoacoustic results, each with reference 1.0
# and no dB level: these quantities have no level reference.
_PSYCHOACOUSTIC_UNITS = {
    "loudness_zwtv": "sone",
    "roughness_dw": "asper",
    "roughness_dw_spec": "asper/Bark",
    "sharpness_din": "acum",
}


def _psychoacoustic_channel_metadata(
    frame: Any, operation_name: str, display_name: str | None = None
) -> list[dict[str, Any]]:
    """Return result channel descriptors in the metric's own unit.

    ``display_name`` relabels each channel as ``display_name(label)``.
    """
    unit = _PSYCHOACOUSTIC_UNITS[operation_name]
    channel_metadata = frame._metadata_after_analysis()
    for descriptor, channel in zip(channel_metadata, frame.channels, strict=True):
        if display_name is not None:
            descriptor["label"] = f"{display_name}({channel.label})"
        descriptor["calibration"] = ChannelCalibration(factor=1.0, unit=unit, ref=1.0, level="none")
    return channel_metadata


def _warn_unless_pascal(frame: Any, metric: str) -> None:
    """Warn once when a sound-quality metric takes samples in another unit as sound pressure."""
    others = [f"{ch.label!r} [{ch.unit or 'no unit'}]" for ch in frame._channel_metadata if ch.unit != "Pa"]
    if not others:
        return
    named = ", ".join(others[:3]) + (f" and {len(others) - 3} more" if len(others) > 3 else "")
    _warn_from_caller(
        f"{metric} takes the samples as sound pressure in Pa, but the unit is another one for {named}; "
        "the result is only valid for a calibrated sound pressure, so set the "
        'unit first, for example with_calibration([ChannelCalibration(factor, unit="Pa")])'
    )


def _apply_psychoacoustic(frame: Any, operation_name: str, **params: Any) -> Any:
    """Apply a time-varying psychoacoustic operation with its result unit."""
    return _apply_psychoacoustic_operation(
        frame, operation_name, create_operation(operation_name, frame.sampling_rate, **params)
    )


def _apply_psychoacoustic_operation(frame: Any, operation_name: str, operation: Any) -> Any:
    """Apply an instance of a time-varying psychoacoustic operation with its result unit."""
    _warn_unless_pascal(frame, operation_name)
    return frame._apply_operation_instance(
        operation,
        operation_name=operation_name,
        frame_metadata_updates={
            "channel_metadata": _psychoacoustic_channel_metadata(
                frame, operation_name, operation.get_display_name() or operation_name
            ),
        },
    )


def _capture_runtime_apply(args: tuple[Any, ...], params: Mapping[str, Any]) -> OperationCapture:
    """Record custom-apply history while rejecting it as a portable Recipe step."""
    if not args or not isinstance(getattr(args[0], "lineage", None), LineageNode):
        raise TypeError("Custom apply requires a Frame receiver")
    operation_params = {name: value for name, value in params.items() if name not in _RUNTIME_APPLY_ARGUMENTS}
    return OperationCapture(
        (InputBinding("frame", "frame"),),
        (args[0].lineage,),
        operation_params,
        recipe_error="Frame.apply(callable) is runtime-only; declare a stable @recipe_operation extension",
    )


def _reject_runtime_apply_recipe(_params: Mapping[str, Any]) -> None:
    """Reject runtime callables during complete portable-Recipe validation."""
    raise ValueError("Frame.apply(callable) is runtime-only")


_runtime_apply_semantic = recipe_operation(
    "wandas.custom.apply",
    capture=_capture_runtime_apply,
    validate_params=_reject_runtime_apply_recipe,
)


class ChannelProcessingMixin:
    """Mixin that provides methods related to signal processing.

    This mixin provides processing methods applied to audio signals and
    other time-series data, such as signal processing filters and
    transformation operations.
    """

    def _get_ref_values(
        self: BaseFrameProtocol,
        *,
        require_non_default: bool = False,
    ) -> list[float]:
        """Extract per-channel reference values from channel metadata.

        Args:
            require_non_default: bool. When ``True``, return an empty list unless at least one channel
                has a non-empty ``unit`` or a ``ref`` that differs from 1.0.
        """
        if not hasattr(self, "_channel_metadata") or not self._channel_metadata:
            return []
        if require_non_default and not any(ch.unit or ch.ref != 1.0 for ch in self._channel_metadata):
            return []
        return [ch.ref for ch in self._channel_metadata]

    def _apply_level_operation(
        self: ProcessingFrameProtocol,
        operation_name: str,
        *,
        _registered_name: str | None = None,
        **params: Any,
    ) -> Any:
        """Apply a dB operation with reference-bearing output metadata."""
        from wandas.processing import create_operation as create_named_operation

        _require_amplitude_channels(cast(Any, self).channels, operation_name)

        calibration_scales = [channel.calibration.factor for channel in cast(Any, self).channels]
        operation = create_named_operation(
            _registered_name or operation_name,
            self.sampling_rate,
            _calibration_scale=calibration_scales or 1.0,
            **params,
        )
        display = operation.get_display_name() or operation_name
        channel_metadata = cast(Any, self)._metadata_after_analysis()
        for descriptor, channel in zip(channel_metadata, cast(Any, self).channels, strict=True):
            descriptor["label"] = f"{display}({channel.label})"
            # Values already in dB have no further level.
            descriptor["calibration"] = ChannelCalibration(
                factor=1.0,
                unit=_format_level_unit(channel.calibration),
                ref=1.0,
                level="none",
            )

        return cast(Any, self)._apply_operation_instance(
            operation,
            operation_name=operation_name,
            frame_metadata_updates={"channel_metadata": channel_metadata},
            process_data=cast(Any, self)._data,
        )

    def _compute_scalar_metric(
        self: BaseFrameProtocol,
        operation: Any,
    ) -> "NDArrayReal":
        """Run *operation* per-channel and return a 1-D NumPy result.

        Shared post-processing logic for steady-state metrics that return one
        scalar per channel (e.g. ``loudness_zwst``, ``sharpness_din_st``).
        """
        from wandas.utils.types import NDArrayReal

        ensure_dependencies = getattr(operation, "ensure_dependencies", None)
        if ensure_dependencies is not None:
            ensure_dependencies()

        data = self.data
        if data.ndim == 1:
            data = data.reshape(1, -1)
        result = operation._process(data)
        values: NDArrayReal = result.squeeze()
        if values.ndim == 0:
            values = values.reshape(1)
        return values

    # Overload 1: no domain transition — return type matches caller's frame type.
    @overload
    @_runtime_apply_semantic
    def apply(
        self: T_Processing,
        func: Callable[..., Any],
        output_shape_func: Callable[[tuple[int, ...]], tuple[int, ...]] | None = ...,
        output_frame_class: None = ...,
        output_frame_kwargs: dict[str, Any] | None = ...,
        *,
        dask_pure: bool = ...,
        **kwargs: Any,
    ) -> T_Processing: ...

    # Overload 2: domain transition — output_frame_class determines the return
    # type statically via T_OutputFrame.
    @overload
    @_runtime_apply_semantic
    def apply(
        self: T_Processing,
        func: Callable[..., Any],
        output_shape_func: Callable[[tuple[int, ...]], tuple[int, ...]] | None = ...,
        output_frame_class: type[T_OutputFrame] = ...,
        output_frame_kwargs: dict[str, Any] | None = ...,
        *,
        dask_pure: bool = ...,
        **kwargs: Any,
    ) -> T_OutputFrame: ...

    @_runtime_apply_semantic
    def apply(
        self: T_Processing,
        func: Callable[..., Any],
        output_shape_func: Callable[[tuple[int, ...]], tuple[int, ...]] | None = None,
        output_frame_class: type[T_OutputFrame] | None = None,
        output_frame_kwargs: dict[str, Any] | None = None,
        *,
        dask_pure: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Apply a custom function to the signal.

        Builds a lazy Dask graph without calling ``func``. At materialization,
        ``func`` receives the whole channel-first NumPy array, shaped
        ``(channels, samples)`` for a ChannelFrame, including mono input.
        Return a new array with the input dtype; this API has no output-dtype
        callback. Supply ``output_shape_func`` for sample-axis shape changes
        that preserve channel count and order. Channel-count changes also need
        new channel IDs and metadata; use a standard channel operation or an
        extension that constructs the output Frame explicitly.

        The input Frame remains unchanged. Array slicing alone does not update
        sampling rate or source-time offsets; use a semantic operation such as
        ``trim()`` when appropriate. Runtime lineage is recorded, but arbitrary
        callables cannot be extracted into a Recipe. See the
        [custom processing how-to](../how-to/custom-processing.md) for the
        external Operation and Recipe extension path.

        Args:
            func: Function to apply.
            output_shape_func: Optional function to calculate output shape.
            output_frame_class: Optional frame class for the output.  When
                provided, the result is wrapped in this class instead of the
                caller's type, enabling domain transitions (e.g.
                ``ChannelFrame`` -> ``SpectralFrame``).
            output_frame_kwargs: Extra constructor keyword arguments required
                by *output_frame_class* (e.g. ``{"n_fft": 1024}``).
            dask_pure: Dask execution-control flag for delayed custom
                operations. Set to ``False`` for non-deterministic or
                side-effecting functions. This value is not forwarded to
                *func* or recorded in operation history.
            **kwargs: Additional arguments for the function. Formal ``apply``
                parameters (``func``, ``output_shape_func``,
                ``output_frame_class``, ``output_frame_kwargs``, ``dask_pure``)
                are consumed by this API and are not forwarded to the callable.

        Returns:
            New frame with the custom function applied.

        Raises:
            ValueError: If function kwargs use reserved ``sampling_rate`` or
                ``pure`` names. Pass sample rate explicitly with a different
                name, for example ``fs=frame.sampling_rate``.

        Examples:
            >>> import numpy as np
            >>> import wandas as wd
            >>> frame = wd.from_numpy(np.ones((2, 8)), sampling_rate=8000)
            >>> scaled = frame.apply(lambda data, factor: data * factor, factor=2.0)
            >>> np.allclose(scaled.to_numpy(), 2.0)
            True
        """
        from wandas.processing.custom import CustomOperation

        # Pre-validation: check for parameter name conflicts
        if "sampling_rate" in kwargs:
            raise ValueError(
                "Parameter name conflict\n"
                "  Cannot use 'sampling_rate' as a parameter in apply().\n"
                "  apply() reserves this name and does not pass a sampling rate to the function.\n"
                "  Pass the rate under another name, e.g. fs=frame.sampling_rate,\n"
                "  or read frame.sampling_rate before calling apply().\n"
                "  Suggested alternatives: 'sr', 'sample_rate', or 'fs'\n"
                f"  Received params: {list(kwargs.keys())}"
            )
        if "pure" in kwargs:
            raise ValueError(
                "Parameter name conflict\n"
                "  Cannot use 'pure' as a parameter in apply().\n"
                "  'pure' is reserved for operation purity and Dask task semantics.\n"
                "  Suggested alternative: rename the function argument to 'is_pure'.\n"
                f"  Received params: {list(kwargs.keys())}"
            )

        operation = CustomOperation(
            sampling_rate=self.sampling_rate,
            func=func,
            output_shape_func=output_shape_func,
            dask_pure=dask_pure,
            **kwargs,
        )

        return cast(Any, self)._apply_operation_instance(
            operation,
            output_frame_class=output_frame_class,
            output_frame_kwargs=output_frame_kwargs,
        )

    @recipe_operation("wandas.audio.highpass_filter", version=2)
    def high_pass_filter(self: T_Processing, cutoff: float, order: int = 4) -> T_Processing:
        """Apply a high-pass filter to the signal.

        The filter runs forwards and backwards, so it adds no delay, the level at
        the cutoff is -6.02 dB, and the slope is that of twice the ``order``.

        Args:
            cutoff: Filter cutoff frequency (Hz)
            order: Filter order. Default is 4.

        Returns:
            New ChannelFrame after filter application

        Raises:
            ValueError: If the cutoff is outside ``(0, Nyquist)``. When the result
                is computed, ``scipy.signal.sosfiltfilt`` also raises it if a
                channel is no longer than its padding.
        """
        logger.debug(f"Setting up highpass filter: cutoff={cutoff}, order={order} (lazy)")
        result = self._apply_named_operation("highpass_filter", cutoff=cutoff, order=order)
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.lowpass_filter", version=2)
    def low_pass_filter(self: T_Processing, cutoff: float, order: int = 4) -> T_Processing:
        """Apply a low-pass filter to the signal.

        The filter runs forwards and backwards, so it adds no delay, the level at
        the cutoff is -6.02 dB, and the slope is that of twice the ``order``.

        Args:
            cutoff: Filter cutoff frequency (Hz)
            order: Filter order. Default is 4.

        Returns:
            New ChannelFrame after filter application

        Raises:
            ValueError: If the cutoff is outside ``(0, Nyquist)``. When the result
                is computed, ``scipy.signal.sosfiltfilt`` also raises it if a
                channel is no longer than its padding.
        """
        logger.debug(f"Setting up lowpass filter: cutoff={cutoff}, order={order} (lazy)")
        result = self._apply_named_operation("lowpass_filter", cutoff=cutoff, order=order)
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.bandpass_filter", version=2)
    def band_pass_filter(self: T_Processing, low_cutoff: float, high_cutoff: float, order: int = 4) -> T_Processing:
        """Apply a band-pass filter to the signal.

        The filter runs forwards and backwards, so it adds no delay, the level at
        each cutoff is -6.02 dB, and the slope is that of twice the ``order``.

        Args:
            low_cutoff: Lower cutoff frequency (Hz)
            high_cutoff: Higher cutoff frequency (Hz)
            order: Order of the Butterworth prototype. Default is 4. The
                band-pass filter itself has order ``2 * order``.

        Returns:
            New ChannelFrame after filter application

        Raises:
            ValueError: If either cutoff is outside ``(0, Nyquist)`` or
                ``low_cutoff >= high_cutoff``. When the result
                is computed, ``scipy.signal.sosfiltfilt`` also raises it if a
                channel is no longer than its padding.
        """
        logger.debug(
            f"Setting up bandpass filter: low_cutoff={low_cutoff}, high_cutoff={high_cutoff}, order={order} (lazy)"
        )
        result = self._apply_named_operation(
            "bandpass_filter",
            low_cutoff=low_cutoff,
            high_cutoff=high_cutoff,
            order=order,
        )
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.bandstop_filter")
    def band_stop_filter(self: T_Processing, low_cutoff: float, high_cutoff: float, order: int = 4) -> T_Processing:
        """Remove one frequency band from the signal.

        The filter runs forwards and backwards, so it adds no delay, the level at
        each cutoff is -6.02 dB, and the slope is that of twice the ``order``.

        Args:
            low_cutoff: Lower cutoff frequency (Hz)
            high_cutoff: Higher cutoff frequency (Hz)
            order: Order of the Butterworth prototype. Default is 4. The
                band-stop filter itself has order ``2 * order``.

        Returns:
            New ChannelFrame after filter application

        Raises:
            ValueError: If either cutoff is outside ``(0, Nyquist)`` or
                ``low_cutoff >= high_cutoff``. When the result
                is computed, ``scipy.signal.sosfiltfilt`` also raises it if a
                channel is no longer than its padding.

        Examples:
            >>> without_hum = signal.band_stop_filter(45, 55)
        """
        logger.debug(
            f"Setting up bandstop filter: low_cutoff={low_cutoff}, high_cutoff={high_cutoff}, order={order} (lazy)"
        )
        result = self._apply_named_operation(
            "bandstop_filter",
            low_cutoff=low_cutoff,
            high_cutoff=high_cutoff,
            order=order,
        )
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.highpass_filter", version=1)
    def _high_pass_filter_recipe_v1(self: T_Processing, cutoff: float, order: int = 4) -> T_Processing:
        """Replay the released Recipe v1 transfer-function filter numerics."""
        from wandas.processing.filters import _RecipeHighPassFilterV1

        operation = _RecipeHighPassFilterV1(self.sampling_rate, cutoff=cutoff, order=order)
        result = cast(Any, self)._apply_operation_instance(operation, operation_name="highpass_filter")
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.lowpass_filter", version=1)
    def _low_pass_filter_recipe_v1(self: T_Processing, cutoff: float, order: int = 4) -> T_Processing:
        """Replay the released Recipe v1 transfer-function filter numerics."""
        from wandas.processing.filters import _RecipeLowPassFilterV1

        operation = _RecipeLowPassFilterV1(self.sampling_rate, cutoff=cutoff, order=order)
        result = cast(Any, self)._apply_operation_instance(operation, operation_name="lowpass_filter")
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.bandpass_filter", version=1)
    def _band_pass_filter_recipe_v1(
        self: T_Processing, low_cutoff: float, high_cutoff: float, order: int = 4
    ) -> T_Processing:
        """Replay the released Recipe v1 transfer-function filter numerics."""
        from wandas.processing.filters import _RecipeBandPassFilterV1

        operation = _RecipeBandPassFilterV1(
            self.sampling_rate, low_cutoff=low_cutoff, high_cutoff=high_cutoff, order=order
        )
        result = cast(Any, self)._apply_operation_instance(operation, operation_name="bandpass_filter")
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.normalize")
    def normalize(
        self: T_Processing,
        norm: float | None = float("inf"),
        axis: int | None = -1,
        threshold: float | None = None,
        fill: bool | None = None,
    ) -> T_Processing:
        """Normalize signal levels using NumPy-based normalization.

        This method normalizes the signal amplitude according to the specified norm.

        Args:
            norm: Norm type. Default is np.inf (maximum absolute value normalization).
                Supported values:
                - np.inf: Maximum absolute value normalization
                - -np.inf: Minimum absolute value normalization
                - 0: Peak normalization
                - float: Lp norm
                - None: No normalization
            axis: Axis along which to normalize. Default is -1 (time axis).
                - -1: Normalize along time axis (each channel independently)
                - None: Global normalization across all axes
                - int: Normalize along specified axis
            threshold: Threshold below which values are considered zero.
                If None, no threshold is applied.
            fill: Value to fill when the norm is zero.
                If None, the zero vector remains zero.

        Returns:
            New ChannelFrame containing the normalized signal

        Examples:
            >>> import wandas as wd
            >>> signal = wd.read("audio.wav")
            >>> # Normalize to maximum absolute value of 1.0 (per channel)
            >>> normalized = signal.normalize()
            >>> # Global normalization across all channels
            >>> normalized_global = signal.normalize(axis=None)
            >>> # L2 normalization
            >>> normalized_l2 = signal.normalize(norm=2)
        """
        logger.debug(f"Setting up normalize: norm={norm}, axis={axis}, threshold={threshold}, fill={fill} (lazy)")
        result = self._apply_named_operation("normalize", norm=norm, axis=axis, threshold=threshold, fill=fill)
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.remove_dc")
    def remove_dc(self: T_Processing) -> T_Processing:
        """Remove DC component (DC offset) from the signal.

        This method removes the DC (direct current) component by subtracting
        the mean value from each channel. This is equivalent to centering the
        signal around zero.

        Returns:
            New ChannelFrame with DC component removed

        Examples:
            >>> import wandas as wd
            >>> import numpy as np
            >>> # Create signal with DC offset
            >>> signal = wd.read("audio.wav")
            >>> signal_with_dc = signal + 2.0  # Add DC offset
            >>> # Remove DC offset
            >>> signal_clean = signal_with_dc.remove_dc()
            >>> # Verify DC removal
            >>> assert np.allclose(signal_clean.data.mean(axis=1), 0, atol=1e-10)

        Notes:
            - This operation is performed per channel
            - Equivalent to applying a high-pass filter with very low cutoff
            - Useful for removing sensor drift or measurement offset
        """
        logger.debug("Setting up DC removal (lazy)")
        result = self._apply_named_operation("remove_dc")
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.envelope")
    def envelope(self: T_Processing) -> T_Processing:
        """Return the amplitude envelope (magnitude of the analytic signal).

        Each channel becomes ``abs(scipy.signal.hilbert(x))`` over its whole
        time axis, computed lazily. The sampling rate, length and
        ``source_time_offset`` are kept, labels become ``env(<label>)``, and
        the result is in the calibrated
        input unit (calibration is applied first). float32 input stays float32.
        SciPy's FFT-based analytic signal assumes a periodic signal, so the
        first and last samples carry edge effects. Band-pass filter around a
        resonance first to get the envelope of that band, then take its
        spectrum to see modulation (fault) frequencies.

        Returns:
            New ChannelFrame containing the envelope of each channel.

        Examples:
            >>> import wandas as wd
            >>> signal = wd.read("bearing.wav")
            >>> env = signal.band_pass_filter(2000, 4000).envelope()
            >>> envelope_spectrum = env.remove_dc().fft()
        """
        return cast(T_Processing, self._apply_named_operation("envelope"))

    @recipe_operation("wandas.audio.integrate")
    def integrate(self: T_Processing, order: int = 1, unit: str | None = None) -> T_Processing:
        """Integrate each channel in time with the trapezoidal rule.

        Uses ``scipy.integrate.cumulative_trapezoid``, starting from 0 at the
        first sample. Calibration is applied first. Integration amplifies low
        frequencies, so a DC offset or low-frequency noise in the input grows
        into a drift: apply :meth:`high_pass_filter` to the result, below the
        band of interest. For displacement, filter after each integration.

        Each integration with the trapezoidal rule reads low at high
        frequencies: -0.2 dB at 1/12 of the sampling rate and -0.85 dB at 1/6.

        Args:
            order: Number of integrations, at least 1. ``1`` turns acceleration
                into velocity, ``2`` into displacement.
            unit: Unit of the result. When omitted, ``m/s^2``, ``m/s`` and
                ``m`` are moved along that chain by ``order``; other units need
                ``unit``.

        Returns:
            New ChannelFrame with the integrated signal in the result unit.

        Raises:
            ValueError: If ``order`` is not an integer of at least 1, or the
                result unit cannot be inferred.

        Examples:
            >>> accel = wd.read("accel.wav").with_calibration([wd.ChannelCalibration(0.01, "m/s^2")])
            >>> velocity = accel.integrate().high_pass_filter(cutoff=10.0)
            >>> displacement = velocity.integrate().high_pass_filter(cutoff=10.0)
        """
        from wandas.processing import create_operation as create_named_operation

        operation = create_named_operation("integrate", self.sampling_rate, order=order)
        channels = cast(Any, self).channels
        units = [unit if unit is not None else _integrated_unit(channel, order) for channel in channels]
        display = operation.get_display_name() or "integrate"
        channel_metadata = cast(Any, self)._metadata_after_analysis()
        for descriptor, channel, result_unit in zip(channel_metadata, channels, units, strict=True):
            descriptor["label"] = f"{display}({channel.label})"
            descriptor["calibration"] = ChannelCalibration(
                factor=1.0, unit=result_unit, level=channel.calibration.level
            )
        result = cast(Any, self)._apply_operation_instance(
            operation,
            operation_name="integrate",
            frame_metadata_updates={"channel_metadata": channel_metadata},
        )
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.a_weighting", version=2)
    def a_weighting(self: T_Processing) -> T_Processing:
        """Apply A-weighting filter to the signal.

        A-weighting adjusts the frequency response to approximate human
        auditory perception using the implemented digital curve. This returns
        a weighted linear waveform in the input unit; it does not calculate
        RMS or convert to dB. No sound-level-meter conformance is implied.

        Returns:
            New ChannelFrame containing the A-weighted signal
        """
        from wandas.processing.filters import AWeighting

        result = self._apply_named_operation("a_weighting")
        cast(Any, self)._keep_blocks_weighted(result, AWeighting(self.sampling_rate))
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.a_weighting", version=1)
    def _a_weighting_recipe_v1(self: T_Processing) -> T_Processing:
        """Replay the released Recipe v1 bilinear-only A-weighting numerics."""
        from wandas.processing.filters import _RecipeAWeightingV1

        operation = _RecipeAWeightingV1(self.sampling_rate)
        result = cast(Any, self)._apply_operation_instance(operation, operation_name="a_weighting")
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.abs")
    def abs(self: T_Processing) -> T_Processing:
        """Compute the absolute value of the signal.

        Returns:
            New ChannelFrame containing the absolute values
        """
        result = self._apply_named_operation("abs")
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.power", version=2)
    def power(self: T_Processing, exponent: float = 2.0) -> T_Processing:
        """Compute the power of the signal.

        Like ``frame ** exponent``, the result unit and reference are raised to
        ``exponent``: ``Pa`` becomes ``Pa^2`` with reference ``4e-10``, and a
        squared amplitude quantity is a power quantity, whose dB level uses
        ``10 * log10``.

        Args:
            exponent: Exponent to raise the signal to. Default is 2.0.

        Returns:
            New ChannelFrame containing the powered signal
        """
        from wandas.core._unit_rules import raised
        from wandas.processing import create_operation as create_named_operation

        operation = create_named_operation("power", self.sampling_rate, exponent=exponent)
        display = operation.get_display_name() or "power"
        channel_metadata = cast(Any, self)._metadata_after_analysis()
        for descriptor, channel in zip(channel_metadata, cast(Any, self).channels, strict=True):
            descriptor["label"] = f"{display}({channel.label})"
            descriptor["calibration"] = raised(descriptor["calibration"], float(exponent))
        result = cast(Any, self)._apply_operation_instance(
            operation,
            operation_name="power",
            frame_metadata_updates={"channel_metadata": channel_metadata},
        )
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.power", version=1)
    def _power_recipe_v1(self: T_Processing, exponent: float = 2.0) -> T_Processing:
        """Replay released Recipe v1, whose result kept the input channel unit."""
        return cast(T_Processing, self._apply_named_operation("power", exponent=exponent))

    def _reduce_channels(self: T_Processing, op: str, *, recipe_v1: bool = False) -> T_Processing:
        """Helper to reduce all channels with the given operation ('sum' or 'mean').

        The reduced channel keeps the unit, the reference when every channel also
        shares it, and the first channel's source-time offset, like the left
        operand of binary arithmetic. ``recipe_v1`` replays the released contract:
        the reference resets to the unit default and differing offsets reset to 0.
        """
        from wandas.processing import create_operation

        if op == "sum":
            label = "sum"
        elif op == "mean":
            label = "mean"
        else:
            raise ValueError(f"Unsupported reduction operation: {op}")
        operation = create_operation(op, self.sampling_rate)
        reduced_data = operation.process(self._effective_data)

        units = [ch.unit for ch in self._channel_metadata]
        reduced_unit = units[0] if all(u == units[0] for u in units) else ""
        domains = {(ch.unit, ch.ref) for ch in self._channel_metadata}
        reduced_ref = self._channel_metadata[0].ref if not recipe_v1 and len(domains) == 1 else _REF_UNSET

        levels = {ch.calibration.level for ch in self._channel_metadata}
        reduced_level = levels.pop() if len(levels) == 1 else "none"

        reduced_extra = {"source_extras": [ch.extra for ch in self._channel_metadata]}
        new_channel_metadata = [
            ChannelMetadata(
                label=label,
                calibration=ChannelCalibration(unit=reduced_unit, ref=reduced_ref, level=reduced_level),
                extra=reduced_extra,
            )
        ]
        source_time_offset = cast(Any, self).source_time_offset
        reduced_source_time_offset = (
            source_time_offset[:1] if not recipe_v1 or (source_time_offset == source_time_offset[0]).all() else 0.0
        )
        new_metadata = self._updated_metadata(op, {})
        result = self._create_new_instance(
            data=reduced_data,
            metadata=new_metadata,
            channel_metadata=new_channel_metadata,
            source_time_offset=reduced_source_time_offset,
            lineage=cast(Any, self)._required_semantic_lineage(),
        )
        return result

    @recipe_operation("wandas.audio.sum", version=2)
    def sum(self: T_Processing) -> T_Processing:
        """Sum all channels.

        The result keeps the unit and reference shared by all channels and
        the first channel's source-time offset.

        Returns:
            A new ChannelFrame with summed signal.
        """
        return cast(T_Processing, cast(Any, self)._reduce_channels("sum"))

    @recipe_operation("wandas.audio.mean", version=2)
    def mean(self: T_Processing) -> T_Processing:
        """Average all channels.

        The result keeps the unit and reference shared by all channels and
        the first channel's source-time offset.

        Returns:
            A new ChannelFrame with averaged signal.
        """
        return cast(T_Processing, cast(Any, self)._reduce_channels("mean"))

    @recipe_operation("wandas.audio.sum", version=1)
    def _sum_recipe_v1(self: T_Processing) -> T_Processing:
        """Replay the released Recipe v1 reference and offset resets."""
        return cast(T_Processing, cast(Any, self)._reduce_channels("sum", recipe_v1=True))

    @recipe_operation("wandas.audio.mean", version=1)
    def _mean_recipe_v1(self: T_Processing) -> T_Processing:
        """Replay the released Recipe v1 reference and offset resets."""
        return cast(T_Processing, cast(Any, self)._reduce_channels("mean", recipe_v1=True))

    @recipe_operation("wandas.audio.trim", version=1)
    def _trim_recipe_v1(
        self: T_Processing,
        start: float = 0,
        end: float | None = None,
    ) -> T_Processing:
        """Replay the released array-operation contract for saved Recipe plans."""
        if end is None:
            end = self.duration
        if start > end:
            raise ValueError("start must be less than end")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            operation = create_operation("trim", self.sampling_rate, start=start, end=end)
        start_sample = int(start * self.sampling_rate)
        return cast(
            T_Processing,
            cast(Any, self)._apply_operation_instance(
                operation,
                operation_name="trim",
                frame_metadata_updates={
                    "source_time_offset": cast(Any, self).source_time_offset + start_sample / self.sampling_rate,
                },
            ),
        )

    @recipe_operation("wandas.frame.time_slice", version=2)
    def trim(
        self: T_Processing,
        start: TimeValue | None = None,
        end: TimeValue | None = None,
        *,
        reference: TimeReference = "local",
    ) -> T_Processing:
        """Trim the signal to the half-open time range ``[start, end)``.

        Times are seconds, or strings with the units ``h``, ``min``, ``s`` and
        ``ms`` such as ``"1min30s"``. Each time is rounded to the nearest sample,
        with halves rounded up.

        Args:
            start: Start time. None keeps the signal from its first sample.
            end: End time, excluded. None keeps the signal to its end.
            reference: ``"local"`` measures times from the first sample of this
                frame, so ``trim(90, 120).trim(2, 5)`` is 92 s to 95 s of the
                source. ``"source"`` measures them on the original source
                timeline (``source_time``), which needs one source offset shared
                by every channel.

        Returns:
            New ChannelFrame containing the trimmed signal. The operation is a
                lazy structural time slice: channel labels, calibration, metadata,
                and channel IDs are preserved, while source-time offsets advance
                to the first selected sample. A range reaching past the signal is
                clipped to it.

        Raises:
            TypeError: If a time string has no unit or an unknown one.
            ValueError: If either time is negative, end is earlier than start, or
                ``reference="source"`` is used on channels with different source
                offsets.

        Examples:
            >>> frame.trim("1min30s", "2min")
            >>> frame.trim(5, reference="source")
        """
        local_start, local_end = _local_time_range(self, start, end, reference)
        start_sample = 0 if local_start is None else _nearest_sample(local_start, self.sampling_rate, self.n_samples)
        end_sample = (
            self.n_samples if local_end is None else _nearest_sample(local_end, self.sampling_rate, self.n_samples)
        )
        result = cast(Any, self)[slice(None), slice(start_sample, end_sample)]
        return cast(T_Processing, result)

    @recipe_operation("wandas.frame.time_slice", version=1)
    def _time_slice_recipe_v1(
        self: T_Processing,
        start: float = 0,
        end: float | None = None,
    ) -> T_Processing:
        """Replay the released contract that truncated times to samples."""
        if start < 0 or (end is not None and end < 0):
            raise ValueError("Trim times must be non-negative")
        if end is not None and start > end:
            raise ValueError("start must be less than or equal to end")
        start_sample = int(start * self.sampling_rate)
        end_sample = self.n_samples if end is None else int(end * self.sampling_rate)
        result = cast(Any, self)[slice(None), slice(start_sample, end_sample)]
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.fix_length")
    def fix_length(
        self: T_Processing,
        length: int | None = None,
        duration: float | None = None,
    ) -> T_Processing:
        """Adjust the signal to the specified length.

        Args:
            duration: Signal length in seconds
            length: Signal length in samples

        Returns:
            New ChannelFrame containing the adjusted signal
        """

        result = self._apply_named_operation("fix_length", length=length, duration=duration)
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.rms_trend", version=3)
    def rms_trend(
        self: T_Processing,
        frame_length: int = 2048,
        hop_length: int = 512,
        dB: bool = False,  # noqa: N803
        Aw: bool = False,  # noqa: N803
    ) -> T_Processing:
        """Compute a linear RMS trend or an RMS amplitude level.

        This method calculates root mean square over centered, zero-padded
        sliding windows. Calibration is applied per channel. With ``dB=False``
        the output is linear and retains each channel's physical unit. With
        ``dB=True`` the output is ``20 * log10(max(window_rms / channel_ref,
        1e-12))``, bounded below by -240 dB. It is dB SPL only when the signal
        is pressure in Pa and the reference is ``2e-5 Pa``.

        The padding lowers the values whose window reaches past either end. With
        the default lengths, the first value of a steady tone reads -3.0 dB and
        the second -1.25 dB. The last values are lowered too, by an amount that
        depends on how far their windows reach past the end.

        Args:
            frame_length: Size of the sliding window in samples. Default is 2048.
            hop_length: Hop length between windows in samples. Default is 512.
            dB: Return amplitude level relative to each channel reference.
                Default is False.
            Aw: Apply the implemented A-frequency-weighting filter before RMS.
                Default is False.

        Returns:
            New lazy ChannelFrame with shape ``(n_channels, n_frames)``.
                Linear output retains the physical channel unit; dB output encodes
                its original reference in the channel unit (for example,
                ``dB SPL re 2e-05 Pa``). Its sampling rate is divided by
                ``hop_length``. The input Frame remains unchanged and the result
                carries the new operation in lineage.

        Raises:
            ValueError: If the window parameters or channel references are
                invalid for the input Frame.
        """
        # Access _channel_metadata to retrieve reference values
        ref_values = cast(ProcessingFrameProtocol, self)._get_ref_values()

        params = {
            "frame_length": frame_length,
            "hop_length": hop_length,
            "dB": dB,
            "Aw": Aw,
            **({"ref": ref_values} if ref_values else {}),
        }
        if dB:
            result = cast(Any, self)._apply_level_operation("rms_trend", **params)
        else:
            result = self._apply_named_operation("rms_trend", **params)

        # Sampling rate update is handled by the Operation class
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.rms_trend", version=2)
    def _rms_trend_recipe_v2(
        self: T_Processing,
        frame_length: int = 2048,
        hop_length: int = 512,
        dB: bool = False,  # noqa: N803
        Aw: bool = False,  # noqa: N803
    ) -> T_Processing:
        """Replay the released Recipe v2 numerics with the bilinear-only A filter."""
        ref_values = cast(ProcessingFrameProtocol, self)._get_ref_values()
        params = {
            "frame_length": frame_length,
            "hop_length": hop_length,
            "dB": dB,
            "Aw": Aw,
            **({"ref": ref_values} if ref_values else {}),
        }
        return cast(T_Processing, cast(Any, self)._apply_released_level_operation("rms_trend", level=dB, params=params))

    def _apply_released_level_operation(
        self: T_Processing,
        operation_name: str,
        *,
        level: bool,
        params: dict[str, Any],
    ) -> Any:
        """Apply the private replay operation ``_recipe_<name>_v2`` under the public name."""
        registered_name = f"_recipe_{operation_name}_v2"
        if level:
            return cast(Any, self)._apply_level_operation(operation_name, _registered_name=registered_name, **params)
        from wandas.processing import create_operation

        operation = create_operation(registered_name, self.sampling_rate, **params)
        return cast(Any, self)._apply_operation_instance(operation, operation_name=operation_name)

    @recipe_operation("wandas.audio.sound_level", version=3)
    def sound_level(
        self: T_Processing,
        freq_weighting: Literal["A", "C", "Z"] | None = "Z",
        time_weighting: Literal["Fast", "Slow"] = "Fast",
        dB: bool = False,  # noqa: N803
    ) -> T_Processing:
        """Compute a frequency- and time-weighted RMS or reference-relative level.

        The selected frequency weighting is applied first. Squared samples are
        then smoothed by a first-order exponential filter using 125 ms (Fast)
        or 1 s (Slow). With ``dB=False`` the square root is returned in the
        calibrated input unit. With ``dB=True`` the result is
        ``10 * log10(max(smoothed_power / channel_ref**2, 1e-20))``, bounded
        below by -200 dB. A Pa channel whose reference is ``2e-5 Pa`` yields
        dB SPL; an uncalibrated channel yields relative dB re 1 input unit.

        This method validates the implemented filters and time constants, not
        the complete tolerance, detector, calibration, or directional-response
        requirements of an IEC/JIS sound-level meter.

        Args:
            freq_weighting: Implemented frequency-weighting curve: ``"A"``,
                ``"C"``, or flat ``"Z"``. ``None`` is treated as ``"Z"``.
            time_weighting: Exponential time constant: ``"Fast"`` (125 ms) or
                ``"Slow"`` (1 s).
            dB: Return level relative to the channel reference when ``True``;
                otherwise return linear time-weighted RMS.

        Returns:
            New lazy ChannelFrame with shape ``(n_channels, n_samples)`` and
                the input sampling rate. Linear output retains the physical channel
                unit; dB output encodes its original reference in the channel unit
                (for example, ``dB SPL re 2e-05 Pa``). The input Frame remains
                unchanged and the result preserves metadata while extending
                lineage.

        Raises:
            ValueError: If the frequency/time weighting or channel references
                are invalid for the input Frame.
        """
        ref_values = cast(ProcessingFrameProtocol, self)._get_ref_values(
            require_non_default=True,
        )

        params = {
            "freq_weighting": freq_weighting,
            "time_weighting": time_weighting,
            "dB": dB,
            **({"ref": ref_values} if ref_values else {}),
        }
        if dB:
            result = cast(Any, self)._apply_level_operation("sound_level", **params)
        else:
            result = self._apply_named_operation("sound_level", **params)
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.sound_level", version=2)
    def _sound_level_recipe_v2(
        self: T_Processing,
        freq_weighting: Literal["A", "C", "Z"] | None = "Z",
        time_weighting: Literal["Fast", "Slow"] = "Fast",
        dB: bool = False,  # noqa: N803
    ) -> T_Processing:
        """Replay the released Recipe v2 numerics with the bilinear-only filters."""
        ref_values = cast(ProcessingFrameProtocol, self)._get_ref_values(
            require_non_default=True,
        )
        params = {
            "freq_weighting": freq_weighting,
            "time_weighting": time_weighting,
            "dB": dB,
            **({"ref": ref_values} if ref_values else {}),
        }
        return cast(
            T_Processing, cast(Any, self)._apply_released_level_operation("sound_level", level=dB, params=params)
        )

    @recipe_operation("wandas.audio.channel_difference")
    def channel_difference(self: T_Processing, other_channel: int | str = 0) -> T_Processing:
        """Compute index-wise differences between channels.

        ``channel_difference`` subtracts the selected reference channel from
        each channel at the current array indices. It does not compare
        per-channel ``source_time_offset`` values and does not perform
        source-time alignment.

        Args:
            other_channel: Index or label of the reference channel. Default is 0.

        Returns:
            New ChannelFrame containing the channel difference with the input
                source-time offsets preserved.
        """
        # label2index is a method of BaseFrame
        if isinstance(other_channel, str) and hasattr(self, "label2index"):
            other_channel = self.label2index(other_channel)

        result = self._apply_named_operation("channel_difference", other_channel=other_channel)
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.resampling", version=3)
    def resampling(
        self: T_Processing,
        target_sr: float,
        **kwargs: Any,
    ) -> T_Processing:
        """Resample audio data.

        A linear-phase filter keeps frequencies up to 0.90 of the lower Nyquist
        frequency (7.2 kHz when resampling to 16 kHz) within 0.1 dB, and weakens
        those from 1.05 of it, which would fold back, by more than 80 dB. The
        result keeps its alignment in time.

        A ratio that is not simple, such as that of a measured 44100.123 Hz to
        48000 Hz, is taken to 8 significant digits: the time shifts by at most
        36 µs in an hour, less than the clock of a recorder is off. Ratios
        between whole-hertz rates up to 65,536 Hz stay exact.

        Args:
            target_sr: Target sampling rate (Hz)
            **kwargs: Additional resampling parameters

        Returns:
            Resampled ChannelFrame
        """
        return cast(
            T_Processing,
            self._apply_named_operation(
                "resampling",
                target_sr=target_sr,
                **kwargs,
            ),
        )

    @recipe_operation("wandas.audio.resampling", version=2)
    def _resampling_recipe_v2(self: T_Processing, target_sr: float) -> T_Processing:
        """Replay the released Recipe v2, which followed more digits of the ratio."""
        from wandas.processing.temporal import _RecipeReSamplingV2

        operation = _RecipeReSamplingV2(self.sampling_rate, target_sr=target_sr)
        return cast(T_Processing, cast(Any, self)._apply_operation_instance(operation, operation_name="resampling"))

    @recipe_operation("wandas.audio.resampling", version=1)
    def _resampling_recipe_v1(self: T_Processing, target_sr: float) -> T_Processing:
        """Replay the released Recipe v1, whose filter let more fold back."""
        from wandas.processing.temporal import _RecipeReSamplingV1

        operation = _RecipeReSamplingV1(self.sampling_rate, target_sr=target_sr)
        return cast(T_Processing, cast(Any, self)._apply_operation_instance(operation, operation_name="resampling"))

    def _hpss(
        self: T_Processing,
        operation_name: str,
        kernel_size: HpssKernelSize = 31,
        power: HpssFloatLike = 2,
        margin: HpssMargin = 1,
        n_fft: HpssIntLike = 2048,
        hop_length: HpssIntLike | None = None,
        win_length: HpssIntLike | None = None,
        window: "Any" = "hann",
        center: bool = True,
        pad_mode: "str" = "constant",
    ) -> T_Processing:
        """Shared implementation for HPSS harmonic/percussive extraction."""
        result = self._apply_named_operation(
            operation_name,
            kernel_size=kernel_size,
            power=power,
            margin=margin,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=center,
            pad_mode=pad_mode,
        )
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.hpss_harmonic", extras=("effects",))
    def hpss_harmonic(
        self: T_Processing,
        kernel_size: HpssKernelSize = 31,
        power: HpssFloatLike = 2,
        margin: HpssMargin = 1,
        n_fft: HpssIntLike = 2048,
        hop_length: HpssIntLike | None = None,
        win_length: HpssIntLike | None = None,
        window: "Any" = "hann",
        center: bool = True,
        pad_mode: "str" = "constant",
    ) -> T_Processing:
        """
        Extract harmonic components using HPSS
         (Harmonic-Percussive Source Separation).

        This method separates the harmonic (tonal) components from the signal.

        Args:
            kernel_size: Median filter size for HPSS.
            power: Exponent for the Weiner filter used in HPSS.
            margin: Margin size for the separation.
            n_fft: Size of FFT window.
            hop_length: Hop length for STFT.
            win_length: Window length for STFT.
            window: Window type for STFT.
            center: If True, center the frames.
            pad_mode: Padding mode for STFT.

        Returns:
            A new ChannelFrame containing the harmonic components.
        """
        return cast(
            T_Processing,
            self._hpss(
                "hpss_harmonic",
                kernel_size=kernel_size,
                power=power,
                margin=margin,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=center,
                pad_mode=pad_mode,
            ),
        )

    @recipe_operation("wandas.audio.hpss_percussive", extras=("effects",))
    def hpss_percussive(
        self: T_Processing,
        kernel_size: HpssKernelSize = 31,
        power: HpssFloatLike = 2,
        margin: HpssMargin = 1,
        n_fft: HpssIntLike = 2048,
        hop_length: HpssIntLike | None = None,
        win_length: HpssIntLike | None = None,
        window: "Any" = "hann",
        center: bool = True,
        pad_mode: "str" = "constant",
    ) -> T_Processing:
        """
        Extract percussive components using HPSS
        (Harmonic-Percussive Source Separation).

        This method separates the percussive (tonal) components from the signal.

        Args:
            kernel_size: Median filter size for HPSS.
            power: Exponent for the Weiner filter used in HPSS.
            margin: Margin size for the separation.

        Returns:
            A new ChannelFrame containing the harmonic components.
        """
        return cast(
            T_Processing,
            self._hpss(
                "hpss_percussive",
                kernel_size=kernel_size,
                power=power,
                margin=margin,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=center,
                pad_mode=pad_mode,
            ),
        )

    @recipe_operation("wandas.audio.loudness_zwtv", version=4, extras=("psychoacoustic",))
    def loudness_zwtv(self: T_Processing, field_type: Literal["free", "diffuse"] = "free") -> T_Processing:
        """
        Calculate time-varying loudness using Zwicker method (ISO 532-1:2017).

        This method computes the loudness of non-stationary signals according to
        the Zwicker method, as specified in ISO 532-1:2017. The loudness is
        calculated in sones, where a doubling of sones corresponds to a doubling
        of perceived loudness.

        Args:
            field_type: Type of sound field. Options:
                - 'free': Free field (sound from a specific direction)
                - 'diffuse': Diffuse field (sound from all directions)
                Default is 'free'.

        Returns:
            New ChannelFrame containing time-varying loudness values in sones.
                Each channel is processed independently, and its unit is
                ``sone`` with reference 1.0.
                The output sampling rate is adjusted based on the loudness
                calculation time resolution (typically ~500 Hz for 2ms steps).

        Raises:
            ValueError: If field_type is not 'free' or 'diffuse'

        Examples:
            Calculate loudness for a signal:
            >>> import wandas as wd
            >>> calibration = wd.ChannelCalibration(20.0, "Pa")  # Pa at full scale
            >>> signal = wd.read("audio.wav").with_calibration([calibration])
            >>> loudness = signal.loudness_zwtv(field_type="free")
            >>> loudness.plot(title="Time-varying Loudness")

            Compare free field and diffuse field:
            >>> loudness_free = signal.loudness_zwtv(field_type="free")
            >>> loudness_diffuse = signal.loudness_zwtv(field_type="diffuse")

        Notes:
            - The samples are taken as sound pressure in Pa. A channel in another
              unit, such as ``FS`` of an audio file, gives a warning; apply
              ``with_calibration()`` with the unit ``Pa`` first.
            - A channel that contains NaN does not give NaN here: MoSQITo
              returns finite values for it, and from the first NaN onwards
              the loudness decays towards 0 sone, so the result looks valid.
              Check the input first, for example with
              ``np.isnan(frame.data).any()``.
            - A signal sampled above 48 kHz is resampled to 48 kHz first, the
              rate the calculation is defined for, as
              ``resampling(48000)`` does
            - The output contains time-varying loudness values in sones
            - Typical loudness: 1 sone ≈ 40 phon (loudness level)
            - The time resolution is approximately 2ms (determined by the algorithm)
            - For multi-channel signals, loudness is calculated per channel
            - The output sampling rate is updated to reflect the time resolution

            **Time axis convention:**
            The time axis in the returned frame represents the start time of
            each 2ms analysis step. This differs slightly from the MoSQITo
            library, which uses the center time of each step. For example:

            - wandas time: [0.000s, 0.002s, 0.004s, ...] (step start)
            - MoSQITo time: [0.001s, 0.003s, 0.005s, ...] (step center)

            The difference is very small (~1ms) and does not affect the loudness
            values themselves. This design choice ensures consistency with
            wandas's time axis convention across all frame types.

        References:
            ISO 532-1:2017, "Acoustics — Methods for calculating loudness —
            Part 1: Zwicker method"
        """
        result = _apply_psychoacoustic(self, "loudness_zwtv", field_type=field_type)
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.loudness_zwtv", version=3, extras=("psychoacoustic",))
    def _loudness_zwtv_recipe_v3(self: T_Processing, field_type: Literal["free", "diffuse"] = "free") -> T_Processing:
        """Replay released Recipe v3, which lowered rates above 48 kHz with resampling v2."""
        from wandas.processing.psychoacoustic import _RecipeLoudnessZwtvV3

        operation = _RecipeLoudnessZwtvV3(self.sampling_rate, field_type=field_type)
        return cast(T_Processing, _apply_psychoacoustic_operation(self, "loudness_zwtv", operation))

    @recipe_operation("wandas.audio.loudness_zwtv", version=2, extras=("psychoacoustic",))
    def _loudness_zwtv_recipe_v2(self: T_Processing, field_type: Literal["free", "diffuse"] = "free") -> T_Processing:
        """Replay released Recipe v2, which lowered rates above 48 kHz with the older filter."""
        from wandas.processing.psychoacoustic import _RecipeLoudnessZwtvV2

        operation = _RecipeLoudnessZwtvV2(self.sampling_rate, field_type=field_type)
        return cast(T_Processing, _apply_psychoacoustic_operation(self, "loudness_zwtv", operation))

    @recipe_operation("wandas.audio.loudness_zwtv", version=1, extras=("psychoacoustic",))
    def _loudness_zwtv_recipe_v1(self: T_Processing, field_type: Literal["free", "diffuse"] = "free") -> T_Processing:
        """Replay released Recipe v1: the filter of v2, and a result that kept the input channel unit."""
        from wandas.processing.psychoacoustic import _RecipeLoudnessZwtvV2

        _warn_unless_pascal(self, "loudness_zwtv")
        operation = _RecipeLoudnessZwtvV2(self.sampling_rate, field_type=field_type)
        return cast(T_Processing, cast(Any, self)._apply_operation_instance(operation, operation_name="loudness_zwtv"))

    def loudness_zwst(self: ProcessingFrameProtocol, field_type: Literal["free", "diffuse"] = "free") -> "NDArrayReal":
        """
        Calculate steady-state loudness using Zwicker method (ISO 532-1:2017).

        This method computes the loudness of stationary (steady) signals according to
        the Zwicker method, as specified in ISO 532-1:2017. The loudness is
        calculated in sones, where a doubling of sones corresponds to a doubling
        of perceived loudness.

        This method is suitable for analyzing steady sounds such as fan noise,
        constant machinery sounds, or other stationary signals.

        Args:
            field_type: Type of sound field. Options:
                - 'free': Free field (sound from a specific direction)
                - 'diffuse': Diffuse field (sound from all directions)
                Default is 'free'.

        Returns:
            Loudness values in sones, one per channel. Shape: (n_channels,)

        Raises:
            ValueError: If field_type is not 'free' or 'diffuse'

        Examples:
            Calculate steady-state loudness for a fan noise:
            >>> import wandas as wd
            >>> calibration = wd.ChannelCalibration(20.0, "Pa")  # Pa at full scale
            >>> signal = wd.read("fan_noise.wav").with_calibration([calibration])
            >>> loudness = signal.loudness_zwst(field_type="free")
            >>> print(f"Channel 0 loudness: {loudness[0]:.2f} sones")
            >>> print(f"Mean loudness: {loudness.mean():.2f} sones")

            Compare free field and diffuse field:
            >>> loudness_free = signal.loudness_zwst(field_type="free")
            >>> loudness_diffuse = signal.loudness_zwst(field_type="diffuse")
            >>> print(f"Free field: {loudness_free[0]:.2f} sones")
            >>> print(f"Diffuse field: {loudness_diffuse[0]:.2f} sones")

        Notes:
            - The samples are taken as sound pressure in Pa. A channel in another
              unit, such as ``FS`` of an audio file, gives a warning; apply
              ``with_calibration()`` with the unit ``Pa`` first.
            - A channel that contains NaN does not give NaN here: MoSQITo
              returns finite values for it (for example 0 sone), so the result
              looks valid. Check the input first, for example with
              ``np.isnan(frame.data).any()``.
            - Returns a 1D array with one loudness value per channel
            - Typical loudness: 1 sone ≈ 40 phon (loudness level)
            - For multi-channel signals, loudness is calculated independently
              per channel
            - This method is designed for stationary signals (constant sounds)
            - For time-varying signals, use loudness_zwtv() instead
            - Similar to the rms property, returns NDArrayReal for consistency

        References:
            ISO 532-1:2017, "Acoustics — Methods for calculating loudness —
            Part 1: Zwicker method"
        """
        from wandas.processing.psychoacoustic import LoudnessZwst

        _warn_unless_pascal(self, "loudness_zwst")
        operation = LoudnessZwst(self.sampling_rate, field_type=field_type)
        return self._compute_scalar_metric(operation)

    @recipe_operation("wandas.audio.roughness_dw", version=2, extras=("psychoacoustic",))
    def roughness_dw(self: T_Processing, overlap: float = 0.5) -> T_Processing:
        """Calculate time-varying roughness using Daniel and Weber method.

        Roughness is a psychoacoustic metric that quantifies the perceived
        harshness or roughness of a sound, measured in asper. This method
        implements the Daniel & Weber (1997) standard calculation.

        The calculation follows the standard formula:
        R = 0.25 * sum(R'_i) for i=1 to 47 Bark bands

        Args:
            overlap: Overlapping coefficient for 200ms analysis windows (0.0 or more, below 1.0).
                - overlap=0.5: 100ms hop → ~10 Hz output sampling rate
                - overlap=0.0: 200ms hop → ~5 Hz output sampling rate
                Default is 0.5.

        Returns:
            New ChannelFrame containing time-varying roughness values in asper.
                The channel unit is ``asper`` with reference 1.0. The output
                sampling rate depends on the overlap parameter.

        Raises:
            ValueError: If overlap is not in the range [0.0, 1.0)

        Examples:
            Calculate roughness for a motor noise:
            >>> import wandas as wd
            >>> calibration = wd.ChannelCalibration(20.0, "Pa")  # Pa at full scale
            >>> signal = wd.read("motor_noise.wav").with_calibration([calibration])
            >>> roughness = signal.roughness_dw(overlap=0.5)
            >>> roughness.plot(ylabel="Roughness [asper]")

            Analyze roughness statistics:
            >>> mean_roughness = roughness.data.mean()
            >>> max_roughness = roughness.data.max()
            >>> print(f"Mean: {mean_roughness:.2f} asper")
            >>> print(f"Max: {max_roughness:.2f} asper")

            Compare before and after modification:
            >>> before = wd.read("motor_before.wav").with_calibration([calibration]).roughness_dw()
            >>> after = wd.read("motor_after.wav").with_calibration([calibration]).roughness_dw()
            >>> improvement = before.data.mean() - after.data.mean()
            >>> print(f"Roughness reduction: {improvement:.2f} asper")

        Notes:
            - The samples are taken as sound pressure in Pa. A channel in another
              unit, such as ``FS`` of an audio file, gives a warning; apply
              ``with_calibration()`` with the unit ``Pa`` first.
            - A channel that contains NaN does not give NaN here: MoSQITo
              returns finite values for it (for example 0 asper), so the result
              looks valid. Check the input first, for example with
              ``np.isnan(frame.data).any()``.
            - Returns a ChannelFrame with time-varying roughness values
            - Typical roughness values: 0-2 asper for most sounds
            - Higher values indicate rougher, harsher sounds
            - For multi-channel signals, roughness is calculated independently
              per channel
            - This is the standard-compliant total roughness (R)
            - For detailed Bark-band analysis, use roughness_dw_spec() instead

            **Time axis convention:**
            The time axis in the returned frame represents the start time of
            each 200ms analysis window. This differs from the MoSQITo library,
            which uses the center time of each window. For example:

            - wandas time: [0.0s, 0.1s, 0.2s, ...] (window start)
            - MoSQITo time: [0.1s, 0.2s, 0.3s, ...] (window center)

            The difference is constant (half the window duration = 100ms) and
            does not affect the roughness values themselves. This design choice
            ensures consistency with wandas's time axis convention across all
            frame types.

        References:
            Daniel, P., & Weber, R. (1997). "Psychoacoustical roughness:
            Implementation of an optimized model." Acustica, 83, 113-123.
        """
        logger.debug(f"Applying roughness_dw operation with overlap={overlap} (lazy)")
        result = _apply_psychoacoustic(self, "roughness_dw", overlap=overlap)
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.roughness_dw", version=1, extras=("psychoacoustic",))
    def _roughness_dw_recipe_v1(self: T_Processing, overlap: float = 0.5) -> T_Processing:
        """Replay released Recipe v1, whose result kept the input channel unit."""
        _warn_unless_pascal(self, "roughness_dw")
        return cast(T_Processing, self._apply_named_operation("roughness_dw", overlap=overlap))

    @recipe_operation("wandas.audio.roughness_dw_spec", version=2, extras=("psychoacoustic",))
    def roughness_dw_spec(self: ProcessingFrameProtocol, overlap: float = 0.5) -> "RoughnessFrame":
        """Calculate specific roughness with Bark-band frequency information.

        This method returns detailed roughness analysis data organized by
        Bark frequency bands over time, allowing for frequency-specific
        roughness analysis. It uses the Daniel & Weber (1997) method.

        The relationship between total roughness and specific roughness:
        R = 0.25 * sum(R'_i) for i=1 to 47 Bark bands

        Args:
            overlap: Overlapping coefficient for 200ms analysis windows (0.0 or more, below 1.0).
                - overlap=0.5: 100ms hop → ~10 Hz output sampling rate
                - overlap=0.0: 200ms hop → ~5 Hz output sampling rate
                Default is 0.5.

        Returns:
            RoughnessFrame containing:
                - data: Specific roughness by Bark band, shape (47, n_time)
                        for mono or (n_channels, 47, n_time) for multi-channel
                - bark_axis: Frequency axis in Bark scale (47 values, 0.5-23.5)
                - time: Time axis for each analysis frame
                - overlap: Overlap coefficient used
                - plot(): Method for Bark-Time heatmap visualization
                The channel unit is ``asper/Bark`` with reference 1.0; labels,
                ids and extra metadata are kept from the input.

        Raises:
            ValueError: If overlap is not in the range [0.0, 1.0)

        Examples:
            Analyze frequency-specific roughness:
            >>> import wandas as wd
            >>> import numpy as np
            >>> calibration = wd.ChannelCalibration(20.0, "Pa")  # Pa at full scale
            >>> signal = wd.read("motor.wav").with_calibration([calibration])
            >>> roughness_spec = signal.roughness_dw_spec(overlap=0.5)
            >>>
            >>> # Plot Bark-Time heatmap
            >>> roughness_spec.plot(cmap="viridis", title="Roughness Analysis")
            >>>
            >>> # Find dominant Bark band
            >>> dominant_idx = roughness_spec.data.mean(axis=1).argmax()
            >>> dominant_bark = roughness_spec.bark_axis[dominant_idx]
            >>> print(f"Most contributing band: {dominant_bark:.1f} Bark")
            >>>
            >>> # Extract specific Bark band time series
            >>> bark_10_idx = np.argmin(np.abs(roughness_spec.bark_axis - 10.0))
            >>> roughness_at_10bark = roughness_spec.data[bark_10_idx, :]
            >>>
            >>> # Verify standard formula
            >>> total_roughness = 0.25 * roughness_spec.data.sum(axis=-2)
            >>> # This should match signal.roughness_dw(overlap=0.5).data

        Notes:
            - The samples are taken as sound pressure in Pa. A channel in another
              unit, such as ``FS`` of an audio file, gives a warning; apply
              ``with_calibration()`` with the unit ``Pa`` first.
            - A channel that contains NaN does not give NaN here: MoSQITo
              returns finite values for it (for example 0 asper), so the result
              looks valid. Check the input first, for example with
              ``np.isnan(frame.data).any()``.
            - Returns a RoughnessFrame (not ChannelFrame)
            - Contains 47 Bark bands from 0.5 to 23.5 Bark
            - Each Bark band corresponds to a critical band of hearing
            - Useful for identifying which frequencies contribute most to roughness
            - The specific roughness can be integrated to obtain total roughness
            - For simple time-series analysis, use roughness_dw() instead

            **Time axis convention:**
            The time axis represents the start time of each 200ms analysis
            window, consistent with roughness_dw() and other wandas methods.

        References:
            Daniel, P., & Weber, R. (1997). "Psychoacoustical roughness:
            Implementation of an optimized model." Acustica, 83, 113-123.
        """
        _warn_unless_pascal(self, "roughness_dw_spec")
        return cast(Any, self)._roughness_spec_frame(overlap, unit_from_metric=True)

    @recipe_operation("wandas.audio.roughness_dw_spec", version=1, extras=("psychoacoustic",))
    def _roughness_dw_spec_recipe_v1(self: ProcessingFrameProtocol, overlap: float = 0.5) -> "RoughnessFrame":
        """Replay released Recipe v1, whose result kept the input channel unit."""
        _warn_unless_pascal(self, "roughness_dw_spec")
        return cast(Any, self)._roughness_spec_frame(overlap, unit_from_metric=False)

    def _roughness_spec_frame(
        self: ProcessingFrameProtocol, overlap: float, *, unit_from_metric: bool
    ) -> "RoughnessFrame":
        """Build the specific-roughness frame, in ``asper/Bark`` or (v1) the input unit."""
        params = {"overlap": overlap}
        operation_name = "roughness_dw_spec"
        logger.debug(f"Applying operation={operation_name} with params={params} (lazy)")

        # Create operation instance via factory
        operation = create_operation(operation_name, self.sampling_rate, **params)

        # Apply processing lazily to the effective Dask data.
        r_spec_dask = operation.process(self._effective_data)

        # Get metadata updates (sampling rate, bark_axis)
        metadata_updates = operation.get_metadata_updates()

        # Extract bark_axis with proper type handling
        bark_axis_value = metadata_updates.get("bark_axis")
        if bark_axis_value is None:
            raise ValueError("Operation did not provide bark_axis in metadata")

        # Create RoughnessFrame. operation.get_metadata_updates() should provide
        # sampling_rate and bark_axis
        lineage = cast(Any, self)._required_semantic_lineage()
        roughness_frame = RoughnessFrame(
            data=r_spec_dask,
            sampling_rate=metadata_updates.get("sampling_rate", self.sampling_rate),
            bark_axis=bark_axis_value,
            overlap=overlap,
            label=f"{self.label}_roughness_spec" if self.label else "roughness_spec",
            metadata=self.metadata,
            channel_metadata=(
                _psychoacoustic_channel_metadata(self, operation_name)
                if unit_from_metric
                else cast(Any, self)._metadata_after_analysis()
            ),
            channel_ids=cast(Any, self)._channel_ids,
            source_time_offset=cast(Any, self).source_time_offset,
            lineage=lineage,
            previous=cast("BaseFrame[NDArrayReal]", self),
        )

        logger.debug(
            "Created RoughnessFrame via operation %s, shape=%s, sampling_rate=%.2f Hz",
            operation_name,
            r_spec_dask.shape,
            roughness_frame.sampling_rate,
        )

        return roughness_frame

    @recipe_operation("wandas.audio.fade")
    def fade(self: T_Processing, fade_ms: float = 50) -> T_Processing:
        """Apply symmetric fade-in and fade-out to the signal using Tukey window.

        This method applies a symmetric fade-in and fade-out envelope to the signal
        using a Tukey (tapered cosine) window. The fade duration is the same for
        both the beginning and end of the signal.

        Args:
            fade_ms: Fade duration in milliseconds for each end of the signal.
                The total fade duration is 2 * fade_ms. Default is 50 ms.
                Must be positive and less than half the signal duration.

        Returns:
            New ChannelFrame containing the faded signal

        Raises:
            ValueError: If fade_ms is negative or too long for the signal

        Examples:
            >>> import wandas as wd
            >>> signal = wd.read("audio.wav")
            >>> # Apply 10ms fade-in and fade-out
            >>> faded = signal.fade(fade_ms=10.0)
            >>> # Apply very short fade (almost no effect)
            >>> faded_short = signal.fade(fade_ms=0.1)

        Notes:
            - Uses SciPy's Tukey window for smooth fade transitions
            - Fade is applied symmetrically to both ends of the signal
            - The Tukey window alpha parameter is computed automatically
              based on the fade duration and signal length
            - For multi-channel signals, the same fade envelope is applied
              to all channels
            - Lazy evaluation is preserved - computation occurs only when needed
        """
        logger.debug(f"Setting up fade: fade_ms={fade_ms} (lazy)")
        result = self._apply_named_operation("fade", fade_ms=fade_ms)
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.sharpness_din", version=4, extras=("psychoacoustic",))
    def sharpness_din(
        self: T_Processing,
        weighting: Literal["din", "aures", "bismarck", "fastl"] = "din",
        field_type: Literal["free", "diffuse"] = "free",
    ) -> T_Processing:
        """Calculate sharpness using DIN 45692 method.

        This method computes the time-varying sharpness of the signal
        according to DIN 45692 standard, which quantifies the perceived
        sharpness of sounds.

        Args:
            weighting: Default "din". Weighting type for sharpness calculation. Options:
                - 'din': DIN 45692 method
                - 'aures': Aures method
                - 'bismarck': Bismarck method
                - 'fastl': Fastl method
            field_type: Default "free". Type of sound field. Options:
                - 'free': Free field (sound from a specific direction)
                - 'diffuse': Diffuse field (sound from all directions)

        Returns:
            T_Processing: New ChannelFrame containing sharpness time series in acum.
                The channel unit is ``acum`` with reference 1.0. The output
                sampling rate is approximately 500 Hz (2ms time steps).

        Raises:
            ValueError: If weighting or field_type is not one of the options above

        Examples:
            >>> import wandas as wd
            >>> calibration = wd.ChannelCalibration(20.0, "Pa")  # Pa at full scale
            >>> signal = wd.read("sharp_sound.wav").with_calibration([calibration])
            >>> sharpness = signal.sharpness_din(weighting="din", field_type="free")
            >>> print(f"Mean sharpness: {sharpness.data.mean():.2f} acum")

        Notes:
            - The samples are taken as sound pressure in Pa. A channel in another
              unit, such as ``FS`` of an audio file, gives a warning; apply
              ``with_calibration()`` with the unit ``Pa`` first.
            - A channel that contains NaN does not give NaN here: MoSQITo
              returns finite values for it (from the first NaN onwards the
              sharpness decays towards 0 acum), so the result looks valid.
              Check the input first, for example with
              ``np.isnan(frame.data).any()``.
            - A signal sampled above 48 kHz is resampled to 48 kHz first, the
              rate the calculation is defined for, as
              ``resampling(48000)`` does
            - Sharpness is measured in acum (acum = 1 when the sound has the
          same sharpness as a 2 kHz narrow-band noise at 60 dB SPL)
            - A sound below 0.1 sone, such as silence, is too quiet to have a
              sharpness and gives 0 acum
            - The calculation uses MoSQITo's implementation of DIN 45692
            - Output sampling rate is fixed at 500 Hz regardless of input rate
            - For multi-channel signals, sharpness is calculated per channel

        References:
            .. [1] DIN 45692:2009, "Measurement technique for the simulation of the
               auditory sensation of sharpness"
        """
        logger.debug(
            "Setting up sharpness DIN calculation with weighting=%s, field_type=%s (lazy)",
            weighting,
            field_type,
        )
        result = _apply_psychoacoustic(self, "sharpness_din", weighting=weighting, field_type=field_type)
        return cast(T_Processing, result)

    @recipe_operation("wandas.audio.sharpness_din", version=3, extras=("psychoacoustic",))
    def _sharpness_din_recipe_v3(
        self: T_Processing,
        weighting: Literal["din", "aures", "bismarck", "fastl"] = "din",
        field_type: Literal["free", "diffuse"] = "free",
    ) -> T_Processing:
        """Replay released Recipe v3, which lowered rates above 48 kHz with resampling v2."""
        from wandas.processing.psychoacoustic import _RecipeSharpnessDinV3

        operation = _RecipeSharpnessDinV3(self.sampling_rate, weighting=weighting, field_type=field_type)
        return cast(T_Processing, _apply_psychoacoustic_operation(self, "sharpness_din", operation))

    @recipe_operation("wandas.audio.sharpness_din", version=2, extras=("psychoacoustic",))
    def _sharpness_din_recipe_v2(
        self: T_Processing,
        weighting: Literal["din", "aures", "bismarck", "fastl"] = "din",
        field_type: Literal["free", "diffuse"] = "free",
    ) -> T_Processing:
        """Replay released Recipe v2, which lowered rates above 48 kHz with the older filter."""
        from wandas.processing.psychoacoustic import _RecipeSharpnessDinV2

        operation = _RecipeSharpnessDinV2(self.sampling_rate, weighting=weighting, field_type=field_type)
        return cast(T_Processing, _apply_psychoacoustic_operation(self, "sharpness_din", operation))

    @recipe_operation("wandas.audio.sharpness_din", version=1, extras=("psychoacoustic",))
    def _sharpness_din_recipe_v1(
        self: T_Processing,
        weighting: Literal["din", "aures", "bismarck", "fastl"] = "din",
        field_type: Literal["free", "diffuse"] = "free",
    ) -> T_Processing:
        """Replay released Recipe v1: the filter of v2, and a result that kept the input channel unit."""
        from wandas.processing.psychoacoustic import _RecipeSharpnessDinV2

        _warn_unless_pascal(self, "sharpness_din")
        operation = _RecipeSharpnessDinV2(self.sampling_rate, weighting=weighting, field_type=field_type)
        return cast(T_Processing, cast(Any, self)._apply_operation_instance(operation, operation_name="sharpness_din"))

    def sharpness_din_st(
        self: ProcessingFrameProtocol,
        weighting: Literal["din", "aures", "bismarck", "fastl"] = "din",
        field_type: Literal["free", "diffuse"] = "free",
    ) -> "NDArrayReal":
        """Calculate steady-state sharpness using DIN 45692 method.

        This method computes the steady-state sharpness of the signal
        according to DIN 45692 standard, which quantifies the perceived
        sharpness of stationary sounds.

        Args:
            weighting: Default "din". Weighting type for sharpness calculation. Options:
                - 'din': DIN 45692 method
                - 'aures': Aures method
                - 'bismarck': Bismarck method
                - 'fastl': Fastl method
            field_type: Default "free". Type of sound field. Options:
                - 'free': Free field (sound from a specific direction)
                - 'diffuse': Diffuse field (sound from all directions)

        Returns:
            NDArrayReal: Sharpness values in acum, one per channel. Shape: (n_channels,)

        Raises:
            ValueError: If the signal sampling rate is not supported by the algorithm.

        Examples:
            >>> import wandas as wd
            >>> calibration = wd.ChannelCalibration(20.0, "Pa")  # Pa at full scale
            >>> signal = wd.read("constant_tone.wav").with_calibration([calibration])
            >>> sharpness = signal.sharpness_din_st(weighting="din", field_type="free")
            >>> print(f"Steady-state sharpness: {sharpness[0]:.2f} acum")

        Notes:
            - The samples are taken as sound pressure in Pa. A channel in another
              unit, such as ``FS`` of an audio file, gives a warning; apply
              ``with_calibration()`` with the unit ``Pa`` first.
            - Sharpness is measured in acum (acum = 1 when the sound has the
          same sharpness as a 2 kHz narrow-band noise at 60 dB SPL)
            - A sound below 0.1 sone, such as silence, is too quiet to have a
              sharpness and gives 0 acum
            - The calculation uses MoSQITo's implementation of DIN 45692
            - Output is a single value per channel, suitable for stationary signals
            - For multi-channel signals, sharpness is calculated per channel

        References:
            .. [1] DIN 45692:2009, "Measurement technique for the simulation of the
               auditory sensation of sharpness"
        """
        from wandas.processing.psychoacoustic import SharpnessDinSt

        _warn_unless_pascal(self, "sharpness_din_st")
        operation = SharpnessDinSt(self.sampling_rate, weighting=weighting, field_type=field_type)
        return self._compute_scalar_metric(operation)
