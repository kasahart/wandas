"""Module providing mixins related to frequency transformations and transform
operations."""

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeGuard, TypeVar, cast

import numpy as np
from dask.array.core import Array as DaArray

from wandas.pipeline.decorators import InputBinding, OperationCapture, recipe_operation
from wandas.processing.spectral import (
    _validate_spectral_params,
    default_noct_fmax,
    require_usable_noct_fmax,
    validate_noct_recipe_params,
    validate_stft_recipe_params,
    welch_length_advice,
)

from ...core.base_frame import BaseFrame
from ...core.metadata import _warn_from_caller
from ..pairwise import CoherenceFrame, CrossSpectralFrame, PairwiseSpectralFrame, TransferFunctionFrame
from .protocols import TransformFrameProtocol

if TYPE_CHECKING:
    from wandas.frames.cepstral import CepstralFrame
    from wandas.frames.correlation import CrossCorrelationFrame
    from wandas.frames.noct import NOctFrame
    from wandas.frames.spectral import SpectralFrame
    from wandas.frames.spectrogram import SpectrogramFrame


logger = logging.getLogger(__name__)
PairwiseFrameT = TypeVar("PairwiseFrameT", bound=PairwiseSpectralFrame)


def _capture_noct_spectrum(args: tuple[Any, ...], params: Mapping[str, Any]) -> OperationCapture:
    """Record the ``fmax`` that the default resolves to, so a Recipe replays the same bands."""
    frame = args[0]
    if params.get("fmax") is None:
        settings = {name: params[name] for name in ("n", "G", "fr") if name in params}
        params = {**params, "fmax": default_noct_fmax(frame.sampling_rate, **settings)}
    return OperationCapture((InputBinding("frame", "frame"),), (frame.lineage,), params)


class _PairwiseSpectralOperationProtocol(Protocol):
    """Minimum typed operation surface needed by the pairwise Frame builder."""

    @property
    def n_fft(self) -> int: ...

    @property
    def window(self) -> str: ...

    def process(self, data: DaArray, *inputs: DaArray) -> DaArray: ...


class _ScaledPairwiseSpectralOperationProtocol(_PairwiseSpectralOperationProtocol, Protocol):
    """Pairwise operation surface for CSD and transfer scaling state."""

    @property
    def scaling(self) -> str: ...


def _is_pairwise_spectral_operation(value: object) -> TypeGuard[_PairwiseSpectralOperationProtocol]:
    """Check the runtime portion of the pairwise Operation protocol.

    ``runtime_checkable`` Protocol checks are intentionally avoided here: their
    treatment of dynamic test doubles differs between supported Python versions.
    The structural check keeps the validation actionable while ``TypeGuard``
    provides the static narrowing needed by the builder.
    """
    try:
        process = getattr(value, "process")
        getattr(value, "n_fft")
        getattr(value, "window")
    except AttributeError:
        return False
    return callable(process)


def _is_scaled_pairwise_spectral_operation(
    value: object,
) -> TypeGuard[_ScaledPairwiseSpectralOperationProtocol]:
    """Check the additional scaling property required by CSD and transfer."""
    return _is_pairwise_spectral_operation(value) and hasattr(value, "scaling")


def _build_cross_channel_source_time_offsets(source_time_offset: Any) -> Any:
    """Build pairwise source offsets for cross-channel spectral outputs."""
    offsets = np.asarray(source_time_offset, dtype=float)
    result: list[float] = []
    for _out_offset in offsets:
        for in_offset in offsets:
            result.append(float(in_offset))
    return np.asarray(result, dtype=float)


def _validate_real_cepstrum_input(data: Any) -> None:
    """Reject complex channel data before constructing a cepstrum operation."""
    if np.issubdtype(data.dtype, np.complexfloating):
        raise TypeError(
            "Cepstrum analysis requires real-valued input\n"
            f"  Got: {data.dtype}\n"
            "  Expected: real time-domain samples\n"
            "Apply cepstrum() to a real ChannelFrame."
        )


def _cross_channel_spectral_transform(
    source: TransformFrameProtocol,
    operation_name: str,
    label_prefix: str,
    label_template: str,
    output_frame_class: type[PairwiseFrameT],
    quantity: Literal["coherence", "csd", "transfer"],
    source_time_offset: Any | None = None,
    **params: Any,
) -> PairwiseFrameT:
    """Build one typed flattened pairwise spectral Frame lazily.

    The generic output class is the sole source of the concrete return type.  This
    helper owns orchestration only; numerical settings and processing remain on the
    supplied Operation, while pair metadata, lineage, and Frame construction remain
    in the Frame layer.
    """
    from wandas.processing import create_operation

    from ..pairwise import _metadata_for_pair_state, build_pair_state

    logger.debug(f"Applying operation={operation_name} with params={params} (lazy)")

    operation_candidate = create_operation(operation_name, source.sampling_rate, **params)
    if not _is_pairwise_spectral_operation(operation_candidate):
        raise TypeError(
            f"Operation '{operation_name}' does not expose the pairwise spectral contract (process, n_fft, and window)."
        )
    operation = operation_candidate
    result_data = operation.process(source._effective_data)

    n_fft = operation.n_fft
    if isinstance(n_fft, bool) or not isinstance(n_fft, int):
        raise TypeError(
            f"Operation '{operation_name}' must provide a positive integer n_fft "
            f"to create a dedicated pairwise Frame, but got {type(n_fft).__name__}."
        )
    if n_fft <= 0:
        raise ValueError(
            f"Operation '{operation_name}' must provide a positive integer n_fft "
            f"to create a dedicated pairwise Frame, but got {n_fft}."
        )

    scaling: Literal["spectrum", "density"] | None = None
    if quantity != "coherence":
        if not _is_scaled_pairwise_spectral_operation(operation):
            raise TypeError(
                f"Operation '{operation_name}' does not expose the scaled pairwise spectral contract; "
                "CSD and transfer operations must provide a scaling property."
            )
        operation_scaling = operation.scaling
        if operation_scaling == "spectrum":
            scaling = "spectrum"
        elif operation_scaling == "density":
            scaling = "density"
        else:
            raise ValueError(f"Operation '{operation_name}' must provide a valid scaling mode")

    source_channel_metadata = source._channel_metadata
    pair_state = build_pair_state(
        source_channel_metadata,
        source._channel_ids,
        quantity=quantity,
        scaling=scaling,
        label_template=label_template,
    )
    channel_metadata = _metadata_for_pair_state(pair_state, source_channel_metadata)
    logger.debug(f"Created {output_frame_class.__name__} with operation {operation_name} added to graph")

    constructor_kwargs: dict[str, Any] = {
        "data": result_data,
        "sampling_rate": source.sampling_rate,
        "n_fft": n_fft,
        "window": operation.window,
        "pair_state": pair_state,
        "source_channel_ids": tuple(source._channel_ids),
        "label": f"{label_prefix} {source.label}",
        "metadata": source.metadata,
        "channel_metadata": channel_metadata,
        "channel_ids": [record.row_id for record in pair_state],
        "source_time_offset": _build_cross_channel_source_time_offsets(
            source.source_time_offset if source_time_offset is None else source_time_offset
        ),
        "lineage": source._required_semantic_lineage(),
        "previous": cast(BaseFrame[Any], source),
    }
    if quantity != "coherence":
        constructor_kwargs["scaling"] = scaling
    if quantity == "transfer":
        constructor_kwargs["estimator"] = getattr(operation, "estimator", "H1")
    return output_frame_class(**constructor_kwargs)


class ChannelTransformMixin:
    """Mixin providing methods related to frequency transformations.

    This mixin provides operations related to frequency analysis and
    transformations such as FFT, STFT, and Welch method.
    """

    @property
    def _as_base_frame(self: TransformFrameProtocol) -> "BaseFrame[Any]":
        """Cast self to BaseFrame for use as ``previous`` in new frames."""
        return cast(BaseFrame[Any], self)

    @recipe_operation("wandas.audio.cepstrum", version=3)
    def cepstrum(
        self: TransformFrameProtocol,
        n_fft: int | None = None,
        window: str = "hann",
        floor: float = 1e-12,
    ) -> "CepstralFrame":
        """Calculate the normalized real cepstrum of each channel.

        Args:
            n_fft: int, optional. FFT size. ``None`` uses the current sample count. Smaller values
                truncate the analysis input; larger values zero-pad it after windowing.
            window: str, default="hann". SciPy window name applied to the analysed samples.
            floor: float, default=1e-12. Positive finite floor applied to normalized magnitude before ``log``.

        Returns:
            CepstralFrame: New lazy real coefficients with dimensions
                ``(channel, quefrency)``. Channel metadata, IDs, user metadata,
                sampling rate, and source-time offsets are preserved.

        Raises:
            TypeError: If the input is complex or a parameter has the wrong type.
            ValueError: If ``n_fft`` or ``floor`` is invalid.

        Notes:
            The method only builds a Dask graph. Accessing ``data``, calling
            ``compute()``, or plotting materializes the coefficients.

        Examples:
            >>> cepstrum = frame.cepstrum(n_fft=2048, window="hann")
            >>> envelope = cepstrum.lifter(0.002).to_spectral_envelope()
        """
        from wandas.processing import Cepstrum, create_operation

        _validate_real_cepstrum_input(self._effective_data)
        operation = cast(
            "Cepstrum",
            create_operation(
                "cepstrum",
                self.sampling_rate,
                n_fft=n_fft,
                window=window,
                floor=floor,
            ),
        )
        return cast(Any, self)._cepstrum_with_operation(operation)

    @recipe_operation("wandas.audio.cepstrum", version=2)
    def _cepstrum_recipe_v2(
        self: TransformFrameProtocol,
        n_fft: int | None = None,
        window: str = "hann",
        floor: float = 1e-12,
    ) -> "CepstralFrame":
        """Replay the released Recipe v2 zero-pad-then-window cepstrum contract."""
        _validate_real_cepstrum_input(self._effective_data)
        from wandas.processing.cepstral import _RecipeCepstrumV2

        operation = _RecipeCepstrumV2(
            self.sampling_rate,
            n_fft=n_fft,
            window=window,
            floor=floor,
        )
        return cast(Any, self)._cepstrum_with_operation(operation, window_spans_fft=True)

    def _cepstrum_with_operation(
        self: TransformFrameProtocol,
        operation: Any,
        *,
        window_spans_fft: bool = False,
    ) -> "CepstralFrame":
        """Build a CepstralFrame for the public or released Recipe operation."""
        from wandas.frames.cepstral import CepstralFrame

        cepstrum_data = operation.process(self._effective_data)
        resolved_n_fft = int(cepstrum_data.shape[-1])
        sample_count = int(self._effective_data.shape[-1])
        win_length = resolved_n_fft if window_spans_fft else min(sample_count, resolved_n_fft)
        return CepstralFrame(
            data=cepstrum_data,
            sampling_rate=self.sampling_rate,
            n_fft=resolved_n_fft,
            window=operation.window,
            win_length=win_length,
            label=f"Cepstrum of {self.label}",
            metadata=self.metadata,
            channel_metadata=cast(Any, self)._metadata_after_analysis(),
            channel_ids=cast(Any, self)._channel_ids,
            previous=self._as_base_frame,
            source_time_offset=cast(Any, self).source_time_offset,
            lineage=cast(Any, self)._required_semantic_lineage(),
        )

    @recipe_operation("wandas.audio.fft", version=3)
    def fft(self: TransformFrameProtocol, n_fft: int | None = None, window: str = "hann") -> "SpectralFrame":
        """Calculate a one-sided peak-amplitude FFT spectrum.

        The signal is truncated to ``n_fft``, the window is applied to the
        remaining ``min(n_samples, n_fft)`` samples, and the result is
        zero-padded to ``n_fft`` and normalized by that window's coherent gain,
        so a short signal keeps its amplitude. The window length is stored as
        ``SpectralFrame.win_length``. Values retain each channel's
        physical unit. Positive-frequency bins other than Nyquist are doubled,
        so an on-bin sinusoid's magnitude equals its peak amplitude. Graph
        construction remains lazy.

        Args:
            n_fft: Number of FFT points. By default, use the current sample
                count exactly.
            window: Window type. Default is "hann".

        Returns:
            A lazy SpectralFrame containing complex peak-amplitude values.
        """
        from wandas.processing import FFT, create_operation

        _n_fft = int(self._effective_data.shape[-1]) if n_fft is None else n_fft
        params = {"n_fft": _n_fft, "window": window}
        operation_name = "fft"
        logger.debug(f"Applying operation={operation_name} with params={params} (lazy)")

        # Create operation instance
        operation = create_operation(operation_name, self.sampling_rate, **params)
        operation = cast("FFT", operation)
        win_length = min(int(self._effective_data.shape[-1]), _n_fft)
        return cast(Any, self)._fft_with_operation(operation, n_fft=_n_fft, win_length=win_length)

    @recipe_operation("wandas.audio.fft", version=2)
    def _fft_recipe_v2(
        self: TransformFrameProtocol,
        n_fft: int | None = None,
        window: str = "hann",
    ) -> "SpectralFrame":
        """Replay the released Recipe v2 zero-pad-then-window FFT contract."""
        from wandas.processing.spectral import _RecipeFFTV2

        _n_fft = int(self._effective_data.shape[-1]) if n_fft is None else n_fft
        operation = _RecipeFFTV2(self.sampling_rate, n_fft=_n_fft, window=window)
        return cast(Any, self)._fft_with_operation(operation, n_fft=_n_fft, win_length=_n_fft)

    def _fft_with_operation(
        self: TransformFrameProtocol,
        operation: Any,
        *,
        n_fft: int,
        win_length: int,
    ) -> "SpectralFrame":
        """Build a SpectralFrame for the public or released Recipe operation."""
        from wandas.frames.spectral import SpectralFrame

        spectrum_data = operation.process(self._effective_data)
        logger.debug("Created new SpectralFrame with FFT operation added to graph")
        return SpectralFrame(
            data=spectrum_data,
            sampling_rate=self.sampling_rate,
            n_fft=n_fft,
            window=operation.window,
            win_length=win_length,
            label=f"Spectrum of {self.label}",
            metadata=self.metadata,
            channel_metadata=cast(Any, self)._metadata_after_analysis(),
            channel_ids=cast(Any, self)._channel_ids,
            source_time_offset=cast(Any, self).source_time_offset,
            lineage=cast(Any, self)._required_semantic_lineage(),
            previous=self._as_base_frame,
        )

    @recipe_operation("wandas.audio.welch", version=3)
    def welch(
        self: TransformFrameProtocol,
        n_fft: int = 2048,
        hop_length: int | None = None,
        win_length: int | None = None,
        window: str = "hann",
        average: Literal["mean", "median"] = "mean",
    ) -> "SpectralFrame":
        """Calculate a Welch-averaged one-sided peak-amplitude spectrum.

        Segment power spectra are averaged and converted to peak amplitude.
        Values retain each channel's physical unit and are not power spectral
        density or expressed per hertz. ``SpectralFrame.dB`` therefore uses the
        amplitude rule ``20 * log10(amplitude / channel_ref)`` for an amplitude
        channel (the channel's level kind is kept). Graph
        construction remains lazy.

        With ``average="mean"``, a long channel is passed to SciPy in runs of
        whole segments and the run means are weighted by their segment counts,
        so peak memory stays near the input size. When the samples come straight
        from a long WAV, AIFF or FLAC file, they are also read run by run, so peak
        memory does not grow with the length. ``average="median"`` needs all
        segments at once and uses several times the input size.

        Args:
            n_fft: Number of FFT points. Default is 2048.
            hop_length: Number of samples between frames.
                Default is ``win_length // 4``.
            win_length: Window length. Default is n_fft.
            window: Window type. Default is "hann".
            average: Method for averaging segments. Default is "mean".

        Returns:
            A lazy SpectralFrame containing real peak-amplitude values.
        """
        from wandas.processing import Welch, create_operation

        params = {
            "n_fft": n_fft,
            "hop_length": hop_length,
            "win_length": win_length,
            "window": window,
            "average": average,
        }
        operation_name = "welch"
        logger.debug(f"Applying operation={operation_name} with params={params} (lazy)")

        # Create operation instance
        operation = create_operation(operation_name, self.sampling_rate, **params)
        operation = cast("Welch", operation)
        return cast(Any, self)._welch_with_operation(operation)

    @recipe_operation("wandas.audio.welch", version=2)
    def _welch_recipe_v2(
        self: TransformFrameProtocol,
        n_fft: int = 2048,
        hop_length: int | None = None,
        win_length: int | None = None,
        window: str = "hann",
        average: Literal["mean", "median"] = "mean",
    ) -> "SpectralFrame":
        """Replay the released Recipe v2 Welch, which used ``win_length`` when ``n_fft`` was 0."""
        from wandas.processing import Welch, create_operation

        operation = create_operation(
            "welch",
            self.sampling_rate,
            n_fft=n_fft or win_length,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            average=average,
        )
        return cast(Any, self)._welch_with_operation(cast("Welch", operation))

    def _welch_with_operation(self: TransformFrameProtocol, operation: Any) -> "SpectralFrame":
        """Build a SpectralFrame for the public or released Recipe operation."""
        from wandas.frames.spectral import SpectralFrame

        spectrum_data = cast(Any, self)._reduce(operation)
        logger.debug("Created new SpectralFrame with Welch operation added to graph")
        return SpectralFrame(
            data=spectrum_data,
            sampling_rate=self.sampling_rate,
            n_fft=operation.n_fft,
            window=operation.window,
            win_length=operation.win_length,
            label=f"Spectrum of {self.label}",
            metadata=self.metadata,
            channel_metadata=cast(Any, self)._metadata_after_analysis(),
            channel_ids=cast(Any, self)._channel_ids,
            source_time_offset=cast(Any, self).source_time_offset,
            lineage=cast(Any, self)._required_semantic_lineage(),
            previous=self._as_base_frame,
        )

    @recipe_operation(
        "wandas.audio.noct_spectrum",
        validate_params=validate_noct_recipe_params,
        capture=_capture_noct_spectrum,
        extras=("psychoacoustic",),
    )
    def noct_spectrum(
        self: TransformFrameProtocol,
        fmin: float = 25,
        fmax: float | None = None,
        n: int = 3,
        G: int = 10,  # noqa: N803
        fr: int = 1000,
    ) -> "NOctFrame":
        """Calculate N-octave band spectrum.

        Each output value is the RMS amplitude in one fractional-octave band
        and retains the input channel's physical unit. ``NOctFrame.dB`` applies
        ``20 * log10(band_rms / channel_ref)`` for an amplitude channel (the
        channel's level kind is kept).

        The band filters start from rest, so short recordings read low in the
        low bands: a 25 Hz tone reads -1.4 dB at 0.5 s and -0.2 dB at 5 s.

        When the samples come straight from a long WAV, AIFF or FLAC file, they are
        read block by block, so peak memory does not grow with the length.

        Args:
            fmin: Minimum center frequency (Hz). Default is 25 Hz.
            fmax: Maximum center frequency (Hz). Default is 20000 Hz, or the
                highest band that the sampling rate allows: 16 kHz at 44.1 kHz
                and 6.3 kHz at 16 kHz. A Recipe records the value used.
            n: Band division (1: octave, 3: 1/3 octave). Default is 3.
            G: Exact center-frequency ratio convention. Use 10 for base
                ``10**(3/10)`` or 2 for base 2. Default is 10.
            fr: Reference frequency (Hz). Default is 1000 Hz.

        Returns:
            A lazy NOctFrame containing per-band RMS amplitudes.

        Raises:
            ValueError: If the highest band is too close to the Nyquist
                frequency. The message names the highest usable ``fmax``.
        """
        from wandas.processing import NOctSpectrum, create_operation

        from ..noct import NOctFrame

        if fmax is None:
            fmax = default_noct_fmax(self.sampling_rate, n, G, fr)
        params = {"fmin": fmin, "fmax": fmax, "n": n, "G": G, "fr": fr}
        operation_name = "noct_spectrum"
        logger.debug(f"Applying operation={operation_name} with params={params} (lazy)")

        # Create operation instance
        operation = create_operation(operation_name, self.sampling_rate, **params)
        operation = cast("NOctSpectrum", operation)
        require_usable_noct_fmax(fmax, self.sampling_rate, n, G, fr)
        # Apply processing to data
        spectrum_data = cast(Any, self)._reduce(operation)

        logger.debug(f"Created new SpectralFrame with operation {operation_name} added to graph")

        lineage = cast(Any, self)._required_semantic_lineage()
        return NOctFrame(
            data=spectrum_data,
            sampling_rate=self.sampling_rate,
            fmin=fmin,
            fmax=fmax,
            n=n,
            G=G,
            fr=fr,
            label=f"1/{n}Oct of {self.label}",
            metadata=self.metadata,
            channel_metadata=cast(Any, self)._metadata_after_analysis(),
            channel_ids=cast(Any, self)._channel_ids,
            source_time_offset=cast(Any, self).source_time_offset,
            lineage=lineage,
            previous=self._as_base_frame,
        )

    @recipe_operation("wandas.audio.stft", version=2, validate_params=validate_stft_recipe_params)
    def stft(
        self: TransformFrameProtocol,
        n_fft: int = 2048,
        hop_length: int | None = None,
        win_length: int | None = None,
        window: str = "hann",
        *,
        allow_sparse: bool = False,
        detrend: Literal["constant", "linear"] | None = None,
    ) -> "SpectrogramFrame":
        """Calculate a one-sided peak-amplitude Short-Time Fourier Transform.

        Each time frame is normalized by its window's coherent gain. Complex
        values retain the input physical unit; an on-bin sinusoid's magnitude
        is its peak amplitude.

        Args:
            n_fft: Number of FFT points. Default is 2048.
            hop_length: Number of samples between frames.
                Default is ``win_length // 4``.
            win_length: Window length. Default is n_fft.
            window: Window type. Default is "hann".
            allow_sparse: Permit hop_length > win_length for sparse display sampling.
                Default is False; sparse results cannot reconstruct the full signal.
            detrend: Trend removed from each frame's samples before windowing:
                None (default), ``"constant"`` (the frame mean) or ``"linear"``.
                Matches the per-segment ``detrend`` of :meth:`csd`, so
                ``stft(detrend="constant").csd()`` equals ``csd()`` over the same
                segments. A detrended STFT cannot reconstruct the signal with
                :meth:`SpectrogramFrame.istft`.

        Returns:
            SpectrogramFrame containing STFT results
        """
        from wandas.processing import STFT, create_operation

        from ..spectrogram import SpectrogramFrame

        validate_stft_recipe_params({"allow_sparse": allow_sparse, "detrend": detrend})

        # Resolve defaults with the shared segmentation validator so stft() fails
        # with the same messages as welch() and csd().
        _win_length, _hop_length = _validate_spectral_params(
            n_fft, win_length, hop_length, "STFT", allow_sparse=allow_sparse
        )

        params = {
            "n_fft": n_fft,
            "hop_length": _hop_length,
            "win_length": _win_length,
            "window": window,
        }
        if allow_sparse:
            params["allow_sparse"] = True
        if detrend is not None:
            params["detrend"] = detrend
        operation_name = "stft"
        logger.debug(f"Applying operation={operation_name} with params={params} (lazy)")

        # Create operation instance
        operation = create_operation(operation_name, self.sampling_rate, **params)
        operation = cast("STFT", operation)

        # Apply processing to data
        spectrogram_data = operation.process(self._effective_data)

        logger.debug(f"Created new SpectrogramFrame with operation {operation_name} added to graph")

        # Create new instance
        lineage = cast(Any, self)._required_semantic_lineage()
        return SpectrogramFrame(
            data=spectrogram_data,
            sampling_rate=self.sampling_rate,
            n_fft=n_fft,
            hop_length=_hop_length,
            win_length=_win_length,
            window=window,
            frame_time_origin=operation.frame_time_origin,
            allow_sparse=allow_sparse,
            signal_length=int(self._effective_data.shape[-1]),
            label=f"stft({self.label})",
            metadata=self.metadata,
            channel_metadata=cast(Any, self)._metadata_after_analysis(),
            channel_ids=cast(Any, self)._channel_ids,
            source_time_offset=cast(Any, self).source_time_offset,
            lineage=lineage,
            previous=self._as_base_frame,
        )

    @recipe_operation("wandas.audio.coherence", version=2)
    def coherence(
        self: TransformFrameProtocol,
        n_fft: int = 2048,
        hop_length: int | None = None,
        win_length: int | None = None,
        window: str = "hann",
        detrend: Literal["constant", "linear", False] | None = "constant",
    ) -> "CoherenceFrame":
        """Calculate typed magnitude-squared coherence for every channel pair.

        The result is a :class:`CoherenceFrame` with flattened ``(pair,
        frequency)`` storage and output-major/input-minor pair order.  Its real
        raw values are dimensionless and lie in ``[0, 1]``; ``NaN`` is retained
        for undefined zero-energy bins.  This mathematical result contract is
        enforced by the numerical operation, not by scanning values in the
        :class:`CoherenceFrame` constructor.  Pair roles, source identity,
        domains, and row order are carried by immutable typed state, not labels
        or operation history.  See the spectral numerical contracts for the
        canonical mathematical definition.

        Sampling rate and user metadata are preserved.  Each pair's
        ``source_time_offset`` is derived from its input-role source offset, and
        input calibration is consumed before the pairwise operation.  Constructing
        the result remains Dask-lazy; accessing data or plotting is the
        materialization boundary.  Invalid spectral parameters or structural
        Frame state raise an actionable ``TypeError`` or ``ValueError`` instead
        of being silently coerced.

        The estimate is biased upwards when few segments are averaged. One segment
        gives 1 at every frequency for any two signals, which gives a warning. Two
        independent noises average 0.31 with 4,096 samples and 0.02 with 48,000
        samples at the default settings. Use a smaller ``n_fft`` or a longer
        signal to average more segments.

        Args:
            n_fft: Number of FFT points. Default is 2048.
            hop_length: Number of samples between frames.
                Default is ``win_length // 4``.
            win_length: Window length. Default is n_fft.
            window: Window type. Default is "hann".
            detrend: Detrend method. Options: "constant", "linear", None (no detrend).
                ``False`` is also accepted as no detrend for backward compatibility.

        Returns:
            CoherenceFrame whose public single-pair shape is ``(frequency,)`` and
            whose multi-pair shape is ``(pair, frequency)``.  Use ``.coherence``
            for the quantity-specific raw values.

        Example:
            ``coherence = frame.coherence(n_fft=1024, window="hann")``
        """
        from ..pairwise import CoherenceFrame

        result = _cross_channel_spectral_transform(
            self,
            "coherence",
            "Coherence of",
            "$\\gamma_{{{out_label}, {in_label}}}$",
            CoherenceFrame,
            "coherence",
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            detrend=detrend,
        )
        segment, hop = _validate_spectral_params(n_fft, win_length, hop_length, "Coherence")
        n_samples = self._effective_data.shape[-1]
        if n_samples < segment + hop:
            _warn_from_caller(
                f"coherence averages only one segment: the signal has {n_samples} samples, with n_fft={n_fft} and "
                f"win_length={segment}. The result is 1 at every frequency for any two signals. "
                f"{welch_length_advice(n_samples, 2)}"
            )
        return result

    @recipe_operation("wandas.audio.cross_correlation")
    def cross_correlation(
        self: TransformFrameProtocol,
        max_lag: float | None = None,
    ) -> "CrossCorrelationFrame":
        """Calculate the normalized cross-correlation of every output/input pair.

        Row ``output * n_channels + input`` of the
        :class:`CrossCorrelationFrame` is
        ``scipy.signal.correlate(x_output, x_input, mode="full")`` divided by
        ``sqrt(sum(x_output**2) * sum(x_input**2))``, a dimensionless
        coefficient in [-1, 1].  A positive lag means the output lags the
        input, so ``frame.cross_correlation().select_pair(1, 0).delays[0]`` is
        how much later channel 1 sees a common signal than channel 0.
        Calibration is applied first; the signals are not mean-removed (call
        ``remove_dc()`` first when an offset matters).  A zero-energy channel
        gives NaN rows.  The result is lazy; ``delays``, ``data`` and plots
        compute it.  Pair ``source_time_offset`` uses the input-role offset, as
        :meth:`csd` does.

        Args:
            max_lag: Keep only lags within ``+-max_lag`` seconds.  ``None``
                (default) keeps every lag, ``2 * n_samples - 1`` of them; the
                correlation always uses the whole signals.

        Returns:
            CrossCorrelationFrame whose single-pair public shape is ``(lag,)``
            and whose multi-pair shape is ``(pair, lag)``.

        Raises:
            TypeError: If ``max_lag`` is not a finite number or None.
            ValueError: If ``max_lag`` is negative.

        Example:
            ``delay = frame.cross_correlation(max_lag=0.01).select_pair(1, 0).delays[0]``
        """
        from wandas.processing.temporal import CrossCorrelation

        from ..correlation import CrossCorrelationFrame
        from ..pairwise import _metadata_for_pair_state, build_pair_state

        operation = CrossCorrelation(self.sampling_rate, max_lag=max_lag)
        pair_state = build_pair_state(
            self._channel_metadata,
            self._channel_ids,
            quantity="correlation",
            label_template="corr({out_label}, {in_label})",
        )
        return CrossCorrelationFrame(
            data=operation.process(self._effective_data),
            sampling_rate=self.sampling_rate,
            pair_state=pair_state,
            lag_start=-operation.max_lag_samples(int(self._effective_data.shape[-1])),
            source_channel_ids=tuple(self._channel_ids),
            label=f"Cross-correlation of {self.label}",
            metadata=self.metadata,
            channel_metadata=_metadata_for_pair_state(pair_state, self._channel_metadata),
            channel_ids=[record.row_id for record in pair_state],
            source_time_offset=_build_cross_channel_source_time_offsets(self.source_time_offset),
            lineage=self._required_semantic_lineage(),
            previous=cast(BaseFrame[Any], self),
        )

    @recipe_operation("wandas.audio.csd", version=2)
    def csd(
        self: TransformFrameProtocol,
        n_fft: int = 2048,
        hop_length: int | None = None,
        win_length: int | None = None,
        window: str = "hann",
        detrend: Literal["constant", "linear", False] | None = "constant",
        scaling: Literal["spectrum", "density"] = "spectrum",
        average: Literal["mean", "median"] = "mean",
    ) -> "CrossSpectralFrame":
        """Calculate a typed cross-spectral density matrix.

        The result is a :class:`CrossSpectralFrame` with flattened
        ``(pair, frequency)`` storage and output-major/input-minor pair order.
        Each raw complex row stores ``P_out_in = conj(X_input) * X_output``;
        pair domains provide the unit and reference, with ``/Hz`` included for
        ``scaling="density"``.  Pair roles and domains are immutable typed state;
        labels and operation history are display/provenance views only.  See the
        spectral numerical contracts for the canonical definition and scaling.

        Sampling rate and user metadata are preserved.  Pair
        ``source_time_offset`` uses the input-role source offset, and input
        calibration is consumed before constructing output metadata.  The result
        stays Dask-lazy until data, a property, or a plot is materialized.
        Invalid spectral parameters or domain/shape violations raise an actionable
        ``TypeError`` or ``ValueError``.  Use the quantity-specific ``magnitude``,
        ``phase``, and ``level_db`` properties; pairwise A-weighting is rejected.

        Args:
            n_fft: Number of FFT points. Default is 2048.
            hop_length: Number of samples between frames.
                Default is ``win_length // 4``.
            win_length: Window length. Default is n_fft.
            window: Window type. Default is "hann".
            detrend: Detrend method. Options: "constant", "linear", None (no detrend).
                ``False`` is also accepted as no detrend for backward compatibility.
            scaling: Scaling method. Options: "spectrum", "density".
            average: Method for averaging segments. Default is "mean".

        Returns:
            CrossSpectralFrame whose public single-pair shape is ``(frequency,)``
            and whose multi-pair shape is ``(pair, frequency)``.

        Example:
            ``spectrum = frame.csd(n_fft=1024, scaling="density")``
        """
        from ..pairwise import CrossSpectralFrame

        return _cross_channel_spectral_transform(
            self,
            "csd",
            "CSD of",
            "csd({out_label}, {in_label})",
            CrossSpectralFrame,
            "csd",
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            detrend=detrend,
            scaling=scaling,
            average=average,
        )

    @recipe_operation("wandas.audio.transfer_function", version=2)
    def transfer_function(
        self: TransformFrameProtocol,
        n_fft: int = 2048,
        hop_length: int | None = None,
        win_length: int | None = None,
        window: str = "hann",
        detrend: Literal["constant", "linear", False] | None = "constant",
        scaling: Literal["spectrum", "density"] = "spectrum",
        average: Literal["mean", "median"] = "mean",
        estimator: Literal["H1", "H2"] = "H1",
    ) -> "TransferFunctionFrame":
        """Calculate the canonical typed output/input transfer-function matrix.

        The v2 result is a :class:`TransferFunctionFrame` with flattened
        ``(pair, frequency)`` storage and output-major/input-minor pair order.  It
        stores ``H_out_in`` estimated as ``H1 = P_out_in / P_in_in`` (default) or
        ``H2 = P_out_out / P_in_out`` and carries the estimator, denominator
        definition, pair roles, unit/reference domain, and row order as immutable
        typed state.  Labels and operation history do not define its meaning.
        H1 is unbiased by noise on the output only, H2 by noise on the input
        only, and with ``average="mean"`` ``H1 / H2`` equals the
        magnitude-squared coherence.  See the
        spectral numerical contracts for the canonical formulas.

        Sampling rate and user metadata are preserved.  Pair
        ``source_time_offset`` uses the input-role source offset, and input
        calibration is consumed before output metadata is derived.  Construction
        remains Dask-lazy; accessing data, a property, or a plot materializes the
        requested values.  Invalid spectral parameters or shape/domain violations
        raise an actionable ``TypeError`` or ``ValueError``.  ``gain_db`` is
        available only after selecting dimensionless pairs; ``transfer_level_db``
        uses each pair's explicit reference ratio.  Pairwise A-weighting is
        rejected.

        Args:
            n_fft: Number of FFT points. Default is 2048.
            hop_length: Number of samples between frames.
                Default is ``win_length // 4``.
            win_length: Window length. Default is n_fft.
            window: Window type. Default is "hann".
            detrend: Detrend method. Options: "constant", "linear", None (no detrend).
                ``False`` is also accepted as no detrend for backward compatibility.
            scaling: Scaling method. Options: "spectrum", "density".
            average: Method for averaging segments. Default is "mean".
            estimator: ``"H1"`` (default) when the output is the noisy
                channel, ``"H2"`` when the input is.

        Returns:
            TransferFunctionFrame whose public single-pair shape is ``(frequency,)``
            and whose multi-pair shape is ``(pair, frequency)``.

        Example:
            ``transfer = frame.transfer_function(n_fft=1024, estimator="H2")``
        """
        from ..pairwise import TransferFunctionFrame

        return _cross_channel_spectral_transform(
            self,
            "transfer_function",
            "Transfer function of",
            "$H_{{{out_label}, {in_label}}}$",
            TransferFunctionFrame,
            "transfer",
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            detrend=detrend,
            scaling=scaling,
            average=average,
            estimator=estimator,
        )
