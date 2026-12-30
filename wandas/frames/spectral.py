# spectral_frame.py
from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from dask.array.core import Array as DaArray

from wandas.pipeline.decorators import recipe_operation
from wandas.utils.optional_imports import require_pandas
from wandas.utils.types import NDArrayComplex, NDArrayReal

from ..core.base_frame import BaseFrame
from ..core.metadata import ChannelMetadata, _warn_from_caller
from ..processing.base import _config_values_equal
from ..processing.semantic import InputBinding, LineageNode, SemanticOperation, freeze_params
from ..processing.spectral import narrow_noct_bands_message, power_average, validate_noct_recipe_params
from .mixins.spectral_properties_mixin import SpectralPropertiesMixin

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes

    from ..processing.peaks import PeakFloor, PeakInterpolation
    from ..processing.spectral import IFFT
    from ..visualization.plotting import PlotStrategy
    from .channel import ChannelFrame
    from .noct import NOctFrame


logger = logging.getLogger(__name__)


class SpectralFrame(SpectralPropertiesMixin, BaseFrame[NDArrayComplex]):
    """
    Class for handling frequency-domain signal data.

    This class represents spectral data, providing methods for spectral analysis,
    manipulation, and visualization. It handles complex-valued frequency domain data
    obtained through operations like FFT.

    Args:
        data: DaArray. The spectral data. Must be a dask array with shape:
            - (channels, frequency_bins) for multi-channel data
            - (frequency_bins,) for single-channel data, which will be
            reshaped to (1, frequency_bins)
        sampling_rate: float. The sampling rate of the original time-domain signal in Hz.
        n_fft: int. Required. The FFT size used to generate this spectral data. Must be a
            positive integer and must be the same FFT size that was used to create
            the complete one-sided spectrum (for example, 512 or 1024). The data must
            contain exactly ``n_fft // 2 + 1`` frequency bins.
        window: str, default="hann". The window function used in the FFT.
        win_length: int, optional. Length of the analysis window applied before
            zero-padding to ``n_fft``. Defaults to ``n_fft``; must satisfy
            ``1 <= win_length <= n_fft``. ``ifft()`` undoes the coherent gain of
            this window.
        label: str, optional. A label for the frame.
        metadata: dict, optional. Additional metadata for the frame.
        lineage: LineageNode, optional. Constructor override for the runtime lineage. When omitted, a source node is
            created. ``operation_history`` is its public derived projection.
        channel_metadata: list[ChannelMetadata], optional. Metadata for each channel in the frame.
        previous: BaseFrame, optional. Immediate receiver Frame for process-local data comparison. For
            multi-input operations, follows only the left/base receiver. Not
            persisted in WDF.

    Attributes:
        magnitude: NDArrayReal. Absolute value of the stored spectral quantity. FFT and Welch results
            are amplitudes in the input channel unit.
        phase: NDArrayReal. The phase spectrum in radians.
        unwrapped_phase: NDArrayReal. The unwrapped phase spectrum in radians.
        power: NDArrayReal. Squared magnitude. This compatibility property is not necessarily
            physical power or power spectral density.
        dB: NDArrayReal. Magnitude level, ``20 * log10(magnitude / channel_ref)`` for amplitude
            channels and ``10 * log10(...)`` for power channels; a channel with level kind ``"none"``
            warns and uses the amplitude formula. For FFT and Welch results of an amplitude signal
            this is an amplitude level.
        dBA: NDArrayReal. A-weighted magnitude level. For FFT and Welch results this is an
            A-weighted amplitude level.
        freqs: NDArrayReal. The frequency axis values in Hz.

    Examples:
        Create a SpectralFrame from FFT:
        >>> signal = ChannelFrame.from_numpy(data, sampling_rate=44100)
        >>> spectrum = signal.fft(n_fft=2048)

        Plot the amplitude level spectrum:
        >>> spectrum.plot()

        Perform binary operations:
        >>> scaled = spectrum * 2.0
        >>> summed = spectrum1 + spectrum2  # Must have matching sampling rates

        Convert back to time domain:
        >>> time_signal = spectrum.ifft()

    Notes:
        - All operations are performed lazily using dask arrays for efficient memory usage.
        - Binary operations (+, -, *, /) can be performed between SpectralFrames or with
      scalar values.
        - The class maintains runtime lineage and metadata through all operations.
    """

    _xarray_dim_suffix = ("channel", "frequency")

    def __init__(
        self,
        data: DaArray,
        sampling_rate: float,
        n_fft: int,
        window: str = "hann",
        label: str | None = None,
        metadata: dict[str, Any] | None = None,
        channel_metadata: Sequence[ChannelMetadata | dict[str, Any]] | None = None,
        channel_ids: list[str] | None = None,
        previous: BaseFrame[Any] | None = None,
        source_time_offset: float | Sequence[float] | NDArrayReal = 0.0,
        lineage: Any | None = None,
        operation_history_prefix: Sequence[Mapping[str, Any]] = (),
        win_length: int | None = None,
    ) -> None:
        """Initialize a complete canonical one-sided spectrum.

        See the class docstring for parameter descriptions. The frequency axis is
        derived from ``sampling_rate`` and ``n_fft`` rather than stored as mutable
        coordinate state.
        """
        if data.ndim == 1:
            data = data.reshape(1, -1)
        elif data.ndim > 2:
            raise ValueError(f"Data must be 1-dimensional or 2-dimensional. Shape: {data.shape}")
        if n_fft <= 0:
            raise ValueError(
                "Invalid n_fft for SpectralFrame\n"
                f"  Got: {n_fft}\n"
                "  Expected: a positive integer\n"
                "Pass the FFT size used to produce this spectrum."
            )
        expected_bins = n_fft // 2 + 1
        if int(data.shape[-1]) != expected_bins:
            raise ValueError(
                "Invalid frequency bin count for SpectralFrame\n"
                f"  Got: {data.shape[-1]} bins\n"
                f"  Expected: {expected_bins} bins for n_fft={n_fft}\n"
                "Use the complete canonical one-sided spectrum."
            )
        if win_length is None:
            win_length = n_fft
        elif (
            isinstance(win_length, bool) or not isinstance(win_length, int | np.integer) or not 1 <= win_length <= n_fft
        ):
            raise ValueError(
                "Invalid win_length for SpectralFrame\n"
                f"  Got: {win_length!r}\n"
                f"  Expected: an integer with 1 <= win_length <= n_fft ({n_fft})\n"
                "Pass the length of the analysis window applied before zero-padding."
            )
        self._n_fft = n_fft
        self._window = window
        self._win_length = int(win_length)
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

    @property
    def n_fft(self) -> int:
        """Return the read-only FFT size defining the frequency axis."""
        return self._n_fft

    @property
    def window(self) -> str:
        """Return the read-only analysis window; rerun FFT to change it."""
        return self._window

    @property
    def win_length(self) -> int:
        """Return the read-only length of the analysis window before zero-padding."""
        return self._win_length

    def _binary_operand_op(
        self,
        other: Any,
        op: Callable[[Any, Any], Any],
        symbol: str,
        *,
        reverse: bool = False,
        widen: bool = True,
    ) -> SpectralFrame:
        """Reject spectra whose window gains ``ifft()`` and ``noct_synthesis()`` would undo differently."""
        if isinstance(other, SpectralFrame) and self.window != other.window:
            raise ValueError(
                "Spectral window mismatch\n"
                f"  Left operand: window={self.window!r}\n"
                f"  Right operand: window={other.window!r}\n"
                f"Use spectra analysed with the same window before performing {symbol} operation."
            )
        if isinstance(other, SpectralFrame) and self.win_length != other.win_length:
            raise ValueError(
                "Spectral window length mismatch\n"
                f"  Left operand: win_length={self.win_length}\n"
                f"  Right operand: win_length={other.win_length}\n"
                f"Use spectra analysed with the same window length before performing {symbol} operation."
            )
        return cast("SpectralFrame", super()._binary_operand_op(other, op, symbol, reverse=reverse, widen=widen))

    @property
    def unwrapped_phase(self) -> NDArrayReal:
        """
        Get the unwrapped phase spectrum.

        The unwrapped phase removes discontinuities of 2π radians, providing
        continuous phase values across frequency bins.

        Returns:
            NDArrayReal: The unwrapped phase angles of the complex spectrum in radians.
        """
        return np.unwrap(np.angle(self.data))

    @property
    def freqs(self) -> NDArrayReal:
        """
        Get the frequency axis values in Hz.

        Values are derived on access from ``sampling_rate`` and ``n_fft`` using the
        canonical one-sided real-FFT grid. They are not duplicated in Frame state.

        Returns:
            NDArrayReal: Array of frequency values corresponding to each frequency bin.

        """
        return np.fft.rfftfreq(self.n_fft, 1.0 / self.sampling_rate)

    def find_peaks(
        self,
        min_prominence_db: float = 10.0,
        *,
        fmin: float | None = None,
        fmax: float | None = None,
        max_peaks: int | None = None,
        interpolation: PeakInterpolation = "none",
        min_level_db: float | None = None,
        min_over_floor_db: float | None = None,
        floor: PeakFloor = "median",
        floor_half_width_hz: float | None = None,
    ) -> pd.DataFrame:
        """Find the spectral peaks of each channel.

        Peaks are found on :attr:`dB` (the level relative to each channel's
        reference) with ``scipy.signal.find_peaks``, keeping peaks whose
        prominence over their surroundings is at least ``min_prominence_db``.
        This computes the data and returns a table, not a Frame, so no lineage
        entry is created.

        Use an averaged spectrum such as :meth:`ChannelFrame.welch`. In a single
        FFT the noise floor scatters by several dB from bin to bin, so many
        noise bins pass the prominence threshold: on one second of tones in
        weak noise, a single FFT gave hundreds of peaks where a Welch spectrum
        gave only the tones. When an averaged spectrum cannot be used, such
        as the spectrum of one window at a time position, also give
        ``min_over_floor_db`` to keep only the peaks that stand that far over
        the noise floor. The floor is the median level of the whole spectrum
        (``floor="median"``), or the mean level of the bins around each peak
        (``floor="local_mean"``, the moving-average condition of
        ``librosa.util.peak_pick``). The median is one level for the whole
        spectrum and moves up as tones and their skirts take more of the bins
        (a few dB while they take less than half, with the tones beyond); the
        local mean follows a sloping noise floor,
        but tones a few bins apart raise it themselves and the weaker ones can
        fall under it.

        Args:
            min_prominence_db: Minimum prominence of a peak in dB.
            fmin: Lowest peak frequency to keep in Hz. ``None`` keeps all.
            fmax: Highest peak frequency to keep in Hz. ``None`` keeps all.
                Prominence is still measured on the whole spectrum.
                The first and last bins (0 Hz and Nyquist) are never peaks,
                as in ``scipy.signal.find_peaks``.
            max_peaks: Number of highest peaks to keep per channel. ``None``
                keeps all.
            interpolation: ``"none"`` returns bin values. ``"parabolic"`` fits
                a parabola to the level of the peak bin and its two neighbours
                to refine the frequency and level between bins.
            min_level_db: Lowest bin level of a peak in dB re the channel
                reference. ``None`` keeps all. Bins under it also count as
                this level in the floor, so silence does not pull it down.
            min_over_floor_db: Minimum height of a peak's bin level over the
                floor in dB. ``None`` does not test it.
            floor: ``"median"``: the median of the channel's dB levels.
                ``"local_mean"``: the mean of the dB levels of the bins within
                ``floor_half_width_hz`` on each side of the peak, its own bin
                included, cut at the ends of the spectrum.
            floor_half_width_hz: Half width in Hz of the ``"local_mean"``
                window, ``floor(half width / bin width)`` bins on each side, at
                least one. Needed for ``"local_mean"``; not taken by
                ``"median"``.

        Returns:
            pandas DataFrame with one row per peak, sorted by channel and then
            frequency, and the columns ``channel`` (label), ``frequency`` [Hz],
            ``level_db`` [dB re channel reference], ``amplitude`` (the level
            converted back to the channel's unit, ``ref * 10 ** (level_db / 20)``)
            and ``prominence_db`` [dB].

        Raises:
            ValueError: If ``interpolation`` or ``floor`` is unknown,
                ``max_peaks`` is below 1, ``min_level_db``,
                ``min_over_floor_db`` or ``floor_half_width_hz`` is not finite,
                or ``floor_half_width_hz`` does not match ``floor`` or is
                shorter than one bin.

        Examples:
            >>> spectrum = cf.welch(n_fft=4096)
            >>> peaks = spectrum.find_peaks(min_prominence_db=10, fmax=2000)
            >>> one_window = cf.fft(n_fft=2048)
            >>> peaks = one_window.find_peaks(min_prominence_db=15, min_over_floor_db=20)
        """
        from ..processing.peaks import find_spectral_peaks

        pd = require_pandas("SpectralFrame.find_peaks")
        freqs = self.freqs
        levels = np.atleast_2d(self.dB)
        columns = ["channel", "frequency", "level_db", "amplitude", "prominence_db"]
        tables = []
        for channel, level in zip(self.channels, levels):
            peaks = find_spectral_peaks(
                level,
                freqs,
                min_prominence_db=min_prominence_db,
                fmin=fmin,
                fmax=fmax,
                max_peaks=max_peaks,
                interpolation=interpolation,
                min_level_db=min_level_db,
                min_over_floor_db=min_over_floor_db,
                floor=floor,
                floor_half_width_hz=floor_half_width_hz,
            )
            tables.append(
                pd.DataFrame(
                    {
                        "channel": channel.label,
                        "frequency": peaks["frequency"],
                        "level_db": peaks["level_db"],
                        "amplitude": channel.ref * 10.0 ** (peaks["level_db"] / 20.0),
                        "prominence_db": peaks["prominence_db"],
                    }
                )
            )
        if not tables:
            return pd.DataFrame(columns=columns)
        return pd.concat(tables, ignore_index=True)

    def plot(
        self,
        plot_type: str = "frequency",
        ax: Axes | None = None,
        title: str | None = None,
        overlay: bool = False,
        xlabel: str | None = None,
        ylabel: str | None = None,
        alpha: float = 1.0,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        Aw: bool = False,  # noqa: N803
        **kwargs: Any,
    ) -> Axes | Iterator[Axes]:
        """
        Plot the spectral data using various visualization strategies.

        Args:
            plot_type: str, default="frequency". Type of plot to create. Options include:
                - "frequency": Standard frequency plot
                - "matrix": Matrix plot for comparing channels
                - Other types as defined by available plot strategies
            ax: matplotlib.axes.Axes, optional. Axes to plot on. If None, creates new axes.
            title: str, optional. Title for the plot. If None, uses the frame label.
            overlay: bool, default=False. Whether to overlay all channels on a single plot (True)
                or create separate subplots for each channel (False).
            xlabel: str, optional. Label for the x-axis. If None, uses default "Frequency [Hz]".
            ylabel: str, optional. Label for the y-axis. If None, uses default based on data type.
            alpha: float, default=1.0. Transparency level for the plot lines (0.0 to 1.0).
            xlim: tuple[float, float], optional. Limits for the x-axis as (min, max) tuple.
            ylim: tuple[float, float], optional. Limits for the y-axis as (min, max) tuple.
            Aw: bool, default=False. Whether to apply A-weighting to the data.
            **kwargs: dict. Additional matplotlib Line2D parameters
                (e.g., color, linewidth, linestyle) or their short names (c, lw, ls).

        Returns:
            Union[Axes, Iterator[Axes]]: The matplotlib axes containing the plot, or an iterator of axes
                for multi-plot outputs.

        Examples:
            >>> spectrum = cf.fft()
            >>> # Basic frequency plot
            >>> spectrum.plot()
            >>> # Overlay with A-weighting
            >>> spectrum.plot(overlay=True, Aw=True)
            >>> # Custom styling
            >>> spectrum.plot(title="Frequency Spectrum", color="red", linewidth=2)
        """
        from wandas.visualization.plotting import create_operation

        logger.debug(f"Plotting audio with plot_type={plot_type} (will compute now)")

        # Get plot strategy
        plot_strategy: PlotStrategy[SpectralFrame] = create_operation(plot_type)

        # Build kwargs for plot strategy
        plot_kwargs = {
            "title": title,
            "overlay": overlay,
            "Aw": Aw,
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

    @recipe_operation("wandas.spectral.ifft", version=3)
    def ifft(self) -> ChannelFrame:
        """
        Invert Wandas FFT normalization to a windowed time-domain signal.

        For a spectrum returned by ``ChannelFrame.fft()`` with matching stored
        ``n_fft``, ``window`` and ``win_length``, this returns the analysed
        samples multiplied by the FFT window and zero-padded to ``n_fft``. With
        ``window="boxcar"``,
        that prepared input is reconstructed exactly. A tapered window such as
        the default Hann window is not divided out because its zero-valued
        samples cannot be recovered. Graph construction remains lazy.

        Returns:
            ChannelFrame: A new ChannelFrame containing the windowed time-domain signal in
                the original channel unit.

        """
        from ..processing import create_operation

        params = {"n_fft": self.n_fft, "window": self.window, "win_length": self.win_length}
        operation_name = "ifft"
        logger.debug(f"Applying operation={operation_name} with params={params} (lazy)")

        # Create operation instance
        operation = create_operation(operation_name, self.sampling_rate, **params)
        operation = cast("IFFT", operation)
        return self._ifft_with_operation(operation)

    @recipe_operation("wandas.spectral.ifft", version=2)
    def _ifft_recipe_v2(self) -> ChannelFrame:
        """Replay the released Recipe v2 IFFT, which used the gain of an ``n_fft`` window."""
        from ..processing.spectral import _RecipeIFFTV2

        operation = _RecipeIFFTV2(
            self.sampling_rate,
            n_fft=self.n_fft,
            window=self.window,
        )
        return self._ifft_with_operation(operation)

    def _ifft_with_operation(self, operation: IFFT) -> ChannelFrame:
        """Build an inverse transform while preserving Frame orchestration."""
        from .channel import ChannelFrame

        # Apply processing to data
        time_series = operation.process(self._data)

        logger.debug("Created new ChannelFrame with IFFT operation added to graph")

        # Create new instance
        lineage = self._required_semantic_lineage()
        return ChannelFrame(
            data=time_series,
            sampling_rate=self.sampling_rate,
            label=f"ifft({self.label})",
            metadata=self.metadata,
            channel_metadata=self._borrowed_channel_metadata_descriptors(),
            channel_ids=self._channel_ids,
            source_time_offset=self.source_time_offset,
            lineage=lineage,
            previous=self,
        )

    def _get_additional_init_kwargs(self) -> dict[str, Any]:
        """
        Provide additional initialization arguments required for SpectralFrame.

        Returns:
            dict[str, Any]: Additional initialization arguments for SpectralFrame.
        """
        return {
            "n_fft": self.n_fft,
            "window": self.window,
            "win_length": self.win_length,
        }

    def _get_dataframe_index(self) -> pd.Index[Any]:
        """Get frequency index for DataFrame."""
        pd = require_pandas("SpectralFrame.to_dataframe")
        return pd.Index(self.freqs, name="frequency")

    @recipe_operation(
        "wandas.spectral.noct_synthesis",
        version=3,
        validate_params=validate_noct_recipe_params,
        extras=("psychoacoustic",),
    )
    def noct_synthesis(
        self,
        fmin: float,
        fmax: float,
        n: int = 3,
        G: int = 10,  # noqa: N803
        fr: int = 1000,
    ) -> NOctFrame:
        """
        Synthesize N-octave band spectrum.

        This method combines frequency components into N-octave bands according to
        standard acoustical band definitions. This is commonly used in noise and
        vibration analysis. The authoritative FFT size and analysis window are
        read from this frame's ``n_fft``, ``window`` and ``win_length``; they are
        not caller-supplied parameters. The peak-amplitude bins are converted to
        RMS and divided by the square root of the window's equivalent noise
        bandwidth, so band levels of stationary noise match
        :meth:`ChannelFrame.noct_spectrum`.

        A band has to be wider than the frequency resolution, which is
        ``sampling_rate / win_length``; zero padding to a larger ``n_fft`` does not
        improve it. Narrower bands can be wrong by many dB and give a warning: with
        the default ``n_fft=2048`` of ``welch()``, third-octave bands are usable
        from 125 Hz. That is the least a band needs and holds for broadband noise.
        A strong tone leaks through the window into the bands next to its own,
        which can then read 10 dB too high; once the bands are several times as
        wide as the resolution, this fades.

        Args:
            fmin: float. Lower frequency bound in Hz.
            fmax: float. Upper frequency bound in Hz.
            n: int, default=3. Number of bands per octave (e.g., 3 for third-octave bands).
            G: int, default=10. Exact center-frequency ratio convention. Use 10 for base
                ``10**(3/10)`` or 2 for base 2.
            fr: int, default=1000. Reference frequency in Hz.

        Returns:
            NOctFrame: A new NOctFrame containing the N-octave band spectrum.

        Raises:
            ValueError: If the sampling rate is not 48000 Hz.
            TypeError: If ``G`` is not an integer ratio convention.
        """
        if self.sampling_rate != 48000:
            raise ValueError("noct_synthesis can only be used with a sampling rate of 48000 Hz.")
        from ..processing import NOctSynthesis

        params: dict[str, Any] = {"fmin": fmin, "fmax": fmax, "n": n, "G": G, "fr": fr}
        operation_name = "noct_synthesis"
        logger.debug(f"Applying operation={operation_name} with params={params} (lazy)")
        from ..processing import create_operation

        # Create operation instance
        operation = create_operation(
            operation_name,
            self.sampling_rate,
            **params,
            n_fft=self.n_fft,
            window=self.window,
            win_length=self.win_length,
        )
        operation = cast("NOctSynthesis", operation)
        message = narrow_noct_bands_message(self.sampling_rate, self.win_length, **params)
        if message is not None:
            _warn_from_caller(message)
        return self._noct_synthesis_with_operation(
            operation,
            fmin=fmin,
            fmax=fmax,
            n=n,
            g=G,
            fr=fr,
        )

    @recipe_operation(
        "wandas.spectral.noct_synthesis",
        version=2,
        validate_params=validate_noct_recipe_params,
        extras=("psychoacoustic",),
    )
    def _noct_synthesis_recipe_v2(
        self,
        fmin: float,
        fmax: float,
        n: int = 3,
        G: int = 10,  # noqa: N803
        fr: int = 1000,
    ) -> NOctFrame:
        """Replay the released Recipe v2 peak-amplitude numerics."""
        if self.sampling_rate != 48000:
            raise ValueError("noct_synthesis can only be used with a sampling rate of 48000 Hz.")
        from ..processing.spectral import _RecipeNOctSynthesisV2

        operation = _RecipeNOctSynthesisV2(
            self.sampling_rate,
            fmin=fmin,
            fmax=fmax,
            n=n,
            G=G,
            fr=fr,
            n_fft=self.n_fft,
        )
        return self._noct_synthesis_with_operation(
            operation,
            fmin=fmin,
            fmax=fmax,
            n=n,
            g=G,
            fr=fr,
        )

    def _noct_synthesis_with_operation(
        self,
        operation: Any,
        *,
        fmin: float,
        fmax: float,
        n: int,
        g: int,
        fr: int,
    ) -> NOctFrame:
        """Build an NOctFrame from either the current or legacy operation."""
        from .noct import NOctFrame

        spectrum_data = operation.process(self._data)
        logger.debug("Created new NOctFrame with N-octave synthesis operation added to graph")
        lineage = self._required_semantic_lineage()
        return NOctFrame(
            data=spectrum_data,
            sampling_rate=self.sampling_rate,
            fmin=fmin,
            fmax=fmax,
            n=n,
            G=g,
            fr=fr,
            label=f"1/{n}Oct of {self.label}",
            metadata=self.metadata,
            channel_metadata=self._borrowed_channel_metadata_descriptors(),
            channel_ids=self._channel_ids,
            source_time_offset=self.source_time_offset,
            lineage=lineage,
            previous=self,
        )

    def plot_matrix(
        self,
        plot_type: str = "matrix",
        **kwargs: Any,
    ) -> Axes | Iterator[Axes]:
        """
        Plot channel relationships in matrix format.

        This method creates a matrix plot showing relationships between channels,
        such as coherence, transfer functions, or cross-spectral density.

        Args:
            plot_type: str, default="matrix". Type of matrix plot to create.
            **kwargs: dict. Additional plot parameters:
                - vmin, vmax: Color scale limits
                - cmap: Colormap name
                - title: Plot title

        Returns:
            Union[Axes, Iterator[Axes]]: The matplotlib axes containing the plot.
        """
        from wandas.visualization.plotting import create_operation

        logger.debug(f"Plotting audio with plot_type={plot_type} (will compute now)")

        # Get plot strategy
        plot_strategy: PlotStrategy[SpectralFrame] = create_operation(plot_type)

        # Execute plot
        _ax = plot_strategy.plot(self, **kwargs)

        logger.debug("Plot rendering complete")

        return _ax

    def info(self) -> None:
        """Display comprehensive information about the SpectralFrame.

        This method prints a summary of the frame's properties including:
        - Number of channels
        - Sampling rate
        - FFT size
        - Frequency range
        - Number of frequency bins
        - Frequency resolution (ΔF)
        - Channel labels

        This is a convenience method to view all key properties at once,
        similar to pandas DataFrame.info().

        Examples:
            >>> spectrum = cf.fft()
            >>> spectrum.info()
            SpectralFrame Information:
              Channels: 2
              Sampling rate: 44100 Hz
              FFT size: 2048
              Frequency range: 0.0 - 22050.0 Hz
              Frequency bins: 1025
              Frequency resolution (ΔF): 21.5 Hz
              Channel labels: ['ch0', 'ch1']
              Operations Applied: 1
        """
        # Calculate frequency resolution (ΔF)
        delta_f = self.sampling_rate / self.n_fft

        print("SpectralFrame Information:")
        print(f"  Channels: {self.n_channels}")
        print(f"  Sampling rate: {self.sampling_rate} Hz")
        print(f"  FFT size: {self.n_fft}")
        print(f"  Frequency range: {self.freqs[0]:.1f} - {self.freqs[-1]:.1f} Hz")
        print(f"  Frequency bins: {len(self.freqs)}")
        print(f"  Frequency resolution (ΔF): {delta_f:.1f} Hz")
        print(f"  Channel labels: {self.labels}")
        self._print_operation_history()


def _power_average(spectra: Sequence[SpectralFrame], *, names: Sequence[str]) -> SpectralFrame:
    """Return ``sqrt(mean(|X| ** 2))`` over spectra of recordings of one condition.

    ``names`` identify the recordings in error messages. The spectra must come
    from the same analysis settings.
    """
    if not spectra:
        raise ValueError("Cannot average the spectra: there are no recordings")
    first = spectra[0]
    expected = _comparable_state(first)
    for spectrum, name in zip(spectra[1:], names[1:], strict=True):
        for what, got, want in zip(
            ("sampling rate", "channels (label, unit, dB reference, level kind)"),
            _comparable_state(spectrum),
            expected,
            strict=True,
        ):
            if got != want:
                raise ValueError(
                    f"Cannot average the spectra: the recordings differ in {what}\n"
                    f"  Got: {got} in {name}\n"
                    f"  Expected: {want} as in {names[0]}\n"
                    "Average only recordings measured in the same way."
                )
    operation = SemanticOperation(
        "wandas.dataset.average_spectrum",
        1,
        tuple(InputBinding(f"recording_{index}", "frame") for index in range(len(spectra))),
        freeze_params({}),
    )
    return SpectralFrame(
        data=power_average([spectrum._effective_data for spectrum in spectra]),
        sampling_rate=first.sampling_rate,
        n_fft=first.n_fft,
        window=first.window,
        win_length=first.win_length,
        label=f"Power average of {len(spectra)} recordings",
        metadata=_shared_entries([spectrum.metadata for spectrum in spectra]),
        channel_metadata=[
            {
                **channel,
                "extra": _shared_entries([spectrum.channels[index].extra for spectrum in spectra]),
            }
            for index, channel in enumerate(first._metadata_after_analysis())
        ],
        lineage=LineageNode(
            operation,
            tuple(spectrum.lineage for spectrum in spectra),
            recipe_error="An average over a dataset has no fixed number of inputs, so a Recipe cannot replay it",
        ),
    )


def _comparable_state(spectrum: SpectralFrame) -> tuple[float, list[tuple[str, str, float, str]]]:
    """Return the sampling rate and what each channel's values mean."""
    return spectrum.sampling_rate, [
        (channel.label, channel.unit, channel.ref, channel.calibration.level) for channel in spectrum.channels
    ]


def _shared_entries(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the entries that every mapping holds with the same value."""
    first, *others = entries
    return {
        key: value
        for key, value in first.items()
        if all(key in other and _config_values_equal(other[key], value) for other in others)
    }
