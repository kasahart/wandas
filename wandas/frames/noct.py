# spectral_frame.py
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from dask.array.core import Array as DaArray

from wandas.core.base_frame import BaseFrame
from wandas.core.metadata import ChannelMetadata
from wandas.processing.spectral import noct_band_labels
from wandas.processing.weighting import a_weighting_db
from wandas.utils.optional_imports import require_mosqito_center_freq, require_pandas
from wandas.utils.types import NDArrayReal
from wandas.utils.util import ref_weighted_dB

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes

    from wandas.visualization.plotting import PlotStrategy


logger = logging.getLogger(__name__)

S = TypeVar("S", bound="BaseFrame[Any]")


def _center_freq(*args: Any, **kwargs: Any) -> Any:
    return require_mosqito_center_freq("NOctFrame.freqs")(*args, **kwargs)


class NOctFrame(BaseFrame[NDArrayReal]):
    """
    Class for handling N-octave band analysis data.

    This class represents frequency data analyzed in fractional octave bands,
    typically used in acoustic and vibration analysis. It handles real-valued
    data representing RMS amplitude in each frequency band, following standard
    acoustical band definitions. Values retain the input channel's physical unit.

    Args:
        data: DaArray. The N-octave band data. Must be a dask array with shape:
            - (channels, frequency_bins) for multi-channel data
            - (frequency_bins,) for single-channel data, which will be
            reshaped to (1, frequency_bins)
        sampling_rate: float. The sampling rate of the original time-domain signal in Hz.
        fmin: float, default=0. Lower frequency bound in Hz.
        fmax: float, default=0. Upper frequency bound in Hz.
        n: int, default=3. Number of bands per octave (e.g., 3 for third-octave bands).
        G: int, default=10. Exact center-frequency ratio convention: 10 selects base
            ``10**(3/10)`` and 2 selects base 2.
        fr: int, default=1000. Reference frequency in Hz, typically 1000 Hz for acoustic analysis.
        label: str, optional. A label for the frame.
        metadata: dict, optional. Additional metadata for the frame.
        lineage: LineageNode, optional. Constructor override for the runtime lineage. When omitted, a source node is
            created. ``operation_history`` is its public derived projection.
        channel_metadata: list[ChannelMetadata], optional. Metadata for each channel in the frame.
        previous: BaseFrame, optional. Immediate receiver Frame for process-local data comparison. For
            multi-input operations, follows only the left/base receiver. Not
            persisted in WDF.

    Attributes:
        freqs: NDArrayReal. The center frequencies of each band in Hz, calculated according to
            the standard fractional octave band definitions.
        dB: NDArrayReal. Band RMS level, ``20 * log10(band_rms / channel_ref)`` for
            amplitude channels and ``10 * log10(...)`` for power channels.
        dBA: NDArrayReal. The A-weighted spectrum in decibels, applying frequency weighting
            for better correlation with perceived loudness.
        fmin: float. Lower frequency bound in Hz.
        fmax: float. Upper frequency bound in Hz.
        n: int. Number of bands per octave.
        G: int. Exact center-frequency ratio convention.
        fr: int. Reference frequency in Hz.

    Examples:
        Create an N-octave band spectrum from a time-domain signal:
        >>> signal = wd.read("audio.wav")
        >>> spectrum = signal.noct_spectrum(fmin=20, fmax=20000, n=3)

        Plot the N-octave band spectrum:
        >>> spectrum.plot()

        Plot with A-weighting applied:
        >>> spectrum.plot(Aw=True)

    Notes:
        - Binary operations (addition, multiplication, etc.) are not currently
      supported for N-octave band data.
        - The actual frequency bands are determined by the parameters n, G, and fr
      according to IEC 61260-1:2014 standard for fractional octave band filters.
        - The class follows acoustic standards for band definitions and analysis,
      making it suitable for noise measurements and sound level analysis.
        - A-weighting is available for better correlation with human hearing
      perception, following IEC 61672-1:2013.
    """

    _xarray_dim_suffix = ("channel", "band")

    fmin: float
    fmax: float
    n: int
    G: int
    fr: int

    def __init__(
        self,
        data: DaArray,
        sampling_rate: float,
        fmin: float = 0,
        fmax: float = 0,
        n: int = 3,
        G: int = 10,  # noqa: N803
        fr: int = 1000,
        label: str | None = None,
        metadata: dict[str, Any] | None = None,
        channel_metadata: Sequence[ChannelMetadata | dict[str, Any]] | None = None,
        channel_ids: list[str] | None = None,
        previous: "BaseFrame[Any] | None" = None,
        source_time_offset: float | Sequence[float] | NDArrayReal = 0.0,
        lineage: Any | None = None,
        operation_history_prefix: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        """
        Initialize a NOctFrame instance.

        Sets up N-octave band analysis parameters and prepares the frame for
        storing band-filtered data. Data shape is validated to ensure compatibility
        with N-octave band analysis.

        See class docstring for parameter descriptions.
        """
        if not np.isfinite(fmin) or fmin < 0:
            raise ValueError(f"fmin must be finite and non-negative, got {fmin}")
        if not np.isfinite(fmax) or fmax < fmin:
            raise ValueError(
                "Invalid frequency bounds for NOctFrame\n"
                f"  Got: fmin={fmin}, fmax={fmax}\n"
                "  Expected: 0 <= fmin <= fmax\n"
                "Use the frequency bounds of the N-octave analysis."
            )
        if n <= 0 or G <= 0 or fr <= 0:
            raise ValueError(f"n, G, and fr must be positive, got n={n}, G={G}, fr={fr}")
        self.n = n
        self.G = G
        self.fr = fr
        self.fmin = fmin
        self.fmax = fmax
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
    def dB(self) -> NDArrayReal:  # noqa: N802
        """
        Get band RMS amplitude levels relative to each channel reference.

        The conversion is
        ``20 * log10(max(band_rms / channel_ref, 1e-12))`` for amplitude
        channels and ``10 * log10(...)`` for power channels; a channel with
        level kind ``"none"`` warns and uses the amplitude formula. The reference has
        the same physical unit as the band RMS value and is specified by each
        channel's calibration metadata.

        Returns:
            NDArrayReal: The spectrum in decibels. Shape matches the input data shape:
                (channels, frequency_bins).
        """
        return ref_weighted_dB(self.data, self._channel_metadata, self._data.ndim)

    @property
    def dBA(self) -> NDArrayReal:  # noqa: N802
        """
        Get the A-weighted spectrum in decibels.

        A-weighting applies a frequency-dependent weighting filter that approximates
        the human ear's response to different frequencies. This is particularly useful
        for analyzing noise and acoustic measurements as it provides a better
        correlation with perceived loudness.

        The weighting is applied according to IEC 61672-1:2013 standard.

        Returns:
            NDArrayReal: The A-weighted spectrum in decibels. Shape matches the input data shape:
                (channels, frequency_bins).
        """
        # Collect dB reference values from _channel_metadata
        weighted: NDArrayReal = a_weighting_db(frequencies=self.freqs, min_db=None)
        return self.dB + weighted

    @property
    def freqs(self) -> NDArrayReal:
        """
        Get the center frequencies of each band in Hz.

        These frequencies are calculated based on the N-octave band parameters
        (n, G, fr) and the frequency bounds (fmin, fmax) according to
        IEC 61260-1:2014 standard for fractional octave band filters.

        Bands in MoSQITo's nominal table (25 Hz to 20 kHz for 1/3 octave,
        31.5 Hz to 16 kHz for octave) are labelled with their nominal
        frequency, such as 125 Hz. Bands outside it are labelled with their
        exact center frequency, such as 19.95 Hz. A frame from
        ``noct_synthesis`` omits the top bands MoSQITo drops above the Nyquist
        frequency.

        Returns:
            NDArrayReal: Array of center frequencies for each frequency band.

        Raises:
            ValueError: If the center frequencies cannot be calculated or the result
                is not a numpy array.
        """
        f_exact, freqs = _center_freq(
            fmax=self.fmax,
            fmin=self.fmin,
            n=self.n,
            G=self.G,
            fr=self.fr,
        )
        if isinstance(freqs, np.ndarray):
            # noct_synthesis drops the top bands above its Nyquist frequency.
            return noct_band_labels(f_exact, freqs)[: self._data.shape[-1]]
        raise ValueError("freqs is not numpy array.")

    def _handle_multidim_indexing(self, key: tuple[Any, ...]) -> "NOctFrame":
        """Select bands and move ``fmin``/``fmax`` to the selected bands.

        ``freqs`` is derived from ``fmin``/``fmax``, so a band slice must update
        them for the labels to follow the selected data.

        Raises:
            ValueError: If the band slice is stepped or selects no band.
        """
        band_key = key[1] if len(key) > 1 else slice(None)
        if band_key == slice(None):
            return super()._handle_multidim_indexing(key)
        labels = self.freqs
        if isinstance(band_key, slice):
            start, stop, step = band_key.indices(len(labels))
            if step != 1:
                raise ValueError(
                    "Stepped band slices are not supported for NOctFrame\n"
                    f"  Got: step={band_key.step}\n"
                    "  Expected: a contiguous slice such as frame[:, 3:6]\n"
                    "fmin and fmax can only describe a contiguous run of bands."
                )
            if start >= stop:
                raise ValueError(
                    "Band slice selects no band\n"
                    f"  Got: {band_key} for {len(labels)} bands\n"
                    "  Expected: at least one band\n"
                    "Select a non-empty range of bands."
                )
        result = super()._handle_multidim_indexing(key)
        selected = labels[band_key]
        result.fmin = float(selected[0])
        result.fmax = float(selected[-1])
        return result

    def _binary_op(
        self: S,
        other: S | complex | NDArrayReal | DaArray,
        op: Callable[[DaArray, Any], DaArray],
        symbol: str,
    ) -> S:
        raise NotImplementedError(f"Operation {symbol} is not implemented for NOctFrame.")

    def _apply_operation_impl(self: S, operation_name: str, **params: Any) -> S:
        raise NotImplementedError(f"Operation {operation_name} is not implemented for NOctFrame.")

    def plot(
        self,
        plot_type: str = "noct",
        ax: "Axes | None" = None,
        title: str | None = None,
        overlay: bool = False,
        xlabel: str | None = None,
        ylabel: str | None = None,
        alpha: float = 1.0,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        Aw: bool = False,  # noqa: N803
        **kwargs: Any,
    ) -> "Axes | Iterator[Axes]":
        """
        Plot the N-octave band data using various visualization strategies.

        Supports standard plotting configurations for acoustic analysis,
        including decibel scales and A-weighting.

        Args:
            plot_type: str, default="noct". Type of plot to create. The default "noct" type creates a step plot
                suitable for displaying N-octave band data.
            ax: matplotlib.axes.Axes, optional. Axes to plot on. If None, creates new axes.
            title: str, optional. Title for the plot. If None, uses a default title with band specification.
            overlay: bool, default=False. Whether to overlay all channels on a single plot (True)
                or create separate subplots for each channel (False).
            xlabel: str, optional. Label for the x-axis. If None, uses default "Center frequency [Hz]".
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
            >>> noct = wd.read("audio.wav").noct_spectrum(n=3)
            >>> # Basic 1/3-octave plot
            >>> noct.plot()
            >>> # Overlay with A-weighting
            >>> noct.plot(overlay=True, Aw=True)
            >>> # Custom styling
            >>> noct.plot(title="1/3-Octave Spectrum", color="blue", linewidth=2)
        """
        from wandas.visualization.plotting import create_operation

        logger.debug(f"Plotting audio with plot_type={plot_type} (will compute now)")

        # Get plot strategy
        plot_strategy: PlotStrategy[NOctFrame] = create_operation(plot_type)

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

    def _get_additional_init_kwargs(self) -> dict[str, Any]:
        """
        Get additional initialization arguments for NOctFrame.

        This internal method provides the additional initialization arguments
        required by NOctFrame beyond those required by BaseFrame. These include
        the N-octave band analysis parameters that define the frequency bands.

        Returns:
            dict[str, Any]: Additional initialization arguments specific to NOctFrame:
                - n: Number of bands per octave
                - G: Exact center-frequency ratio convention
                - fr: Reference frequency
                - fmin: Lower frequency bound
                - fmax: Upper frequency bound
        """
        return {
            "n": self.n,
            "G": self.G,
            "fr": self.fr,
            "fmin": self.fmin,
            "fmax": self.fmax,
        }

    def _get_dataframe_index(self) -> "pd.Index[Any]":
        """Get frequency index for DataFrame."""
        pd = require_pandas("NOctFrame.to_dataframe")
        return pd.Index(self.freqs, name="frequency")
