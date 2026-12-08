"""Peak picking on one spectrum level curve."""

from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy.signal import find_peaks

from wandas.utils.types import NDArrayReal

PeakInterpolation = Literal["none", "parabolic"]
PeakFloor = Literal["median", "local_mean"]


def find_spectral_peaks(
    level_db: NDArrayReal,
    freqs: NDArrayReal,
    min_prominence_db: float = 10.0,
    fmin: float | None = None,
    fmax: float | None = None,
    max_peaks: int | None = None,
    interpolation: PeakInterpolation = "none",
    min_level_db: float | None = None,
    min_over_floor_db: float | None = None,
    floor: PeakFloor = "median",
    floor_half_width_hz: float | None = None,
) -> dict[str, npt.NDArray[np.float64]]:
    """Return the peaks of one spectrum level curve.

    Peaks are found with ``scipy.signal.find_peaks(level_db,
    prominence=min_prominence_db)`` on the whole curve, so the prominence of a
    peak near ``fmin`` or ``fmax`` still sees the bins outside that range. Peaks
    outside ``[fmin, fmax]`` are then dropped, and ``max_peaks`` keeps the
    highest levels. As in SciPy, the first and last bins (0 Hz and Nyquist for
    a one-sided spectrum) are never peaks, because they have only one
    neighbour.

    ``min_level_db`` drops peaks whose bin level is under it. ``min_over_floor_db``
    keeps only the peaks whose bin level is at least that many dB over the
    floor, a level estimated from the curve itself:

    - ``floor="median"``: the median level of the whole curve, one floor for
      every peak. Bins of tones and their skirts lift it as they take more
      of the curve: it moves up through the noise levels (with noise
      scattering 5 dB, 40 % of the bins at a tone lift it about 5 dB) and
      rises with the tones once they take more than half, which can drop
      real peaks. On a sloping noise floor it sits under the low end and
      over the high end.
    - ``floor="local_mean"``: for each peak, the mean level of the bins within
      ``floor_half_width_hz`` on each side, its own bin included, cut at the
      ends of the curve. This is the moving-average condition of
      ``librosa.util.peak_pick`` (``x[n] >= mean(x[n - pre_avg:n + post_avg]) +
      delta`` with ``pre_avg = k`` and ``post_avg = k + 1`` bins). It follows a
      sloping noise floor, but tones a few bins apart raise it themselves.

    Both floors are taken of the dB values; with ``min_level_db``, a bin under
    it counts as ``min_level_db``, so bins of silence or numerical residue do
    not pull the floor down.

    With ``interpolation="parabolic"``, a parabola through the level of the
    peak bin and its two neighbours refines the frequency and the level. A
    peak on a flat top keeps its bin values.

    Args:
        level_db: 1-D level curve in dB.
        freqs: Frequency of each bin in Hz, evenly spaced, same length as
            ``level_db``.
        min_prominence_db: Minimum prominence of a peak in dB.
        fmin: Lowest peak frequency to keep in Hz. ``None`` keeps all.
        fmax: Highest peak frequency to keep in Hz. ``None`` keeps all.
        max_peaks: Number of highest peaks to keep; peaks of equal level keep
            the lower frequency first. ``None`` keeps all.
        interpolation: ``"none"`` or ``"parabolic"``.
        min_level_db: Lowest bin level of a peak in dB. ``None`` keeps all.
        min_over_floor_db: Minimum height of a peak's bin level over the
            floor in dB. ``None`` does not test it.
        floor: How the floor is estimated, ``"median"`` or ``"local_mean"``.
        floor_half_width_hz: Half width in Hz of the ``"local_mean"`` window,
            ``floor(half width / bin width)`` bins on each side, at least one.
            Needed for ``"local_mean"``; not taken by ``"median"``.

    Returns:
        ``frequency``, ``level_db`` and ``prominence_db`` arrays of the kept
        peaks, sorted by frequency.

    Raises:
        ValueError: If the inputs are not matching 1-D arrays,
            ``interpolation`` or ``floor`` is unknown, ``max_peaks`` is below
            1, ``min_level_db``, ``min_over_floor_db`` or
            ``floor_half_width_hz`` is not finite, or ``floor_half_width_hz``
            does not match ``floor`` or is shorter than one bin.
    """
    if level_db.ndim != 1 or freqs.shape != level_db.shape:
        raise ValueError(
            "Peak picking needs a 1-D level curve and one frequency per bin\n"
            f"  Got: level shape {level_db.shape}, frequency shape {freqs.shape}"
        )
    if interpolation not in ("none", "parabolic"):
        raise ValueError(f"Unknown peak interpolation\n  Got: {interpolation!r}\n  Expected: 'none' or 'parabolic'")
    if max_peaks is not None and (
        isinstance(max_peaks, bool) or not isinstance(max_peaks, int | np.integer) or max_peaks < 1
    ):
        raise ValueError(f"max_peaks must be an integer of at least 1, or None\n  Got: {max_peaks!r}")

    if floor not in ("median", "local_mean"):
        raise ValueError(f"Unknown peak floor\n  Got: {floor!r}\n  Expected: 'median' or 'local_mean'")
    if (floor == "local_mean") != (floor_half_width_hz is not None):
        raise ValueError(
            "floor_half_width_hz is the window of floor='local_mean' only\n"
            f"  Got: floor={floor!r}, floor_half_width_hz={floor_half_width_hz!r}\n"
            "  Give it with floor='local_mean', and not with floor='median'"
        )
    for name, value in (
        ("min_level_db", min_level_db),
        ("min_over_floor_db", min_over_floor_db),
        ("floor_half_width_hz", floor_half_width_hz),
    ):
        if value is not None and not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number\n  Got: {value!r}")
    half_bins = 0
    if floor_half_width_hz is not None:
        bin_width = float(freqs[1] - freqs[0]) if freqs.size > 1 else 0.0
        # A window wider than the curve is the whole curve: cap before int() so huge widths do not overflow.
        half_bins = int(min(np.floor(floor_half_width_hz / bin_width), level_db.size)) if bin_width > 0 else 0
        if half_bins < 1:
            raise ValueError(
                "floor_half_width_hz must cover at least one bin\n"
                f"  Got: {floor_half_width_hz!r} Hz with a bin width of {bin_width!r} Hz"
            )

    indices, properties = find_peaks(level_db, prominence=min_prominence_db)
    prominences = np.asarray(properties["prominences"], dtype=np.float64)
    kept = np.ones(indices.shape, dtype=bool)
    if min_level_db is not None:
        kept &= level_db[indices] >= min_level_db
    if min_over_floor_db is not None:
        counted = level_db if min_level_db is None else np.maximum(level_db, min_level_db)
        kept &= level_db[indices] >= _floor_at(counted, indices, half_bins) + min_over_floor_db
    indices, prominences = indices[kept], prominences[kept]
    frequency = freqs[indices].astype(np.float64)
    level = level_db[indices].astype(np.float64)
    if interpolation == "parabolic" and indices.size:
        bin_width = float(freqs[1] - freqs[0])
        for k, index in enumerate(indices):
            # find_peaks never returns the first or last bin, so both neighbours exist.
            left, centre, right = (float(v) for v in level_db[index - 1 : index + 2])
            if left == centre or right == centre:
                continue  # flat top: no single vertex to refine
            offset = 0.5 * (left - right) / (left - 2.0 * centre + right)
            frequency[k] += offset * bin_width
            level[k] = centre - 0.25 * (left - right) * offset

    # The range and max_peaks apply to the returned (possibly refined) values.
    keep = np.ones(indices.shape, dtype=bool)
    if fmin is not None:
        keep &= frequency >= fmin
    if fmax is not None:
        keep &= frequency <= fmax
    frequency, level, prominences = frequency[keep], level[keep], prominences[keep]
    if max_peaks is not None:
        highest = np.argsort(-level, kind="stable")[:max_peaks]
        frequency, level, prominences = frequency[highest], level[highest], prominences[highest]

    order = np.argsort(frequency, kind="stable")
    return {
        "frequency": frequency[order],
        "level_db": level[order],
        "prominence_db": prominences[order],
    }


def _floor_at(level_db: NDArrayReal, indices: npt.NDArray[np.intp], half_bins: int) -> npt.NDArray[np.float64]:
    """The floor under each peak: the median of the whole curve (``half_bins == 0``), else the mean of the bins
    within ``half_bins`` of the peak, cut at the ends of the curve."""
    levels = np.asarray(level_db, dtype=np.float64)
    if half_bins == 0:
        return np.full(indices.shape, float(np.median(levels)), dtype=np.float64)
    size = levels.shape[0]
    return np.array(
        [np.mean(levels[max(0, index - half_bins) : min(index + half_bins + 1, size)]) for index in indices],
        dtype=np.float64,
    )
