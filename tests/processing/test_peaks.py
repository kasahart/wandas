import numpy as np
import pytest
from scipy.signal import find_peaks

from wandas.processing.peaks import find_spectral_peaks


def _comb(freqs: np.ndarray, centres: list[float], heights: list[float]) -> np.ndarray:
    """Level curve with narrow triangular peaks on a -60 dB floor."""
    level = np.full(freqs.shape, -60.0)
    for centre, height in zip(centres, heights):
        level = np.maximum(level, height - 20.0 * np.abs(freqs - centre))
    return level


class TestFindSpectralPeaks:
    """Peak picking against scipy.signal.find_peaks and closed-form curves."""

    def setup_method(self) -> None:
        self.freqs = np.arange(0.0, 101.0)
        self.level = _comb(self.freqs, [10.0, 40.0, 70.0], [0.0, -20.0, -10.0])

    def test_peaks_match_scipy_find_peaks_sorted_by_frequency(self) -> None:
        expected, properties = find_peaks(self.level, prominence=10.0)
        peaks = find_spectral_peaks(self.level, self.freqs, min_prominence_db=10.0)

        np.testing.assert_array_equal(peaks["frequency"], self.freqs[expected])
        np.testing.assert_array_equal(peaks["level_db"], self.level[expected])
        np.testing.assert_array_equal(peaks["prominence_db"], properties["prominences"])
        np.testing.assert_array_equal(peaks["frequency"], [10.0, 40.0, 70.0])

    def test_prominence_threshold_drops_small_peaks(self) -> None:
        # Prominences over the -60 dB floor are 60, 40 and 50 dB.
        peaks = find_spectral_peaks(self.level, self.freqs, min_prominence_db=45.0)
        np.testing.assert_array_equal(peaks["frequency"], [10.0, 70.0])

    def test_frequency_range_and_max_peaks(self) -> None:
        in_range = find_spectral_peaks(self.level, self.freqs, fmin=20.0, fmax=80.0)
        np.testing.assert_array_equal(in_range["frequency"], [40.0, 70.0])

        # max_peaks keeps the highest levels, and the result stays sorted by frequency.
        highest = find_spectral_peaks(self.level, self.freqs, max_peaks=2)
        np.testing.assert_array_equal(highest["frequency"], [10.0, 70.0])

    def test_parabolic_interpolation_recovers_vertex_of_a_parabola(self) -> None:
        freqs = np.arange(0.0, 50.0) * 0.5
        vertex, top = 12.3, -3.0
        level = top - 2.0 * (freqs - vertex) ** 2

        peaks = find_spectral_peaks(level, freqs, min_prominence_db=1.0, interpolation="parabolic")

        # A parabola through three samples of a parabola is that parabola.
        np.testing.assert_allclose(peaks["frequency"], [vertex], rtol=1e-12)
        np.testing.assert_allclose(peaks["level_db"], [top], rtol=1e-12)
        bin_values = find_spectral_peaks(level, freqs, min_prominence_db=1.0)
        np.testing.assert_array_equal(bin_values["frequency"], [12.5])

    def test_max_peaks_keeps_lower_frequency_among_equal_levels(self) -> None:
        level = np.array([0.0, 5.0, 0.0, 5.0, 0.0, 5.0, 0.0])
        peaks = find_spectral_peaks(level, np.arange(7.0), min_prominence_db=1.0, max_peaks=1)
        np.testing.assert_array_equal(peaks["frequency"], [1.0])

    @pytest.mark.parametrize("level", [[0.0, 10.0, 10.0, 0.0], [0.0, 10.0, 10.0, 10.0, 0.0]])
    def test_parabolic_keeps_flat_tops_on_their_bin(self, level: list[float]) -> None:
        curve = np.array(level)
        peaks = find_spectral_peaks(
            curve, np.arange(float(len(curve))), min_prominence_db=1.0, interpolation="parabolic"
        )
        bin_values = find_spectral_peaks(curve, np.arange(float(len(curve))), min_prominence_db=1.0)
        np.testing.assert_array_equal(peaks["frequency"], bin_values["frequency"])
        np.testing.assert_array_equal(peaks["level_db"], [10.0])

    def test_range_applies_to_refined_frequency(self) -> None:
        freqs = np.arange(0.0, 6.0)
        level = -((freqs - 2.3) ** 2)  # bin 2 refines to 2.3 Hz
        kwargs: dict = {"min_prominence_db": 0.1, "interpolation": "parabolic"}
        assert find_spectral_peaks(level, freqs, fmax=2.1, **kwargs)["frequency"].size == 0
        np.testing.assert_allclose(find_spectral_peaks(level, freqs, fmin=2.1, **kwargs)["frequency"], [2.3])

    def test_edge_bins_are_never_peaks(self) -> None:
        level = np.array([10.0, -40.0, -40.0, -10.0, -40.0, -40.0, 10.0])
        peaks = find_spectral_peaks(level, np.arange(7.0), min_prominence_db=1.0, interpolation="parabolic")
        np.testing.assert_array_equal(peaks["frequency"], [3.0])

    def test_no_peak_returns_empty_arrays(self) -> None:
        peaks = find_spectral_peaks(np.zeros(16), np.arange(16.0))
        for values in peaks.values():
            assert values.shape == (0,)

    def test_input_is_not_modified(self) -> None:
        original = self.level.copy()
        find_spectral_peaks(self.level, self.freqs, interpolation="parabolic")
        np.testing.assert_array_equal(self.level, original)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"interpolation": "cubic"}, "Unknown peak interpolation"),
            ({"max_peaks": 0}, "max_peaks must be an integer of at least 1"),
            ({"max_peaks": 1.5}, "max_peaks must be an integer of at least 1"),
            ({"max_peaks": True}, "max_peaks must be an integer of at least 1"),
        ],
    )
    def test_invalid_options_raise(self, kwargs: dict[str, object], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            find_spectral_peaks(self.level, self.freqs, **kwargs)  # ty: ignore[invalid-argument-type]

    def test_mismatched_shapes_raise(self) -> None:
        with pytest.raises(ValueError, match="1-D level curve"):
            find_spectral_peaks(self.level, self.freqs[:-1])


class TestFindSpectralPeaksFloor:
    """Height over a floor estimated from the curve: whole-curve median, or librosa's local mean, in Hz."""

    def setup_method(self) -> None:
        self.freqs = np.arange(0.0, 101.0)
        # Peaks of 0, -20 and -10 dB on a -60 dB floor, falling 20 dB per bin; most bins are -60 dB.
        self.level = _comb(self.freqs, [10.0, 40.0, 70.0], [0.0, -20.0, -10.0])

    def test_off_by_default(self) -> None:
        plain = find_spectral_peaks(self.level, self.freqs)
        np.testing.assert_array_equal(plain["frequency"], [10.0, 40.0, 70.0])

    def test_median_floor_is_the_level_most_bins_have(self) -> None:
        # Median -60 dB: the peaks stand 60, 40 and 50 dB over it.
        kept = find_spectral_peaks(self.level, self.freqs, min_over_floor_db=45.0)
        np.testing.assert_array_equal(kept["frequency"], [10.0, 70.0])
        all_three = find_spectral_peaks(self.level, self.freqs, min_over_floor_db=40.0)
        np.testing.assert_array_equal(all_three["frequency"], [10.0, 40.0, 70.0])

    def test_min_level_drops_low_peaks_and_lifts_the_floor(self) -> None:
        kept = find_spectral_peaks(self.level, self.freqs, min_level_db=-15.0)
        np.testing.assert_array_equal(kept["frequency"], [10.0, 70.0])

        # Silence at -300 dB with a tone and a small bump: over the raw median (-300 dB) the bump stands 60 dB,
        # but bins under min_level_db count as -250 dB, so it stands only 10 dB over the floor.
        level = np.full(self.freqs.shape, -300.0)
        level[20], level[60] = 0.0, -240.0
        raw = find_spectral_peaks(level, self.freqs, min_over_floor_db=20.0)
        np.testing.assert_array_equal(raw["frequency"], [20.0, 60.0])
        lifted = find_spectral_peaks(level, self.freqs, min_level_db=-250.0, min_over_floor_db=20.0)
        np.testing.assert_array_equal(lifted["frequency"], [20.0])

    def test_local_mean_of_the_bins_around_the_peak_by_hand(self) -> None:
        # Half width 5 Hz = 5 bins on each side, 11 bins:
        #   10 Hz: (0 - 2*20 - 2*40 - 6*60) / 11 = -43.6 dB, peak 43.6 dB over it
        #   40 Hz: (-20 - 2*40 - 8*60) / 11 = -52.7 dB, peak 32.7 dB over it
        #   70 Hz: (-10 - 2*30 - 2*50 - 6*60) / 11 = -48.2 dB, peak 38.2 dB over it
        kept = find_spectral_peaks(
            self.level, self.freqs, min_over_floor_db=35.0, floor="local_mean", floor_half_width_hz=5.0
        )
        np.testing.assert_array_equal(kept["frequency"], [10.0, 70.0])
        all_three = find_spectral_peaks(
            self.level, self.freqs, min_over_floor_db=32.0, floor="local_mean", floor_half_width_hz=5.0
        )
        np.testing.assert_array_equal(all_three["frequency"], [10.0, 40.0, 70.0])

    def test_local_mean_matches_librosa_greedy_mean_condition(self) -> None:
        # librosa: x[n] >= mean(x[max(0, n - pre_avg):min(n + post_avg, len(x))]) + delta,
        # here with pre_avg = k and post_avg = k + 1 (k bins on each side, cut at the ends).
        rng = np.random.default_rng(3)
        freqs = np.arange(512) * 2.5
        level = -60.0 + 6.0 * rng.standard_normal(512)
        level[[3, 100, 300, 508]] += 30.0  # two near the ends, where the window is cut
        k, delta = 8, 12.0

        peaks = find_spectral_peaks(
            level,
            freqs,
            min_prominence_db=0.0,
            min_over_floor_db=delta,
            floor="local_mean",
            floor_half_width_hz=k * 2.5 + 1.0,
        )

        candidates, _ = find_peaks(level, prominence=0.0)
        expected = [
            n for n in candidates if level[n] >= np.mean(level[max(0, n - k) : min(n + k + 1, level.size)]) + delta
        ]
        np.testing.assert_array_equal(peaks["frequency"], freqs[expected])
        assert {3, 100, 300, 508} <= set(expected)

    def test_half_width_goes_with_local_mean_only(self) -> None:
        with pytest.raises(ValueError, match="floor='local_mean' only"):
            find_spectral_peaks(self.level, self.freqs, min_over_floor_db=20.0, floor="local_mean")
        with pytest.raises(ValueError, match="floor='local_mean' only"):
            find_spectral_peaks(self.level, self.freqs, min_over_floor_db=20.0, floor_half_width_hz=5.0)
        with pytest.raises(ValueError, match="at least one bin"):
            find_spectral_peaks(
                self.level, self.freqs, min_over_floor_db=20.0, floor="local_mean", floor_half_width_hz=0.5
            )
        with pytest.raises(ValueError, match="Unknown peak floor"):
            find_spectral_peaks(self.level, self.freqs, floor="mode")  # ty: ignore[invalid-argument-type]

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_options_must_be_finite(self, value: float) -> None:
        with pytest.raises(ValueError, match="floor_half_width_hz must be a finite number"):
            find_spectral_peaks(
                self.level, self.freqs, min_over_floor_db=20.0, floor="local_mean", floor_half_width_hz=value
            )
        with pytest.raises(ValueError, match="min_over_floor_db must be a finite number"):
            find_spectral_peaks(self.level, self.freqs, min_over_floor_db=value)
        with pytest.raises(ValueError, match="min_level_db must be a finite number"):
            find_spectral_peaks(self.level, self.freqs, min_level_db=value)

    @pytest.mark.parametrize("half_width_hz", [1e20, 1e308])
    def test_window_wider_than_the_curve_is_the_whole_curve(self, half_width_hz: float) -> None:
        # The window covers every bin, so the floor is the mean of the whole curve (-56.1 dB); 15 dB under the
        # peaks' heights over it keeps the 0 and -10 dB peaks and drops the -20 dB one.
        mean = float(np.mean(self.level))
        peaks = find_spectral_peaks(
            self.level,
            self.freqs,
            min_over_floor_db=-mean - 15.0,
            floor="local_mean",
            floor_half_width_hz=half_width_hz,
        )
        np.testing.assert_array_equal(peaks["frequency"], [10.0, 70.0])
