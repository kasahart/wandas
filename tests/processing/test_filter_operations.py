from unittest import mock

import dask.array as da
import numpy as np
import pytest
import scipy.signal as signal
from dask.array.core import Array as DaArray

from wandas.processing.base import create_operation, get_operation
from wandas.processing.filters import (
    AWeighting,
    BandPassFilter,
    BandStopFilter,
    HighPassFilter,
    LowPassFilter,
    _ButterworthFilter,
)

# ---------------------------------------------------------------------------
# Constants shared across filter tests
# ---------------------------------------------------------------------------
_SR: int = 16000
_CUTOFF_HPF: float = 500.0
_ORDER: int = 4
_LOW_FREQ: float = 50.0  # below typical cutoff — must be attenuated by HPF/LPF
_HIGH_FREQ: float = 1000.0  # above typical cutoff — must be preserved by HPF


class TestHighPassFilter:
    """High-pass filter: Layer 1 (unit) + Layer 2 (domain) + Layer 3 (wrapper)."""

    # -- Layer 1: Unit tests (input validation) ----------------------------

    def test_highpass_init_default_order_is_four(self) -> None:
        """Test HPF default order parameter."""
        hpf = HighPassFilter(_SR, _CUTOFF_HPF)
        assert hpf.sampling_rate == _SR
        assert hpf.cutoff == _CUTOFF_HPF
        assert hpf.order == 4  # documented default

    def test_highpass_init_custom_order_stored(self) -> None:
        """Test HPF stores custom order."""
        hpf = HighPassFilter(_SR, _CUTOFF_HPF, order=6)
        assert hpf.order == 6

    def test_highpass_filter_coefficients_are_defensive_copies(self) -> None:
        """Public coefficient arrays cannot mutate the operation used for compute."""
        hpf = HighPassFilter(_SR, _CUTOFF_HPF)
        original_b = hpf.b.copy()
        original_a = hpf.a.copy()

        exposed_b = hpf.b
        exposed_a = hpf.a
        exposed_b[0] = 999.0
        exposed_a[0] = 999.0

        np.testing.assert_array_equal(hpf.b, original_b)
        np.testing.assert_array_equal(hpf.a, original_a)

        original_sos = hpf.sos.copy()
        hpf.sos[0, 0] = 999.0
        np.testing.assert_array_equal(hpf.sos, original_sos)

    def test_highpass_cutoff_zero_raises_error(self) -> None:
        """Test that cutoff=0 is rejected."""
        with pytest.raises(ValueError, match=r"Cutoff frequency out of valid range"):
            HighPassFilter(_SR, 0)

    def test_highpass_cutoff_above_nyquist_raises_error(self) -> None:
        """Test that cutoff above Nyquist is rejected."""
        with pytest.raises(ValueError, match=r"Cutoff frequency out of valid range"):
            HighPassFilter(_SR, _SR / 2 + 1)

    def test_highpass_cutoff_above_nyquist_error_message_what_why_how(self) -> None:
        """Test WHAT/WHY/HOW structure of cutoff error message."""
        invalid_cutoff = 10000.0
        nyquist = _SR / 2

        with pytest.raises(ValueError) as exc_info:
            HighPassFilter(_SR, invalid_cutoff)

        error_msg = str(exc_info.value)
        # WHAT
        assert "Cutoff frequency out of valid range" in error_msg
        assert f"{invalid_cutoff}" in error_msg
        # WHY
        assert "Nyquist" in error_msg
        assert f"{nyquist}" in error_msg
        # Check HOW
        assert "Solutions:" in error_msg
        assert "resample" in error_msg.lower()

    # -- Layer 2: Domain tests (physics) -----------------------------------

    def test_highpass_composite_attenuates_below_cutoff(self, composite_50hz_1khz_dask: tuple[DaArray, int]) -> None:
        """50 Hz component (below 500 Hz cutoff) must be attenuated >20 dB."""
        dask_input, sr = composite_50hz_1khz_dask
        hpf = HighPassFilter(sr, _CUTOFF_HPF, _ORDER)
        input_copy = dask_input.compute().copy()

        # Act
        result_da = hpf.process(dask_input)

        # Assert 1: Immutability — input unchanged
        assert result_da is not dask_input
        np.testing.assert_array_equal(dask_input.compute(), input_copy)

        # Assert 2: Dask graph preserved
        assert isinstance(result_da, DaArray)

        # Assert 3: Value — frequency-domain verification
        result = result_da.compute()
        fft_orig = np.abs(np.fft.rfft(input_copy[0]))
        fft_filt = np.abs(np.fft.rfft(result[0]))
        freq_bins = np.fft.rfftfreq(sr, 1 / sr)

        low_idx = np.argmin(np.abs(freq_bins - _LOW_FREQ))
        high_idx = np.argmin(np.abs(freq_bins - _HIGH_FREQ))

        # 50 Hz (below cutoff): >20 dB attenuation (ratio < 0.1)
        assert fft_filt[low_idx] < 0.1 * fft_orig[low_idx], (
            "HPF must attenuate 50 Hz component by >20 dB (4th-order Butterworth)"
        )
        # 1000 Hz (above cutoff): <1 dB attenuation (ratio > 0.89)
        assert fft_filt[high_idx] > 0.89 * fft_orig[high_idx], "HPF must preserve 1000 Hz component within 1 dB"

    # -- Layer 3: Integration test (wrapper equivalence) --------------------

    def test_highpass_matches_scipy_sosfiltfilt(self, composite_50hz_1khz_dask: tuple[DaArray, int]) -> None:
        """HPF output matches scipy.signal.sosfiltfilt within numerical tolerance."""
        dask_input, sr = composite_50hz_1khz_dask
        hpf = HighPassFilter(sr, _CUTOFF_HPF, _ORDER)

        result = hpf.process(dask_input).compute()

        # Reference: same Butterworth sections + sosfiltfilt
        nyquist = sr / 2
        sos = signal.butter(_ORDER, _CUTOFF_HPF / nyquist, btype="high", output="sos")
        raw_input = dask_input.compute()
        expected = signal.sosfiltfilt(sos, raw_input, axis=1)

        # Compare the same algorithm within numerical tolerance.
        np.testing.assert_allclose(result, expected)


class TestLowPassFilter:
    """Low-pass filter: Layer 1 (unit) + Layer 2 (domain) + Layer 3 (wrapper)."""

    # -- Layer 1: Unit tests -----------------------------------------------

    def test_lowpass_init_default_order_is_four(self) -> None:
        """Test LPF default order parameter."""
        lpf = LowPassFilter(_SR, _CUTOFF_HPF)
        assert lpf.sampling_rate == _SR
        assert lpf.cutoff == _CUTOFF_HPF
        assert lpf.order == 4  # documented default

    def test_lowpass_init_custom_order_stored(self) -> None:
        """Test LPF stores custom order."""
        lpf = LowPassFilter(_SR, _CUTOFF_HPF, order=6)
        assert lpf.order == 6

    def test_lowpass_cutoff_zero_raises_error(self) -> None:
        """Test that cutoff=0 is rejected."""
        with pytest.raises(ValueError, match=r"Cutoff frequency out of valid range"):
            LowPassFilter(_SR, 0)

    def test_lowpass_cutoff_above_nyquist_raises_error(self) -> None:
        """Test that cutoff above Nyquist is rejected."""
        with pytest.raises(ValueError, match=r"Cutoff frequency out of valid range"):
            LowPassFilter(_SR, _SR / 2 + 1)

    def test_lowpass_cutoff_above_nyquist_error_message_what_why_how(self) -> None:
        """Test WHAT/WHY/HOW structure of cutoff error message."""
        invalid_cutoff = 10000.0
        nyquist = _SR / 2

        with pytest.raises(ValueError) as exc_info:
            LowPassFilter(_SR, invalid_cutoff)

        error_msg = str(exc_info.value)
        assert "Cutoff frequency out of valid range" in error_msg
        assert f"{invalid_cutoff}" in error_msg
        assert "Nyquist" in error_msg
        assert f"{nyquist}" in error_msg
        assert "Solutions:" in error_msg
        assert "resample" in error_msg.lower()

    # -- Layer 2: Domain tests (physics) -----------------------------------

    def test_lowpass_composite_attenuates_above_cutoff(self, composite_50hz_1khz_dask: tuple[DaArray, int]) -> None:
        """1000 Hz component (above 500 Hz cutoff) must be attenuated >20 dB."""
        dask_input, sr = composite_50hz_1khz_dask
        lpf = LowPassFilter(sr, _CUTOFF_HPF, _ORDER)
        input_copy = dask_input.compute().copy()

        # Act
        result_da = lpf.process(dask_input)

        # Assert 1: Immutability
        assert result_da is not dask_input
        np.testing.assert_array_equal(dask_input.compute(), input_copy)

        # Assert 2: Dask graph preserved
        assert isinstance(result_da, DaArray)

        # Assert 3: Value — frequency-domain verification
        result = result_da.compute()
        fft_orig = np.abs(np.fft.rfft(input_copy[0]))
        fft_filt = np.abs(np.fft.rfft(result[0]))
        freq_bins = np.fft.rfftfreq(sr, 1 / sr)

        low_idx = np.argmin(np.abs(freq_bins - _LOW_FREQ))
        high_idx = np.argmin(np.abs(freq_bins - _HIGH_FREQ))

        # 50 Hz (below cutoff): preserved within 1 dB
        assert fft_filt[low_idx] > 0.89 * fft_orig[low_idx], "LPF must preserve 50 Hz component within 1 dB"
        # 1000 Hz (above cutoff): >20 dB attenuation
        assert fft_filt[high_idx] < 0.1 * fft_orig[high_idx], (
            "LPF must attenuate 1000 Hz component by >20 dB (4th-order Butterworth)"
        )

    # -- Layer 3: Integration test (wrapper equivalence) --------------------

    def test_lowpass_matches_scipy_sosfiltfilt(self, composite_50hz_1khz_dask: tuple[DaArray, int]) -> None:
        """LPF output matches scipy.signal.sosfiltfilt within numerical tolerance."""
        dask_input, sr = composite_50hz_1khz_dask
        lpf = LowPassFilter(sr, _CUTOFF_HPF, _ORDER)

        result = lpf.process(dask_input).compute()

        # Reference: same Butterworth sections + sosfiltfilt
        nyquist = sr / 2
        sos = signal.butter(_ORDER, _CUTOFF_HPF / nyquist, btype="low", output="sos")
        raw_input = dask_input.compute()
        expected = signal.sosfiltfilt(sos, raw_input, axis=1)

        # Compare the same algorithm within numerical tolerance.
        np.testing.assert_allclose(result, expected)

    def test_lowpass_values_are_independent_of_sample_chunks(
        self, composite_50hz_1khz_dask: tuple[DaArray, int]
    ) -> None:
        """The same signal gives the same filtered samples under split chunks."""
        source, sr = composite_50hz_1khz_dask
        split_source = source.rechunk((1, 256))
        assert len(source.chunks[1]) == 1
        assert len(split_source.chunks[1]) > 1

        operation = LowPassFilter(sr, _CUTOFF_HPF, _ORDER)
        whole_result = operation.process(source).compute()
        split_result = operation.process(split_source).compute()

        np.testing.assert_allclose(split_result, whole_result)


class TestAWeightingOperation:
    """A-weighting filter: Layer 1 (unit) + Layer 2 (domain) + Layer 3 (wrapper)."""

    _AW_SR = 300000  # High sr needed to capture A-weighting curve up to 20 kHz

    # -- Layer 1: Unit tests -----------------------------------------------

    def test_aweighting_init_stores_sample_rate(self) -> None:
        """Test AWeighting stores sampling rate."""
        a_weight = AWeighting(self._AW_SR)
        assert a_weight.sampling_rate == self._AW_SR

    def test_aweighting_registry_returns_correct_class(self) -> None:
        """Test AWeighting is registered as 'a_weighting'."""
        assert get_operation("a_weighting") == AWeighting

        a_weight_op = create_operation("a_weighting", self._AW_SR)
        assert isinstance(a_weight_op, AWeighting)
        assert a_weight_op.sampling_rate == self._AW_SR

    # -- Layer 2: Domain tests (IEC 61672 / ANSI S1.4) ---------------------

    def test_aweighting_impulse_frequency_response_100hz_1khz_10khz(
        self, impulse_highsr_dask: tuple[DaArray, int]
    ) -> None:
        """Verify A-weighting frequency response at key frequencies.

        Reference: IEC 61672-1 Table A.1 approximate values:
        - 100 Hz: ~-19.1 dB
        - 1000 Hz: 0 dB (reference)
        - 10000 Hz: ~-2.5 dB
        """
        dask_input, sr = impulse_highsr_dask
        a_weight = AWeighting(sr)
        input_copy = dask_input.compute().copy()

        # Act
        result_da = a_weight.process(dask_input)

        # Assert 1: Immutability
        assert result_da is not dask_input
        np.testing.assert_array_equal(dask_input.compute(), input_copy)

        # Assert 2: Dask graph preserved
        assert isinstance(result_da, DaArray)

        # Assert 3: Frequency response values
        result = result_da.compute()
        assert result.shape == input_copy.shape

        fft_orig = np.abs(np.fft.rfft(input_copy[0]))
        fft_filt = np.abs(np.fft.rfft(result[0]))
        freq_bins = np.fft.rfftfreq(sr, 1 / sr)

        low_idx = np.argmin(np.abs(freq_bins - 100.0))
        mid_idx = np.argmin(np.abs(freq_bins - 1000.0))
        high_idx = np.argmin(np.abs(freq_bins - 10000.0))

        # 100 Hz: ~-19 dB (IEC 61672-1 nominal: -19.1 dB, int truncation gives -19)
        gain_100 = 20 * np.log10(fft_filt[low_idx] / fft_orig[low_idx])
        np.testing.assert_allclose(
            int(gain_100),
            -19,
            atol=1,  # 1 dB tolerance for IEC approximation
        )

        # 1000 Hz: 0 dB reference (A-weighting is defined as 0 dB at 1 kHz)
        gain_1k = 20 * np.log10(fft_filt[mid_idx] / fft_orig[mid_idx])
        np.testing.assert_allclose(
            int(gain_1k),
            0,
            atol=1,  # 1 dB tolerance — 0 dB by definition
        )

        # 10000 Hz: ~-2.5 dB
        gain_10k = 20 * np.log10(fft_filt[high_idx] / fft_orig[high_idx])
        np.testing.assert_allclose(
            gain_10k * 10,
            -2.5 * 10,
            atol=5,  # 0.5 dB tolerance scaled x10
        )

    def test_aweighting_process_preserves_dask_laziness(self, impulse_highsr_dask: tuple[DaArray, int]) -> None:
        """Verify that process() does not eagerly compute the Dask graph."""
        dask_input, sr = impulse_highsr_dask
        a_weight = AWeighting(sr)

        with mock.patch.object(DaArray, "compute", return_value=dask_input.compute()) as mock_compute:
            result = a_weight.process(dask_input)
            mock_compute.assert_not_called()
            result.compute()
            mock_compute.assert_called_once()


class TestBandPassFilter:
    """Bandpass filter: Layer 1 (unit) + Layer 2 (domain) + Layer 3 (wrapper)."""

    _BPF_LOW = 300.0
    _BPF_HIGH = 1000.0

    # -- Layer 1: Unit tests ------------------------------------------------

    def test_bandpass_init_default_order_is_four(self) -> None:
        """Test BPF default order parameter."""
        bpf = BandPassFilter(_SR, self._BPF_LOW, self._BPF_HIGH)
        assert bpf.sampling_rate == _SR
        assert bpf.low_cutoff == self._BPF_LOW
        assert bpf.high_cutoff == self._BPF_HIGH
        assert bpf.order == 4  # documented default

    def test_bandpass_init_custom_order_stored(self) -> None:
        """Test BPF stores custom order."""
        bpf = BandPassFilter(_SR, self._BPF_LOW, self._BPF_HIGH, order=6)
        assert bpf.order == 6

    def test_bandpass_low_cutoff_zero_raises_error(self) -> None:
        """Test that low_cutoff=0 is rejected."""
        with pytest.raises(ValueError, match=r"Lower cutoff frequency out of valid range"):
            BandPassFilter(_SR, 0, self._BPF_HIGH)

    def test_bandpass_high_cutoff_above_nyquist_raises_error(self) -> None:
        """Test that high_cutoff above Nyquist is rejected."""
        with pytest.raises(ValueError, match=r"Higher cutoff frequency out of valid range"):
            BandPassFilter(_SR, self._BPF_LOW, _SR / 2 + 1)

    def test_bandpass_inverted_cutoffs_raises_error(self) -> None:
        """Test that low > high cutoff is rejected."""
        with pytest.raises(ValueError, match=r"Invalid bandpass filter cutoff frequencies"):
            BandPassFilter(_SR, 1000, 500)

    def test_bandpass_inverted_cutoffs_error_message_what_why_how(self) -> None:
        """Test WHAT/WHY/HOW structure of inverted cutoff error."""
        low, high = 1000.0, 500.0

        with pytest.raises(ValueError) as exc_info:
            BandPassFilter(_SR, low, high)

        error_msg = str(exc_info.value)
        assert "Invalid bandpass filter" in error_msg
        assert f"{low}" in error_msg
        assert f"{high}" in error_msg
        assert "Lower cutoff must be less than higher cutoff" in error_msg
        assert "bandpass filter passes frequencies between" in error_msg
        assert "low_cutoff < high_cutoff" in error_msg

    def test_bandpass_registry_returns_correct_class(self) -> None:
        """Test BandPassFilter is registered as 'bandpass_filter'."""
        assert get_operation("bandpass_filter") == BandPassFilter

        bpf_op = create_operation(
            "bandpass_filter",
            _SR,
            low_cutoff=self._BPF_LOW,
            high_cutoff=self._BPF_HIGH,
        )
        assert isinstance(bpf_op, BandPassFilter)
        assert bpf_op.sampling_rate == _SR
        assert bpf_op.low_cutoff == self._BPF_LOW
        assert bpf_op.high_cutoff == self._BPF_HIGH

    # -- Layer 2: Domain tests (physics) -----------------------------------

    def test_bandpass_composite_passes_inband_attenuates_outband(
        self, composite_100_500_1500hz_dask: tuple[DaArray, int]
    ) -> None:
        """500 Hz (in-band) preserved; 100 Hz and 1500 Hz (out-of-band) attenuated >20 dB."""
        dask_input, sr = composite_100_500_1500hz_dask
        bpf = BandPassFilter(sr, self._BPF_LOW, self._BPF_HIGH, _ORDER)
        input_copy = dask_input.compute().copy()

        # Act
        result_da = bpf.process(dask_input)

        # Assert 1: Immutability
        assert result_da is not dask_input
        np.testing.assert_array_equal(dask_input.compute(), input_copy)

        # Assert 2: Dask graph preserved
        assert isinstance(result_da, DaArray)

        # Assert 3: Value — frequency-domain verification
        result = result_da.compute()
        fft_orig = np.abs(np.fft.rfft(input_copy[0]))
        fft_filt = np.abs(np.fft.rfft(result[0]))
        freq_bins = np.fft.rfftfreq(sr, 1 / sr)

        below_idx = np.argmin(np.abs(freq_bins - 100.0))
        in_idx = np.argmin(np.abs(freq_bins - 500.0))
        above_idx = np.argmin(np.abs(freq_bins - 1500.0))

        # 100 Hz (below band): >20 dB attenuation
        assert fft_filt[below_idx] < 0.1 * fft_orig[below_idx], "BPF must attenuate 100 Hz (below band) by >20 dB"
        # 500 Hz (in-band): preserved within 1 dB
        assert fft_filt[in_idx] > 0.89 * fft_orig[in_idx], "BPF must preserve 500 Hz (in-band) within 1 dB"
        # 1500 Hz (above band): >20 dB attenuation
        assert fft_filt[above_idx] < 0.1 * fft_orig[above_idx], "BPF must attenuate 1500 Hz (above band) by >20 dB"

    # -- Layer 3: Integration test (wrapper equivalence) --------------------

    def test_bandpass_matches_scipy_sosfiltfilt(self, composite_100_500_1500hz_dask: tuple[DaArray, int]) -> None:
        """BPF output matches scipy.signal.sosfiltfilt within numerical tolerance."""
        dask_input, sr = composite_100_500_1500hz_dask
        bpf = BandPassFilter(sr, self._BPF_LOW, self._BPF_HIGH, _ORDER)

        result = bpf.process(dask_input).compute()

        # Reference: same Butterworth sections + sosfiltfilt
        nyquist = sr / 2
        sos = signal.butter(_ORDER, [self._BPF_LOW / nyquist, self._BPF_HIGH / nyquist], btype="band", output="sos")
        raw_input = dask_input.compute()
        expected = signal.sosfiltfilt(sos, raw_input, axis=1)

        # Compare the same algorithm within numerical tolerance.
        np.testing.assert_allclose(result, expected)


class TestBandStopFilter:
    """Band-stop filter: parameters, what it removes, and SciPy as the reference."""

    _LOW = 300.0
    _HIGH = 1000.0

    def test_bandstop_registry_name_and_default_order(self) -> None:
        operation = create_operation("bandstop_filter", _SR, low_cutoff=self._LOW, high_cutoff=self._HIGH)

        assert type(operation) is BandStopFilter
        assert (operation.low_cutoff, operation.high_cutoff, operation.order) == (self._LOW, self._HIGH, 4)

    @pytest.mark.parametrize(
        ("low", "high", "message"),
        [
            (0, 1000, r"Lower cutoff frequency out of valid range"),
            (300, _SR / 2, r"Higher cutoff frequency out of valid range"),
            (1000, 500, r"Invalid bandstop filter cutoff frequencies[\s\S]*bandstop filter removes frequencies"),
            (500, 500, r"Invalid bandstop filter cutoff frequencies"),
        ],
    )
    def test_bandstop_invalid_cutoffs_are_refused(self, low: float, high: float, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            BandStopFilter(_SR, low, high)

    def test_bandstop_removes_the_band_and_keeps_the_rest(
        self, composite_100_500_1500hz_dask: tuple[DaArray, int]
    ) -> None:
        """500 Hz (in the band) loses more than 60 dB; 100 Hz and 1500 Hz keep their level within 0.1 dB."""
        dask_input, sr = composite_100_500_1500hz_dask
        source = dask_input.compute()

        result = BandStopFilter(sr, self._LOW, self._HIGH).process(dask_input).compute()

        # The middle half: the ends carry the transients of the two passes. Every tone has whole periods in it.
        middle = slice(sr // 4, sr // 4 + sr // 2)
        before = np.abs(np.fft.rfft(source[0, middle]))
        after = np.abs(np.fft.rfft(result[0, middle]))
        freqs = np.fft.rfftfreq(sr // 2, 1 / sr)
        change_db = {
            f: 20 * np.log10(after[i] / before[i]) for f in (100, 500, 1500) if (i := int(np.argmin(abs(freqs - f))))
        }
        assert change_db[500] < -60
        assert abs(change_db[100]) < 0.1
        assert abs(change_db[1500]) < 0.1

    def test_bandstop_matches_scipy_sosfiltfilt(self, composite_100_500_1500hz_dask: tuple[DaArray, int]) -> None:
        dask_input, sr = composite_100_500_1500hz_dask

        result = BandStopFilter(sr, self._LOW, self._HIGH, order=3).process(dask_input).compute()

        sos = signal.butter(3, [self._LOW, self._HIGH], btype="bandstop", output="sos", fs=sr)
        np.testing.assert_allclose(result, signal.sosfiltfilt(sos, dask_input.compute(), axis=1))


_FILTERS_OF_EVERY_KIND = [
    pytest.param(HighPassFilter(_SR, 1000.0), id="high-pass"),
    pytest.param(LowPassFilter(_SR, 1000.0, order=3), id="low-pass"),
    pytest.param(BandPassFilter(_SR, 500.0, 1000.0), id="band-pass"),
    pytest.param(BandStopFilter(_SR, 500.0, 1000.0, order=2), id="band-stop"),
]


class TestMagnitudeResponse:
    """The response a filter reports is the gain it applies."""

    @pytest.mark.parametrize("operation", _FILTERS_OF_EVERY_KIND)
    def test_response_is_the_gain_measured_on_filtered_sines(self, operation: _ButterworthFilter) -> None:
        # Below, at and above each cutoff; whole periods in the middle second, away from the transients of the ends.
        freqs = np.array([400.0, 500.0, 700.0, 1000.0, 1300.0, 2000.0])
        sines = np.sin(2 * np.pi * freqs[:, np.newaxis] * np.arange(3 * _SR) / _SR)

        filtered = operation.process(da.from_array(sines, chunks=(1, -1))).compute()

        middle = slice(_SR, 2 * _SR)
        measured = np.sqrt(np.mean(filtered[:, middle] ** 2, axis=1) / np.mean(sines[:, middle] ** 2, axis=1))
        np.testing.assert_allclose(operation.magnitude_response(freqs), measured, rtol=1e-6, atol=1e-9)

    @pytest.mark.parametrize("operation", _FILTERS_OF_EVERY_KIND)
    def test_response_is_half_at_each_cutoff(self, operation: _ButterworthFilter) -> None:
        """Both passes together: -6.02 dB, not the -3.01 dB of one."""
        cutoffs = [value for key, value in operation.params.items() if key.endswith("cutoff")]

        np.testing.assert_allclose(operation.magnitude_response(cutoffs), 0.5, rtol=1e-9)

    def test_response_at_both_ends_of_the_frequency_range(self) -> None:
        ends = [0.0, _SR / 2]

        np.testing.assert_allclose(HighPassFilter(_SR, 1000.0).magnitude_response(ends), [0, 1], atol=1e-12)
        np.testing.assert_allclose(LowPassFilter(_SR, 1000.0).magnitude_response(ends), [1, 0], atol=1e-12)
        np.testing.assert_allclose(BandPassFilter(_SR, 500.0, 1000.0).magnitude_response(ends), 0, atol=1e-12)
        np.testing.assert_allclose(BandStopFilter(_SR, 500.0, 1000.0).magnitude_response(ends), 1, atol=1e-12)

    @pytest.mark.parametrize("shape", [(), (0,), (3,), (2, 3)])
    def test_response_has_the_shape_of_the_frequencies(self, shape: tuple[int, ...]) -> None:
        gain = LowPassFilter(_SR, 1000.0).magnitude_response(np.full(shape, 1000.0))

        assert isinstance(gain, np.ndarray)
        assert gain.shape == shape
        assert gain.dtype == np.float64

    @pytest.mark.parametrize("frequency", [-1.0, _SR / 2 + 1, np.nan, np.inf])
    def test_frequency_outside_the_range_is_refused(self, frequency: float) -> None:
        with pytest.raises(ValueError, match=r"Frequency out of valid range"):
            LowPassFilter(_SR, 1000.0).magnitude_response([100.0, frequency])


class TestButterworthNumericalStability:
    """High orders, low normalized cutoffs and short inputs stay finite and correct."""

    _FS: int = 48_000

    @pytest.mark.parametrize(
        "operation",
        [
            HighPassFilter(48_000, 100.0, order=8),
            LowPassFilter(48_000, 100.0, order=8),
            BandPassFilter(48_000, 100.0, 200.0, order=4),
            BandStopFilter(48_000, 100.0, 200.0, order=4),
        ],
        ids=["hpf-order8-100Hz", "lpf-order8-100Hz", "bpf-order4-100-200Hz", "bsf-order4-100-200Hz"],
    )
    def test_low_cutoff_high_order_output_is_finite(
        self, operation: HighPassFilter | LowPassFilter | BandPassFilter | BandStopFilter
    ) -> None:
        """The expanded (b, a) form diverged to NaN for all samples here."""
        x = np.random.default_rng(0).standard_normal((1, 4 * self._FS))

        result = operation.process(da.from_array(x, chunks=(1, -1))).compute()

        assert np.isfinite(result).all()

    def test_low_cutoff_high_order_hpf_separates_bands(self) -> None:
        """Order-8 100 Hz HPF removes 20 Hz and keeps 1 kHz (|H|^2 from zero-phase)."""
        t = np.arange(4 * self._FS) / self._FS
        low = np.sin(2 * np.pi * 20.0 * t)
        high = np.sin(2 * np.pi * 1000.0 * t)
        hpf = HighPassFilter(self._FS, 100.0, order=8)

        result = hpf.process(da.from_array((low + high)[np.newaxis, :], chunks=(1, -1))).compute()[0]

        # Interior only: zero-phase edge transients are not part of the steady state.
        interior = slice(self._FS, 3 * self._FS)
        # Ideal 8th-order Butterworth at 20 Hz / 100 Hz, squared by filtfilt: about -224 dB.
        np.testing.assert_allclose(result[interior], high[interior], atol=1e-3)

    @pytest.mark.parametrize("n_samples", [0, 5, 15])
    def test_input_not_longer_than_padding_raises_scipy_error(self, n_samples: int) -> None:
        """SciPy's own error reaches the caller; wandas neither clips the padding nor adds a check."""
        hpf = HighPassFilter(self._FS, 1000.0, order=4)
        x = da.from_array(np.zeros((2, n_samples)), chunks=(1, -1))

        with pytest.raises(ValueError, match="greater than padlen, which is 15"):
            hpf.process(x).compute()

    def test_input_one_sample_longer_than_padding_is_filtered(self) -> None:
        hpf = HighPassFilter(self._FS, 1000.0, order=4)
        x = np.arange(16, dtype=float)[np.newaxis, :]

        result = hpf.process(da.from_array(x, chunks=(1, -1))).compute()

        np.testing.assert_allclose(result, signal.sosfiltfilt(hpf.sos, x, axis=-1))

    @pytest.mark.parametrize("operation_class", [HighPassFilter, LowPassFilter])
    def test_odd_order_transfer_function_keeps_minimal_length(
        self, operation_class: type[HighPassFilter] | type[LowPassFilter]
    ) -> None:
        operation = operation_class(self._FS, 1000.0, order=1)

        expected_b, expected_a = signal.butter(1, 1000.0 / (self._FS / 2), btype=operation._btype)
        np.testing.assert_array_equal(operation.b, expected_b)
        np.testing.assert_array_equal(operation.a, expected_a)

    def test_bandpass_order_is_twice_the_prototype_order(self) -> None:
        """A band-pass built from prototype order N has 2N poles (N sections)."""
        bpf = BandPassFilter(self._FS, 1000.0, 2000.0, order=4)

        assert bpf.sos.shape == (4, 6)
        assert len(bpf.a) - 1 == 8
