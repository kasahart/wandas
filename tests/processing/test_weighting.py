"""
A-weighting filter design and application.

Vendored from waveform-analysis (https://github.com/endolith/waveform-analysis)
Commit: baece1e4db3fa2324090086efe1d74cce314e65b

Original license:

    The MIT License (MIT)

    Copyright (c) 2016 endolith@gmail.com

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

import numpy as np
import pytest
from numpy import pi
from scipy import signal
from scipy.interpolate import interp1d

# This package must first be installed with `pip install -e .` or similar
from wandas.processing.weighting import (
    A_weight,
    A_weighting,
    ABC_weighting,
    _reference_level_db,
    frequency_weight,
    frequency_weighting,
)


@pytest.mark.parametrize(
    ("input_dtype", "expected_dtype"),
    [
        (np.float32, np.float32),
        (np.complex64, np.float32),
        (np.float64, np.float64),
        (np.complex128, np.float64),
        (np.int16, np.float64),
    ],
)
def test_reference_level_db_follows_input_precision(input_dtype: type, expected_dtype: type) -> None:
    """Levels are computed in float64 and returned in the input's precision."""
    result = _reference_level_db(np.array([1, 2], dtype=input_dtype), np.asarray(1.0, dtype=float))

    assert result.dtype == np.dtype(expected_dtype)
    np.testing.assert_allclose(result, [0.0, 20.0 * np.log10(2.0)], rtol=1e-6)


def test_reference_level_db_uses_magnitude_ratio_floor_and_broadcasting() -> None:
    values = np.array(
        [
            [1.0, -0.5, 0.0],
            [0.5j, -0.25j, 5e-14j],
        ]
    )
    references = np.array([[1.0], [0.5]])

    result = _reference_level_db(values, references)

    np.testing.assert_allclose(
        result,
        [
            [0.0, 20.0 * np.log10(0.5), -240.0],
            [0.0, 20.0 * np.log10(0.5), -240.0],
        ],
    )


def test_reference_level_db_avoids_ratio_overflow_and_underflow() -> None:
    result = _reference_level_db(
        np.array([1e300, 1e-300]),
        np.array([1e-300, 1e300]),
    )

    np.testing.assert_array_equal(result, [12000.0, -240.0])


def test_reference_level_db_avoids_complex_magnitude_overflow() -> None:
    component = 1.7e308

    result = _reference_level_db(
        np.asarray(complex(component, component)),
        np.asarray(component),
    )

    assert np.isfinite(result)
    assert result.item() == pytest.approx(20.0 * np.log10(np.sqrt(2.0)))


@pytest.mark.parametrize("reference", [0.0, -1.0, np.inf, np.nan])
def test_reference_level_db_rejects_invalid_reference(reference: float) -> None:
    with pytest.raises(ValueError, match="references must be positive and finite"):
        _reference_level_db(np.array([1.0]), reference)


# It will plot things for sanity-checking if MPL is installed
try:
    import matplotlib.pyplot as plt

    mpl = True
except ImportError:
    mpl = False


# ANSI S1.4-1983 Table AI "Exact frequency"
frequencies = np.array(
    (
        10.00,
        12.59,
        15.85,
        19.95,
        25.12,
        31.62,
        39.81,
        50.12,
        65.10,
        79.43,
        100.00,
        125.90,
        158.50,
        199.50,
        251.20,
        316.20,
        398.10,
        501.20,
        631.00,
        794.30,
        1000.00,
        1259.00,
        1585.00,
        1995.00,
        2512.00,
        3162.00,
        3981.00,
        5012.00,
        6310.00,
        7943.00,
        10000.00,
        12590.00,
        15850.00,
        19950.00,
        25120.00,
        31620.00,
        39810.00,
        50120.00,
        63100.00,
        79430.00,
        100000.00,
    )
)

responses = {}

# ANSI S1.4-1983 Table AI "A weighting"
responses["A"] = np.array(
    (
        -70.4,
        -63.4,
        -56.7,
        -50.5,
        -44.7,
        -39.4,
        -34.6,
        -30.2,
        -26.2,
        -22.5,
        -19.1,
        -16.1,
        -13.4,
        -10.9,
        -8.6,
        -6.6,
        -4.8,
        -3.2,
        -1.9,
        -0.8,
        0.0,
        +0.6,
        +1.0,
        +1.2,
        +1.3,
        +1.2,
        +1.0,
        +0.5,
        -0.1,
        -1.1,
        -2.5,
        -4.3,
        -6.6,
        -9.3,
        -12.4,
        -15.8,
        -19.3,
        -23.1,
        -26.9,
        -30.8,
        -34.7,
    )
)

# ANSI S1.4-1983 Table IV "B Weighting"
responses["B"] = np.array(
    (
        -38.2,
        -33.2,
        -28.5,
        -24.2,
        -20.4,
        -17.1,
        -14.2,
        -11.6,
        -9.3,
        -7.4,
        -5.6,
        -4.2,
        -3.0,
        -2.0,
        -1.3,
        -0.8,
        -0.5,
        -0.3,
        -0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        -0.1,
        -0.2,
        -0.4,
        -0.7,
        -1.2,
        -1.9,
        -2.9,
        -4.3,
        -6.1,
        -8.4,
        -11.1,
    )
)

# ANSI S1.4-1983 Table IV "C Weighting"
responses["C"] = np.array(
    (
        -14.3,
        -11.2,
        -8.5,
        -6.2,
        -4.4,
        -3.0,
        -2.0,
        -1.3,
        -0.8,
        -0.5,
        -0.3,
        -0.2,
        -0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -0.1,
        -0.2,
        -0.3,
        -0.5,
        -0.8,
        -1.3,
        -2.0,
        -3.0,
        -4.4,
        -6.2,
        -8.5,
        -11.2,
    )
)

# ANSI S1.4-1983 Table AII "Type 0"
# Stricter than IEC 61672-1 (2002) Table 2 Class 1 (±1.1 dB at 1 kHz)
upper_limits = np.array(
    (
        +2.0,
        +2.0,
        +2.0,
        +2.0,
        +1.5,
        +1.0,
        +1.0,
        +1.0,
        +1.0,
        +1.0,
        +0.7,
        +0.7,
        +0.7,
        +0.7,
        +0.7,
        +0.7,
        +0.7,
        +0.7,
        +0.7,
        +0.7,
        +0.7,
        +0.7,
        +0.7,
        +0.7,
        +0.7,
        +0.7,
        +0.7,
        +1.0,
        +1.0,
        +1.0,
        +2.0,
        +2.0,
        +2.0,
        +2.0,
        +2.4,
        +2.8,
        +3.3,
        +4.1,
        +4.9,
        +5.1,
        +5.6,
    )
)

lower_limits = np.array(
    (
        -5.0,
        -4.0,
        -3.0,
        -2.0,
        -1.5,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -1.0,
        -0.7,
        -0.7,
        -0.7,
        -0.7,
        -0.7,
        -0.7,
        -0.7,
        -0.7,
        -0.7,
        -0.7,
        -0.7,
        -0.7,
        -0.7,
        -0.7,
        -0.7,
        -0.7,
        -0.7,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -3.0,
        -3.0,
        -3.0,
        -4.5,
        -6.2,
        -7.9,
        -9.3,
        -10.9,
        -12.2,
        -14.3,
    )
)


class TestABCWeighting:
    def test_unknown_curve_raises_value_error(self):
        with pytest.raises(ValueError):
            ABC_weighting("D")

    def test_analog_responses_meet_ansi_tolerances(self):
        # Test that frequency response meets tolerance from ANSI S1.4-1983
        for curve in {"A", "B", "C"}:
            n = len(responses[curve])  # Number of frequencies in spec
            f_test = frequencies[:n]
            upper = responses[curve] + upper_limits[:n]
            lower = responses[curve] + lower_limits[:n]

            z, p, k = ABC_weighting(curve)
            w, h = signal.freqs_zpk(z, p, k, 2 * pi * f_test)
            levels = 20 * np.log10(abs(h))

            if mpl:
                plt.figure(curve)
                plt.title(f"{curve}-weighting limits (Type 0)")
                plt.semilogx(f_test, levels, alpha=0.7, label="analog")
                plt.semilogx(f_test, upper, "r:", alpha=0.7)
                plt.semilogx(f_test, lower, "r:", alpha=0.7)
                plt.grid(True, color="0.7", linestyle="-", which="major")
                plt.grid(True, color="0.9", linestyle="-", which="minor")
                plt.legend()

            assert all(np.less_equal(levels, upper))
            assert all(np.greater_equal(levels, lower))


class TestAWeighting:
    def test_invalid_sampling_rate_type_or_output_raises(self):
        with pytest.raises((ValueError, TypeError)):
            A_weighting(fs="spam")  # ty: ignore[invalid-argument-type]

        with pytest.raises(ValueError):
            A_weighting(fs=10000, output="eggs")

    def test_zpk_gain_is_nonzero(self):
        # https://github.com/scipy/scipy/pull/7504
        # Previously copied a local version and fixed it, but now using SciPy's version:
        z, p, k = A_weighting(fs=48000, output="zpk")
        assert k != 0

    def test_ba_response_meets_ansi_tolerances(self):
        # Test that frequency response meets tolerance from ANSI S1.4-1983.
        # An 8th-order polynomial at a few hundred kHz cannot resolve 10 Hz:
        # a 1-ulp change of b moves it by tens of dB, so ba is checked at 48 kHz.
        fs = 48000
        band = frequencies < 0.9 * fs / 2
        b, a = A_weighting(fs)
        w, h = signal.freqz(b, a, 2 * pi * frequencies[band] / fs)
        levels = 20 * np.log10(abs(h))

        if mpl:
            plt.figure("A")
            plt.semilogx(frequencies[band], levels, alpha=0.7, label="ba")
            plt.legend()

        assert all(np.less_equal(levels, responses["A"][band] + upper_limits[band]))
        assert all(np.greater_equal(levels, responses["A"][band] + lower_limits[band]))

    def test_zpk_response_meets_ansi_tolerances(self):
        # Test that frequency response meets tolerance from ANSI S1.4-1983
        fs = 270000
        z, p, k = A_weighting(fs, "zpk")
        w, h = signal.freqz_zpk(z, p, k, 2 * pi * frequencies / fs)
        levels = 20 * np.log10(abs(h))

        if mpl:
            plt.figure("A")
            plt.semilogx(frequencies, levels, alpha=0.7, label="zpk")
            plt.legend()

        assert all(np.less_equal(levels, responses["A"] + upper_limits))
        assert all(np.greater_equal(levels, responses["A"] + lower_limits))

    def test_sos_response_meets_ansi_tolerances(self):
        # Test that frequency response meets tolerance from ANSI S1.4-1983
        fs = 400000
        sos = A_weighting(fs, output="sos")
        w, h = signal.sosfreqz(sos, 2 * pi * frequencies / fs)
        levels = 20 * np.log10(abs(h))

        if mpl:
            plt.figure("A")
            plt.semilogx(frequencies, levels, alpha=0.7, label="sos")
            plt.legend()

        assert all(np.less_equal(levels, responses["A"] + upper_limits))
        assert all(np.greater_equal(levels, responses["A"] + lower_limits))


class TestAWeight:
    def test_filtered_impulse_response_meets_ansi_tolerances(self):
        # Test that frequency response meets tolerance from ANSI S1.4-1983
        n = 40000
        fs = 300000
        impulse = signal.unit_impulse(n)
        out = A_weight(impulse, fs)
        freq = np.fft.rfftfreq(n, 1 / fs)
        levels = 20 * np.log10(abs(np.fft.rfft(np.asarray(out, dtype=np.float64))))

        if mpl:
            plt.figure("A")
            plt.semilogx(freq, levels, alpha=0.7, label="fft")
            plt.legend()
            plt.ylim(-80, +5)

        # Interpolate FFT points to measure response at spec's frequencies
        func = interp1d(freq, levels)
        levels = func(frequencies)
        assert all(np.less_equal(levels, responses["A"] + upper_limits))
        assert all(np.greater_equal(levels, responses["A"] + lower_limits))


class TestFrequencyWeighting:
    def test_invalid_curve_rejects_z(self):
        with pytest.raises(ValueError, match=r"Curve type not understood"):
            frequency_weighting(fs=48000, curve="Z")

    def test_b_curve_design(self):
        sos = frequency_weighting(fs=48000, curve="B", output="sos")
        assert sos.shape[1] == 6


_SAMPLING_RATES = [8_000, 16_000, 22_050, 32_000, 44_100, 48_000, 96_000, 192_000]


def _analog_magnitude(curve: str, frequencies: np.ndarray) -> np.ndarray:
    z, p, k = ABC_weighting(curve)
    return abs(signal.freqs_zpk(z, p, k, 2 * pi * frequencies)[1])


class TestFrequencyWeightingAccuracy:
    @pytest.mark.parametrize("fs", _SAMPLING_RATES)
    @pytest.mark.parametrize("curve", ["A", "B", "C"])
    def test_response_follows_the_analog_curve_up_to_0_9_nyquist(self, curve: str, fs: int) -> None:
        frequencies = np.geomspace(10.0, 0.9 * fs / 2, 2000)
        sos = frequency_weighting(fs, curve=curve, output="sos")
        digital = abs(signal.sosfreqz(sos, worN=2 * pi * frequencies / fs)[1])

        error_db = 20 * np.log10(digital / _analog_magnitude(curve, frequencies))

        # The released bilinear-only design was off by up to 22 dB here.
        assert np.max(np.abs(error_db)) < 0.25

    @pytest.mark.parametrize("fs", _SAMPLING_RATES)
    @pytest.mark.parametrize("curve", ["A", "B", "C"])
    def test_filter_is_stable_and_minimum_phase(self, curve: str, fs: int) -> None:
        z, p, _ = frequency_weighting(fs, curve=curve, output="zpk")
        assert np.all(np.abs(p) < 1.0)
        assert np.all(np.abs(z) <= 1.0)

    def test_gain_at_1_khz_matches_the_analog_curve(self) -> None:
        for curve in ("A", "B", "C"):
            sos = frequency_weighting(48_000, curve=curve, output="sos")
            gain = abs(signal.sosfreqz(sos, worN=[2 * pi * 1000 / 48_000])[1][0])
            np.testing.assert_allclose(gain, _analog_magnitude(curve, np.array([1000.0]))[0], rtol=1e-12)

    @pytest.mark.parametrize("fs", [500, 1000, 1500, 2000])
    def test_rates_without_1_khz_below_nyquist_use_the_bilinear_design(self, fs: int) -> None:
        sos = frequency_weighting(fs, curve="A", output="sos")
        expected = signal.zpk2sos(*signal.bilinear_zpk(*ABC_weighting("A"), fs))

        np.testing.assert_array_equal(sos, expected)
        assert np.all(np.isfinite(frequency_weight(np.random.default_rng(1).normal(size=fs), fs)))

    def test_lowest_matched_rate_keeps_a_finite_unit_gain_at_1_khz(self) -> None:
        sos = frequency_weighting(2001, curve="A", output="sos")
        gain = abs(signal.sosfreqz(sos, worN=[2 * pi * 1000 / 2001])[1][0])
        np.testing.assert_allclose(gain, _analog_magnitude("A", np.array([1000.0]))[0], rtol=1e-9)

    @pytest.mark.parametrize("curve", ["A", "C"])
    def test_white_noise_level_matches_the_analog_curve_integral(self, curve: str) -> None:
        fs = 48_000
        noise = np.random.default_rng(607).normal(scale=0.1, size=fs * 20)
        weighted = frequency_weight(noise, fs, curve=curve)[fs:]

        # Flat noise up to Nyquist: the weighted power is the band average of |H|^2.
        frequencies = np.linspace(0.0, fs / 2, 200_001)[1:]
        expected_power = np.mean(noise[fs:] ** 2) * np.mean(_analog_magnitude(curve, frequencies) ** 2)
        error_db = 10 * np.log10(np.mean(weighted**2) / expected_power)

        # The released bilinear-only filter read A-weighted white noise 0.87 dB low.
        assert abs(error_db) < 0.05


class TestFrequencyWeight:
    def test_invalid_curve_rejects_z(self):
        with pytest.raises(ValueError, match=r"Curve type not understood"):
            frequency_weight(np.ones(16), fs=48000, curve="Z")

    def test_b_curve_application_preserves_shape(self):
        signal_in = np.ones((1, 32))
        signal_out = frequency_weight(signal_in, fs=48000, curve="B")
        assert signal_out.shape == signal_in.shape


if __name__ == "__main__":
    pytest.main([__file__])
