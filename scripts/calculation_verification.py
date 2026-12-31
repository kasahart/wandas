"""Compute the tables of the calculation verification page and check their tolerances.

``docs/src/explanation/calculation-verification.md`` runs :func:`render` when the
site is built, and ``tests/docs/test_calculation_verification.py`` checks every
row, so a value outside its tolerance fails CI.

Expected values must not come from wandas or from a library routine wandas calls.
Changing an expected value or a tolerance needs the maintainer's approval.

Run ``uv run --python 3.12 --group docs python scripts/calculation_verification.py`` to
print the tables. The ``docs`` group installs phonometry, the independent LAeq.
"""

from __future__ import annotations

import cmath
import importlib
import math
import platform
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

import wandas as wd
from wandas.processing.weighting import _bilinear_weighting_sos

FS = 48_000
PA_REF = 2e-5  # 20 µPa, the reference sound pressure
ROUNDING = 1e-6
WEIGHTING_LIMIT_DB = 0.25
NOISE_LIMIT_DB = 0.05
HAS_PHONOMETRY_SUPPORT = sys.version_info >= (3, 12)

CLOSED_FORM = "Closed-form value / 理論値"
INDEPENDENT = "Independent implementation / 独立した実装"
STANDARD = "Tolerance from a standard / 規格の許容差"


class VerificationError(AssertionError):
    """A value on the page is outside its tolerance."""


@dataclass(frozen=True)
class Row:
    """One comparison. ``lower`` and ``upper`` bound ``actual - expected``."""

    label: str
    expected: float
    actual: float
    lower: float
    upper: float
    unit: str = "dB"

    @property
    def difference(self) -> float:
        return self.actual - self.expected

    @property
    def passed(self) -> bool:
        # NaN compares false, so an undefined result fails.
        return self.lower <= self.difference <= self.upper


@dataclass(frozen=True)
class Group:
    """Rows that share one kind of evidence, one source and one tolerance basis."""

    evidence: str
    basis: tuple[str, str]
    rows: tuple[Row, ...]


def _row(label: str, expected: float, actual: float, tolerance: float, unit: str = "dB") -> Row:
    return Row(label, float(expected), float(actual), -tolerance, tolerance, unit)


# --- Expected values, written out from the definitions ---------------------------------


def _weighting_corner_frequencies() -> tuple[float, float, float, float]:
    """Solve IEC 61672-1 Annex E for the pole frequencies f1 to f4."""
    f_r, f_l, f_h, f_a = 1000.0, 10**1.5, 10**3.9, 10**2.45
    d = math.sqrt(0.5)
    b = (f_r**2 + (f_l * f_h / f_r) ** 2 - d * (f_l**2 + f_h**2)) / (1 - d)
    c = (f_l * f_h) ** 2
    root = math.sqrt(b**2 - 4 * c)
    return (
        math.sqrt((-b - root) / 2),
        (3 - math.sqrt(5)) / 2 * f_a,
        (3 + math.sqrt(5)) / 2 * f_a,
        math.sqrt((-b + root) / 2),
    )


def a_weighting_formula_db(frequency: Any) -> Any:
    """Return the A-weighting of IEC 61672-1 Annex E, 0 dB at 1 kHz."""
    f1, f2, f3, f4 = _weighting_corner_frequencies()

    def gain(f: Any) -> Any:
        return f4**2 * f**4 / ((f**2 + f1**2) * np.sqrt((f**2 + f2**2) * (f**2 + f3**2)) * (f**2 + f4**2))

    return 20 * np.log10(gain(np.asarray(frequency, dtype=float)) / gain(1000.0))


def direct_dft_amplitude(samples: list[float]) -> list[complex]:
    """Return the one-sided Hann-windowed peak-amplitude spectrum, summed term by term."""
    n = len(samples)
    window = [0.5 - 0.5 * math.cos(2 * math.pi * i / n) for i in range(n)]
    gain = math.fsum(window)
    spectrum = []
    for k in range(n // 2 + 1):
        terms = [x * w * cmath.exp(-2j * math.pi * (k * i % n) / n) for i, (x, w) in enumerate(zip(samples, window))]
        total = complex(math.fsum(t.real for t in terms), math.fsum(t.imag for t in terms))
        spectrum.append(total / gain * (1 if k in (0, n // 2) else 2))
    return spectrum


# --- Inputs ------------------------------------------------------------------------------


def _tone(frequency: Any, rms: float, seconds: float, fs: int = FS) -> Any:
    time = np.arange(round(seconds * fs)) / fs
    return rms * math.sqrt(2) * np.sin(2 * np.pi * np.asarray(frequency)[..., np.newaxis] * time)


def _frame(samples: Any, fs: int = FS, calibration: wd.ChannelCalibration | None = None) -> Any:
    frame = wd.from_numpy(np.atleast_2d(samples), sampling_rate=fs)
    if calibration is None:
        return frame
    return frame.with_calibration({i: calibration for i in range(frame.n_channels)})


def _pcm16_file(directory: Path, samples: Any, fs: int = FS) -> Path:
    path = directory / "tone.wav"
    sf.write(path, np.round(np.asarray(samples) * 32768).astype(np.int16), fs, subtype="PCM_16")
    return path


# --- Calibration ---------------------------------------------------------------------------


def calibration_groups() -> list[Group]:
    """Check the raw-to-physical factor and the level reference."""
    pa = wd.ChannelCalibration(factor=10.0, unit="Pa")
    frame = _frame(_tone(1000.0, 0.1, 1.0), calibration=pa)
    spectrum = frame.fft()
    acceleration = _frame(_tone(100.0, 0.1, 1.0), calibration=wd.ChannelCalibration(10.0, "m/s^2", ref=1e-6))
    exact = Group(
        CLOSED_FORM,
        (
            "Raw sine of 0.1 RMS and a factor of 10 per raw unit, so exactly 1 Pa (or 1 m/s²) RMS. "
            "Tolerance: float64 rounding, with a wide margin.",
            "実効値 0.1 の正弦波に係数 10 をかけるので、ちょうど 1 Pa（または 1 m/s²）です。"
            "許容差は、float64 の丸めに十分な余裕を足したものです。",
        ),
        (
            _row("`rms`, 1 kHz", 1.0, frame.rms[0], ROUNDING, "Pa"),
            _row("`leq()`, re 20 µPa", 20 * math.log10(1 / PA_REF), frame.leq()[0], ROUNDING),
            _row("`fft()` peak amplitude / 振幅のピーク", math.sqrt(2), np.max(spectrum.magnitude), ROUNDING, "Pa"),
            _row(
                "`fft().dB` peak / ピーク, re 20 µPa",
                20 * math.log10(math.sqrt(2) / PA_REF),
                np.max(spectrum.dB),
                ROUNDING,
            ),
            _row("`leq()`, m/s², `ref=1e-6`", 120.0, acceleration.leq()[0], ROUNDING),
        ),
    )

    half_step = 0.5 / 32768
    file_rows = []
    with tempfile.TemporaryDirectory() as directory:
        for raw_rms in (0.1, 0.01):
            path = _pcm16_file(Path(directory), _tone(1000.0, raw_rms, 1.0))
            level = wd.read(path).with_calibration({0: pa}).leq()[0]
            tolerance = -20 * math.log10(1 - half_step / raw_rms)
            file_rows.append(
                _row(
                    f"16-bit WAV, raw RMS / 校正前の実効値 {raw_rms:g}",
                    20 * math.log10(raw_rms * 10 / PA_REF),
                    level,
                    tolerance,
                )
            )
    return [
        exact,
        Group(
            CLOSED_FORM,
            (
                "The same tone written to a 16-bit WAV file, read with `wd.read()` and calibrated. "
                "Tolerance: each sample moves by at most half a 16-bit step, so the RMS does too.",
                "同じ正弦波を 16 bit の WAV に書き、`wd.read()` で読んで校正します。"
                "各サンプルのずれは 16 bit の刻みの半分以下なので、実効値のずれもそれ以下です。",
            ),
            tuple(file_rows),
        ),
    ]


# --- A-weighting -----------------------------------------------------------------------------

# Nominal frequency, design goal and class 1 limits: IEC 61672-1:2013, Table 3.
_CLASS_1 = (
    (10, -70.4, -math.inf, 3.0),
    (20, -50.5, -2.0, 2.0),
    (31.5, -39.4, -1.5, 1.5),
    (63, -26.2, -1.0, 1.0),
    (125, -16.1, -1.0, 1.0),
    (250, -8.6, -1.0, 1.0),
    (500, -3.2, -1.0, 1.0),
    (1000, 0.0, -0.7, 0.7),
    (2000, 1.2, -1.0, 1.0),
    (4000, 1.0, -1.0, 1.0),
    (8000, -1.1, -2.5, 1.5),
    (10000, -2.5, -3.0, 2.0),
    (12500, -4.3, -5.0, 2.0),
    (16000, -6.6, -16.0, 2.5),
    (20000, -9.3, -math.inf, 3.0),
)
_SAMPLING_RATES = (8_000, 16_000, 22_050, 32_000, 44_100, 48_000, 96_000, 192_000)


def _exact_frequency(nominal: float) -> float:
    """Return the base-10 one-third-octave frequency behind a nominal label."""
    return 10 ** (round(10 * math.log10(nominal)) / 10)


def _tone_gains_db(output: Any, frequencies: Any, fs: int) -> list[float]:
    """Return the gain of unit-amplitude tones, fitted over the settled last second."""
    time = (np.arange(output.shape[-1]) / fs)[-fs:]
    gains = []
    for samples, frequency in zip(output, frequencies):
        phase = 2 * np.pi * frequency * time
        parts = np.linalg.lstsq(np.stack([np.sin(phase), np.cos(phase)], axis=1), samples[-fs:], rcond=None)[0]
        gains.append(20 * math.log10(math.hypot(*parts)))
    return gains


def _largest_response_error_db(fs: int) -> float:
    """Return the ``a_weighting()`` response error of largest size from 10 Hz to 0.9 Nyquist."""
    impulse = np.zeros(2 * fs)
    impulse[0] = 1.0
    response = np.abs(np.fft.rfft(_frame(impulse, fs).a_weighting().data))
    frequencies = np.fft.rfftfreq(impulse.size, 1 / fs)
    band = (frequencies >= 10) & (frequencies <= 0.9 * fs / 2)
    error = 20 * np.log10(response[band]) - a_weighting_formula_db(frequencies[band])
    return float(error[np.argmax(np.abs(error))])


def a_weighting_groups() -> list[Group]:
    """Check the time-domain filter and the spectral dBA path."""
    frequencies = [_exact_frequency(row[0]) for row in _CLASS_1]
    tones = _tone(np.array(frequencies), 1 / math.sqrt(2), 2.0)
    gains = _tone_gains_db(_frame(tones).a_weighting().data, frequencies, FS)

    on_bin = np.array([20, 100, 1000, 4000, 10000, 20000])
    spectrum = _frame(_tone(on_bin, 1.0, 1.0)).fft()
    spectral = [float(spectrum.dBA[i, f] - spectrum.dB[i, f]) for i, f in enumerate(on_bin)]
    return [
        Group(
            CLOSED_FORM,
            (
                "Two-second sines through `a_weighting()` at 48 kHz. Expected: the formula of IEC 61672-1 Annex E, "
                "at the exact one-third-octave frequency. Tolerance: the project's own limit for this filter, "
                "0.25 dB up to 0.9 × Nyquist; it is not taken from a standard.",
                "2 秒の正弦波を 48 kHz で `a_weighting()` に通します。期待値は IEC 61672-1 附属書 E の式を、"
                "1/3 オクターブの正確な周波数で計算した値です。許容差は、このフィルタに wandas が決めた上限"
                "（ナイキスト周波数の 0.9 倍まで 0.25 dB）で、規格の値ではありません。",
            ),
            tuple(
                _row(f"{row[0]:g} Hz", a_weighting_formula_db(f), gain, WEIGHTING_LIMIT_DB)
                for row, f, gain in zip(_CLASS_1, frequencies, gains)
            ),
        ),
        Group(
            CLOSED_FORM,
            (
                "The largest deviation of the `a_weighting()` impulse response from the same formula, "
                "from 10 Hz to 0.9 × Nyquist. Same tolerance.",
                "`a_weighting()` のインパルス応答と同じ式との差のうち、10 Hz からナイキスト周波数の 0.9 倍までで"
                "最も大きいものです。許容差は上と同じです。",
            ),
            tuple(
                _row(
                    f"Largest error at / 最大の誤差 {fs:,} Hz",
                    0.0,
                    _largest_response_error_db(fs),
                    WEIGHTING_LIMIT_DB,
                )
                for fs in _SAMPLING_RATES
            ),
        ),
        Group(
            CLOSED_FORM,
            (
                "`fft().dBA` minus `fft().dB` for sines on a frequency bin. This path adds the curve to the "
                "spectrum and does not use the filter. Tolerance: half of the 0.1 dB step to which the standard "
                "tabulates the curve.",
                "周波数ビン上の正弦波での `fft().dBA` と `fft().dB` の差です。この経路はフィルタを使わず、"
                "スペクトルに曲線を足します。許容差は、規格の表の刻み 0.1 dB の半分です。",
            ),
            tuple(_row(f"{f} Hz", a_weighting_formula_db(f), gain, 0.05) for f, gain in zip(on_bin, spectral)),
        ),
        Group(
            STANDARD,
            (
                "The gains of the first table against the design goals and class 1 acceptance limits of "
                "IEC 61672-1:2013, Table 3. The limits are for a whole sound level meter; here only the filter "
                "is compared.",
                "1 つ目の表のゲインを、IEC 61672-1:2013 の表 3 の設計目標とクラス 1 の許容限度に照らします。"
                "この限度はサウンドレベルメータ全体に対するもので、ここではフィルタだけを比べています。",
            ),
            tuple(
                Row(f"{nominal:g} Hz", goal, gain, lower, upper)
                for (nominal, goal, lower, upper), gain in zip(_CLASS_1, gains)
            ),
        ),
    ]


# --- LAeq --------------------------------------------------------------------------------------


def _white_noise(seconds: int, fs: int, seed: int) -> Any:
    return np.random.default_rng(seed).normal(scale=0.1, size=seconds * fs)


def _pink_noise(seconds: int, fs: int, seed: int) -> Any:
    spectrum = np.fft.rfft(_white_noise(seconds, fs, seed))
    spectrum[0] = 0
    spectrum[1:] /= np.sqrt(np.arange(1, spectrum.size))
    samples = np.fft.irfft(spectrum, seconds * fs)
    return 0.1 * samples / np.sqrt(np.mean(samples**2))


def _phonometry_group() -> Group:
    # Imported by name: only the docs group installs it, and type checks run without that group.
    levels = importlib.import_module("phonometry.signals.levels")
    rows = []
    for fs in (16_000, 44_100, 48_000):
        for name, make in (("White noise / 白色雑音", _white_noise), ("Pink noise / ピンク雑音", _pink_noise)):
            samples = make(10, fs, 844)
            expected = float(levels.laeq(samples, fs, calibration_factor=1.0))
            actual = _frame(samples, fs, wd.ChannelCalibration(1.0, "Pa")).leq("A")[0]
            rows.append(_row(f"{name}, {fs:,} Hz", expected, actual, NOISE_LIMIT_DB))
    return Group(
        INDEPENDENT,
        (
            f'Ten seconds of noise through `leq("A")` and through `laeq()` of phonometry {version("phonometry")}, a '
            "separate project with its own A-weighting filter design. Both run their filter with SciPy's `sosfilt`, so "
            "this row does not test `sosfilt`. Tolerance: the white-noise limit above.",
            f'10 秒の雑音を、`leq("A")` と phonometry {version("phonometry")} の `laeq()` で計算します。phonometry は'
            "別のプロジェクトで、A 特性フィルタの設計も別です。フィルタの実行にはどちらも SciPy の `sosfilt` を"
            "使うので、`sosfilt` 自体の確認にはなりません。許容差は上の白色雑音と同じです。",
        ),
        tuple(rows),
    )


def laeq_groups() -> list[Group]:
    """Check the equivalent level with and without A-weighting."""
    pa = wd.ChannelCalibration(1.0, "Pa")
    tone_level = 20 * math.log10(1 / PA_REF)

    nominal = (100, 1000, 4000, 10000, 16000)
    frequencies = [_exact_frequency(f) for f in nominal]
    levels = _frame(_tone(np.array(frequencies), 1.0, 10.0), calibration=pa).leq("A")
    rows = [
        _row(f"{n} Hz, 10 s", tone_level + a_weighting_formula_db(f), level, WEIGHTING_LIMIT_DB)
        for n, f, level in zip(nominal, frequencies, levels)
    ]
    with tempfile.TemporaryDirectory() as directory:
        # More than 2**20 samples, so leq() reads the file block by block.
        path = _pcm16_file(Path(directory), _tone(1000.0, 0.1, 30.0))
        file_level = wd.read(path).with_calibration({0: pa.with_factor(10.0)}).leq("A")[0]
    rows.append(_row("1000 Hz, 30 s 16-bit WAV", tone_level, file_level, WEIGHTING_LIMIT_DB))

    half = _tone(1000.0, 1.0, 5.0)
    quiet = half / math.sqrt(10)
    noise = _white_noise(20, FS, 607)
    curve = 10 ** (a_weighting_formula_db(np.linspace(0, FS / 2, 200_001)[1:]) / 10)
    noise_level = 10 * math.log10(np.mean(noise**2) * np.mean(curve) / PA_REF**2)

    groups = [
        Group(
            CLOSED_FORM,
            (
                '`leq("A")` of a 1 Pa RMS sine, 93.98 dB before weighting. Expected: that level plus the '
                "A-weighting formula. Tolerance: the filter limit of 0.25 dB. The long file is read block by block.",
                '実効値 1 Pa の正弦波（重み付け前は 93.98 dB）の `leq("A")` です。期待値は、これに A 特性の式を'
                "足した値です。許容差は、フィルタの上限 0.25 dB です。長いファイルは、少しずつ読みながら計算します。",
            ),
            tuple(rows),
        ),
        Group(
            CLOSED_FORM,
            (
                "`leq()` of a level that changes halfway: the average is over energy, not over dB. "
                "Tolerance: float64 rounding.",
                "途中でレベルが変わる音の `leq()` です。dB ではなくエネルギーで平均します。"
                "許容差は float64 の丸めです。",
            ),
            (
                _row(
                    "5 s at 93.98 dB, 5 s of silence / 無音",
                    tone_level + 10 * math.log10(0.5),
                    _frame(np.concatenate([half, 0 * half]), calibration=pa).leq()[0],
                    ROUNDING,
                ),
                _row(
                    "5 s at 93.98 dB, 5 s at 83.98 dB",
                    tone_level + 10 * math.log10(0.55),
                    _frame(np.concatenate([half, quiet]), calibration=pa).leq()[0],
                    ROUNDING,
                ),
            ),
        ),
        Group(
            CLOSED_FORM,
            (
                "Twenty seconds of white noise at 48 kHz. Expected: the measured RMS and the average of the squared "
                "A-weighting formula from 0 Hz to Nyquist. Tolerance: the project's limit of 0.05 dB.",
                "48 kHz、20 秒の白色雑音です。期待値は、雑音の実効値と、A 特性の式の 2 乗を 0 Hz からナイキスト"
                "周波数まで平均した値から求めます。許容差は、wandas が決めた上限 0.05 dB です。",
            ),
            (
                _row(
                    "White noise / 白色雑音, 48,000 Hz",
                    noise_level,
                    _frame(noise, calibration=pa).leq("A")[0],
                    NOISE_LIMIT_DB,
                ),
            ),
        ),
    ]
    if HAS_PHONOMETRY_SUPPORT:
        groups.append(_phonometry_group())
    return groups


# --- FFT amplitude ----------------------------------------------------------------------------


def fft_groups() -> list[Group]:
    """Check the peak-amplitude normalization of ``fft()``."""
    n = 4096
    index = np.arange(n)
    on_bin = 0.5 * np.sin(2 * np.pi * 512 * index / n)
    half_bin = 0.5 * np.sin(2 * np.pi * 512.5 * index / n)
    nyquist = 0.25 * (-1.0) ** index

    noise = np.random.default_rng(844).normal(size=256)
    direct = np.array(direct_dft_amplitude(noise.tolist()))
    computed = _frame(noise).fft().data
    return [
        Group(
            CLOSED_FORM,
            (
                "4,096 samples, with the frequency on a bin. Expected: the peak amplitude of the input. "
                "Tolerance: float64 rounding.",
                "4,096 サンプルで、周波数はビンの上です。期待値は、入力の振幅（ピーク値）です。"
                "許容差は float64 の丸めです。",
            ),
            (
                _row("Sine / 正弦波 0.5, Hann", 0.5, _frame(on_bin).fft().magnitude[512], ROUNDING, ""),
                _row(
                    "Sine / 正弦波 0.5, no window / 窓なし",
                    0.5,
                    _frame(on_bin).fft(window="boxcar").magnitude[512],
                    ROUNDING,
                    "",
                ),
                _row(
                    "Sine / 正弦波 0.5, zero-padded / ゼロ埋め 8,192",
                    0.5,
                    _frame(on_bin).fft(n_fft=8192).magnitude[1024],
                    ROUNDING,
                    "",
                ),
                _row("Constant / 一定値 0.25, 0 Hz", 0.25, _frame(np.full(n, 0.25)).fft().magnitude[0], ROUNDING, ""),
                _row("Alternating / 交互 ±0.25, Nyquist", 0.25, _frame(nyquist).fft().magnitude[-1], ROUNDING, ""),
            ),
        ),
        Group(
            CLOSED_FORM,
            (
                "The same sine midway between two bins, the worst case for the Hann window. Expected: 8 / (3π) of the "
                "amplitude, so an FFT peak can read up to 1.42 dB low. This is a property of the window, not an "
                "error. Tolerance: rounding and the finite length.",
                "同じ正弦波が 2 つのビンのちょうど中間にあるときで、Hann 窓では最も小さく出ます。期待値は振幅の "
                "8 / (3π) 倍です。つまり、FFT のピークは最大で 1.42 dB 小さく読めます。これは窓の性質で、誤りでは"
                "ありません。許容差は、丸めと有限の長さによるずれの分です。",
            ),
            (
                _row(
                    "Sine / 正弦波 0.5, half a bin off / 半ビンずれ",
                    0.5 * 8 / (3 * math.pi),
                    _frame(half_bin).fft().magnitude[512],
                    ROUNDING,
                    "",
                ),
            ),
        ),
        Group(
            INDEPENDENT,
            (
                "256 samples of noise against a Fourier sum written out term by term with Python's `math` module, "
                "without NumPy or SciPy. The value is the largest complex difference over all 129 bins. "
                "Tolerance: float64 rounding.",
                "256 サンプルの雑音を、NumPy も SciPy も使わず、Python の `math` だけで 1 項ずつ足したフーリエ和と"
                "比べます。値は、129 個のビンでの複素数の差のうち最も大きいものです。許容差は float64 の丸めです。",
            ),
            (
                _row(
                    "Largest error over all bins / 全ビンでの最大の誤差", 0.0, float(np.max(np.abs(computed - direct))), ROUNDING, ""
                ),
            ),
        ),
    ]


SECTIONS: dict[str, Callable[[], list[Group]]] = {
    "calibration": calibration_groups,
    "a-weighting": a_weighting_groups,
    "laeq": laeq_groups,
    "fft": fft_groups,
}


# --- Output -------------------------------------------------------------------------------------


def _number(value: float, unit: str) -> str:
    digits = 3 if unit == "dB" else 6
    text = f"{value:.{digits}f}"
    # No "-0.000".
    text = text.lstrip("-") if float(text) == 0 else text
    return f"{text} {unit}".strip()


def _signed(value: float) -> str:
    if abs(value) < ROUNDING:
        return "< 0.000001"
    return f"{value:+.6f}" if abs(value) < 0.001 else f"{value:+.3f}"


def _allowed(row: Row) -> str:
    def limit(value: float) -> str:
        return "no limit" if math.isinf(value) else f"{value:+.6f}".rstrip("0").rstrip(".")

    if row.lower == -row.upper:
        return "±" + limit(row.upper).lstrip("+")
    return f"{limit(row.lower)} / {limit(row.upper)}"


def render(section: str) -> str:
    """Return the Markdown tables of ``section``.

    Raises:
        VerificationError: If a row is outside its tolerance.
    """
    groups = SECTIONS[section]()
    failures = [row for group in groups for row in group.rows if not row.passed]
    if failures:
        details = "\n".join(
            f"  {row.label}: expected {row.expected!r}, got {row.actual!r}, allowed {_allowed(row)}" for row in failures
        )
        raise VerificationError(
            f"{section}: a value is outside its tolerance.\n{details}\n"
            "Rule: the verification page shows only values inside their tolerance "
            "(see docs/src/explanation/calculation-verification.md).\n"
            "Fix: correct the calculation; a new expected value or tolerance needs the maintainer's approval."
        )
    lines: list[str] = []
    for group in groups:
        english, japanese = group.basis
        lines += [f"**{group.evidence}**", "", english, "", japanese, ""]
        lines += ["| Input / 入力 | Expected / 期待値 | wandas | Difference / 差 | Allowed / 許容差 |"]
        lines += ["| --- | ---: | ---: | ---: | ---: |"]
        lines += [
            f"| {row.label} | {_number(row.expected, row.unit)} | {_number(row.actual, row.unit)} "
            f"| {_signed(row.difference)} | {_allowed(row)} |"
            for row in group.rows
        ]
        lines.append("")
    if section == "laeq" and not HAS_PHONOMETRY_SUPPORT:
        lines += [
            "The phonometry comparison is missing: this build used Python 3.11. / "
            "Python 3.11 のため、phonometry との比較はありません。",
            "",
        ]
    return "\n".join(lines)


def render_weighting_history() -> str:
    """Return the A-weighting gain at 48 kHz before and after #617."""
    from scipy.signal import sosfilt

    nominal = (1000, 4000, 10000, 16000, 20000)
    frequencies = [_exact_frequency(f) for f in nominal]
    tones = _tone(np.array(frequencies), 1 / math.sqrt(2), 2.0)
    before = _tone_gains_db(np.asarray(sosfilt(_bilinear_weighting_sos(FS), tones)), frequencies, FS)
    after = _tone_gains_db(_frame(tones).a_weighting().data, frequencies, FS)
    lines = [
        "| Frequency / 周波数 | Formula / 式 | Before / 修正前 | Error / 誤差 | Now / 現在 | Error / 誤差 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for n, frequency, old, new in zip(nominal, frequencies, before, after):
        expected = float(a_weighting_formula_db(frequency))
        cells = [_number(expected, "dB"), _number(old, "dB"), _signed(old - expected)]
        cells += [_number(new, "dB"), _signed(new - expected)]
        lines.append(f"| {n:,} Hz | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_versions() -> str:
    """Return the versions that computed the tables."""
    names = ["wandas", "numpy", "scipy"] + (["phonometry"] if HAS_PHONOMETRY_SUPPORT else [])
    lines = ["| Package | Version |", "| --- | --- |", f"| Python | {platform.python_version()} |"]
    return "\n".join(lines + [f"| {name} | {version(name)} |" for name in names])


def main() -> int:
    """Print every table; return 1 when a value is outside its tolerance."""
    failed = False
    for section in SECTIONS:
        try:
            print(f"## {section}\n\n{render(section)}")
        except VerificationError as error:
            failed = True
            print(error, file=sys.stderr)
    print(f"{render_weighting_history()}\n\n{render_versions()}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
