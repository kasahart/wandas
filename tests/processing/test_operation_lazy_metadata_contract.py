from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

import wandas.processing._mosqito_metrics as mosqito_metrics_module
import wandas.processing.custom  # noqa: F401
import wandas.processing.effects as effects_module
import wandas.processing.filters  # noqa: F401
import wandas.processing.psychoacoustic as psychoacoustic_module
import wandas.processing.spectral as spectral_module
import wandas.processing.stats  # noqa: F401
import wandas.processing.temporal  # noqa: F401
from tests.processing_helpers import run_operation_lazy
from wandas.processing.base import _OPERATION_PROVIDERS, AudioOperation
from wandas.processing.cepstral import (
    Cepstrum,
    Lifter,
    SpectralEnvelope,
    SpectrogramCepstrum,
)
from wandas.processing.conversion import Astype
from wandas.processing.custom import CustomOperation
from wandas.processing.effects import AddWithSNR, Envelope, Fade, HpssHarmonic, HpssPercussive, Normalize, RemoveDC
from wandas.processing.filters import (
    AWeighting,
    BandPassFilter,
    BandStopFilter,
    HighPassFilter,
    Integrate,
    LowPassFilter,
)
from wandas.processing.psychoacoustic import (
    LoudnessZwst,
    LoudnessZwtv,
    RoughnessDw,
    RoughnessDwSpec,
    SharpnessDin,
    SharpnessDinSt,
)
from wandas.processing.spectral import (
    CSD,
    FFT,
    IFFT,
    ISTFT,
    STFT,
    Coherence,
    CoherenceFromCSD,
    NOctSpectrum,
    NOctSynthesis,
    SpectrogramCSD,
    TransferFunction,
    TransferFunctionFromCSD,
    Welch,
)
from wandas.processing.stats import ABS, ChannelDifference, Mean, Power, Sum
from wandas.processing.temporal import CrossCorrelation, FixLength, ReSampling, RmsTrend, SoundLevel, Trim

pytestmark = pytest.mark.filterwarnings("ignore:wandas.processing.Trim is deprecated:DeprecationWarning")

SR = 16000


@dataclass(frozen=True)
class OperationCase:
    name: str
    operation_factory: Callable[[], AudioOperation[Any, Any]]
    data: np.ndarray
    extra_inputs: tuple[np.ndarray, ...] = ()


def _wave(samples: int, *, channels: int = 2, dtype: np.dtype[Any] | type[Any] = np.float64) -> np.ndarray:
    t = np.arange(samples, dtype=np.float64) / SR
    rows = [np.sin(2 * np.pi * 440 * t)]
    if channels > 1:
        rows.append(0.5 * np.sin(2 * np.pi * 880 * t))
    return np.vstack(rows).astype(dtype)


def _complex_spectrum(freqs: int, *, frames: int | None = None) -> np.ndarray:
    if frames is None:
        return np.ones((2, freqs), dtype=np.complex128)
    return np.ones((2, freqs, frames), dtype=np.complex128)


def _custom_halve(x: np.ndarray) -> np.ndarray:
    return x[..., ::2]


def _halve_shape(input_shape: tuple[int, ...]) -> tuple[int, ...]:
    return (*input_shape[:-1], input_shape[-1] // 2)


def _psycho_signal(samples: int = 1000) -> np.ndarray:
    t = np.arange(samples, dtype=np.float64) / 1000.0
    return np.vstack(
        [
            0.05 * np.sin(2 * np.pi * 40 * t),
            0.04 * np.sin(2 * np.pi * 80 * t),
        ]
    )


class _FakeLibrosaEffects:
    @staticmethod
    def harmonic(x: np.ndarray, **_: Any) -> np.ndarray:
        return np.asarray(x)

    @staticmethod
    def percussive(x: np.ndarray, **_: Any) -> np.ndarray:
        return np.asarray(x)


def _fake_center_freq(*, fmin: float, fmax: float, n: int, **_: Any) -> tuple[np.ndarray, np.ndarray]:
    bands = max(1, int(np.ceil(np.log2(fmax / fmin) * n)))
    indices = np.arange(bands, dtype=np.float64)
    fpref = fmin * 2.0 ** (indices / n)
    return indices, fpref


def _fake_noct_spectrum(
    *,
    sig: np.ndarray,
    fs: float,
    fmin: float,
    fmax: float,
    n: int,
    fr: int,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    del fs, fr
    _, fpref = _fake_center_freq(fmin=fmin, fmax=fmax, n=n, **kwargs)
    input_array = np.asarray(sig)
    n_channels = 1 if input_array.ndim == 1 else input_array.shape[-1]
    spec = np.ones((fpref.shape[0], n_channels), dtype=np.float64)
    if n_channels == 1:
        return spec[:, 0], fpref
    return spec, fpref


def _fake_noct_synthesis(
    *,
    spectrum: np.ndarray,
    freqs: np.ndarray,
    fmin: float,
    fmax: float,
    n: int,
    fr: int,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    del freqs, fr
    _, fpref = _fake_center_freq(fmin=fmin, fmax=fmax, n=n, **kwargs)
    input_array = np.asarray(spectrum)
    n_channels = 1 if input_array.ndim == 1 else input_array.shape[-1]
    result = np.ones((fpref.shape[0], n_channels), dtype=np.float64)
    if n_channels == 1:
        return result[:, 0], fpref
    return result, fpref


def _noop_ensure_dependencies(self: object) -> None:
    return None


def _patch_optional_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        effects_module,
        "require_librosa_effects",
        lambda _feature: _FakeLibrosaEffects,
    )
    monkeypatch.setattr(
        spectral_module,
        "require_mosqito_center_freq",
        lambda _feature: _fake_center_freq,
    )
    monkeypatch.setattr(spectral_module, "_center_freq", _fake_center_freq)
    monkeypatch.setattr(spectral_module, "noct_spectrum", _fake_noct_spectrum)
    monkeypatch.setattr(spectral_module, "noct_synthesis", _fake_noct_synthesis)
    psychoacoustic_classes = [
        psychoacoustic_module._PsychoacousticOperation,
        LoudnessZwtv,
        LoudnessZwst,
        RoughnessDw,
        RoughnessDwSpec,
        SharpnessDin,
        SharpnessDinSt,
    ]
    for operation_class in psychoacoustic_classes:
        monkeypatch.setattr(operation_class, "ensure_dependencies", _noop_ensure_dependencies)

    def time_samples(ch: np.ndarray, sampling_rate: float) -> int:
        return int(ch.shape[-1] / (sampling_rate * 0.002))

    def roughness_samples(ch: np.ndarray, sampling_rate: float, overlap: float) -> int:
        window_samples = int(0.2 * sampling_rate)
        hop_samples = int(window_samples * (1 - overlap))
        if hop_samples > 0:
            return max(1, (ch.shape[-1] - window_samples) // hop_samples + 1)
        return 1

    def loudness_zwtv(ch: np.ndarray, sampling_rate: float, **_: Any) -> tuple[np.ndarray, None, None, None]:
        return np.linspace(0.0, 1.0, time_samples(ch, sampling_rate)), None, None, None

    def loudness_zwst(ch: np.ndarray, sampling_rate: float, **_: Any) -> tuple[float, None, None]:
        return float(np.mean(np.abs(ch)) + sampling_rate * 0.0), None, None

    def roughness_dw(
        ch: np.ndarray, sampling_rate: float, overlap: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, None]:
        n_times = roughness_samples(ch, sampling_rate, overlap)
        bark_axis = np.arange(47, dtype=np.float64)
        roughness = np.linspace(0.0, 1.0, n_times)
        specific = np.tile(roughness, (bark_axis.size, 1))
        return roughness, specific, bark_axis, None

    def sharpness_din_tv(ch: np.ndarray, sampling_rate: float, **_: Any) -> tuple[np.ndarray, None]:
        return np.linspace(0.0, 1.0, time_samples(ch, sampling_rate)), None

    def sharpness_din_from_loudness(loudness: float, specific_loudness: None, **_: Any) -> float:
        return loudness

    monkeypatch.setattr(mosqito_metrics_module, "loudness_zwtv_mosqito", loudness_zwtv)
    monkeypatch.setattr(mosqito_metrics_module, "loudness_zwst_mosqito", loudness_zwst)
    monkeypatch.setattr(mosqito_metrics_module, "roughness_dw_mosqito", roughness_dw)
    monkeypatch.setattr(mosqito_metrics_module, "sharpness_din_tv_mosqito", sharpness_din_tv)
    monkeypatch.setattr(mosqito_metrics_module, "sharpness_din_from_loudness_mosqito", sharpness_din_from_loudness)


def _operation_cases() -> list[OperationCase]:
    real = _wave(256, dtype=np.float32)
    real64 = _wave(256, dtype=np.float64)
    stereo_long = _wave(4096, dtype=np.float64)
    psycho = _psycho_signal()

    return [
        OperationCase("astype", lambda: Astype(SR, dtype="float32"), real64),
        OperationCase(
            "custom",
            lambda: CustomOperation(SR, func=_custom_halve, output_shape_func=_halve_shape),
            real64,
        ),
        OperationCase("hpss_harmonic", lambda: HpssHarmonic(SR), stereo_long),
        OperationCase("hpss_percussive", lambda: HpssPercussive(SR), stereo_long),
        OperationCase("normalize", lambda: Normalize(SR, norm=2, axis=-1), real),
        OperationCase("remove_dc", lambda: RemoveDC(SR), real.astype(np.int16)),
        OperationCase("add_with_snr", lambda: AddWithSNR(SR, snr=10), real.astype(np.int16), (real,)),
        OperationCase("fade", lambda: Fade(SR, fade_ms=0), real),
        OperationCase("envelope", lambda: Envelope(SR), real),
        OperationCase("highpass_filter", lambda: HighPassFilter(SR, cutoff=200.0), real),
        OperationCase("lowpass_filter", lambda: LowPassFilter(SR, cutoff=2000.0), real),
        OperationCase("bandpass_filter", lambda: BandPassFilter(SR, low_cutoff=200.0, high_cutoff=2000.0), real),
        OperationCase("bandstop_filter", lambda: BandStopFilter(SR, low_cutoff=200.0, high_cutoff=2000.0), real),
        OperationCase("integrate", lambda: Integrate(SR, order=1), real),
        OperationCase("a_weighting", lambda: AWeighting(SR), real),
        OperationCase("cepstrum", lambda: Cepstrum(SR, n_fft=64), real),
        OperationCase(
            "spectrogram_cepstrum",
            lambda: SpectrogramCepstrum(SR, n_fft=64),
            _complex_spectrum(33, frames=4),
        ),
        OperationCase("lifter", lambda: Lifter(SR, cutoff=2 / SR), real),
        OperationCase("spectral_envelope", lambda: SpectralEnvelope(SR), np.zeros((2, 64), dtype=np.float64)),
        OperationCase("loudness_zwtv", lambda: LoudnessZwtv(1000, field_type="free"), psycho),
        OperationCase("loudness_zwst", lambda: LoudnessZwst(1000, field_type="free"), psycho),
        OperationCase("roughness_dw", lambda: RoughnessDw(1000, overlap=0.5), psycho),
        OperationCase("roughness_dw_spec", lambda: RoughnessDwSpec(1000, overlap=0.5), psycho),
        OperationCase("sharpness_din", lambda: SharpnessDin(1000, weighting="din", field_type="free"), psycho),
        OperationCase("sharpness_din_st", lambda: SharpnessDinSt(1000, weighting="din", field_type="free"), psycho),
        OperationCase("fft", lambda: FFT(SR, n_fft=64), real64),
        OperationCase("ifft", lambda: IFFT(SR, n_fft=64), _complex_spectrum(33)),
        OperationCase("stft", lambda: STFT(SR, n_fft=64, win_length=64, hop_length=16), real64),
        OperationCase(
            "istft",
            lambda: ISTFT(SR, n_fft=64, win_length=64, hop_length=16),
            _complex_spectrum(33, frames=10),
        ),
        OperationCase("welch", lambda: Welch(SR, n_fft=64, win_length=64, hop_length=32), real),
        OperationCase(
            "noct_spectrum",
            lambda: NOctSpectrum(48000, fmin=100, fmax=1000),
            np.ones((2, 48000), dtype=np.float64),
        ),
        OperationCase(
            "noct_synthesis",
            lambda: NOctSynthesis(48000, fmin=100, fmax=1000, n_fft=1024),
            np.ones((2, 513), dtype=np.float64),
        ),
        OperationCase("coherence", lambda: Coherence(SR, n_fft=64, win_length=64, hop_length=32), real),
        OperationCase("csd", lambda: CSD(SR, n_fft=64, win_length=64, hop_length=32), real),
        OperationCase("transfer_function", lambda: TransferFunction(SR, n_fft=64, win_length=64, hop_length=32), real),
        OperationCase(
            "transfer_function_from_csd",
            lambda: TransferFunctionFromCSD(SR),
            np.ones((4, 33), dtype=np.complex128),
        ),
        OperationCase("coherence_from_csd", lambda: CoherenceFromCSD(SR), np.ones((4, 33), dtype=np.complex128)),
        OperationCase(
            "spectrogram_csd",
            lambda: SpectrogramCSD(SR, n_fft=64, scaling="density"),
            np.ones((2, 33, 5), dtype=np.complex128),
        ),
        OperationCase("abs", lambda: ABS(SR), real),
        OperationCase("power", lambda: Power(SR, exponent=2.0), real),
        OperationCase("sum", lambda: Sum(SR), real),
        OperationCase("mean", lambda: Mean(SR), real),
        OperationCase("channel_difference", lambda: ChannelDifference(SR, other_channel=0), real),
        OperationCase("resampling", lambda: ReSampling(1000, target_sr=500), _wave(100, dtype=np.int16)),
        OperationCase("trim", lambda: Trim(1000, start=0.01, end=0.06), real64[:, :100]),
        OperationCase("fix_length", lambda: FixLength(SR, length=64), real64[:, :100]),
        OperationCase("rms_trend", lambda: RmsTrend(SR, frame_length=32, hop_length=16), real),
        OperationCase("sound_level", lambda: SoundLevel(SR, ref=1.0, freq_weighting="Z", time_weighting="Fast"), real),
        OperationCase("cross_correlation", lambda: CrossCorrelation(SR, max_lag=0.001), real),
    ]


OPERATION_CASES = _operation_cases()


@pytest.mark.parametrize("case", OPERATION_CASES, ids=[case.name for case in OPERATION_CASES])
def test_operation_lazy_metadata_matches_computed_result(case: OperationCase, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare declared shape and dtype with the computed result.

    Selected optional backends are mocked; numerical accuracy and absence of
    eager computation are outside this metadata check.
    """
    _patch_optional_backends(monkeypatch)
    operation = case.operation_factory()

    result_da = run_operation_lazy(operation, case.data, *case.extra_inputs)
    result = result_da.compute()

    assert result_da.shape == result.shape
    assert result_da.dtype == result.dtype


@pytest.mark.parametrize(
    "case_name",
    [
        "hpss_harmonic",
        "hpss_percussive",
        "noct_spectrum",
        "noct_synthesis",
        "loudness_zwtv",
        "loudness_zwst",
        "roughness_dw",
        "roughness_dw_spec",
        "sharpness_din",
        "sharpness_din_st",
    ],
)
def test_operation_lazy_metadata_contract_mocks_optional_backends(
    case_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_optional_dependency(*_args: Any, **_kwargs: Any) -> None:
        raise ImportError("optional dependency should be mocked by this contract test")

    monkeypatch.setattr(effects_module, "require_librosa_effects", fail_optional_dependency)
    monkeypatch.setattr(spectral_module, "require_mosqito_center_freq", fail_optional_dependency)
    monkeypatch.setattr(spectral_module, "_center_freq", fail_optional_dependency)
    monkeypatch.setattr(spectral_module, "noct_spectrum", fail_optional_dependency)
    monkeypatch.setattr(spectral_module, "noct_synthesis", fail_optional_dependency)
    monkeypatch.setattr(mosqito_metrics_module, "require_mosqito_sq_metric", fail_optional_dependency)
    monkeypatch.setattr(mosqito_metrics_module, "roughness_dw_mosqito", fail_optional_dependency)

    _patch_optional_backends(monkeypatch)
    case = next(case for case in OPERATION_CASES if case.name == case_name)
    operation = case.operation_factory()

    result_da = run_operation_lazy(operation, case.data, *case.extra_inputs)
    result = result_da.compute()

    assert result_da.shape == result.shape
    assert result_da.dtype == result.dtype


def test_operation_lazy_metadata_contract_covers_every_public_registered_operation() -> None:
    covered_names = {case.name for case in OPERATION_CASES}
    concrete_registered_names = {name for name in _OPERATION_PROVIDERS if not name.startswith("_")}

    missing = sorted(concrete_registered_names - covered_names)
    unexpected = sorted(covered_names - concrete_registered_names)

    assert not missing and not unexpected, (
        f"Lazy metadata cases out of sync with registered Operations: missing={missing}, unexpected={unexpected}\n"
        "Rule: every public registered Operation name has an OperationCase that checks declared shape and dtype "
        "against the computed result (see docs/src/contributing/frame-operation-extensions.md, "
        "'Add an AudioOperation', step 7).\n"
        "Fix: add or remove the OperationCase in _operation_cases() in "
        "tests/processing/test_operation_lazy_metadata_contract.py."
    )
