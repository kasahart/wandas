"""``noct_synthesis`` warns for bands that are narrower than the frequency resolution."""

import warnings

import numpy as np
import pytest

import wandas as wd
from wandas.frames.spectral import SpectralFrame


def _spectrum(n_fft: int, win_length: int | None = None) -> SpectralFrame:
    noise = wd.from_numpy(np.random.default_rng(0).normal(size=(1, 48_000)), 48_000)
    return noise.welch(n_fft=n_fft, win_length=win_length)


def test_bands_narrower_than_a_bin_warn_and_name_what_to_use() -> None:
    with pytest.warns(UserWarning, match=r"n_fft .* of at least 8\d\d\d .*, or fmin=125\.9$") as caught:
        _spectrum(2048).noct_synthesis(25, 20_000)

    assert caught[0].filename == __file__


def test_only_n_fft_is_advised_when_every_band_is_too_narrow() -> None:
    with pytest.warns(UserWarning, match=r"at least \d+ on a signal that is at least as long$"):
        _spectrum(2048).noct_synthesis(25, 63)


@pytest.mark.parametrize(("n_fft", "fmin"), [(2048, 250), (2048, 125.9), (16_384, 25)])
def test_bands_with_a_bin_inside_do_not_warn(n_fft: int, fmin: float) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _spectrum(n_fft).noct_synthesis(fmin, 20_000)


def test_zero_padding_does_not_silence_the_warning() -> None:
    with pytest.warns(UserWarning, match="23.4 Hz"):
        _spectrum(16_384, win_length=2048).noct_synthesis(25, 20_000)

    short = wd.from_numpy(np.random.default_rng(0).normal(size=(1, 2048)), 48_000)
    with pytest.warns(UserWarning, match="23.4 Hz"):
        short.fft(n_fft=16_384).noct_synthesis(25, 20_000)


@pytest.mark.parametrize("n", [1, 3, 12])
@pytest.mark.parametrize("G", [2, 10])
@pytest.mark.parametrize("fmin", [25, 63, 100])
def test_following_the_advice_computes_without_a_warning(fmin: float, n: int, G: int) -> None:  # noqa: N803
    with pytest.warns(UserWarning) as caught:
        _spectrum(512).noct_synthesis(fmin, 20_000, n=n, G=G)
    message = str(caught[0].message)
    advised_n_fft = int(message.split("at least ")[1].split(" ")[0])
    advised_fmin = float(message.split("fmin=")[1])

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert np.all(np.isfinite(_spectrum(advised_n_fft).noct_synthesis(fmin, 20_000, n=n, G=G).data))
        assert np.all(np.isfinite(_spectrum(512).noct_synthesis(advised_fmin, 20_000, n=n, G=G).data))


@pytest.mark.parametrize("n", [0, -1])
def test_a_wrong_band_setting_gets_its_own_error_only(n: int) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises((ValueError, ZeroDivisionError)):
            _spectrum(2048).noct_synthesis(25, 20_000, n=n)


@pytest.mark.parametrize("fmax", [125, 123.4567])
def test_the_advised_fmin_stays_within_a_nominal_fmax(fmax: float) -> None:
    with pytest.warns(UserWarning, match=f"fmin={fmax}$"):
        _spectrum(2048).noct_synthesis(25, fmax)

    assert _spectrum(2048).noct_synthesis(fmax, fmax).n_channels == 1
