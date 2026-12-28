"""``noct_synthesis`` warns for bands that are narrower than one FFT bin."""

import warnings

import numpy as np
import pytest

import wandas as wd
from wandas.frames.spectral import SpectralFrame


def _spectrum(n_fft: int) -> SpectralFrame:
    noise = wd.from_numpy(np.random.default_rng(0).normal(size=(1, 48_000)), 48_000)
    return noise.welch(n_fft=n_fft)


def test_bands_narrower_than_a_bin_warn_and_name_what_to_use() -> None:
    with pytest.warns(UserWarning, match=r"n_fft of at least 8\d\d\d in .*, or fmin=125\.9") as caught:
        _spectrum(2048).noct_synthesis(25, 20_000)

    assert caught[0].filename == __file__


def test_only_n_fft_is_advised_when_every_band_is_too_narrow() -> None:
    with pytest.warns(UserWarning, match=r"n_fft of at least \d+ in fft\(\) or welch\(\)$"):
        _spectrum(2048).noct_synthesis(25, 63)


@pytest.mark.parametrize(("n_fft", "fmin"), [(2048, 250), (2048, 125.9), (16_384, 25)])
def test_bands_with_a_bin_inside_do_not_warn(n_fft: int, fmin: float) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _spectrum(n_fft).noct_synthesis(fmin, 20_000)


def test_the_advised_n_fft_does_not_warn() -> None:
    with pytest.warns(UserWarning) as caught:
        _spectrum(2048).noct_synthesis(25, 20_000)
    advised = int(str(caught[0].message).split("at least ")[1].split(" ")[0])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _spectrum(advised).noct_synthesis(25, 20_000)
