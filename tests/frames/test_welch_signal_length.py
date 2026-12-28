"""Welch-type methods state when a signal holds one segment or none."""

import warnings
from typing import Any

import numpy as np
import pytest

import wandas as wd

_METHODS = ["welch", "csd", "coherence", "transfer_function"]


def _noises(n_samples: int) -> Any:
    return wd.from_numpy(np.random.default_rng(0).normal(size=(2, n_samples)), 48_000)


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("n_samples", [1_000, 1_536])
def test_a_signal_without_a_segment_raises_at_the_call(method: str, n_samples: int) -> None:
    with pytest.raises(ValueError, match=rf"(?s)Got: {n_samples} samples with n_fft=2048, win_length=2048.*Use n_fft="):
        getattr(_noises(n_samples), method)()


@pytest.mark.parametrize("method", _METHODS)
def test_the_advised_n_fft_is_computable(method: str) -> None:
    result = getattr(_noises(1_000), method)(n_fft=1_000)

    assert np.all(np.isfinite(result.data))


def test_no_n_fft_is_advised_for_a_signal_below_the_shortest_window() -> None:
    with pytest.raises(ValueError, match=r"Got: 3 samples[\s\S]*Use a longer signal"):
        _noises(3).welch()


def test_coherence_of_one_segment_warns_and_is_one() -> None:
    with pytest.warns(UserWarning, match="only one segment: the signal has 2048 samples") as caught:
        result = _noises(2_048).coherence()

    assert caught[0].filename == __file__
    np.testing.assert_allclose(result.select_pair(1, 0).data, 1.0)


@pytest.mark.parametrize(("n_samples", "mean"), [(4_096, 0.31), (48_000, 0.02)])
def test_coherence_of_several_segments_does_not_warn(n_samples: int, mean: float) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _noises(n_samples).coherence()
        values = result.select_pair(1, 0).data

    assert float(np.mean(values)) == pytest.approx(mean, abs=0.03)


@pytest.mark.parametrize("method", ["welch", "csd", "transfer_function"])
def test_other_methods_accept_one_segment(method: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _ = getattr(_noises(2_048), method)().data
