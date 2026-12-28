"""The default ``fmax`` of ``noct_spectrum`` follows the sampling rate."""

import numpy as np
import pytest

import wandas as wd
from wandas.pipeline import RecipePlan

pytest.importorskip("mosqito")


def _noise(sampling_rate: int) -> wd.ChannelFrame:
    return wd.from_numpy(np.random.default_rng(0).normal(size=(1, sampling_rate // 4)), sampling_rate)


@pytest.mark.parametrize(
    ("sampling_rate", "top_band"),
    [(8_000, 3_150), (16_000, 6_300), (44_100, 16_000), (48_000, 20_000)],
)
def test_default_fmax_is_the_highest_band_the_rate_allows(sampling_rate: int, top_band: float) -> None:
    result = _noise(sampling_rate).noct_spectrum(fmin=100)

    assert result.freqs[-1] == pytest.approx(top_band)
    assert np.all(np.isfinite(result.data))
    assert result.operation_history[-1]["params"]["fmax"] == result.fmax


@pytest.mark.parametrize("n", [1, 2, 3, 12])
@pytest.mark.parametrize("G", [2, 10])
@pytest.mark.parametrize("sampling_rate", [8_000, 44_100])
def test_default_fmax_is_computable_and_the_next_band_is_refused(n: int, G: int, sampling_rate: int) -> None:  # noqa: N803
    frame = _noise(sampling_rate)
    result = frame.noct_spectrum(fmin=1_000, n=n, G=G)
    next_band = result.fmax * (10**0.3 if G == 10 else 2) ** (1 / n)

    assert np.all(np.isfinite(result.data))
    with pytest.raises(ValueError, match=f"Highest usable: fmax={result.fmax:g} Hz"):
        frame.noct_spectrum(fmin=1_000, fmax=next_band, n=n, G=G)


def test_default_fmax_at_48_khz_gives_the_values_of_20_khz() -> None:
    frame = _noise(48_000)

    np.testing.assert_array_equal(frame.noct_spectrum(fmin=100).data, frame.noct_spectrum(fmin=100, fmax=20_000).data)


def test_recipe_records_the_resolved_fmax_and_replays_it_at_another_rate() -> None:
    plan = RecipePlan.from_dict(RecipePlan.from_frame(_noise(44_100).noct_spectrum(fmin=100)).to_dict())

    assert plan.apply(_noise(48_000)).freqs[-1] == pytest.approx(16_000)


def test_recipe_without_fmax_still_replays() -> None:
    document = RecipePlan.from_frame(_noise(48_000).noct_spectrum(fmin=100)).to_dict()
    entries = document["nodes"][0]["params"]["entries"]
    entries.remove(["fmax", 20_000])

    assert RecipePlan.from_dict(document).apply(_noise(48_000)).fmax == 20_000
