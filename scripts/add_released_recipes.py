"""Save the Recipes and results of released versions for tests/pipeline/test_released_recipes.py.

Run after a version is on PyPI::

    uv run python scripts/add_released_recipes.py 0.19.0

Each version is installed from PyPI into a temporary environment. This file runs there, and calls
only public methods, so the Recipes and the numbers are those of that release, not of this checkout.
Results that are already saved are what that release produced; they are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version as installed_version
from pathlib import Path
from typing import Any

import numpy as np

RELEASED = Path(__file__).resolve().parents[1] / "tests/pipeline/released_recipes"
INPUT = RELEASED / "input.npy"
SAMPLING_RATE = 8_000


def read_input() -> Any:
    """Return the fixed input: a pressure and an acceleration channel of raw samples."""
    import wandas as wd

    samples = np.load(INPUT).astype(np.float64) / 32_768
    return wd.from_numpy(samples, sampling_rate=SAMPLING_RATE, ch_labels=["mic", "accel"])


def _calibrated(source: Any) -> Any:
    from wandas.core.metadata import ChannelCalibration

    return source.with_calibration(
        [ChannelCalibration(2.5, unit="Pa"), ChannelCalibration(9.8, unit="m/s^2", ref=1e-6)]
    )


# Only append here. A release that is already saved keeps the routes it was saved with.
ROUTES = {
    "calibrated_sound_level": lambda x: _calibrated(x).sound_level(freq_weighting="A", time_weighting="Fast", dB=True),
    "calibrated_rms_trend": lambda x: _calibrated(x).rms_trend(frame_length=256, hop_length=128, dB=True, Aw=True),
    "filtered_spectrum": lambda x: _calibrated(x).high_pass_filter(cutoff=100).low_pass_filter(cutoff=2_000).fft(),
    "averaged_spectrum": lambda x: _calibrated(x).remove_dc().a_weighting().welch(n_fft=512),
    "octave_bands": lambda x: _calibrated(x).noct_spectrum(fmin=100, fmax=2_500, n=3),
}


def describe_result(frame: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the arrays of a result, and what is needed to read them as physical values."""
    axis = frame.freqs if hasattr(frame, "freqs") else frame.time
    arrays = {"values": np.asarray(frame.data), "axis": np.asarray(axis)}
    state: dict[str, Any] = {
        "frame": type(frame).__name__,
        "sampling_rate": float(frame.sampling_rate),
        "units": [channel.unit for channel in frame.channels],
        "refs": [float(channel.ref) for channel in frame.channels],
    }
    levels = [getattr(channel.calibration, "level", None) for channel in frame.channels]
    if None not in levels:  # Early releases have no level kind.
        state["levels"] = levels
    return arrays, state


def _write(release: str, target: Path) -> None:
    """Write the Recipes and results of the installed release; runs inside its environment."""
    from wandas.pipeline import RecipePlan

    if installed_version("wandas") != release:
        raise SystemExit(f"Expected Wandas {release}, but {installed_version('wandas')} is installed.")
    all_arrays = {}
    states = {}
    for route, build in ROUTES.items():
        result = build(read_input())
        RecipePlan.from_frame(result, input_names=("signal",)).save(target / route)
        arrays, states[route] = describe_result(result)
        all_arrays.update({f"{route}.{name}": array for name, array in arrays.items()})
    np.savez_compressed(target / "results.npz", **all_arrays)
    written_with = {name: installed_version(name) for name in ("wandas", "numpy", "scipy", "mosqito")}
    summary = {"written_with": {**written_with, "python": platform.python_version()}, "results": states}
    (target / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def add_release(release: str) -> None:
    """Install one release from PyPI and save what it writes."""
    target = RELEASED / f"v{release}"
    if target.exists():
        raise SystemExit(f"{target} exists. It holds what Wandas {release} produced; do not replace it.")
    with tempfile.TemporaryDirectory() as directory:
        written = Path(directory) / target.name
        written.mkdir()
        command = ["uv", "run", "--no-project", "--python", "3.12", "--with", f"wandas[psychoacoustic]=={release}"]
        subprocess.run([*command, "python", __file__, "--write", str(written), release], check=True, cwd=directory)
        target.mkdir(parents=True)
        for path in sorted(written.iterdir()):
            (target / path.name).write_bytes(path.read_bytes())
    print(f"Saved {target.relative_to(RELEASED.parents[2])}")


def main() -> int:
    """Save each release given on the command line."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("releases", nargs="+", metavar="VERSION")
    parser.add_argument("--write", type=Path, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    for release in arguments.releases:
        if arguments.write:
            _write(release, arguments.write)
        else:
            add_release(release)
    return 0


if __name__ == "__main__":
    sys.exit(main())
