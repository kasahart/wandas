"""Print the oldest version that pyproject.toml allows of each package Wandas needs.

The CI jobs that test the oldest supported NumPy install these versions with it,
so a declared minimum that does not work fails a test (#804). Packages without a
minimum, and NumPy itself, are left to the job.
"""

import tomllib
from pathlib import Path

from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def minimum_requirements(pyproject: Path = PYPROJECT) -> list[str]:
    """Return ``name==minimum`` for the core dependencies and those of the ``io`` extra."""
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    pins = []
    for text in [*project["dependencies"], *project["optional-dependencies"]["io"]]:
        requirement = Requirement(text)
        if requirement.name == "numpy" or (requirement.marker is not None and not requirement.marker.evaluate()):
            continue
        pins += [f"{requirement.name}=={item.version}" for item in requirement.specifier if item.operator == ">="]
    return pins


if __name__ == "__main__":
    print("\n".join(minimum_requirements()))
