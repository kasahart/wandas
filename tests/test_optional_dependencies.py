import importlib
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import tomli
import yaml
from packaging.requirements import Requirement

from wandas.utils.optional_imports import (
    DEPENDENCY_REGISTRY,
    require_dependency,
    require_dependency_attr,
    require_ipython_display,
    require_matplotlib_axes_type,
    require_mosqito_sq_metric,
    require_optional_attr,
    require_optional_dependency,
)

PROJECT_PACKAGE_BY_REGISTRY_KEY = {
    "pandas": "pandas",
    "matplotlib_pyplot": "matplotlib",
    "matplotlib_gridspec": "matplotlib",
    "matplotlib_axes": "matplotlib",
    "matplotlib_figure": "matplotlib",
    "matplotlib_lines": "matplotlib",
    "matplotlib_artist": "matplotlib",
    "h5netcdf": "h5netcdf",
    # h5py is installed through the "h5netcdf[h5py]" requirement of the io extra.
    "h5py": "h5netcdf",
    "librosa": "librosa",
    "librosa_effects": "librosa",
    "mosqito_sq_metrics": "mosqito",
    "mosqito_sound_level_meter": "mosqito",
    "mosqito_center_freq": "mosqito",
    "ipython_display": "ipython",
    "sklearn_base": "scikit-learn",
    "torch": "torch",
    "tensorflow": "tensorflow",
}
REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_RULE_DOC = "docs/design/2026-06-17-ci-extras-strategy.md"


def _pyproject() -> dict:
    return tomli.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _dependency_names(requirements: list[str]) -> set[str]:
    names = set()
    for requirement in requirements:
        name = requirement
        for separator in ("[", ">", "=", "<", "~", "!", ";"):
            name = name.split(separator, 1)[0]
        names.add(name.strip())
    return names


def _run_isolated_script(script: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_runtime_dependencies_are_balanced_core_only() -> None:
    names = _dependency_names(_pyproject()["project"]["dependencies"])

    assert {"numpy", "scipy", "dask", "soundfile", "pandas", "xarray"}.issubset(names)
    assert "matplotlib" in names
    assert "librosa" not in names
    assert "ipykernel" not in names
    assert "ipywidgets" not in names
    assert "ipympl" not in names
    assert "ipycytoscape" not in names
    assert "ipython" not in names
    assert "marimo" not in names
    assert "h5netcdf" not in names
    assert "mosqito" not in names
    assert "torch" not in names
    assert "tensorflow" not in names
    assert "types-requests" not in names


def test_every_runtime_dependency_is_imported_by_wandas() -> None:
    names = _dependency_names(_pyproject()["project"]["dependencies"])
    source = "\n".join(path.read_text(encoding="utf-8") for path in (REPO_ROOT / "wandas").rglob("*.py"))
    imported = set(re.findall(r"^\s*(?:import|from)\s+(\w+)", source, flags=re.MULTILINE))

    assert names - imported == set(), (
        f"Core dependencies never imported under wandas/: {sorted(names - imported)}.\n"
        "Rule: [project.dependencies] lists only packages the core library imports "
        "(see docs/src/contributing.md, Development Environment Setup).\n"
        "Fix: remove the package from [project.dependencies] in pyproject.toml or move it to an optional extra."
    )


def test_optional_dependency_groups_exist() -> None:
    optional = _pyproject()["project"]["optional-dependencies"]

    assert set(optional) >= {"io", "effects", "marimo", "psychoacoustic", "ml", "sklearn"}
    assert any(dep.startswith("h5netcdf") for dep in optional["io"])
    assert "librosa" in optional["effects"]
    assert "ipython" in optional["marimo"]
    assert any(dep.startswith("marimo") for dep in optional["marimo"])
    assert "mosqito" in optional["psychoacoustic"]
    assert "scikit-learn" in optional["sklearn"]
    assert any(dep.startswith("torch") for dep in optional["ml"])
    assert any(dep.startswith("tensorflow") for dep in optional["ml"])


def test_effects_extra_keeps_uv_from_an_unbuildable_numba() -> None:
    """Without a minimum, uv goes back to numba 0.53.1, which has no upper limit for NumPy (#811)."""
    requirements = [Requirement(text) for text in _pyproject()["project"]["optional-dependencies"]["effects"]]
    numba = next((requirement for requirement in requirements if requirement.name == "numba"), None)

    # 0.59.1 is the last numba without support for NumPy 2.
    assert numba is not None and not any(numba.specifier.contains(old) for old in ("0.53.1", "0.59.1")), (
        f"The effects extra allows a numba older than 0.60.0: {[str(requirement) for requirement in requirements]}.\n"
        "Rule: the effects extra sets a minimum for numba, because uv prefers the newest NumPy to a recent numba "
        "and numba 0.53.1 does not build on Python 3.12 and later "
        "(see docs/src/contributing.md, Development Environment Setup).\n"
        'Fix: keep "numba>=0.60.0" or a later minimum in the effects extra of pyproject.toml.'
    )


def test_tensorflow_requirements_skip_python_versions_without_wheels() -> None:
    pyproject = _pyproject()
    supported = [
        classifier.rsplit(" ", 1)[-1]
        for classifier in pyproject["project"]["classifiers"]
        if classifier.startswith("Programming Language :: Python :: 3.")
    ]
    requirements = [
        *pyproject["project"]["optional-dependencies"]["ml"],
        *pyproject["dependency-groups"]["dev"],
    ]
    tensorflow = [requirement for requirement in requirements if requirement.startswith("tensorflow")]

    assert "3.14" in supported
    assert len(tensorflow) == 2
    assert all(requirement.endswith("; python_version < '3.14'") for requirement in tensorflow)


def test_declared_python_versions_are_the_ones_full_compatibility_tests() -> None:
    supported = {
        classifier.rsplit(" ", 1)[-1]
        for classifier in _pyproject()["project"]["classifiers"]
        if classifier.startswith("Programming Language :: Python :: 3.")
    }
    # safe_load, not BaseLoader: an unquoted 3.20 would read as the float 3.2, as GitHub Actions reads it.
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/full-compatibility.yml").read_text(encoding="utf-8"))
    tested = {str(item["python-version"]) for item in workflow["jobs"]["native-test"]["strategy"]["matrix"]["include"]}

    assert supported == tested, (
        f"pyproject.toml declares Python {sorted(supported)} but Full Compatibility tests {sorted(tested)}.\n"
        "Rule: a 'Programming Language :: Python :: 3.x' classifier is declared only for a version "
        "Full Compatibility tests (see docs/src/contributing.md (CI Validation Lanes)).\n"
        "Fix: add or remove the classifier in pyproject.toml together with the matrix entry in "
        ".github/workflows/full-compatibility.yml."
    )


def test_third_party_notices_list_apache_licensed_dependencies() -> None:
    notices = (REPO_ROOT / "LICENSE-THIRD-PARTY").read_text(encoding="utf-8")

    for name in ("xarray", "MoSQITo"):
        assert f"\n{name}\n" in notices
    assert "Apache License" in notices


def test_tensorflow_missing_error_names_the_python_version_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_missing_tensorflow(module_name: str) -> None:
        raise ModuleNotFoundError("No module named 'tensorflow'", name="tensorflow")

    monkeypatch.setattr("wandas.utils.optional_imports.importlib.import_module", raise_missing_tensorflow)

    with pytest.raises(ImportError) as exc_info:
        require_dependency("tensorflow", feature="tensor conversion")

    message = str(exc_info.value)
    assert 'pip install "wandas[ml]"' in message
    assert "Python 3.13 or earlier" in message


def test_dependency_registry_matches_project_dependency_groups() -> None:
    pyproject = _pyproject()["project"]
    dependency_names_by_extra = {
        "core": _dependency_names(pyproject["dependencies"]),
        **{
            extra: _dependency_names(requirements) for extra, requirements in pyproject["optional-dependencies"].items()
        },
    }

    fix = (
        "Fix: keep DEPENDENCY_REGISTRY in wandas/utils/optional_imports.py, "
        "[project.dependencies] / [project.optional-dependencies] in pyproject.toml, and "
        "PROJECT_PACKAGE_BY_REGISTRY_KEY in tests/test_optional_dependencies.py in step."
    )
    rule = (
        "Rule: every DEPENDENCY_REGISTRY entry points at the core dependencies or the matching "
        f"optional extra in pyproject.toml (see {REGISTRY_RULE_DOC})."
    )
    assert set(PROJECT_PACKAGE_BY_REGISTRY_KEY) == set(DEPENDENCY_REGISTRY), (
        f"DEPENDENCY_REGISTRY keys and PROJECT_PACKAGE_BY_REGISTRY_KEY keys differ.\n{rule}\n{fix}"
    )

    for key, spec in DEPENDENCY_REGISTRY.items():
        assert spec.extra in dependency_names_by_extra, (
            f"DEPENDENCY_REGISTRY[{key!r}] names extra {spec.extra!r}, which pyproject.toml does not define.\n"
            f"{rule}\n{fix}"
        )
        assert spec.import_name, f"DEPENDENCY_REGISTRY[{key!r}] has an empty import_name.\n{rule}\n{fix}"
        assert PROJECT_PACKAGE_BY_REGISTRY_KEY[key] in dependency_names_by_extra[spec.extra], (
            f"DEPENDENCY_REGISTRY[{key!r}] says package {PROJECT_PACKAGE_BY_REGISTRY_KEY[key]!r} comes with "
            f"{spec.extra!r}, but pyproject.toml does not list it there.\n{rule}\n{fix}"
        )


def test_dependency_registry_install_hints_match_registered_extras() -> None:
    for key, spec in DEPENDENCY_REGISTRY.items():
        expected_hint = 'pip install "wandas"' if spec.extra == "core" else f'pip install "wandas[{spec.extra}]"'
        assert (spec.install_hint or expected_hint).startswith(expected_hint), (
            f"DEPENDENCY_REGISTRY[{key!r}] install hint {spec.install_hint!r} does not start with {expected_hint!r}.\n"
            f"Rule: install hints match the registered extra (see {REGISTRY_RULE_DOC}).\n"
            "Fix: correct install_hint or extra for this entry in wandas/utils/optional_imports.py."
        )


def test_require_dependency_imports_registered_module() -> None:
    module = require_dependency("pandas", feature="dataframe export")
    assert module.__name__ == "pandas"


def test_require_dependency_error_message_uses_registered_module_and_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_error = ModuleNotFoundError("No module named 'matplotlib'", name="matplotlib")

    def raise_missing_matplotlib(module_name: str) -> None:
        assert module_name == "matplotlib.pyplot"
        raise original_error

    monkeypatch.setattr(
        "wandas.utils.optional_imports.importlib.import_module",
        raise_missing_matplotlib,
    )

    with pytest.raises(ImportError) as exc_info:
        require_dependency("matplotlib_pyplot", feature="roughness plot")

    message = str(exc_info.value)
    assert "roughness plot requires core dependency 'matplotlib.pyplot'" in message
    assert 'pip install "wandas"' in message


def test_require_dependency_attr_uses_registered_install_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_error = ModuleNotFoundError("No module named 'IPython'", name="IPython")

    def raise_missing_ipython(module_name: str) -> None:
        assert module_name == "IPython.display"
        raise original_error

    monkeypatch.setattr(
        "wandas.utils.optional_imports.importlib.import_module",
        raise_missing_ipython,
    )

    with pytest.raises(ImportError) as exc_info:
        require_dependency_attr("ipython_display", "Audio", feature="describe")

    message = str(exc_info.value)
    assert "describe requires optional dependency 'IPython.display'" in message
    assert 'pip install "wandas[marimo]"' in message


def test_pipeline_sklearn_module_import_is_core_only_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_error = ModuleNotFoundError("No module named 'sklearn'", name="sklearn")
    original_import_module = importlib.import_module

    def raise_missing_sklearn(module_name: str) -> ModuleType:
        if module_name == "sklearn.base":
            raise original_error
        return original_import_module(module_name)

    sys.modules.pop("wandas.pipeline.sklearn", None)
    monkeypatch.setattr(
        "wandas.utils.optional_imports.importlib.import_module",
        raise_missing_sklearn,
    )

    sklearn_module = original_import_module("wandas.pipeline.sklearn")

    with pytest.raises(ImportError) as exc_info:
        sklearn_module.WandasOperationTransformer("normalize")

    message = str(exc_info.value)
    assert "Wandas sklearn transformers requires optional dependency 'sklearn.base'" in message
    assert 'pip install "wandas[sklearn]"' in message


def test_require_dependency_reraises_registered_transitive_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_error = ModuleNotFoundError(
        "No module named 'missing_transitive_dependency'",
        name="missing_transitive_dependency",
    )

    def raise_transitive_error(module_name: str) -> None:
        assert module_name == "librosa"
        raise original_error

    monkeypatch.setattr(
        "wandas.utils.optional_imports.importlib.import_module",
        raise_transitive_error,
    )

    with pytest.raises(ModuleNotFoundError) as exc_info:
        require_dependency("librosa", feature="spectrogram plot")

    assert exc_info.value is original_error


def test_require_dependency_attr_missing_attribute_error_message() -> None:
    with pytest.raises(ImportError) as exc_info:
        require_dependency_attr("pandas", "definitely_missing_wandas_attr", feature="dataframe export")

    message = str(exc_info.value)
    assert "dataframe export requires 'pandas' to provide attribute 'definitely_missing_wandas_attr'" in message
    assert 'pip install "wandas"' in message


def test_convenience_helpers_use_registered_import_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    imported: list[str] = []

    def import_module(module_name: str) -> ModuleType:
        imported.append(module_name)
        module = ModuleType(module_name)
        if module_name == "matplotlib.axes":
            setattr(module, "Axes", object())
        elif module_name == "IPython.display":
            setattr(module, "display", object())
            setattr(module, "Audio", object())
        elif module_name == "mosqito.sq_metrics":
            setattr(module, "loudness_zwtv", object())
        return module

    monkeypatch.setattr("wandas.utils.optional_imports.importlib.import_module", import_module)

    assert require_matplotlib_axes_type("waveform plot") is not None
    display, audio = require_ipython_display("describe")
    assert display is not None
    assert audio is not None
    assert require_mosqito_sq_metric("loudness_zwtv", "loudness_zwtv") is not None

    assert imported == [
        "matplotlib.axes",
        "IPython.display",
        "mosqito.sq_metrics",
    ]


def test_require_optional_dependency_imports_installed_module() -> None:
    module = require_optional_dependency("math", extra="core", feature="test feature")
    assert module.sqrt(4) == 2


def test_require_optional_dependency_error_message() -> None:
    with pytest.raises(ImportError) as exc_info:
        require_optional_dependency(
            "definitely_missing_wandas_dependency",
            extra="effects",
            feature="plot",
        )

    message = str(exc_info.value)
    assert "plot requires optional dependency 'definitely_missing_wandas_dependency'" in message
    assert 'pip install "wandas[effects]"' in message


def test_require_optional_dependency_wraps_missing_parent_package() -> None:
    with pytest.raises(ImportError) as exc_info:
        require_optional_dependency(
            "definitely_missing_wandas_dependency.submodule",
            extra="effects",
            feature="plot",
        )

    message = str(exc_info.value)
    assert "plot requires optional dependency 'definitely_missing_wandas_dependency.submodule'" in message
    assert 'pip install "wandas[effects]"' in message


def test_require_optional_dependency_reraises_transitive_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    original_error = ModuleNotFoundError(
        "No module named 'missing_transitive_dependency'",
        name="missing_transitive_dependency",
    )

    def raise_transitive_error(module_name: str) -> None:
        assert module_name == "installed_optional_package"
        raise original_error

    monkeypatch.setattr(
        "wandas.utils.optional_imports.importlib.import_module",
        raise_transitive_error,
    )

    with pytest.raises(ModuleNotFoundError) as exc_info:
        require_optional_dependency(
            "installed_optional_package",
            extra="effects",
            feature="plot",
        )

    assert exc_info.value is original_error


def test_require_optional_dependency_reraises_import_error_without_missing_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_error = ModuleNotFoundError("optional package import failed")

    def raise_transitive_error(module_name: str) -> None:
        assert module_name == "installed_optional_package"
        raise original_error

    monkeypatch.setattr(
        "wandas.utils.optional_imports.importlib.import_module",
        raise_transitive_error,
    )

    with pytest.raises(ModuleNotFoundError) as exc_info:
        require_optional_dependency(
            "installed_optional_package",
            extra="effects",
            feature="plot",
        )

    assert exc_info.value is original_error


def test_require_optional_attr_returns_installed_attribute() -> None:
    sqrt = require_optional_attr("math", "sqrt", extra="core", feature="test feature")
    assert sqrt(9) == 3


def test_require_optional_attr_missing_attribute_error_message() -> None:
    with pytest.raises(ImportError) as exc_info:
        require_optional_attr(
            "math",
            "definitely_missing_wandas_attr",
            extra="effects",
            feature="plot",
        )

    message = str(exc_info.value)
    assert "plot requires 'math' to provide attribute 'definitely_missing_wandas_attr'" in message
    assert 'pip install "wandas[effects]"' in message


def test_sharpness_din_tv_wrapper_missing_mosqito_names_feature(monkeypatch: pytest.MonkeyPatch) -> None:
    from wandas.processing._mosqito_metrics import sharpness_din_tv_mosqito

    original_error = ModuleNotFoundError("No module named 'mosqito'", name="mosqito")

    def raise_missing_mosqito(module_name: str) -> None:
        assert module_name == "mosqito.sq_metrics"
        raise original_error

    monkeypatch.setattr(
        "wandas.utils.optional_imports.importlib.import_module",
        raise_missing_mosqito,
    )

    with pytest.raises(ImportError) as exc_info:
        sharpness_din_tv_mosqito([0.0], 48000)

    message = str(exc_info.value)
    assert "sharpness_din_tv requires optional dependency 'mosqito.sq_metrics'" in message
    assert 'pip install "wandas[psychoacoustic]"' in message


def test_import_wandas_without_optional_analysis_or_sklearn_dependencies() -> None:
    script = """
        import importlib.abc

        BLOCKED = {"librosa", "mosqito", "sklearn"}

        class BlockOptionalImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                top_level_name = fullname.split(".", 1)[0]
                if top_level_name in BLOCKED:
                    raise ModuleNotFoundError(
                        f"No module named {top_level_name!r}",
                        name=top_level_name,
                    )
                return None

        import sys
        sys.meta_path.insert(0, BlockOptionalImports())

        import wandas

        assert wandas.read_wav is not None
        assert "sklearn" not in sys.modules
    """

    _run_isolated_script(script)


def test_import_wandas_and_basic_waveform_ops_without_io_dependencies() -> None:
    script = """
        import importlib.abc
        import sys

        BLOCKED = {"h5netcdf", "tqdm"}

        class BlockOptionalImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                top_level_name = fullname.split(".", 1)[0]
                if top_level_name in BLOCKED:
                    raise ModuleNotFoundError(
                        f"No module named {top_level_name!r}",
                        name=top_level_name,
                    )
                return None

        sys.meta_path.insert(0, BlockOptionalImports())

        import numpy as np
        import wandas

        frame = wandas.ChannelFrame.from_numpy(np.array([[1.0, 2.0, 3.0]]), sampling_rate=48000)

        assert wandas.read_wav is not None
        assert np.allclose((frame + 1).to_numpy(), [[2.0, 3.0, 4.0]])
        assert "h5netcdf" not in sys.modules
        assert "tqdm" not in sys.modules
    """

    _run_isolated_script(script)


def test_import_wandas_and_basic_waveform_ops_without_visualization_or_marimo_dependencies() -> None:
    script = """
        import importlib.abc
        import sys

        BLOCKED = {
            "IPython",
            "ipycytoscape",
            "ipympl",
            "ipywidgets",
            "librosa",
            "marimo",
        }

        class BlockOptionalImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                top_level_name = fullname.split(".", 1)[0]
                if top_level_name in BLOCKED:
                    raise ModuleNotFoundError(
                        f"No module named {top_level_name!r}",
                        name=top_level_name,
                    )
                return None

        sys.meta_path.insert(0, BlockOptionalImports())

        import numpy as np
        import wandas

        frame = wandas.ChannelFrame.from_numpy(np.array([[1.0, 2.0, 3.0]]), sampling_rate=48000)

        assert np.isclose(frame.data.mean(), 2.0)
        for module_name in BLOCKED:
            assert module_name not in sys.modules
    """

    _run_isolated_script(script)


def test_spectrogram_plot_without_librosa_uses_core_matplotlib() -> None:
    script = """
        import importlib.abc
        import sys

        import matplotlib
        matplotlib.use("Agg")

        BLOCKED = {"librosa"}

        class BlockOptionalImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                top_level_name = fullname.split(".", 1)[0]
                if top_level_name in BLOCKED:
                    raise ModuleNotFoundError(
                        f"No module named {top_level_name!r}",
                        name=top_level_name,
                    )
                return None

        sys.meta_path.insert(0, BlockOptionalImports())

        import numpy as np
        import wandas

        data = np.sin(np.linspace(0, 16, 4096, dtype=float))[None, :]
        frame = wandas.ChannelFrame.from_numpy(data, sampling_rate=48000)
        ax = frame.stft().plot()

        assert ax is not None
        assert "librosa" not in sys.modules
    """

    _run_isolated_script(script)


def test_describe_without_ipython_falls_back_to_pyplot_show() -> None:
    script = """
        import importlib.abc
        import sys

        class BlockOptionalImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                top_level_name = fullname.split(".", 1)[0]
                if top_level_name in {"IPython", "librosa"}:
                    raise ModuleNotFoundError(f"No module named {top_level_name!r}", name=top_level_name)
                return None

        sys.meta_path.insert(0, BlockOptionalImports())

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        import wandas

        shown = []
        plt.show = lambda *args, **kwargs: shown.append(len(plt.get_fignums()))

        data = np.sin(np.linspace(0, 16, 4096, dtype=float))[None, :].repeat(2, axis=0)
        frame = wandas.ChannelFrame.from_numpy(data, sampling_rate=48000)

        assert frame.describe() is None
        assert shown == [2]
        assert plt.get_fignums() == []
        assert "IPython" not in sys.modules
    """

    _run_isolated_script(script)


def test_describe_return_figures_without_ipython_does_not_require_marimo_extra() -> None:
    script = """
        import importlib.abc
        import sys

        class BlockOptionalImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                top_level_name = fullname.split(".", 1)[0]
                if top_level_name in {"IPython", "librosa"}:
                    raise ModuleNotFoundError(f"No module named {top_level_name!r}", name=top_level_name)
                return None

        sys.meta_path.insert(0, BlockOptionalImports())

        import numpy as np
        import wandas

        data = np.sin(np.linspace(0, 16, 4096, dtype=float))[None, :]
        frame = wandas.ChannelFrame.from_numpy(data, sampling_rate=48000)

        figures = frame.describe(is_close=False)
        assert len(figures) == 1
    """

    _run_isolated_script(script)


def test_describe_image_save_without_ipython_does_not_require_marimo_extra() -> None:
    script = """
        import importlib.abc
        import sys
        import tempfile
        from pathlib import Path

        class BlockOptionalImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                top_level_name = fullname.split(".", 1)[0]
                if top_level_name in {"IPython", "librosa"}:
                    raise ModuleNotFoundError(f"No module named {top_level_name!r}", name=top_level_name)
                return None

        sys.meta_path.insert(0, BlockOptionalImports())

        import numpy as np
        import wandas

        data = np.sin(np.linspace(0, 16, 4096, dtype=float))[None, :]
        frame = wandas.ChannelFrame.from_numpy(data, sampling_rate=48000)

        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "describe.png"
            frame.describe(image_save=output)
            assert output.exists()
    """

    _run_isolated_script(script)


def test_hpss_harmonic_missing_librosa_effects_raises_at_init(monkeypatch: pytest.MonkeyPatch) -> None:
    from wandas.processing.effects import HpssHarmonic

    original_import = importlib.import_module

    def missing_librosa_effects(name: str, package: str | None = None) -> ModuleType:
        if name == "librosa.effects":
            raise ModuleNotFoundError("No module named 'librosa.effects'", name="librosa.effects")
        return original_import(name, package)

    monkeypatch.setattr("wandas.utils.optional_imports.importlib.import_module", missing_librosa_effects)

    with pytest.raises(ImportError) as exc_info:
        HpssHarmonic(48000)

    message = str(exc_info.value)
    assert "hpss_harmonic requires optional dependency 'librosa.effects'" in message
    assert 'pip install "wandas[effects]"' in message


def test_remote_csv_missing_pandas_raises_before_download(monkeypatch: pytest.MonkeyPatch) -> None:
    from wandas.frames.channel import ChannelFrame

    def raise_missing_pandas(feature: str) -> None:
        assert feature == "CSV file reading"
        raise ImportError(
            "CSV file reading requires core dependency 'pandas'.\nInstall it with: pip install \"wandas\""
        )

    def fail_download(*args: object, **kwargs: object) -> None:
        raise AssertionError("remote CSV should check pandas before download")

    monkeypatch.setattr("wandas.frames.channel.require_pandas", raise_missing_pandas)
    monkeypatch.setattr("wandas.frames.channel._download_url", fail_download)

    with pytest.raises(ImportError) as exc_info:
        ChannelFrame.from_file("https://example.com/data.csv")

    assert 'pip install "wandas"' in str(exc_info.value)


@pytest.mark.parametrize(
    ("method_name", "kwargs", "feature"),
    [
        ("loudness_zwtv", {"field_type": "free"}, "loudness_zwtv"),
        ("roughness_dw", {"overlap": 0.5}, "roughness_dw"),
        ("sharpness_din", {"weighting": "din", "field_type": "free"}, "sharpness_din"),
    ],
)
def test_psychoacoustic_methods_report_missing_mosqito_with_extra_hint(
    monkeypatch: pytest.MonkeyPatch,
    method_name: str,
    kwargs: dict[str, object],
    feature: str,
) -> None:
    from wandas.frames.channel import ChannelFrame

    def raise_missing_mosqito(name: str, actual_feature: str) -> None:
        assert actual_feature == feature
        raise ImportError(
            f"{actual_feature} requires optional dependency 'mosqito.sq_metrics'.\n"
            'Install it with: pip install "wandas[psychoacoustic]"'
        )

    frame = ChannelFrame.from_numpy(np.zeros((1, 4800), dtype=float), sampling_rate=48000)
    monkeypatch.setattr("wandas.processing._mosqito_metrics.require_mosqito_sq_metric", raise_missing_mosqito)

    with pytest.raises(ImportError) as exc_info:
        getattr(frame, method_name)(**kwargs)

    assert 'pip install "wandas[psychoacoustic]"' in str(exc_info.value)


@pytest.mark.parametrize("blocked_module", ["h5netcdf", "h5py"])
@pytest.mark.parametrize("operation", ["save", "load"])
def test_wdf_missing_io_dependency_has_io_extra_hint(blocked_module: str, operation: str) -> None:
    script = f"""
        import importlib.abc
        import sys
        import tempfile
        from pathlib import Path

        class BlockModule(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".", 1)[0] == {blocked_module!r}:
                    raise ModuleNotFoundError("No module named {blocked_module!r}", name={blocked_module!r})
                return None

        sys.meta_path.insert(0, BlockModule())

        import numpy as np
        import wandas as wd

        path = Path(tempfile.mkdtemp()) / "wandas_missing_io_dependency.wdf"
        try:
            if {operation!r} == "save":
                frame = wd.ChannelFrame.from_numpy(np.array([[1.0, 2.0, 3.0]]), sampling_rate=48000)
                frame.save(path)
            else:
                path.write_bytes(b"")
                wd.load(path)
        except ImportError as exc:
            message = str(exc)
            assert {blocked_module!r} in message, message
            assert 'pip install "wandas[io]"' in message, message
        else:
            raise AssertionError("Expected ImportError for missing {blocked_module}")
        assert not path.exists() or path.stat().st_size == 0
    """

    _run_isolated_script(script)


def test_frame_dataset_import_without_tqdm() -> None:
    script = """
        import importlib.abc
        import sys

        class BlockTqdm(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".", 1)[0] == "tqdm":
                    raise ModuleNotFoundError("No module named 'tqdm'", name="tqdm")
                return None

        sys.meta_path.insert(0, BlockTqdm())

        import wandas.utils.frame_dataset as frame_dataset

        assert frame_dataset.FrameDataset is not None
        assert "tqdm" not in sys.modules
    """

    _run_isolated_script(script)


def test_psychoacoustic_missing_mosqito_has_extra_hint() -> None:
    script = """
        import importlib.abc

        class BlockMosqito(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".", 1)[0] == "mosqito":
                    raise ModuleNotFoundError("No module named 'mosqito'", name="mosqito")
                return None

        import sys
        sys.meta_path.insert(0, BlockMosqito())

        import numpy as np
        import wandas as wd

        frame = wd.ChannelFrame.from_numpy(np.zeros((1, 4800), dtype=float), sampling_rate=48000)

        try:
            frame.loudness_zwst()
        except ImportError as exc:
            message = str(exc)
            assert 'pip install "wandas[psychoacoustic]"' in message
        else:
            raise AssertionError("Expected ImportError for missing mosqito")
    """

    _run_isolated_script(script)


def test_processing_getattr_unknown_name_raises_attribute_error() -> None:
    import wandas.processing as processing

    with pytest.raises(AttributeError, match="definitely_missing_operation"):
        processing.__getattr__("definitely_missing_operation")


def test_processing_lazy_registry_without_mosqito() -> None:
    script = """
        import importlib.abc
        import sys

        class BlockMosqito(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".", 1)[0] == "mosqito":
                    raise ModuleNotFoundError("No module named 'mosqito'", name="mosqito")
                return None

        sys.meta_path.insert(0, BlockMosqito())

        import wandas.processing as processing
        from wandas.processing import FFT, NOctSpectrum

        assert FFT.__name__ == "FFT"
        assert NOctSpectrum.__name__ == "NOctSpectrum"
        assert processing.get_operation("noct_spectrum").__name__ == "NOctSpectrum"
        assert "mosqito" not in sys.modules
    """

    _run_isolated_script(script)


def test_noct_missing_mosqito_has_extra_hint() -> None:
    script = """
        import importlib.abc
        import sys

        class BlockMosqito(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".", 1)[0] == "mosqito":
                    raise ModuleNotFoundError("No module named 'mosqito'", name="mosqito")
                return None

        sys.meta_path.insert(0, BlockMosqito())

        from wandas.processing.spectral import NOctSpectrum

        op = NOctSpectrum(48000, fmin=20, fmax=20000)
        try:
            op.calculate_output_shape((1, 48000))
        except ImportError as exc:
            assert 'pip install "wandas[psychoacoustic]"' in str(exc)
        else:
            raise AssertionError("Expected ImportError for missing mosqito")
    """

    _run_isolated_script(script)


def test_roughness_spec_missing_mosqito_has_extra_hint() -> None:
    script = """
        import importlib.abc
        import sys

        class BlockMosqito(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".", 1)[0] == "mosqito":
                    raise ModuleNotFoundError("No module named 'mosqito'", name="mosqito")
                return None

        sys.meta_path.insert(0, BlockMosqito())

        from wandas.processing.psychoacoustic import RoughnessDwSpec

        try:
            RoughnessDwSpec(48000)
        except ImportError as exc:
            assert 'pip install "wandas[psychoacoustic]"' in str(exc)
        else:
            raise AssertionError("Expected ImportError for missing mosqito")
    """

    _run_isolated_script(script)


def test_import_wandas_defers_scipy_signal_until_an_operation_needs_it() -> None:
    script = """
        import sys

        import numpy as np
        import wandas

        assert "scipy.signal" not in sys.modules

        frame = wandas.ChannelFrame.from_numpy(np.random.default_rng(0).normal(size=(1, 256)), sampling_rate=8000)
        frame.low_pass_filter(cutoff=1000).data

        assert "scipy.signal" in sys.modules
    """

    _run_isolated_script(script)
