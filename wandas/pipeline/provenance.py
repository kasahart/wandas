"""Readable record of how a Frame's values were computed; see ``BaseFrame.provenance``."""

from __future__ import annotations

import hashlib
import inspect
import math
import platform
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from wandas.core.base_frame import _UNARY, describe_channels
from wandas.pipeline.registry import default_recipe_registry
from wandas.processing.semantic import (
    LineageNode,
    SemanticOperation,
    thaw_params,
)

if TYPE_CHECKING:
    from wandas.core.base_frame import BaseFrame

RECORD_VERSION = 1


def provenance_record(frame: BaseFrame[Any], *, hash_files: bool) -> dict[str, Any]:
    """Return the record documented in :meth:`BaseFrame.provenance`."""
    inputs: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    names: dict[int, str] = {}
    pending: list[tuple[LineageNode, bool]] = [(frame.lineage, False)]
    while pending:
        node, parents_done = pending.pop()
        if id(node) in names:
            continue
        if node.operation is None:
            names[id(node)] = f"input {len(inputs) + 1}"
            inputs.append({"id": names[id(node)], **_input(node, hash_files=hash_files)})
        elif parents_done:
            names[id(node)] = f"step {len(steps) + 1}"
            taken = ["array" if parent is None else names[id(parent)] for parent in node.inputs]
            steps.append({"id": names[id(node)], "inputs": taken, **_step(node, node.operation)})
        else:
            pending.append((node, True))
            pending.extend((parent, False) for parent in reversed(node.inputs) if parent is not None)
    return {
        "record": "wandas.provenance",
        "record_version": RECORD_VERSION,
        "inputs": inputs,
        "steps": steps,
        "result": {
            "frame": type(frame).__name__,
            "shape": list(frame._data.shape),
            "sampling_rate": frame.sampling_rate,
            "channels": describe_channels(frame),
        },
        "environment": {
            "python": platform.python_version(),
            **{package: version(package) for package in ("wandas", "numpy", "scipy")},
        },
    }


def _input(node: LineageNode, *, hash_files: bool) -> dict[str, Any]:
    source = _plain(node.source)
    if hash_files and source.get("kind") in {"file", "wdf"}:
        digest = hashlib.sha256()
        with Path(source["file"]).open("rb") as file:
            while block := file.read(1 << 20):
                digest.update(block)
        source["sha256"] = digest.hexdigest()
    if node.history_prefix:
        source["earlier_steps"] = [record.to_dict() for record in node.history_prefix]
    return source


def _step(node: LineageNode, operation: SemanticOperation) -> dict[str, Any]:
    given = thaw_params(operation.params)
    settings: dict[str, dict[str, Any]] = {name: {"value": _plain(value)} for name, value in given.items()}
    for name, default in _defaults(operation).items():
        if default is not _UNARY:  # Says that a call took no second value; not an argument.
            settings.setdefault(name, {"value": _plain(default), "default": True})
    return {
        "operation": operation.operation_id,
        "version": operation.version,
        "settings": settings,
        "computed_with": [
            {"operation": kernel.name, "settings": _plain(kernel.to_params())} for kernel in node.kernels
        ],
    }


def _defaults(operation: SemanticOperation) -> dict[str, Any]:
    """Return the default of every argument, or nothing when they cannot be told.

    An operation from outside the built-in registry, or one that records other
    names than its arguments, gives no way to tell which arguments were omitted.
    """
    try:
        method = default_recipe_registry().require(operation.operation_id, operation.version).method
    except KeyError:
        return {}
    parameters = [] if method is None else list(inspect.signature(method).parameters.values())[1:]
    if not {name for name, _ in operation.params.entries} <= {parameter.name for parameter in parameters}:
        return {}
    return {
        parameter.name: parameter.default
        for parameter in parameters
        if parameter.default is not inspect.Parameter.empty
    }


def _plain(value: Any) -> Any:
    """Return a JSON-safe copy; what JSON cannot hold becomes a short description."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return {"array": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, complex) or (isinstance(value, float) and not math.isfinite(value)):
        return str(value)
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return {"not_recorded": getattr(value, "__qualname__", type(value).__name__)}
