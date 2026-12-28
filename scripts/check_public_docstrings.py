"""Check that public exports are documented and that their examples call methods that exist."""

from __future__ import annotations

import ast
import doctest
import importlib
import inspect
import pkgutil
from collections.abc import Iterator
from types import ModuleType

import wandas


def _modules() -> Iterator[ModuleType]:
    """Yield Wandas modules so each module-level ``__all__`` is checked."""
    yield wandas
    for module_info in pkgutil.walk_packages(wandas.__path__, prefix="wandas."):
        yield importlib.import_module(module_info.name)


def _callable_docstring_errors(name: str, value: object) -> list[str]:
    """Return missing-docstring errors for an exported callable or class."""
    errors: list[str] = []
    if not (inspect.isclass(value) or inspect.isfunction(value) or inspect.ismethod(value)):
        return errors
    if not inspect.getdoc(value):
        errors.append(f"{name} has no docstring")
    if inspect.isclass(value):
        for member_name, member in value.__dict__.items():
            if member_name.startswith("_"):
                continue
            if isinstance(member, (staticmethod, classmethod)):
                member = member.__func__
            if callable(member) and not inspect.getdoc(member):
                errors.append(f"{name}.{member_name} has no docstring")
    return errors


def check_public_exports() -> list[str]:
    """Return importability and documentation errors for declared exports."""
    errors: list[str] = []
    for module in _modules():
        exported = getattr(module, "__all__", ())
        if not isinstance(exported, (list, tuple)):
            errors.append(f"{module.__name__}.__all__ must be a list or tuple")
            continue
        for name in exported:
            if not isinstance(name, str):
                errors.append(f"{module.__name__}.__all__ contains a non-string name")
                continue
            try:
                value = getattr(module, name)
            except AttributeError:
                errors.append(f"{module.__name__}.{name} is not importable")
                continue
            if not name.startswith("_"):
                errors.extend(_callable_docstring_errors(f"{module.__name__}.{name}", value))
    return errors


def _documented_objects() -> Iterator[tuple[str, object]]:
    """Yield every function, class, method and property defined in Wandas with its dotted name."""
    for module in _modules():
        for name, value in vars(module).items():
            if getattr(value, "__module__", None) != module.__name__:
                continue
            if inspect.isfunction(value) or inspect.isclass(value):
                yield f"{module.__name__}.{name}", value
            if inspect.isclass(value):
                for member_name, member in vars(value).items():
                    member = getattr(member, "__func__", member)
                    if inspect.isfunction(member) or isinstance(member, property):
                        yield f"{module.__name__}.{name}.{member_name}", member


# Names that the examples use for the values of other libraries, whose methods are not checked.
_OTHER_LIBRARY_NAMES = {"ax", "df", "fig", "np", "pd", "plt"}


def _is_other_library_call(call: str) -> bool:
    return call.split(".")[0] in _OTHER_LIBRARY_NAMES or ".data." in call


def unknown_example_calls(docstring: str, known: set[str]) -> list[str]:
    """Return the ``x.name(...)`` calls in the ``>>>`` examples whose ``name`` is not in ``known``."""
    unknown = []
    for example in doctest.DocTestParser().get_examples(docstring):
        for node in ast.walk(ast.parse(example.source)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr not in known:
                call = ast.unparse(node.func)
                if not _is_other_library_call(call):
                    unknown.append(call)
    return unknown


def known_example_names() -> set[str]:
    """Return the names that an example can call on Wandas and on the objects it defines.

    The names of all classes are pooled, so a method of one class passes on another.
    """
    known = set(wandas.__all__)
    for _, value in _documented_objects():
        if inspect.isclass(value):
            known.update(dir(value))
    return known


def check_docstring_examples() -> list[str]:
    """Return an error for each docstring example that calls a method no class has or does not parse."""
    known = known_example_names()
    errors = []
    for name, value in _documented_objects():
        try:
            calls = unknown_example_calls(getattr(value, "__doc__", None) or "", known)
        except (SyntaxError, ValueError) as error:
            errors.append(f"{name}: the example does not parse: {error}")
            continue
        errors.extend(f"{name}: the example calls {call}(), which does not exist" for call in calls)
    return errors


def main() -> int:
    """Run the public documentation checks as a command-line program."""
    errors = check_public_exports() + check_docstring_examples()
    if errors:
        print("Public documentation errors:")
        print("\n".join(f"- {error}" for error in errors))
        return 1
    print("Public exports are documented, and their examples call existing methods.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
