"""Enforce import boundaries between spec versions and shared code.

- A module belonging to a spec version (any module with a `vNN` component in its
  dotted path, e.g. `ome_zarr_models.v05._image` or
  `ome_zarr_models.write.v05._write`) must never directly import a module
  belonging to a *different* version.
  Older versions must not change behavior as a side effect of work on newer ones.
- `ome_zarr_models._common` holds building blocks shared across versions.  It must not
  import any version module (or `ome_zarr_models.write`), and must not contain version
  string literals (i.e. it may not branch on version: "fork, don't flag").
- `ome_zarr_models.write._common` is the same for the writers: no version modules,
  and no version string literals.
- A field alias goes inside `Annotated` (`x: Annotated[int, Field(alias="x-y")]`),
  never in an assigned `Field` (`x: int = Field(alias="x-y")`): type checkers
  (PEP 681) take the latter's alias as the `__init__` parameter name, so `Model(x=1)`
  is flagged.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

SRC = Path(__file__).parent.parent / "src"
PY_FILES = sorted((SRC / "ome_zarr_models").rglob("*.py"))
VERSION_PART = re.compile(r"v\d\d")
VERSION_LITERAL = re.compile(r"0\.\d+(\.\d+)?((rc|\.dev)\d+)?")


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SRC).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


COMMON_PACKAGES = ("ome_zarr_models._common", "ome_zarr_models.write._common")
COMMON_FILES = [p for p in PY_FILES if _module_name(p).startswith(COMMON_PACKAGES)]


def _version_of(module: str) -> str | None:
    return next((p for p in module.split(".") if VERSION_PART.fullmatch(p)), None)


def _imported_modules(path: Path) -> list[str]:
    """Return absolute names of all modules imported by the file at `path`."""
    module = _module_name(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.rsplit(".", node.level - 1)[0]
                name = f"{base}.{node.module}" if node.module else base
            else:
                name = node.module or ""
            out.append(name)
            # `from pkg import submodule` imports the submodule too
            out.extend(f"{name}.{alias.name}" for alias in node.names)
    return [m for m in out if m.startswith("ome_zarr_models")]


@pytest.mark.parametrize("path", PY_FILES, ids=[_module_name(p) for p in PY_FILES])
def test_import_boundaries(path: Path) -> None:
    module = _module_name(path)
    imported = _imported_modules(path)

    if (version := _version_of(module)) is not None:
        bad = [m for m in imported if _version_of(m) not in (None, version)]
        assert not bad, f"{module} ({version}) imports other versions: {bad}"

    if module.startswith("ome_zarr_models._common"):
        bad = [
            m
            for m in imported
            if _version_of(m) or m.startswith("ome_zarr_models.write")
        ]
        assert not bad, f"{module} imports version-specific modules: {bad}"

    if module.startswith("ome_zarr_models.write._common"):
        bad = [m for m in imported if _version_of(m)]
        assert not bad, f"{module} imports version-specific modules: {bad}"


@pytest.mark.parametrize(
    "path", COMMON_FILES, ids=[_module_name(p) for p in COMMON_FILES]
)
def test_common_has_no_version_literals(path: Path) -> None:
    literals = [
        node.value
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and VERSION_LITERAL.fullmatch(node.value)
    ]
    assert not literals, f"{_module_name(path)} contains version literals: {literals}"


@pytest.mark.parametrize("path", PY_FILES, ids=[_module_name(p) for p in PY_FILES])
def test_no_alias_in_assigned_field(path: Path) -> None:
    bad = [
        node.lineno
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.value, ast.Call)
        and getattr(node.value.func, "id", None) == "Field"
        and any(kw.arg == "alias" for kw in node.value.keywords)
    ]
    assert not bad, f"{_module_name(path)}: move `alias` into `Annotated` (lines {bad})"
