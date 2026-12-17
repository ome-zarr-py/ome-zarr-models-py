"""Tests for the command-line interface."""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING

import pytest

try:
    import zarr  # noqa: F401
except ImportError:
    pytest.skip("zarr not installed", allow_module_level=True)

from ome_zarr_models._cli import main

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_cli_no_args() -> None:
    """Test CLI with no arguments shows help."""
    result = main([])
    assert result == 0


def test_cli_validate_valid_store(write_demo_ome: Callable) -> None:
    """Test CLI validate command with valid zarr store."""
    path = write_demo_ome("image", version="0.5")
    result = main(["validate", str(path)])
    assert result == 0


def test_cli_validate_invalid_store(write_demo_ome: Callable) -> None:
    """Test CLI validate command with invalid zarr store."""
    path = write_demo_ome("image", version="0.5")
    # Remove a required dataset to make it invalid
    shutil.rmtree(path / "s0")

    result = main(["validate", str(path)])
    assert result == 1


def test_cli_validate_strict(write_demo_ome: Callable) -> None:
    path = write_demo_ome("image", version="0.5")
    meta = json.loads((path / "zarr.json").read_text())
    dataset = meta["attributes"]["ome"]["multiscales"][0]["datasets"][0]
    dataset["coordinateTransformations"][0]["scale"][0] = "1"
    (path / "zarr.json").write_text(json.dumps(meta))

    assert main(["validate", str(path)]) == 0
    assert main(["validate", str(path), "--strict"]) == 1


def test_cli_validate_nonexistent_store(tmp_path: Path) -> None:
    """Test CLI validate command with nonexistent zarr store."""
    nonexistent = tmp_path / "nonexistent"
    result = main(["validate", str(nonexistent)])
    assert result == 2


def test_cli_validate_labels(write_demo_ome: Callable) -> None:
    """Test CLI validate command with labels zarr store."""
    path = write_demo_ome("labels", version="0.5")
    result = main(["validate", str(path)])
    assert result == 0


def test_cli_validate_plate(write_demo_ome: Callable) -> None:
    """Test CLI validate command with plate zarr store."""
    path = write_demo_ome("plate", version="0.5")
    result = main(["validate", str(path)])
    assert result == 0


def test_cli_validate_bioformats2raw(write_demo_ome: Callable) -> None:
    """Test CLI validate command with bioformats2raw zarr store."""
    path = write_demo_ome("bioformats2raw", version="0.5")
    result = main(["validate", str(path)])
    assert result == 0


def test_cli_validate_image_with_labels(write_demo_ome: Callable) -> None:
    """Test CLI validate command with image-with-labels zarr store."""
    path = write_demo_ome("image-with-labels", version="0.5")
    result = main(["validate", str(path)])
    assert result == 0


def test_cli_tree_valid_store(
    write_demo_ome: Callable, capsys: pytest.CaptureFixture
) -> None:
    """Test CLI tree command with valid zarr store."""
    path = write_demo_ome("image", version="0.5")
    result = main(["tree", str(path)])
    assert result == 0

    captured = capsys.readouterr()
    assert path.name in captured.out
    # Should contain tree icons (📦=array, 🖼️=image, 🏷️=label, 🅾️=OME group)
    assert any(icon in captured.out for icon in ("📦", "🖼️", "🏷️", "🅾️"))


def test_cli_tree_with_depth(
    write_demo_ome: Callable, capsys: pytest.CaptureFixture
) -> None:
    """Test CLI tree command with depth limit."""
    path = write_demo_ome("image", version="0.5")
    result = main(["tree", str(path), "-d", "1"])
    assert result == 0

    captured = capsys.readouterr()
    assert path.name in captured.out


def test_cli_tree_with_max_per_level(
    write_demo_ome: Callable, capsys: pytest.CaptureFixture
) -> None:
    """Test CLI tree command with max-per-level limit."""
    path = write_demo_ome("image", version="0.5")
    result = main(["tree", str(path), "-n", "1"])
    assert result == 0

    captured = capsys.readouterr()
    assert path.name in captured.out
    # With max_per_level=1 and multiple children, should show ellipsis
    assert "⋯" in captured.out


def test_cli_tree_nonexistent_store(tmp_path: Path) -> None:
    """Test CLI tree command with nonexistent zarr store."""
    nonexistent = tmp_path / "nonexistent"
    result = main(["tree", str(nonexistent)])
    assert result == 2


def test_cli_tree_plate(
    write_demo_ome: Callable, capsys: pytest.CaptureFixture
) -> None:
    """Test CLI tree command with plate zarr store."""
    path = write_demo_ome("plate", version="0.5")
    result = main(["tree", str(path), "-d", "2"])
    assert result == 0

    captured = capsys.readouterr()
    assert path.name in captured.out
