"""Tests for OME-Zarr v0.5 write functionality."""

from __future__ import annotations

import doctest
import importlib.metadata
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest

import yaozarrs
from yaozarrs import DimSpec, v05
from yaozarrs.write._common._plate import _autogenerate_plate_metadata
from yaozarrs.write.v05 import (
    Bf2RawBuilder,
    LabelsBuilder,
    PlateBuilder,
    _write,
    prepare_image,
    write_bioformats2raw,
    write_image,
    write_plate,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from yaozarrs.write.v05._write import (
        CompressionName,
        CreateArrayFunc,
        ZarrWriter,
    )


try:
    import numpy as np
except ImportError:
    pytest.skip("numpy not available", allow_module_level=True)

WRITERS: list[ZarrWriter] = []
if importlib.util.find_spec("zarr") is not None:
    zarr_version_str = importlib.metadata.version("zarr")
    if int(zarr_version_str.split(".")[0]) >= 3:
        WRITERS.append("zarr")
if importlib.util.find_spec("tensorstore") is not None:
    WRITERS.append("tensorstore")

if not WRITERS:
    pytest.skip(
        "No supported Zarr writer (zarrs, or tensorstore) found",
        allow_module_level=True,
    )

np.random.seed(42)


def _make_image(name: str, dims_scale: Mapping[str, float]) -> v05.Image:
    """Create a simple v05.Image model for testing."""
    dims = [DimSpec(name=n, scale=s) for n, s in dims_scale.items()]
    return v05.Image(multiscales=[v05.Multiscale.from_dims(dims, name=name)])


def _make_multiscale_image(
    name: str = "test", n_levels: int = 3
) -> tuple[list[np.ndarray], v05.Image]:
    """Create multiscale pyramid data and matching Image model."""
    shape = (2, 128, 128)  # CYX
    dims = [DimSpec(name=n, scale=s) for n, s in [("c", 1.0), ("y", 0.5), ("x", 0.5)]]
    data = [
        np.random.rand(shape[0], shape[1] // 2**i, shape[2] // 2**i).astype("float32")
        for i in range(n_levels)
    ]
    ms = v05.Multiscale.from_dims(dims, name=name, n_levels=n_levels)
    return data, v05.Image(multiscales=[ms])


def _make_plate(
    n_rows: int = 2, n_cols: int = 2
) -> tuple[v05.Plate, dict[tuple[str, str, str], tuple[v05.Image, list[np.ndarray]]]]:
    """Create a simple plate for testing."""
    row_names = [chr(ord("A") + i) for i in range(n_rows)]
    col_names = [f"{i + 1:02d}" for i in range(n_cols)]

    wells = [
        v05.PlateWell(path=f"{r}/{c}", rowIndex=ri, columnIndex=ci)
        for ri, r in enumerate(row_names)
        for ci, c in enumerate(col_names)
    ]
    plate = v05.Plate(
        plate=v05.PlateDef(
            columns=[v05.Column(name=name) for name in col_names],
            rows=[v05.Row(name=name) for name in row_names],
            wells=wells,
        )
    )
    images = {
        (r, c, "0"): (
            _make_image(f"{r}/{c}/0", {"c": 1.0, "y": 0.5, "x": 0.5}),
            [np.random.rand(2, 64, 64).astype("float32")],
        )
        for r in row_names
        for c in col_names
    }
    return plate, images


def _make_label_image() -> v05.LabelImage:
    """Create a simple v05.LabelImage model for testing."""
    return v05.LabelImage(
        multiscales=[
            v05.Multiscale(
                axes=[v05.SpaceAxis(name="y"), v05.SpaceAxis(name="x")],
                datasets=[
                    v05.Dataset(
                        path="0",
                        coordinateTransformations=[
                            v05.ScaleTransformation(scale=[1.0, 1.0])
                        ],
                    )
                ],
            )
        ],
        image_label=v05.ImageLabel(),
    )


# =============================================================================
# write_image tests
# =============================================================================


def test_write_image_remote_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zarr = pytest.importorskip("zarr")
    monkeypatch.chdir(tmp_path)
    dest = f"memory://{tmp_path.name}/image.zarr"
    image = _make_image("remote", {"y": 1.0, "x": 1.0})
    data = np.array([[1, 2], [3, 4]], dtype=np.uint16)

    result = write_image(dest, image, data, writer="zarr")
    assert isinstance(result, str)
    assert result == dest

    yaozarrs.validate_zarr_store(dest)
    np.testing.assert_array_equal(zarr.open_array(f"{dest}/0", mode="r")[:], data)
    with pytest.raises(FileExistsError):
        write_image(dest, image, data, writer="zarr")
    replacement = np.array([[5, 6], [7, 8]], dtype=np.uint16)
    write_image(dest, image, replacement, writer="zarr", overwrite=True)
    np.testing.assert_array_equal(
        zarr.open_array(f"{dest}/0", mode="r")[:], replacement
    )


def test_write_remote_hierarchies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zarr = pytest.importorskip("zarr")
    monkeypatch.chdir(tmp_path)
    root = f"memory://{tmp_path.name}"
    image = _make_image("remote", {"y": 1.0, "x": 1.0})
    data = np.array([[1, 2], [3, 4]], dtype=np.uint16)

    plate = f"{root}/plate.zarr"
    result = write_plate(plate, {("A", "06", "0"): (image, data)}, writer="zarr")
    assert isinstance(result, str)
    builder = PlateBuilder(plate, writer="zarr")
    builder.write_well("A", "07", {"0": (image, data)})
    assert isinstance(builder.root_path, str)
    yaozarrs.validate_zarr_store(plate)
    np.testing.assert_array_equal(
        zarr.open_array(f"{plate}/A/07/0/0", mode="r")[:], data
    )

    collection = f"{root}/collection.zarr"
    builder = Bf2RawBuilder(collection, writer="zarr", ome_xml="<OME/>")
    builder.write_image("0", image, data)
    Bf2RawBuilder(collection, writer="zarr").write_image("1", image, data)
    series, _ = Bf2RawBuilder(collection, writer="zarr").prepare_series(
        "2", image, (data.shape, data.dtype)
    )
    assert isinstance(series, str)
    yaozarrs.validate_zarr_store(collection)
    np.testing.assert_array_equal(
        zarr.open_array(f"{collection}/1/0", mode="r")[:], data
    )

    labels = f"{root}/labels.zarr"
    label = _make_label_image()
    LabelsBuilder(labels, writer="zarr").write_label("cells", label, data)
    builder = LabelsBuilder(labels, writer="zarr")
    builder.write_label("nuclei", label, data)
    assert isinstance(builder.root_path, str)
    np.testing.assert_array_equal(
        zarr.open_array(f"{labels}/nuclei/0", mode="r")[:], data
    )


def test_write_image_file_uri(tmp_path: Path) -> None:
    pytest.importorskip("fsspec")
    pytest.importorskip("zarr")
    image = _make_image("local", {"y": 1.0, "x": 1.0})
    data = np.array([[1, 2], [3, 4]], dtype=np.uint16)

    result = write_image(f"{tmp_path.as_uri()}/img.zarr", image, data, writer="zarr")

    assert isinstance(result, Path)
    assert (tmp_path / "img.zarr" / "zarr.json").exists()
    yaozarrs.validate_zarr_store(result)


def test_overwrite_remote_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("zarr")
    monkeypatch.chdir(tmp_path)
    dest = f"memory://{tmp_path.name}/collection.zarr"
    image = _make_image("remote", {"y": 1.0, "x": 1.0})
    data = np.array([[1, 2], [3, 4]], dtype=np.uint16)
    Bf2RawBuilder(dest, writer="zarr").write_image("0", image, data)

    Bf2RawBuilder(dest, writer="zarr", overwrite=True).write_image("1", image, data)

    assert Bf2RawBuilder(dest, writer="zarr").series == ("1",)
    yaozarrs.validate_zarr_store(dest)


def test_failed_first_remote_series_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fsspec = pytest.importorskip("fsspec")
    pytest.importorskip("zarr")
    monkeypatch.chdir(tmp_path)
    dest = f"memory://{tmp_path.name}/collection.zarr"
    image = _make_image("remote", {"y": 1.0, "x": 1.0})
    data = np.array([[1, 2], [3, 4]], dtype=np.uint16)
    failing_writer = Mock(side_effect=RuntimeError("disk full"))

    with pytest.raises(RuntimeError, match="disk full"):
        Bf2RawBuilder(dest, writer=failing_writer).write_image("0", image, data)
    fs, path = fsspec.core.url_to_fs(dest)
    assert not fs.exists(path)

    Bf2RawBuilder(dest, writer="zarr").write_image("0", image, data)  # (retry)
    yaozarrs.validate_zarr_store(dest)


def test_unsupported_remote_writer_preserves_existing_image(tmp_path: Path) -> None:
    zarr = pytest.importorskip("zarr")
    pytest.importorskip("tensorstore")
    dest = f"memory://{tmp_path.name}/preserve.zarr"
    image = _make_image("remote", {"y": 1.0, "x": 1.0})
    data = np.array([[1, 2], [3, 4]], dtype=np.uint16)
    write_image(dest, image, data, writer="zarr")

    with pytest.raises(ValueError):
        write_image(dest, image, data, writer="tensorstore", overwrite=True)
    with pytest.raises(ValueError):
        PlateBuilder(dest, writer="tensorstore", overwrite=True)

    np.testing.assert_array_equal(zarr.open_array(f"{dest}/0", mode="r")[:], data)


def test_write_with_storage_options(
    tmp_path: Path, credentialed_fs: dict[str, Any]
) -> None:
    zarr = pytest.importorskip("zarr")
    image = _make_image("remote", {"y": 1.0, "x": 1.0})
    data = np.array([[1, 2], [3, 4]], dtype=np.uint16)
    root = f"tokenmem://{tmp_path.name}"
    dest = f"{root}/image.zarr"

    with pytest.raises(PermissionError):
        write_image(dest, image, data, writer="zarr")

    result = write_image(
        dest, image, data, writer="zarr", storage_options=credentialed_fs
    )
    assert isinstance(result, str)
    yaozarrs.validate_zarr_store(
        yaozarrs.open_group(result, storage_options=credentialed_fs)
    )
    array = zarr.open_array(f"{dest}/0", mode="r", storage_options=credentialed_fs)
    np.testing.assert_array_equal(array[:], data)

    plate = f"{root}/plate.zarr"
    images = {("A", "06", "0"): (image, data)}
    write_plate(plate, images, writer="zarr", storage_options=credentialed_fs)
    builder = PlateBuilder(plate, writer="zarr", storage_options=credentialed_fs)
    builder.write_well("A", "07", {"0": (image, data)})
    yaozarrs.validate_zarr_store(
        yaozarrs.open_group(plate, storage_options=credentialed_fs)
    )
    array = zarr.open_array(
        f"{plate}/A/07/0/0", mode="r", storage_options=credentialed_fs
    )
    np.testing.assert_array_equal(array[:], data)


def test_tensorstore_rejects_storage_options() -> None:
    pytest.importorskip("tensorstore")
    pytest.importorskip("s3fs")
    image = _make_image("remote", {"y": 1.0, "x": 1.0})
    dest = "s3://example-bucket/image.zarr"
    options = {"anon": True}

    with pytest.raises(ValueError):
        prepare_image(
            dest, image, YX_SPEC, writer="tensorstore", storage_options=options
        )
    with pytest.raises(ValueError):
        PlateBuilder(dest, writer="tensorstore", storage_options=options)


def test_remote_default_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, credentialed_fs: dict[str, Any]
) -> None:
    # (the default writer is zarr-python for remote destinations, even when
    # tensorstore, which "auto" prefers locally, is installed)
    zarr = pytest.importorskip("zarr")
    monkeypatch.chdir(tmp_path)
    image = _make_image("remote", {"y": 1.0, "x": 1.0})
    data = np.array([[1, 2], [3, 4]], dtype=np.uint16)

    dest = f"memory://{tmp_path.name}/image.zarr"
    write_image(dest, image, data)
    np.testing.assert_array_equal(zarr.open_array(f"{dest}/0", mode="r")[:], data)

    plate = f"memory://{tmp_path.name}/plate.zarr"
    PlateBuilder(plate).write_well("A", "1", {"0": (image, data)})
    yaozarrs.validate_zarr_store(plate)

    dest = f"tokenmem://{tmp_path.name}/credentialed.zarr"
    write_image(dest, image, data, storage_options=credentialed_fs)
    array = zarr.open_array(f"{dest}/0", mode="r", storage_options=credentialed_fs)
    np.testing.assert_array_equal(array[:], data)


@pytest.mark.parametrize(
    ("dest", "storage_options", "suggests_tensorstore"),
    [
        ("s3://example-bucket/image.zarr", None, True),
        ("s3://example-bucket/image.zarr", {"anon": True}, False),
        ("memory://no-zarr/image.zarr", None, False),
    ],
    ids=["s3", "s3-storage-options", "memory"],
)
def test_remote_default_writer_without_zarr(
    monkeypatch: pytest.MonkeyPatch,
    dest: str,
    storage_options: dict[str, Any] | None,
    suggests_tensorstore: bool,
) -> None:
    # (tensorstore is suggested only where it could write instead)
    pytest.importorskip("s3fs")
    pytest.importorskip("tensorstore")
    monkeypatch.setitem(sys.modules, "zarr", None)  # (as if it weren't installed)
    image = _make_image("remote", {"y": 1.0, "x": 1.0})
    data = np.zeros((2, 2), dtype=np.uint16)

    for write in (
        lambda: write_image(dest, image, data, storage_options=storage_options),
        lambda: PlateBuilder(dest, storage_options=storage_options),
    ):
        with pytest.raises(ImportError) as excinfo:
            write()
        assert ("writer='tensorstore'" in str(excinfo.value)) is suggests_tensorstore


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize(
    ("ndim", "dims_scale", "shape"),
    [
        (2, {"y": 0.5, "x": 0.5}, (64, 64)),
        (3, {"c": 1.0, "y": 0.5, "x": 0.5}, (2, 64, 64)),
        (4, {"t": 100.0, "c": 1.0, "y": 0.5, "x": 0.5}, (5, 2, 32, 32)),
    ],
    ids=["2D", "3D", "4D"],
)
def test_write_image_dimensions(
    tmp_path: Path, writer: ZarrWriter, ndim: int, dims_scale: dict, shape: tuple
) -> None:
    """Test write_image with different dimensions."""
    dest = tmp_path / f"test{ndim}d.zarr"
    data = np.random.rand(*shape).astype("float32")
    result = write_image(
        dest, _make_image(f"test{ndim}d", dims_scale), datasets=[data], writer=writer
    )
    assert result == dest and dest.exists()
    yaozarrs.validate_zarr_store(dest)


@pytest.mark.parametrize("writer", WRITERS)
def test_write_image_multiscale(tmp_path: Path, writer: ZarrWriter) -> None:
    """Test write_image with multiple resolution levels."""
    dest = tmp_path / "multiscale.zarr"
    datasets, image = _make_multiscale_image("pyramid", n_levels=3)
    write_image(dest, image, datasets=datasets, writer=writer)
    for level in range(3):
        assert (dest / str(level)).exists()
    yaozarrs.validate_zarr_store(dest)


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize(
    ("chunks", "data_shape", "expected"),
    [
        ((1, 32, 32), (2, 64, 64), [1, 32, 32]),
        ("auto", (128, 256, 256), [64, 128, 128]),
        (None, (2, 32, 32), [2, 32, 32]),
    ],
    ids=["custom", "auto", "none"],
)
def test_write_image_chunks(
    tmp_path: Path, writer: ZarrWriter, chunks, data_shape: tuple, expected: list
) -> None:
    """Test write_image with different chunk configurations."""
    dest = tmp_path / "chunks.zarr"
    data = np.random.rand(*data_shape).astype("float32")
    write_image(
        dest,
        _make_image("chunks_test", {"c": 1.0, "y": 0.5, "x": 0.5}),
        datasets=[data],
        chunks=chunks,
        writer=writer,
    )
    arr_meta = json.loads((dest / "0" / "zarr.json").read_bytes())
    assert arr_meta["chunk_grid"]["configuration"]["chunk_shape"] == expected
    yaozarrs.validate_zarr_store(dest)


YX_SPEC = ((64, 64), "uint16")


@pytest.mark.parametrize(
    "write",
    [
        pytest.param(
            lambda dest, kw: write_image(
                dest, _make_yx_image(), np.zeros((64, 64)), **kw
            ),
            id="write_image",
        ),
        pytest.param(
            lambda dest, kw: prepare_image(dest, _make_yx_image(), YX_SPEC, **kw),
            id="prepare_image",
        ),
        pytest.param(
            lambda dest, kw: write_bioformats2raw(
                dest, {"0": (_make_yx_image(), np.zeros((64, 64)))}, **kw
            ),
            id="write_bioformats2raw",
        ),
        pytest.param(
            lambda dest, kw: write_plate(
                dest, {("A", "1", "0"): (_make_yx_image(), np.zeros((64, 64)))}, **kw
            ),
            id="write_plate",
        ),
        pytest.param(
            lambda dest, kw: Bf2RawBuilder(dest, **kw).write_image(
                "0", _make_yx_image(), np.zeros((64, 64))
            ),
            id="Bf2RawBuilder.write_image",
        ),
        pytest.param(
            lambda dest, kw: Bf2RawBuilder(dest, **kw).add_series(
                "0", _make_yx_image(), YX_SPEC
            ),
            id="Bf2RawBuilder.add_series",
        ),
        pytest.param(
            lambda dest, kw: PlateBuilder(
                dest, plate=_make_plate(1, 1)[0], **kw
            ).write_well("A", "01", {"0": (_make_yx_image(), np.zeros((64, 64)))}),
            id="PlateBuilder.write_well",
        ),
        pytest.param(
            lambda dest, kw: PlateBuilder(
                dest, plate=_make_plate(1, 1)[0], **kw
            ).add_well(row="A", col="01", images={"0": (_make_yx_image(), YX_SPEC)}),
            id="PlateBuilder.add_well",
        ),
        pytest.param(
            lambda dest, kw: LabelsBuilder(dest, **kw).write_label(
                "cells", _make_label_image(), np.zeros((64, 64))
            ),
            id="LabelsBuilder.write_label",
        ),
        pytest.param(
            lambda dest, kw: LabelsBuilder(dest, **kw).add_label(
                "cells", _make_label_image(), YX_SPEC
            ),
            id="LabelsBuilder.add_label",
        ),
    ],
)
@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunks": (16, 32, 32)},
        {"chunks": (32,)},
        {"chunks": (16, 16), "shards": (32, 32, 32)},
        {"chunks": (16, 16), "shards": (32,)},
    ],
    ids=["chunks-long", "chunks-short", "shards-long", "shards-short"],
)
def test_wrong_chunks_or_shards_ndim(tmp_path: Path, write: Any, kwargs: dict) -> None:
    """Too many or too few entries are rejected before anything is written (#84)."""
    dest = tmp_path / "bad.zarr"
    with pytest.raises(ValueError, match=r"(chunks|shards)=.* but dataset '0' has 2"):
        write(dest, kwargs)
    assert not dest.exists()


def test_wrong_chunks_ndim_keeps_existing_store(tmp_path: Path) -> None:
    dest = tmp_path / "keep.zarr"
    data = np.zeros((64, 64), "uint16")
    write_image(dest, _make_yx_image(), data)
    with pytest.raises(ValueError, match="chunks="):
        write_image(dest, _make_yx_image(), data, chunks=(16,), overwrite=True)
    yaozarrs.validate_zarr_store(dest)


def test_wrong_chunks_ndim_in_labels_writes_nothing(tmp_path: Path) -> None:
    """`chunks` also applies to the labels, which can have fewer dimensions."""
    dest = tmp_path / "labels.zarr"
    with pytest.raises(ValueError, match="Label 'cells': chunks="):
        write_image(
            dest,
            _make_image("zyx", {"z": 1.0, "y": 1.0, "x": 1.0}),
            np.zeros((4, 64, 64), "uint16"),
            labels={"cells": (_make_label_image(), np.zeros((64, 64), "uint8"))},
            chunks=(1, 32, 32),
        )
    assert not dest.exists()


def test_wrong_chunks_ndim_in_later_image_writes_nothing(tmp_path: Path) -> None:
    dest = tmp_path / "mixed.zarr"
    zyx = (_make_image("zyx", {"z": 1.0, "y": 1.0, "x": 1.0}), np.zeros((4, 64, 64)))
    yx = (_make_yx_image(), np.zeros((64, 64)))
    with pytest.raises(ValueError, match="Series '1': chunks="):
        write_bioformats2raw(dest, {"0": yx, "1": zyx}, chunks=(32, 32))
    assert not dest.exists()
    with pytest.raises(ValueError, match="Well 'A/1', field '1': chunks="):
        write_plate(dest, {("A", "1", "0"): yx, ("A", "1", "1"): zyx}, chunks=(32, 32))
    assert not dest.exists()


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize(
    ("chunks", "shards"),
    [((16, 32, 32), None), ((16, 16, 16), (16, 64, 64)), ((1, 32, 32), None)],
    ids=["chunk-spans-z", "shard-spans-z", "aligned"],
)
def test_write_image_dask_misaligned_chunks(
    tmp_path: Path, writer: ZarrWriter, chunks: tuple, shards: tuple | None
) -> None:
    """Dask chunks that split a zarr chunk/shard must not lose data (#63)."""
    da = pytest.importorskip("dask.array")
    dest = tmp_path / "dask.zarr"
    ref = np.random.randint(1, 1000, size=(16, 64, 64)).astype("uint16")
    # one dask chunk per plane, like `nd2.ND2File.to_dask()`
    data = da.from_array(ref, chunks=(1, 64, 64))
    write_image(
        dest,
        _make_image("dask_test", {"z": 1.0, "y": 0.5, "x": 0.5}),
        datasets=[data],
        chunks=chunks,
        shards=shards,
        writer=writer,
    )
    zarr = pytest.importorskip("zarr")
    np.testing.assert_array_equal(zarr.open_array(dest / "0")[:], ref)


@pytest.mark.skipif("tensorstore" not in WRITERS, reason="needs tensorstore")
def test_write_dask_tensorstore_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dask array is written to tensorstore block by block, not computed whole."""
    da = pytest.importorskip("dask.array")
    ref = np.random.randint(1, 1000, size=(16, 64, 64)).astype("uint16")
    data = da.from_array(ref, chunks=(4, 64, 64))

    def _no_compute(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the whole dask array was computed")

    monkeypatch.setattr(da.Array, "compute", _no_compute)
    dest = write_image(
        tmp_path / "dask.zarr",
        _make_image("dask_test", {"z": 1.0, "y": 0.5, "x": 0.5}),
        datasets=[data],
        chunks=(4, 32, 32),
        writer="tensorstore",
    )
    assert isinstance(dest, Path)
    zarr = pytest.importorskip("zarr")
    np.testing.assert_array_equal(zarr.open_array(dest / "0")[:], ref)


@pytest.mark.parametrize("writer", WRITERS)
def test_write_image_dask_streams_to_backends(
    tmp_path: Path, writer: ZarrWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """zarr and tensorstore arrays get dask chunks lazily, without computing it all."""
    da = pytest.importorskip("dask.array")
    store = Mock(wraps=da.store)
    monkeypatch.setattr(da, "store", store)
    dest = tmp_path / "dask.zarr"
    ref = np.random.randint(1, 1000, size=(8, 16)).astype("uint16")
    write_image(dest, _make_yx_image(), _as_input("dask", ref), writer=writer)
    assert store.called
    zarr = pytest.importorskip("zarr")
    np.testing.assert_array_equal(zarr.open_array(dest / "0")[:], ref)


@pytest.mark.parametrize("via", ["write_image", "bf2raw"])
@pytest.mark.parametrize("writer", WRITERS)
def test_write_dask_pyramid_computes_source_once(
    tmp_path: Path, writer: ZarrWriter, via: str
) -> None:
    """Dask levels derived from one source compute it once, not once per level."""
    da = pytest.importorskip("dask.array")
    data, image = _make_multiscale_image(n_levels=3)
    reads: list[int] = []

    def read(block: np.ndarray) -> np.ndarray:
        reads.append(1)
        return block

    ref = data[0]
    source = da.from_array(ref, chunks=(1, 64, 64)).map_blocks(
        read, meta=np.empty((0, 0, 0), ref.dtype)
    )
    levels = [source, source[:, ::2, ::2], source[:, ::4, ::4]]
    if via == "write_image":
        dest = write_image(tmp_path / "dask.zarr", image, levels, writer=writer)
        assert isinstance(dest, Path)
    else:
        builder = Bf2RawBuilder(tmp_path / "dask.zarr", writer=writer)
        root = builder.write_image("0", image, levels).root_path
        assert isinstance(root, Path)
        dest = root / "0"
    assert len(reads) == source.npartitions
    zarr = pytest.importorskip("zarr")
    for i, level in enumerate(levels):
        np.testing.assert_array_equal(zarr.open_array(dest / str(i))[:], level)


class _IndexOnlyArray:
    """Custom array that honors the `CreateArrayFunc` contract, and nothing more."""

    def __init__(self, shape: tuple[int, ...], dtype: Any) -> None:
        self._data = np.zeros(shape, dtype=dtype)
        self.writes: list[tuple[Any, Any]] = []

    def __getitem__(self, key: Any) -> np.ndarray:
        return self._data[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        self.writes.append((key, value))
        self._data[key] = value


def _index_only_writer(
    created: dict[Path | str, _IndexOnlyArray], **attrs: Any
) -> CreateArrayFunc:
    """Return a custom writer that records the arrays it creates in `created`."""

    def create(
        path: Path | str,
        shape: tuple[int, ...],
        dtype: Any,
        chunks: tuple[int, ...],
        *,
        shards: tuple[int, ...] | None,
        overwrite: bool,
        compression: CompressionName,
        dimension_names: list[str] | None,
    ) -> _IndexOnlyArray:
        created[path] = _IndexOnlyArray(shape, dtype)
        vars(created[path]).update(attrs)
        return created[path]

    return create


def _as_input(kind: str, ref: np.ndarray) -> Any:
    """Return `ref` as numpy, or as dask with one chunk per plane."""
    if kind == "numpy":
        return ref
    da = pytest.importorskip("dask.array")
    return da.from_array(ref, chunks=(1, *ref.shape[1:]))


def _make_yx_image() -> v05.Image:
    return _make_image("custom", {"y": 0.5, "x": 0.5})


@pytest.mark.parametrize("kind", ["numpy", "dask"])
@pytest.mark.parametrize(
    ("write", "array_path"),
    [
        pytest.param(
            lambda dest, data, w: write_image(dest, _make_yx_image(), data, writer=w),
            "0",
            id="write_image",
        ),
        pytest.param(
            lambda dest, data, w: write_image(
                dest,
                _make_yx_image(),
                data,
                labels={"cells": (_make_label_image(), data)},
                writer=w,
            ),
            "labels/cells/0",
            id="write_image-labels",
        ),
        pytest.param(
            lambda dest, data, w: write_bioformats2raw(
                dest, {"0": (_make_yx_image(), data)}, writer=w
            ),
            "0/0",
            id="write_bioformats2raw",
        ),
        pytest.param(
            lambda dest, data, w: write_plate(
                dest, {("A", "1", "0"): (_make_yx_image(), data)}, writer=w
            ),
            "A/1/0/0",
            id="write_plate",
        ),
        pytest.param(
            lambda dest, data, w: Bf2RawBuilder(dest, writer=w).write_image(
                "0", _make_yx_image(), data
            ),
            "0/0",
            id="Bf2RawBuilder.write_image",
        ),
        pytest.param(
            lambda dest, data, w: PlateBuilder(
                dest, plate=_make_plate(1, 1)[0], writer=w
            ).write_well("A", "01", {"0": (_make_yx_image(), data)}),
            "A/01/0/0",
            id="PlateBuilder.write_well",
        ),
        pytest.param(
            lambda dest, data, w: LabelsBuilder(dest, writer=w).write_label(
                "cells", _make_label_image(), data
            ),
            "cells/0",
            id="LabelsBuilder.write_label",
        ),
    ],
)
def test_custom_writer_index_only_array(
    tmp_path: Path, write: Any, array_path: str, kind: str
) -> None:
    """A custom array only needs numpy-style indexing, on every write path."""
    dest = tmp_path / "custom.zarr"
    ref = np.random.randint(1, 1000, size=(8, 16)).astype("uint16")
    created: dict[Path | str, _IndexOnlyArray] = {}
    write(dest, _as_input(kind, ref), _index_only_writer(created))
    np.testing.assert_array_equal(created[dest / array_path][:], ref)


@pytest.mark.parametrize(
    "attrs",
    [
        {"store": object()},
        {"chunks": (8, 16)},
        {"chunks": (4, 16), "shards": (8, 16)},
        {"store": object(), "chunks": (2, 16), "shards": None},
        {"store": object(), "chunks": (1, 16), "shards": (4, 16)},
    ],
    ids=["store", "chunks", "shards", "store-chunks", "store-shards"],
)
def test_custom_writer_dask_written_in_one_call(tmp_path: Path, attrs: dict) -> None:
    """Dask chunks can split a custom array's write unit, so they aren't written apart.

    Having zarr-like attributes doesn't make an array a `zarr.Array`.
    """
    dest = tmp_path / "custom.zarr"
    ref = np.random.randint(1, 1000, size=(8, 16)).astype("uint16")
    created: dict[Path | str, _IndexOnlyArray] = {}
    write_image(
        dest,
        _make_yx_image(),
        _as_input("dask", ref),
        writer=_index_only_writer(created, **attrs),
    )
    array = created[dest / "0"]
    assert len(array.writes) == 1
    key, value = array.writes[0]
    assert key == slice(None)
    assert isinstance(value, np.ndarray)
    np.testing.assert_array_equal(array[:], ref)


@pytest.mark.parametrize("kind", ["numpy", "dask"])
def test_custom_writer_needs_no_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Telling custom arrays from zarr and tensorstore must not import either."""
    data = _as_input(kind, ref := np.arange(128, dtype="uint16").reshape(8, 16))
    for backend in ("zarr", "tensorstore"):
        monkeypatch.setitem(sys.modules, backend, None)  # `import backend` now raises
    dest = tmp_path / "custom.zarr"
    created: dict[Path | str, _IndexOnlyArray] = {}
    write_image(dest, _make_yx_image(), data, writer=_index_only_writer(created))
    np.testing.assert_array_equal(created[dest / "0"][:], ref)


@pytest.mark.parametrize("writer", WRITERS)
def test_write_image_metadata_correct(tmp_path: Path, writer: ZarrWriter) -> None:
    """Test that written metadata matches input Image model."""
    dest = tmp_path / "metadata.zarr"
    data = np.random.rand(2, 64, 64).astype("float32")
    write_image(
        dest,
        _make_image("metadata_test", {"c": 1.0, "y": 0.5, "x": 0.5}),
        datasets=[data],
        writer=writer,
    )
    meta = json.loads((dest / "zarr.json").read_bytes())
    assert meta["attributes"]["ome"]["multiscales"][0]["name"] == "metadata_test"
    yaozarrs.validate_zarr_store(dest)


def test_write_image_mismatch_datasets_error(tmp_path: Path) -> None:
    """Test that mismatched number of datasets raises error."""
    # Image model with 2 datasets but only 1 array provided
    image = v05.Image(
        multiscales=[
            v05.Multiscale(
                axes=[
                    v05.ChannelAxis(name="c"),
                    v05.SpaceAxis(name="y"),
                    v05.SpaceAxis(name="x"),
                ],
                datasets=[
                    v05.Dataset(
                        path="0",
                        coordinateTransformations=[
                            v05.ScaleTransformation(scale=[1.0, 0.5, 0.5])
                        ],
                    ),
                    v05.Dataset(
                        path="1",
                        coordinateTransformations=[
                            v05.ScaleTransformation(scale=[1.0, 1.0, 1.0])
                        ],
                    ),
                ],
            )
        ]
    )
    with pytest.raises(ValueError, match="Number of data arrays"):
        write_image(
            tmp_path / "mismatch.zarr",
            image,
            datasets=[np.random.rand(2, 64, 64).astype("float32")],
        )


def test_write_image_invalid_writer(tmp_path: Path) -> None:
    """Test that invalid writer raises error."""
    with pytest.raises(ValueError, match="Unknown writer"):
        write_image(
            tmp_path / "invalid.zarr",
            _make_image("invalid", {"c": 1.0, "y": 0.5, "x": 0.5}),
            datasets=[np.random.rand(2, 64, 64).astype("float32")],
            writer="invalid",  # ty: ignore[invalid-argument-type]
        )


@pytest.mark.parametrize("writer", WRITERS)
def test_write_image_with_omero(tmp_path: Path, writer: ZarrWriter) -> None:
    """Test write_image with omero metadata."""
    dest = tmp_path / "omero.zarr"
    image = _make_image("rgb_image", {"c": 1.0, "y": 0.5, "x": 0.5}).model_copy(
        update={
            "omero": v05.Omero(
                channels=[
                    v05.OmeroChannel(
                        window=v05.OmeroWindow(start=0, min=0, end=255, max=255),
                        color="FF0000",
                        label="Red",
                        active=True,
                    ),
                    v05.OmeroChannel(
                        window=v05.OmeroWindow(start=0, min=0, end=255, max=255),
                        color="00FF00",
                        label="Green",
                        active=True,
                    ),
                    v05.OmeroChannel(
                        window=v05.OmeroWindow(start=0, min=0, end=255, max=255),
                        color="0000FF",
                        label="Blue",
                        active=True,
                    ),
                ],
                rdefs=v05.OmeroRenderingDefs(model="color"),
            )
        }
    )
    write_image(
        dest,
        image,
        datasets=[np.random.rand(3, 64, 64).astype("float32")],
        writer=writer,
    )
    meta = json.loads((dest / "zarr.json").read_bytes())
    assert len(meta["attributes"]["ome"]["omero"]["channels"]) == 3
    assert meta["attributes"]["ome"]["omero"]["channels"][0]["color"] == "FF0000"
    yaozarrs.validate_zarr_store(dest)


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float32", "float64"])
def test_write_image_different_dtypes(
    tmp_path: Path, writer: ZarrWriter, dtype
) -> None:
    """Test write_image with various data types."""
    dest = tmp_path / f"dtype_{dtype}.zarr"
    data = np.random.rand(2, 32, 32).astype(dtype)
    if np.issubdtype(dtype, np.integer):
        data = (data * 255).astype(dtype)
    write_image(
        dest,
        _make_image(f"dtype_{dtype}", {"c": 1.0, "y": 0.5, "x": 0.5}),
        datasets=[data],
        writer=writer,
    )
    yaozarrs.validate_zarr_store(dest)


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize(
    ("compression", "expected_codec", "expected_config"),
    [
        ("blosc-zstd", "blosc", {"cname": "zstd", "clevel": 3, "shuffle": "shuffle"}),
        ("blosc-lz4", "blosc", {"cname": "lz4", "clevel": 5, "shuffle": "shuffle"}),
        ("zstd", "zstd", {"level": 3, "checksum": False}),
        ("none", None, None),
    ],
)
def test_write_image_compression_options(
    tmp_path: Path,
    writer: ZarrWriter,
    compression: CompressionName,
    expected_codec: str | None,
    expected_config: dict | None,
) -> None:
    """Test that each writer backend correctly honors each compression option."""
    dest = tmp_path / f"{writer}_{compression}.zarr"
    write_image(
        dest,
        _make_image(f"{compression}_test", {"c": 1.0, "y": 0.5, "x": 0.5}),
        datasets=[np.random.rand(2, 32, 32).astype("float32")],
        writer=writer,
        compression=compression,
    )
    arr_meta = json.loads((dest / "0" / "zarr.json").read_bytes())
    codecs = arr_meta.get("codecs", [])
    assert codecs[0]["name"] == "bytes"
    if expected_codec:
        assert codecs[1]["name"] == expected_codec
        for key, val in expected_config.items():
            assert codecs[1]["configuration"][key] == val
    else:
        assert len(codecs) == 1
    yaozarrs.validate_zarr_store(dest)


# =============================================================================
# write_bioformats2raw tests
# =============================================================================


@pytest.mark.parametrize("writer", WRITERS)
def test_write_bioformats2raw_single_series(tmp_path: Path, writer: ZarrWriter) -> None:
    """Test write_bioformats2raw with a single series."""
    dest = tmp_path / "bf2raw.zarr"
    data = np.random.rand(2, 64, 64).astype("float32")
    write_bioformats2raw(
        dest,
        {"0": (_make_image("series_0", {"c": 1.0, "y": 0.5, "x": 0.5}), [data])},
        writer=writer,
    )
    root_meta = json.loads((dest / "zarr.json").read_bytes())
    assert root_meta["attributes"]["ome"]["bioformats2raw.layout"] == 3
    ome_meta = json.loads((dest / "OME" / "zarr.json").read_bytes())
    assert ome_meta["attributes"]["ome"]["series"] == ["0"]
    yaozarrs.validate_zarr_store(str(dest / "0"))


@pytest.mark.parametrize("writer", WRITERS)
def test_write_bioformats2raw_multiple_series(
    tmp_path: Path, writer: ZarrWriter
) -> None:
    """Test write_bioformats2raw with multiple series."""
    dest = tmp_path / "multi_series.zarr"
    images = {
        str(i): (
            _make_image(f"series_{i}", {"c": 1.0, "y": 0.5, "x": 0.5}),
            [np.random.rand(2, 32, 32).astype("float32")],
        )
        for i in range(3)
    }
    write_bioformats2raw(dest, images, writer=writer)
    ome_meta = json.loads((dest / "OME" / "zarr.json").read_bytes())
    assert ome_meta["attributes"]["ome"]["series"] == ["0", "1", "2"]
    for i in range(3):
        yaozarrs.validate_zarr_store(str(dest / str(i)))


@pytest.mark.parametrize("writer", WRITERS)
def test_write_bioformats2raw_with_ome_xml(tmp_path: Path, writer: ZarrWriter) -> None:
    """Test write_bioformats2raw with OME-XML metadata."""
    dest = tmp_path / "with_xml.zarr"
    ome_xml = '<?xml version="1.0"?><OME xmlns="test">test content</OME>'
    write_bioformats2raw(
        dest,
        {
            "0": (
                _make_image("with_xml", {"c": 1.0, "y": 0.5, "x": 0.5}),
                [np.zeros((2, 64, 64))],
            )
        },
        ome_xml=ome_xml,
        writer=writer,
    )
    assert (dest / "OME" / "METADATA.ome.xml").read_text() == ome_xml


@pytest.mark.parametrize("writer", WRITERS)
def test_write_bioformats2raw_multiscale_series(
    tmp_path: Path, writer: ZarrWriter
) -> None:
    """Test write_bioformats2raw with multiscale pyramid series."""
    dest = tmp_path / "pyramid_series.zarr"
    datasets, image = _make_multiscale_image("pyramid_series", n_levels=2)
    write_bioformats2raw(dest, {"0": (image, datasets)}, writer=writer)
    assert (dest / "0" / "0").exists() and (dest / "0" / "1").exists()
    yaozarrs.validate_zarr_store(str(dest / "0"))


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize(
    ("first_method", "second_method", "error_match"),
    [
        ("write_image", "add_series", "already exists"),
        ("add_series", "write_image", "already added via add_series"),
    ],
)
def test_bf2raw_builder_conflict_detection(
    tmp_path: Path,
    writer: ZarrWriter,
    first_method: str,
    second_method: str,
    error_match: str,
) -> None:
    """Test that Bf2RawBuilder detects conflicts between write_image and add_series."""
    dest = tmp_path / "conflict.zarr"
    data = np.random.rand(2, 32, 32).astype("float32")
    image = _make_image("test", {"c": 1.0, "y": 0.5, "x": 0.5})
    builder = Bf2RawBuilder(dest, writer=writer)
    getattr(builder, first_method)("0", image, [data])
    with pytest.raises(ValueError, match=error_match):
        getattr(builder, second_method)("0", image, [data])


# =============================================================================
# write_plate and PlateBuilder tests
# =============================================================================


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize(
    ("n_rows", "n_cols"),
    [(1, 1), (2, 2), (4, 6)],
    ids=["1x1", "2x2", "4x6"],
)
def test_write_plate_grid_sizes(
    tmp_path: Path, writer: ZarrWriter, n_rows: int, n_cols: int
) -> None:
    """Test write_plate with various plate grid sizes."""
    dest = tmp_path / f"plate_{n_rows}x{n_cols}.zarr"
    plate, images = _make_plate(n_rows=n_rows, n_cols=n_cols)
    result = write_plate(dest, images, plate=plate, writer=writer)
    assert result == dest
    plate_meta = json.loads((dest / "zarr.json").read_bytes())
    assert len(plate_meta["attributes"]["ome"]["plate"]["wells"]) == n_rows * n_cols
    yaozarrs.validate_zarr_store(dest)


@pytest.mark.parametrize("writer", WRITERS)
def test_write_plate_zero_padded_columns(tmp_path: Path, writer: ZarrWriter) -> None:
    """Auto-generated columns keep the zero-padding of the given column names."""
    dest = tmp_path / "plate_padded.zarr"
    image = _make_image("img", {"y": 0.5, "x": 0.5})
    data = np.zeros((16, 16), dtype="uint16")
    images = {("A", "01", "0"): (image, [data]), ("B", "03", "0"): (image, [data])}

    write_plate(dest, images, writer=writer)
    plate = json.loads((dest / "zarr.json").read_bytes())["attributes"]["ome"]["plate"]
    assert [c["name"] for c in plate["columns"]] == ["01", "02", "03"]
    assert [w["path"] for w in plate["wells"]] == ["A/01", "B/03"]
    assert (dest / "B" / "03" / "0").exists()
    yaozarrs.validate_zarr_store(dest)


@pytest.mark.parametrize(
    ("cols", "expected"),
    [
        (["1", "3"], ["1", "2", "3"]),
        (["2", "10"], [str(i) for i in range(1, 11)]),
        (["10", "11"], [str(i) for i in range(1, 12)]),
        (["01", "12"], [f"{i:02d}" for i in range(1, 13)]),
        (["003"], ["001", "002", "003"]),
    ],
)
def test_autogenerated_column_names(cols: list[str], expected: list[str]) -> None:
    meta = _autogenerate_plate_metadata([("A", c, "0") for c in cols])
    assert [c["name"] for c in meta["columns"]] == expected
    assert [w["path"] for w in meta["wells"]] == [f"A/{c}" for c in sorted(cols)]


@pytest.mark.parametrize("cols", [["1", "02"], ["01", "100"], ["1", "01"]])
def test_autogenerated_columns_mixed_padding(cols: list[str]) -> None:
    with pytest.raises(ValueError, match="mix zero-padded"):
        _autogenerate_plate_metadata([("A", c, "0") for c in cols])


@pytest.mark.parametrize("writer", WRITERS)
def test_write_plate_multi_field(tmp_path: Path, writer: ZarrWriter) -> None:
    """Test write_plate with multiple fields per well."""
    dest = tmp_path / "plate_multi_field.zarr"

    # Create simple 1x1 plate with 2 fields
    plate = v05.Plate(
        plate=v05.PlateDef(
            columns=[v05.Column(name="01")],
            rows=[v05.Row(name="A")],
            wells=[v05.PlateWell(path="A/01", rowIndex=0, columnIndex=0)],
        )
    )

    images = {}
    for fov in ["0", "1"]:
        data = np.random.rand(2, 32, 32).astype("float32")
        image = _make_image(f"field_{fov}", {"c": 1.0, "y": 0.5, "x": 0.5})
        images[("A", "01", fov)] = (image, [data])

    result = write_plate(dest, images, plate=plate, writer=writer)
    assert result == dest

    # Check both fields exist
    well_path = dest / "A" / "01"
    assert (well_path / "0").exists()
    assert (well_path / "1").exists()

    # Check well metadata has both images
    well_meta = json.loads((well_path / "zarr.json").read_bytes())
    assert len(well_meta["attributes"]["ome"]["well"]["images"]) == 2

    yaozarrs.validate_zarr_store(dest)


def _hierarchy(dest: Path) -> dict[str, str]:
    """Every zarr node in `dest`, as ``{path relative to dest: node_type}``.

    Descends only through groups, since an array's chunk directories are storage
    rather than hierarchy -- so every directory this *does* reach is required to be a
    node, and a bare directory left between two groups fails right here.
    """
    nodes: dict[str, str] = {}

    def walk(path: Path, rel: str) -> None:
        zarr_json = path / "zarr.json"
        assert zarr_json.exists(), f"'{rel}' is a directory but not a zarr node"
        node_type = json.loads(zarr_json.read_bytes())["node_type"]
        nodes[rel] = node_type
        if node_type != "group":
            return
        for child in sorted(child for child in path.iterdir() if child.is_dir()):
            walk(child, f"{rel}/{child.name}" if rel != "." else child.name)

    walk(dest, ".")
    return nodes


def _expected_hierarchy(
    images: Mapping[tuple[str, str, str], tuple[v05.Image, list[np.ndarray]]],
) -> dict[str, str]:
    """The nodes a plate of `images` must have: plate/row/well/field/array."""
    expected = {".": "group"}
    for (row, col, fov), (image, _datasets) in images.items():
        expected[row] = "group"
        expected[f"{row}/{col}"] = "group"
        expected[f"{row}/{col}/{fov}"] = "group"
        for dataset in image.multiscales[0].datasets:
            expected[f"{row}/{col}/{fov}/{dataset.path}"] = "array"
    return expected


@pytest.mark.parametrize("writer", WRITERS)
def test_plate_builder_immediate_write(tmp_path: Path, writer: ZarrWriter) -> None:
    """Test PlateBuilder immediate write workflow."""
    dest = tmp_path / "builder_immediate.zarr"
    plate, images_mapping = _make_plate(n_rows=1, n_cols=2)
    builder = PlateBuilder(dest, plate=plate, writer=writer)
    # Group images by well and write
    wells_data: dict[tuple[str, str], dict[str, tuple[v05.Image, list]]] = {}
    for (row, col, fov), (image, datasets) in images_mapping.items():
        wells_data.setdefault((row, col), {})[fov] = (image, datasets)
    for (row, col), fields in wells_data.items():
        assert builder.write_well(row=row, col=col, images=fields) is builder
    assert repr(builder) == "<PlateBuilder: 2 wells>"
    assert _hierarchy(dest) == _expected_hierarchy(images_mapping)
    yaozarrs.validate_zarr_store(dest)


@pytest.mark.parametrize("writer", WRITERS)
def test_plate_builder_prepare_only(tmp_path: Path, writer: ZarrWriter) -> None:
    """Test PlateBuilder prepare-only workflow."""

    dest = tmp_path / "builder_prepare.zarr"
    plate, images_mapping = _make_plate(n_rows=2, n_cols=1)

    builder = PlateBuilder(dest, plate=plate, writer=writer)

    # Add wells - convert arrays to specs (shape, dtype) for add_well
    for (row, col, fov), (image, datasets) in images_mapping.items():
        specs = [(arr.shape, arr.dtype) for arr in datasets]
        result = builder.add_well(row=row, col=col, images={fov: (image, specs)})
        assert result is builder

    # Prepare
    path, arrays = builder.prepare()
    assert path == dest
    assert "A/01/0/0" in arrays

    # Write data to arrays
    for _key, arr in arrays.items():
        # Get shape from array and write matching data
        data = np.random.rand(*arr.shape).astype("float32")
        arr[:] = data

    assert _hierarchy(dest) == _expected_hierarchy(images_mapping)
    yaozarrs.validate_zarr_store(dest)


@pytest.mark.parametrize("writer", WRITERS)
def test_plate_builder_well_metadata_generation(
    tmp_path: Path, writer: ZarrWriter
) -> None:
    """Test that PlateBuilder correctly generates well metadata."""
    dest = tmp_path / "well_metadata.zarr"
    plate, _ = _make_plate(n_rows=1, n_cols=1)
    builder = PlateBuilder(dest, plate=plate, writer=writer)
    # Create well with multiple fields in non-sorted order
    fields = {
        fov: (
            _make_image(f"field_{fov}", {"c": 1.0, "y": 0.5, "x": 0.5}),
            [np.random.rand(2, 32, 32).astype("float32")],
        )
        for fov in ["2", "0", "1"]
    }
    builder.write_well(row="A", col="01", images=fields)
    well_meta = json.loads((dest / "A" / "01" / "zarr.json").read_bytes())
    images_meta = well_meta["attributes"]["ome"]["well"]["images"]
    assert [img["path"] for img in images_meta] == ["0", "1", "2"]


def test_plate_builder_extends_existing_plate(tmp_path: Path) -> None:
    dest = tmp_path / "plate.zarr"
    image = _make_image("field", {"y": 1.0, "x": 1.0})
    fov = {"0": (image, np.zeros((8, 8), "uint8"))}
    names = ["1", "2", "3"]
    plate = v05.Plate(
        plate=v05.PlateDef(
            name="my plate",
            rows=[v05.Row(name=n) for n in "ABC"],
            columns=[v05.Column(name=n) for n in names],
            wells=[v05.PlateWell(path="A/1", rowIndex=0, columnIndex=0)],
        )
    )
    PlateBuilder(dest, plate=plate).write_well(row="A", col="1", images=fov)

    # a later session adds wells to the plate, keeping what's there
    builder = PlateBuilder(dest)
    builder.write_well(row="B", col="2", images=fov)
    meta = json.loads((dest / "zarr.json").read_bytes())["attributes"]["ome"]["plate"]
    assert meta["name"] == "my plate"
    assert [r["name"] for r in meta["rows"]] == ["A", "B", "C"]
    assert [c["name"] for c in meta["columns"]] == names
    assert [w["path"] for w in meta["wells"]] == ["A/1", "B/2"]
    yaozarrs.validate_zarr_store(dest)
    with pytest.raises(FileExistsError, match="already exists"):
        builder.write_well(row="A", col="1", images=fov)


@pytest.mark.parametrize(
    ("setup", "action", "error_match"),
    [
        # invalid well path
        (
            lambda b, img, data: None,
            lambda b, img, data: b.write_well(
                row="B", col="01", images={"0": (img, [data])}
            ),
            "not found in plate metadata",
        ),
        # duplicate write_well
        (
            lambda b, img, data: b.write_well(
                row="A", col="01", images={"0": (img, [data])}
            ),
            lambda b, img, data: b.write_well(
                row="A", col="01", images={"0": (img, [data])}
            ),
            "already written via write_well",
        ),
        # add_well then write_well
        (
            lambda b, img, data: b.add_well(
                row="A", col="01", images={"0": (img, [data])}
            ),
            lambda b, img, data: b.write_well(
                row="A", col="01", images={"0": (img, [data])}
            ),
            "already added via add_well",
        ),
        # prepare with no wells
        (
            lambda b, img, data: None,
            lambda b, img, data: b.prepare(),
            "No wells added",
        ),
        # dataset count mismatch
        (
            lambda b, img, data: None,
            lambda b, img, data: b.add_well(
                row="A", col="01", images={"0": (img, [data, np.zeros((2, 16, 16))])}
            ),
            "must match",
        ),
    ],
    ids=[
        "invalid_well",
        "duplicate_write",
        "add_then_write",
        "prepare_empty",
        "dataset_mismatch",
    ],
)
def test_plate_builder_errors(tmp_path: Path, setup, action, error_match: str) -> None:
    """Test PlateBuilder error cases."""
    plate, _ = _make_plate(n_rows=1, n_cols=1)
    builder = PlateBuilder(tmp_path / "error.zarr", plate=plate)
    data = np.random.rand(2, 32, 32).astype("float32")
    image = _make_image("test", {"c": 1.0, "y": 0.5, "x": 0.5})
    setup(builder, image, data)
    with pytest.raises((ValueError, NotImplementedError), match=error_match):
        action(builder, image, data)


def test_plate_builder_multiscale_error(tmp_path: Path) -> None:
    """Test that PlateBuilder raises error for multiple multiscales."""
    plate, _ = _make_plate(n_rows=1, n_cols=1)
    builder = PlateBuilder(tmp_path / "multiscale_error.zarr", plate=plate)
    # Create image with 2 multiscales (not supported)
    image = v05.Image(
        multiscales=[
            v05.Multiscale(
                name="multiscale_0",
                axes=[
                    v05.ChannelAxis(name="c"),
                    v05.SpaceAxis(name="y"),
                    v05.SpaceAxis(name="x"),
                ],
                datasets=[
                    v05.Dataset(
                        path="0",
                        coordinateTransformations=[
                            v05.ScaleTransformation(scale=[1.0, 0.5, 0.5])
                        ],
                    )
                ],
            ),
            v05.Multiscale(
                name="multiscale_1",
                axes=[
                    v05.ChannelAxis(name="c"),
                    v05.SpaceAxis(name="y"),
                    v05.SpaceAxis(name="x"),
                ],
                datasets=[
                    v05.Dataset(
                        path="1",
                        coordinateTransformations=[
                            v05.ScaleTransformation(scale=[1.0, 1.0, 1.0])
                        ],
                    )
                ],
            ),
        ]
    )
    with pytest.raises(NotImplementedError, match="exactly one multiscale"):
        builder.add_well(
            row="A", col="01", images={"0": (image, [((2, 32, 32), np.float32)])}
        )


@pytest.mark.parametrize("writer", WRITERS)
def test_write_plate_with_different_chunks(tmp_path: Path, writer: ZarrWriter) -> None:
    """Test write_plate with custom chunk settings."""
    dest = tmp_path / "plate_chunks.zarr"
    plate, images = _make_plate(n_rows=1, n_cols=1)
    write_plate(dest, images, plate=plate, chunks=(1, 32, 32), writer=writer)
    arr_meta = json.loads((dest / "A" / "01" / "0" / "0" / "zarr.json").read_bytes())
    assert arr_meta["chunk_grid"]["configuration"]["chunk_shape"] == [1, 32, 32]
    yaozarrs.validate_zarr_store(dest)


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("compression", ["blosc-zstd", "blosc-lz4", "zstd", "none"])
def test_write_plate_compression(
    tmp_path: Path, writer: ZarrWriter, compression: CompressionName
) -> None:
    """Test write_plate with different compression options."""
    dest = tmp_path / f"plate_{compression}.zarr"
    plate, images = _make_plate(n_rows=1, n_cols=1)
    write_plate(dest, images, plate=plate, compression=compression, writer=writer)
    arr_meta = json.loads((dest / "A" / "01" / "0" / "0" / "zarr.json").read_bytes())
    codecs = arr_meta.get("codecs", [])
    assert len(codecs) == (1 if compression == "none" else 2)
    yaozarrs.validate_zarr_store(dest)


@pytest.mark.parametrize("writer", WRITERS)
def test_write_plate_overwrite(tmp_path: Path, writer: ZarrWriter) -> None:
    """Test write_plate with overwrite=True."""
    dest = tmp_path / "plate_overwrite.zarr"
    plate, images = _make_plate(n_rows=1, n_cols=1)
    write_plate(dest, images, plate=plate, writer=writer)
    with pytest.raises(FileExistsError):
        write_plate(dest, images, plate=plate, writer=writer, overwrite=False)
    write_plate(dest, images, plate=plate, writer=writer, overwrite=True)
    yaozarrs.validate_zarr_store(dest)


# =============================================================================
# prepare_image streaming tests
# =============================================================================


@pytest.mark.parametrize("writer", WRITERS)
def test_prepare_image_streaming_frames(tmp_path: Path, writer: ZarrWriter) -> None:
    """Test prepare_image with frame-by-frame streaming writes (microscope pattern)."""
    dest = tmp_path / "streaming_5d.zarr"
    (nt, nc, nz, *_) = shape = (2, 3, 4, 16, 16)  # TCZYX
    image = _make_image(
        "streaming_test", {"t": 100.0, "c": 1.0, "z": 1.0, "y": 0.5, "x": 0.5}
    )
    _, arrays = prepare_image(dest, image, (shape, "uint16"), writer=writer)
    arr = arrays["0"]

    # Simulate microscope acquiring frames one at a time
    reference = np.zeros(shape, dtype="uint16")
    frame_count = 0
    futures = []
    for idx in np.ndindex(nt, nc, nz):
        frame = np.full((16, 16), frame_count, dtype="uint16")
        if writer == "tensorstore":
            # exercise the async write path for tensorstore
            futures.append(arr[idx].write(frame))
        else:
            arr[idx] = frame
        reference[idx] = frame
        frame_count += 1

    for fut in futures:
        fut.result()

    assert frame_count == math.prod(shape[:-2])
    np.testing.assert_array_equal(arr, reference)
    yaozarrs.validate_zarr_store(dest)


# =============================================================================
# LabelsBuilder incremental tests
# =============================================================================


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("use_prepare", [False, True], ids=["write", "prepare"])
def test_labels_builder_incremental(
    tmp_path: Path, writer: ZarrWriter, use_prepare: bool
) -> None:
    """Test that LabelsBuilder can add labels incrementally across instances."""
    labels_dest = tmp_path / "my_image.zarr" / "labels"

    # Add first label
    builder1 = LabelsBuilder(labels_dest, writer=writer)
    if use_prepare:
        builder1.add_label("cell_masks", _make_label_image(), ((64, 64), np.uint32))
        _path, arrays = builder1.prepare()
        arrays["cell_masks/0"][:] = np.zeros((64, 64), dtype=np.uint32)
    else:
        builder1.write_label(
            "cell_masks", _make_label_image(), np.zeros((64, 64), dtype=np.uint32)
        )

    # Verify first label exists
    labels_meta = json.loads((labels_dest / "zarr.json").read_bytes())
    assert labels_meta["attributes"]["ome"]["labels"] == ["cell_masks"]

    # Add second label with new builder instance
    builder2 = LabelsBuilder(labels_dest, writer=writer)
    if use_prepare:
        builder2.add_label("nuclear_masks", _make_label_image(), ((64, 64), np.uint32))
        _path, arrays = builder2.prepare()
        arrays["nuclear_masks/0"][:] = np.zeros((64, 64), dtype=np.uint32)
    else:
        builder2.write_label(
            "nuclear_masks", _make_label_image(), np.zeros((64, 64), dtype=np.uint32)
        )

    # Verify both labels are present
    labels_meta = json.loads((labels_dest / "zarr.json").read_bytes())
    assert set(labels_meta["attributes"]["ome"]["labels"]) == {
        "cell_masks",
        "nuclear_masks",
    }


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("overwrite", [False, True])
def test_labels_builder_duplicate_handling(
    tmp_path: Path, writer: ZarrWriter, overwrite: bool
) -> None:
    """Test duplicate label handling with/without overwrite."""
    labels_dest = tmp_path / "my_image.zarr" / "labels"

    # Write first label
    builder1 = LabelsBuilder(labels_dest, writer=writer)
    builder1.write_label(
        "cell_masks", _make_label_image(), np.zeros((64, 64), dtype=np.uint32)
    )

    # Try to write same label again
    builder2 = LabelsBuilder(labels_dest, writer=writer, overwrite=overwrite)
    if overwrite:
        # Should succeed and not duplicate
        builder2.write_label(
            "cell_masks", _make_label_image(), np.ones((64, 64), dtype=np.uint32)
        )
        labels_meta = json.loads((labels_dest / "zarr.json").read_bytes())
        assert labels_meta["attributes"]["ome"]["labels"] == ["cell_masks"]
    else:
        # Should raise error
        with pytest.raises(ValueError, match="already exists in the labels group"):
            builder2.write_label(
                "cell_masks", _make_label_image(), np.zeros((64, 64), dtype=np.uint32)
            )


# =============================================================================
# Extra attributes tests
# =============================================================================


@pytest.mark.parametrize("writer", WRITERS)
def test_write_image_extra_attributes(tmp_path: Path, writer: ZarrWriter) -> None:
    """Test that extra_attributes are written alongside ome in zarr.json."""
    dest = tmp_path / "extra_attrs.zarr"
    image = _make_image("test", {"y": 0.5, "x": 0.5})
    data = np.zeros((64, 64), dtype="uint16")
    extra = {"ist_metadata": {"affine_transform": [1, 0, 0, 1]}, "custom_key": 42}

    write_image(dest, image, data, extra_attributes=extra, writer=writer)

    zarr_json = json.loads((dest / "zarr.json").read_bytes())
    attrs = zarr_json["attributes"]
    assert "ome" in attrs
    assert attrs["ist_metadata"] == {"affine_transform": [1, 0, 0, 1]}
    assert attrs["custom_key"] == 42
    yaozarrs.validate_zarr_store(dest)


@pytest.mark.parametrize("writer", WRITERS)
def test_prepare_image_extra_attributes(tmp_path: Path, writer: ZarrWriter) -> None:
    """Test that prepare_image passes extra_attributes through."""
    dest = tmp_path / "extra_attrs_prepare.zarr"
    image = _make_image("test", {"y": 0.5, "x": 0.5})
    extra = {"experiment_id": "EXP-001"}

    prepare_image(
        dest,
        image,
        ((64, 64), "uint16"),
        extra_attributes=extra,
        writer=writer,
    )

    zarr_json = json.loads((dest / "zarr.json").read_bytes())
    assert zarr_json["attributes"]["experiment_id"] == "EXP-001"
    assert "ome" in zarr_json["attributes"]


@pytest.mark.parametrize("writer", WRITERS)
def test_extra_attributes_roundtrip(tmp_path: Path, writer: ZarrWriter) -> None:
    """Test that extra attributes survive a write -> read round trip."""
    dest = tmp_path / "roundtrip.zarr"
    image = _make_image("test", {"y": 0.5, "x": 0.5})
    data = np.zeros((64, 64), dtype="uint16")
    extra = {"custom": {"nested": True}, "version": "1.0"}

    write_image(dest, image, data, extra_attributes=extra, writer=writer)

    # Read back with open_group
    group = yaozarrs.open_group(dest)
    assert group.attrs["custom"] == {"nested": True}
    assert group.attrs["version"] == "1.0"
    assert "ome" in group.attrs

    # OME metadata still parses correctly
    ome = group.ome_metadata()
    assert ome is not None

    # Validate via OMEZarrGroupJSON model (tests OMEAttributes extra="allow")
    from yaozarrs.v05 import OMEZarrGroupJSON

    zarr_json = json.loads((dest / "zarr.json").read_bytes())
    parsed = OMEZarrGroupJSON.model_validate(zarr_json)
    dumped = parsed.model_dump(mode="json", exclude_none=True)
    assert dumped["attributes"]["custom"] == {"nested": True}
    assert dumped["attributes"]["version"] == "1.0"


@pytest.mark.parametrize("writer", WRITERS)
def test_write_bioformats2raw_extra_attributes(
    tmp_path: Path, writer: ZarrWriter
) -> None:
    """Test that extra_attributes work with write_bioformats2raw."""
    dest = tmp_path / "bf2raw_extra.zarr"
    image = _make_image("series0", {"y": 0.5, "x": 0.5})
    extra = {"project": "merfish"}

    write_bioformats2raw(
        dest,
        {"0": (image, np.zeros((32, 32), dtype="uint16"))},
        extra_attributes=extra,
        writer=writer,
    )

    zarr_json = json.loads((dest / "zarr.json").read_bytes())
    assert zarr_json["attributes"]["project"] == "merfish"
    assert "ome" in zarr_json["attributes"]


@pytest.mark.parametrize("writer", WRITERS)
def test_write_plate_extra_attributes(tmp_path: Path, writer: ZarrWriter) -> None:
    """Test that extra_attributes work with write_plate."""
    dest = tmp_path / "plate_extra.zarr"
    plate, images = _make_plate(n_rows=1, n_cols=1)
    extra = {"experiment": "spatial_transcriptomics"}

    write_plate(
        dest,
        images,
        plate=plate,
        extra_attributes=extra,
        writer=writer,
    )

    zarr_json = json.loads((dest / "zarr.json").read_bytes())
    assert zarr_json["attributes"]["experiment"] == "spatial_transcriptomics"
    assert "ome" in zarr_json["attributes"]


# =============================================================================
# Doctests
# =============================================================================

finder = doctest.DocTestFinder()


@pytest.mark.skipif("zarr" not in WRITERS, reason="zarr writer not available")
@pytest.mark.parametrize(
    "case",
    [test for test in finder.find(_write) if test.examples],
    ids=lambda t: t.name.split(".")[-1],
)
def test_write_doctests_parametrized(
    tmp_path: Path,
    case: doctest.DocTest,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    runner = doctest.DocTestRunner(
        optionflags=doctest.ELLIPSIS | doctest.REPORTING_FLAGS
    )

    monkeypatch.chdir(tmp_path)
    runner.run(case)
    if runner.failures > 0:
        captured = capsys.readouterr().out.split("******************")[-1]
        pytest.fail(f"Doctest {case.name} failed:\n\n{captured}")

    for result in tmp_path.glob("*.zarr"):
        if result.is_dir() and (result / "zarr.json").exists():
            yaozarrs.validate_zarr_store(result)
