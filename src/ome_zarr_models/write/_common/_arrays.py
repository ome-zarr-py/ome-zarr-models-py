"""Array creation and writing backends (zarr-python, tensorstore, or custom)."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import itertools
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from contextlib import AbstractContextManager
    from typing import Literal, TypeAlias

    import dask.array as da
    import tensorstore
    import zarr
    from numpy.typing import DTypeLike

    from ._groups import _RemotePath

    WriterName = Literal["zarr", "tensorstore", "auto"]
    """The name of a built-in array backend.

    ("auto": tensorstore, if installed, else zarr-python, but always zarr-python for a
    remote destination.)
    """
    ZarrWriter: TypeAlias = WriterName | "CreateArrayFunc"
    """A built-in array backend, by name, or a custom array-creating function."""
    CompressionName = Literal["blosc-zstd", "blosc-lz4", "zstd", "none"]
    """The compression codec for the arrays."""
    AnyZarrArray: TypeAlias = zarr.Array | tensorstore.TensorStore
    """An array created by one of the built-in backends."""
    ShapeLike: TypeAlias = tuple[int, ...]
    """The shape of an array."""

    # Actual data arrays - for write functions
    ArrayLike: TypeAlias = Any
    """Array data: a numpy array, dask array, or anything with `shape` and `dtype`."""
    ArrayOrPyramid: TypeAlias = ArrayLike | Sequence[ArrayLike]
    """One array, or a sequence of arrays (one per dataset/resolution level)."""

    # Shape/dtype specification only (no data) - for prepare/add functions
    ShapeAndDType: TypeAlias = tuple[ShapeLike, DTypeLike]
    """A tuple of (shape, dtype) describing an array."""
    ShapeAndDTypeOrPyramid: TypeAlias = ShapeAndDType | Sequence[ShapeAndDType]
    """One (shape, dtype) tuple, or a sequence of them (one per dataset)."""


@runtime_checkable
class CreateArrayFunc(Protocol):
    """Protocol for custom array creation functions.

    This is the type signature for functions that can be passed as the `writer`
    parameter to many functions in this module.  Use this if you'd like to completely
    customize how arrays are created, e.g., using a different backend, or custom
    storage options.  See `_create_array_zarr` and `_create_array_tensorstore` for
    (our internal) reference implementations.
    """

    def __call__(
        self,
        path: Path | str,
        shape: tuple[int, ...],
        dtype: Any,
        chunks: tuple[int, ...],
        *,
        shards: tuple[int, ...] | None,  # = None,
        overwrite: bool,  # = False,
        compression: CompressionName,  # = "blosc-zstd",
        dimension_names: list[str] | None,  # = None,
    ) -> Any:
        """Create array structure without writing data.

        Parameters
        ----------
        path : Path | str
            Local path, or URI of a remote destination (e.g. `s3://...`).
        shape : tuple[int, ...]
            Array shape
        dtype : DTypeLike
            Data type
        chunks : tuple[int, ...]
            Chunk shape (already resolved by yaozarrs)
        shards : tuple[int, ...] | None
            Shard shape for Zarr v3 sharding, or None
        dimension_names : list[str] | None
            Names for each dimension
        overwrite : bool
            Whether to overwrite existing array
        compression : "blosc-zstd" | "blosc-lz4" | "zstd" | "none"
            Compression codec to use

        Returns
        -------
        Any
            Array object that supports numpy-style indexing for writing
            (e.g., `zarr.Array` or `tensorstore.TensorStore`).  Other arrays are
            written with a single `array[:] = data`, computing dask data in memory.
        """
        ...


# TODO: I suspect there are better chunk calculation algorithms in the backends.
def _resolve_chunks(
    shape: tuple[int, ...],
    dtype: Any,
    chunk_shape: tuple[int, ...] | Literal["auto"] | None,
) -> tuple[int, ...]:
    """Resolve chunk shape based on user input."""
    if chunk_shape == "auto":
        # FIXME: numpy is not listed in any of our extras...
        # this is a big assumption, and could be avoided by writing our own itemsize()
        import numpy as np

        # Convert to np.dtype to ensure we have itemsize (handles types like np.uint16)
        dtype = np.dtype(dtype)
        return _calculate_auto_chunks(shape, dtype.itemsize)
    elif chunk_shape is None:
        return shape
    else:
        # Clamp to array shape
        return tuple(min(c, s) for c, s in zip(chunk_shape, shape, strict=False))


def _calculate_auto_chunks(
    shape: tuple[int, ...],
    dtype_itemsize: int,
    target_mb: int = 4,
) -> tuple[int, ...]:
    """Calculate chunk shape targeting approximately target_mb chunk size.

    Strategy:
    - Set non-spatial dims (T, C) to 1 for efficient single-plane access
    - Iteratively halve largest spatial dimension until under target size
    """
    target_elements = (target_mb * 1024 * 1024) // dtype_itemsize
    # (the last 3 dims, or all if fewer, are taken to be spatial)
    n_non_spatial = max(0, len(shape) - 3)
    spatial = list(shape[n_non_spatial:])
    while math.prod(spatial) > target_elements and max(spatial) > 1:
        i = spatial.index(max(spatial))
        spatial[i] = max(1, spatial[i] // 2)
    return (1,) * n_non_spatial + tuple(spatial)


# ######################## Array Creation Functions #############################


def _create_array_zarr(
    path: Path | str,
    shape: tuple[int, ...],
    dtype: Any,
    chunks: tuple[int, ...],
    *,
    shards: tuple[int, ...] | None,
    dimension_names: list[str] | None,
    overwrite: bool,
    compression: CompressionName,
    storage_options: dict[str, Any] | None = None,
) -> Any:
    """Create zarr array structure using zarr-python, return array object."""
    import zarr
    from zarr.codecs import BloscCodec, BytesCodec, ZstdCodec
    from zarr.storage import FsspecStore

    serializer = BytesCodec(endian="little")
    if compression == "blosc-zstd":
        compressors = (BloscCodec(cname="zstd", clevel=3, shuffle="shuffle"),)
    elif compression == "blosc-lz4":
        compressors = (BloscCodec(cname="lz4", clevel=5, shuffle="shuffle"),)
    elif compression == "zstd":
        compressors = (ZstdCodec(level=3),)
    elif compression == "none":
        compressors = ()
    else:
        raise ValueError(f"Unknown compression: {compression}")

    store = (
        FsspecStore.from_url(str(path), storage_options=storage_options)
        if storage_options
        else str(path)
    )
    return zarr.create_array(
        store,
        shape=shape,
        chunks=chunks,
        shards=shards,
        dtype=dtype,
        dimension_names=dimension_names,
        zarr_format=3,
        overwrite=overwrite,
        serializer=serializer,
        compressors=compressors,
    )


def _create_array_tensorstore(
    path: Path | str,
    shape: tuple[int, ...],
    dtype: Any,
    chunks: tuple[int, ...],
    *,
    shards: tuple[int, ...] | None,
    dimension_names: list[str] | None,
    overwrite: bool,
    compression: CompressionName,
) -> Any:
    """Create zarr array using tensorstore, return store object."""
    import tensorstore as ts

    if compression == "blosc-zstd":
        chunk_codecs = [
            {"name": "blosc", "configuration": {"cname": "zstd", "clevel": 3}}
        ]
    elif compression == "blosc-lz4":
        chunk_codecs = [
            {"name": "blosc", "configuration": {"cname": "lz4", "clevel": 5}}
        ]
    elif compression == "zstd":
        chunk_codecs = [{"name": "zstd", "configuration": {"level": 3}}]
    elif compression == "none":
        chunk_codecs = []
    else:
        raise ValueError(f"Unknown compression: {compression}")

    codecs = chunk_codecs
    chunk_layout = {"chunk": {"shape": list(chunks)}}
    if shards is not None:
        codecs = [
            {
                "name": "sharding_indexed",
                "configuration": {"chunk_shape": list(chunks), "codecs": chunk_codecs},
            }
        ]
        chunk_layout = {"write_chunk": {"shape": list(shards)}}

    domain: dict = {"shape": list(shape)}
    if dimension_names:
        domain["labels"] = dimension_names

    # Get dtype string - handle both np.dtype objects and type classes
    try:
        dtype_str = dtype.name  # np.dtype object
    except AttributeError:
        dtype_str = str(dtype)  # fallback

    if "://" in str(path):
        from fsspec import get_mapper

        from yaozarrs._zarr import _fsmap_to_tensorstore_kvstore

        kvstore = _fsmap_to_tensorstore_kvstore(get_mapper(str(path)))
    else:
        kvstore = {"driver": "file", "path": str(path)}

    spec = {
        "driver": "zarr3",
        "kvstore": kvstore,
        "schema": {
            "dtype": dtype_str,
            "domain": domain,
            "chunk_layout": chunk_layout,
            "codec": {"driver": "zarr3", "codecs": codecs},
        },
        "create": True,
        "delete_existing": overwrite,
    }
    return ts.open(spec).result()


def _resolve_writer(writer: ZarrWriter, path: Path | _RemotePath) -> ZarrWriter:
    """The writer to use at `path` (raising before anything is written, if none can).

    Remote destinations default to zarr-python: tensorstore only writes to s3 or gcs,
    and can't take `storage_options`.
    """
    if isinstance(path, Path):
        return writer

    if writer == "auto":
        try:
            return _get_create_func("zarr")
        except ImportError as e:
            if importlib.util.find_spec("tensorstore") and not _tensorstore_error(path):
                raise ImportError(f"{e}  (Or pass writer='tensorstore'.)") from e
            raise
    if writer == "tensorstore" and (error := _tensorstore_error(path)):
        raise ValueError(error)
    return writer


def _tensorstore_error(path: _RemotePath) -> str | None:
    """Why the tensorstore writer can't write to `path` (None, if it can)."""
    if str(path).split("://", 1)[0] not in ("s3", "s3a", "gs", "gcs"):
        return f"TensorStore cannot write to {path}"
    if path.storage_options:
        return (
            "The tensorstore writer does not support storage_options: "
            "use writer='zarr'."
        )
    return None


def _align_dask_chunks(data: da.Array, unit: tuple[int, ...]) -> da.Array:
    """Rechunk axes whose dask chunk boundaries don't fall on `unit` boundaries."""
    new_chunks: list[int | tuple[int, ...]] = []
    for chunks, size in zip(data.chunks, unit, strict=False):
        bounds = itertools.accumulate(chunks[:-1])
        new_chunks.append(chunks if all(b % size == 0 for b in bounds) else size)
    if tuple(new_chunks) == data.chunks:
        return data
    return data.rechunk(tuple(new_chunks))


def _is_loaded_instance(obj: Any, module: str, cls: str) -> bool:
    """Return whether `obj` is a `module.cls`, without importing `module`."""
    mod = sys.modules.get(module)
    return mod is not None and isinstance(obj, getattr(mod, cls))


class _TensorStoreTarget:
    """A `da.store` target that writes each block to a tensorstore array."""

    def __init__(self, array: Any) -> None:
        self._array = array

    def __setitem__(self, key: Any, value: Any) -> None:
        self._array[key].write(value).result()


def _progress(progress: bool) -> AbstractContextManager[Any]:
    """A dask progress bar, if `progress`, else a context that does nothing."""
    if progress:
        from dask.diagnostics.progress import ProgressBar

        return ProgressBar()
    return nullcontext()


def _write_to_arrays(
    arrays: Iterable[Any], data: Sequence[ArrayLike], *, progress: bool
) -> None:
    """Write each of `data` to its already-created array (zarr, tensorstore, custom).

    Dask data is stored all at once, so that levels computed from the same source
    (e.g. a pyramid) compute it once, rather than once per level.
    """
    sources: list[da.Array] = []
    targets: list[Any] = []
    for array, values in zip(arrays, data, strict=True):
        if "dask" in sys.modules and hasattr(values, "compute"):
            # With lock=False, dask chunks must not split a write unit (shard, else
            # chunk): concurrent read-modify-writes of the same unit would race, and
            # the last writer wins (losing data).
            if _is_loaded_instance(array, "zarr", "Array"):
                write_unit = getattr(array, "shards", None) or array.chunks
                sources.append(_align_dask_chunks(values, write_unit))
                targets.append(array)
                continue
            if _is_loaded_instance(array, "tensorstore", "TensorStore"):
                # (block by block, rather than computing the whole array first)
                write_unit = tuple(array.chunk_layout.write_chunk.shape)
                sources.append(_align_dask_chunks(values, write_unit))
                targets.append(_TensorStoreTarget(array))
                continue
            # The write unit of any other array is unknown (custom arrays may not
            # even expose one), so concurrent chunk writes could lose data.
            with _progress(progress):
                values = values.compute()

        if _is_loaded_instance(array, "tensorstore", "TensorStore"):
            array[:].write(values).result()
        else:
            array[:] = values

    if sources:
        import dask.array as da

        with _progress(progress):
            da.store(sources, targets, lock=False)  # ty: ignore[invalid-argument-type]


# ######################## Array Writing Functions #############################


def _get_create_func(writer: str | CreateArrayFunc) -> CreateArrayFunc:
    if isinstance(writer, CreateArrayFunc):
        return writer

    if writer == "auto":
        for candidate in ["tensorstore", "zarr"]:
            try:
                return _get_create_func(candidate)
            except ImportError:
                continue
        raise ImportError(
            "No suitable writer found for OME-Zarr writing. "
            "Please install either yaozarrs[write-zarr] or yaozarrs[write-tensorstore]"
        )

    if writer == "tensorstore":
        if not importlib.util.find_spec("tensorstore"):
            raise ImportError(
                "tensorstore is required for the 'tensorstore' writer. "
                "Please pip install with yaozarrs[write-tensorstore]"
            )
        return _create_array_tensorstore

    if writer == "zarr":
        if not importlib.util.find_spec("zarr"):
            raise ImportError(
                "zarr-python is required for the 'zarr' writer. "
                "Please pip install with yaozarrs[write-zarr]"
            )
        zarr_version_str = importlib.metadata.version("zarr")
        if int(zarr_version_str.split(".")[0]) < 3:
            raise ImportError(
                f"zarr v3 or higher is required for OME-Zarr writing, "
                f"but zarr v{zarr_version_str} is installed. "
                "Please upgrade zarr to v3 or higher."
            )
        return _create_array_zarr

    raise ValueError(
        f"Unknown writer option: {writer}.  "
        "Must be 'zarr', 'tensorstore', 'auto', or a custom function."
    )
