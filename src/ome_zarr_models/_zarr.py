"""Minimal zarr v2/v3 support for reading metadata and structure.

Allows avoiding a full dependency on zarr-python
(which pins strictly, and has a much larger API surface).

This implementation matches zarr-python's behavior: a zarr group expects
all children to be the same zarr_format version. Mixed v2/v3 hierarchies
are not supported.

Array data access is only supported via conversion to tensorstore or zarr-python.

Stores are plain `Mapping[str, bytes]` objects, keyed by paths like `"0/zarr.json"`.
fsspec is only required to open a store from a URI.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
from collections.abc import Iterator, Mapping
from contextlib import suppress
from pathlib import Path
from types import MappingProxyType, NoneType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Literal,
    TypeAlias,
    overload,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from ome_zarr_models import v04, v05, v06
from ome_zarr_models._base import type_adapter
from ome_zarr_models.v04._zarr_json import _discriminate_ome_v04_metadata
from ome_zarr_models.v06._version import VERSIONS as V06_VERSIONS

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterable
    from typing import Self, TypeVar

    import rich.tree
    import tensorstore
    import zarr
    from fsspec import FSMap
    from zarr.abc.store import Store

    _T = TypeVar("_T")

__all__ = ["ZarrArray", "ZarrGroup", "ZarrMetadata", "open_group"]


class ZGroupV2(BaseModel):
    """Metadata for a zarr group, version 2.

    .zgroup file
    """

    zarr_format: Literal[2]


class ZArrayV2(BaseModel):
    """Metadata for a zarr array, version 2.

    .zarray file
    """

    zarr_format: Literal[2]
    shape: list[int]
    chunks: list[int]
    dtype: str | list
    compressor: dict | None
    fill_value: int | float | str | None
    order: Literal["C", "F"]
    filters: list[dict] | None
    dimension_separator: str | None = None


class ZarrJsonArrayV3(BaseModel):
    """Metadata for a zarr array, version 3.

    zarr.json file for an array
    """

    zarr_format: Literal[3]
    node_type: Literal["array"]
    shape: list[int]
    data_type: str | list
    chunk_grid: dict
    chunk_key_encoding: dict
    fill_value: int | float | str | None
    codecs: list[dict] | None

    storage_transformers: list[dict] | None = None
    dimension_names: list[str] | None = None
    attributes: dict = Field(default_factory=dict)


class ZarrJsonGroupV3(BaseModel):
    """Metadata for a zarr group, version 3.

    zarr.json file for a group
    """

    zarr_format: Literal[3]
    node_type: Literal["group"]
    attributes: dict = Field(default_factory=dict)


# Union of all possible zarr.json structures
ZarrJson: TypeAlias = Annotated[
    ZarrJsonArrayV3 | ZarrJsonGroupV3, Field(discriminator="node_type")
]

AnyOMEMetadata: TypeAlias = v04.OMEZarrGroupJSON | v05.OMEMetadata


class OMEAttributesV5(BaseModel):
    """The attributes field of a zarr.json document that usually appears nested."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="allow")

    ome: v05.OMEMetadata


class OMEZarrJSON(BaseModel):
    """A zarr.json document found in any ome-zarr group."""

    zarr_format: Literal[3] = 3
    node_type: Literal["group"] = "group"
    attributes: OMEAttributesV5


# -------------------  Metadata Loading  -------------------


class ZarrMetadata(BaseModel):
    """Metadata from a zarr metadata file.

    We don't differentiate between v2 and v3 here - both are loaded into this
    common format.  Extra fields may be present depending on the zarr version
    and node type, use `getattr()` or `model_dump()` to access them.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="allow", frozen=True)

    zarr_format: Literal[2, 3]
    node_type: Literal["group", "array"]
    attributes: dict[str, Any] = Field(default_factory=dict)
    shape: tuple[int, ...] | None = None
    data_type: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _fix_inputs(cls, val: Any) -> Any:
        """Fix up input dictionary before validation."""
        # cast v2 "dtype" to "data_type"
        if isinstance(val, dict):
            if "dtype" in val and "data_type" not in val:
                val["data_type"] = val.pop("dtype")
        return val

    def ome_metadata(
        self, *, version: str | None = None, strict: bool | None = None
    ) -> v06.OMEMetadata | v05.OMEMetadata | v04.OMEZarrGroupJSON | None:
        """Return the OME metadata if present in attributes, else None."""
        attrs = self.attributes
        version = version or self._guess_ome_version()
        if version in (*V06_VERSIONS, "0.5") and "ome" not in attrs:
            return None
        if version in V06_VERSIONS:
            return type_adapter(v06.OMEMetadata).validate_python(
                attrs["ome"], strict=strict
            )
        elif version == "0.5":
            return type_adapter(v05.OMEMetadata).validate_python(
                attrs["ome"], strict=strict
            )
        elif version == "0.4":
            if _discriminate_ome_v04_metadata(attrs) is None:
                return None  # none of the keys that identify v0.4 OME metadata
            return type_adapter(v04.OMEZarrGroupJSON).validate_python(
                attrs, strict=strict
            )
        elif version:
            raise ValueError(f"Unsupported OME-Zarr version: {version}")
        elif "bioformats2raw.layout" in attrs:
            # this is the most annoying case... something like
            # {'bioformats2raw.layout': 3} in ome zarr v0.4 ... there's no way
            # to determine version for sure without traversing the tree.
            # so we just try to fallback to v4 if no version has been specified/parsed.
            with suppress(ValidationError):
                return type_adapter(v04.Bf2Raw).validate_python(attrs, strict=strict)
        return None

    def _guess_ome_version(self) -> str | None:
        attrs = self.attributes
        if isinstance(ome := attrs.get("ome"), Mapping) and "version" in ome:
            return ome["version"]
        # TODO: this is probably flaky
        # metadata outside of "ome" means v0.4 (zarr v2), where version is only a SHOULD
        default = "0.4" if self.zarr_format == 2 else None
        if "multiscales" in attrs:
            ms = attrs["multiscales"]
            ms0 = ms[0] if isinstance(ms, list) and ms else None
            return ms0.get("version", default) if isinstance(ms0, Mapping) else default
        for possible_key in ["plate", "well", "labels", "series"]:
            if possible_key in attrs:
                if isinstance(val := attrs[possible_key], Mapping) and "version" in val:
                    return val["version"]
                return attrs.get("version", default)

        return None


def _load_zarr_json(prefix: str, mapper: Mapping[str, bytes]) -> ZarrMetadata | None:
    """Load and parse zarr v3 metadata (zarr.json)."""
    if json_data := mapper.get(f"{prefix}zarr.json".lstrip("/")):
        return ZarrMetadata.model_validate_json(json_data)
    return None


def _load_zgroup(prefix: str, mapper: Mapping[str, bytes]) -> ZarrMetadata | None:
    """Load and parse zarr v2 group metadata (.zgroup)."""
    zgroup_data = mapper.get(f"{prefix}.zgroup".lstrip("/"))
    if zgroup_data is not None:
        z_group_meta = json.loads(zgroup_data.decode("utf-8"))
        attrs_data = mapper.get(f"{prefix}.zattrs".lstrip("/"))
        attrs = json.loads(attrs_data.decode("utf-8")) if attrs_data else {}
        meta = {**z_group_meta, "node_type": "group", "attributes": attrs}
        return ZarrMetadata.model_validate(meta)
    return None


def _load_zarray(prefix: str, mapper: Mapping[str, bytes]) -> ZarrMetadata | None:
    """Load and parse zarr v2 array metadata (.zarray)."""
    zarray_data = mapper.get(f"{prefix}.zarray".lstrip("/"))
    if zarray_data is not None:
        zarray_meta = json.loads(zarray_data.decode("utf-8"))
        attrs_data = mapper.get(f"{prefix}.zattrs".lstrip("/"))
        attrs = json.loads(attrs_data.decode("utf-8")) if attrs_data else {}
        meta = {**zarray_meta, "node_type": "array", "attributes": attrs}
        return ZarrMetadata.model_validate(meta)
    return None


def _load_attrs(
    prefix: str, mapper: Mapping[str, bytes], zarr_format: int
) -> dict[str, Any] | None:
    """Load just the attributes from a zarr node without full metadata parsing.

    This is a lightweight function for walking up the tree to find inherited
    OME version information.
    """
    if zarr_format >= 3:
        if json_data := mapper.get(f"{prefix}zarr.json".lstrip("/")):
            data = json.loads(json_data.decode("utf-8"))
            return data.get("attributes", {})
    else:
        if attrs_data := mapper.get(f"{prefix}.zattrs".lstrip("/")):
            return json.loads(attrs_data.decode("utf-8"))
    return None


def _load_zarr_metadata(mapper: Mapping[str, bytes], path: str = "") -> ZarrMetadata:
    """Load and parse zarr metadata (v2 or v3).

    First checks for v3 (zarr.json), then v2 (.zgroup or .zarray).  Note that `path`
    does *not* include the name of the metadata file itself (e.g. "zarr.json"), but
    should include any path within the zarr store.

    Parameters
    ----------
    path : str
        The path path within the zarr store (may be empty).
    mapper : Mapping[str, bytes]
        The mapper for the zarr store.

    Returns
    -------
    ZarrMetadata
        The parsed zarr metadata.

    Raises
    ------
    FileNotFoundError
        If no zarr metadata is found at the specified prefix.
    ValidationError
        If the metadata is invalid or inconsistent.
    """
    prefix = f"{path}/" if path else ""

    # Try v3 first (zarr.json)
    if (meta := _load_zarr_json(prefix, mapper)) is not None:
        return meta

    # Try v2 (.zgroup or .zarray)
    if (meta := _load_zgroup(prefix, mapper)) is not None:
        return meta

    if (meta := _load_zarray(prefix, mapper)) is not None:
        return meta

    where = f"{_store_name(mapper)}/{path}".rstrip("/")
    raise FileNotFoundError(
        f"No zarr metadata found at {where!r} (tried zarr.json, .zgroup, .zarray)"
    )


def _store_name(mapper: Mapping[str, bytes]) -> str:
    """Return the URI of a store mapping, or a name like `"<dict>"` if it has none."""
    _mapper: Any = getattr(mapper, "_mapper", mapper)  # (unwrap a _CachedMapper)
    if hasattr(_mapper, "root") and hasattr(_mapper, "fs"):
        return _mapper.fs.unstrip_protocol(_mapper.root)
    if isinstance(_mapper, _ZarrPythonStore):  # (name the user's store)
        _mapper = _mapper.store
    return f"<{type(_mapper).__name__}>"


# ---------------------------------------------------


# the metadata documents of a zarr v2 node
_V2_DOCUMENTS = (".zgroup", ".zarray", ".zattrs")


def _local_root(mapper: Mapping[str, bytes]) -> str | None:
    """Return the directory of a store on the local filesystem (an FSMap), else None."""
    protocol = getattr(getattr(mapper, "fs", None), "protocol", None)
    protocols = (protocol,) if isinstance(protocol, str) else protocol or ()
    root = getattr(mapper, "root", None)
    return root if "file" in protocols and isinstance(root, str) else None


class _CachedMapper(Mapping[str, bytes]):
    """Caching wrapper for a store mapping that caches metadata file reads.

    fsspec does NOT cache individual file reads - it only caches directory
    listings and maintains HTTP connection pools. Since zarr validation
    requires reading thousands of small metadata files, we add an application-
    level cache here.

    This cache is unbounded since zarr metadata files are:
    - Small (typically < 10KB each)
    - Immutable (don't change during validation)
    - Limited in number (even large plates have ~10K metadata files)

    For HTTPS stores, this cache works with fsspec's async batch fetching
    via getitems(), which uses aiohttp to fetch up to 1280 files concurrently.
    """

    def __init__(self, mapper: Mapping[str, bytes]) -> None:
        self._mapper = mapper
        self._cache: dict[str, bytes | Exception | None] = {}
        self._local_root = _local_root(mapper)
        # (whether many keys can be fetched in one call, e.g. concurrently over http)
        self._batched: bool = self._local_root is None and hasattr(mapper, "getitems")

    def _fetch(self, key: str) -> bytes | None:
        """Read `key` from the mapper (None if it's missing).

        Local files are read directly: fsspec's overhead per file is larger than
        reading a small metadata file.
        """
        if self._local_root is None:
            return self._mapper.get(key)
        try:
            with open(f"{self._local_root}/{key}", "rb", buffering=0) as f:
                return f.read()
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            return None  # (FSMap's `missing_exceptions`: other errors are raised)

    @overload
    def get(self, key: str, /) -> bytes | None: ...
    @overload
    def get(self, key: str, /, default: bytes) -> bytes: ...
    @overload
    def get(self, key: str, /, default: _T) -> bytes | _T: ...
    def get(  # ty: ignore[invalid-method-override]
        self, key: str, default: _T | None = None
    ) -> bytes | _T | None:
        """Get a value from the mapper with caching."""
        # (cache what the mapper holds, never the caller's `default`)
        val = self._lookup(key)
        if val is None or isinstance(val, Exception):
            return default
        return val

    def __contains__(self, key: object) -> bool:
        """Check if a key exists in the mapper."""
        if not isinstance(key, str):
            return False
        return not isinstance(self._lookup(key), (Exception, NoneType))

    def _lookup(self, key: str) -> bytes | Exception | None:
        """Return the cached value of `key`, fetching it first if need be."""
        if key not in self._cache:
            prefix, sep, name = key.rpartition("/")
            if self._batched and name in _V2_DOCUMENTS:
                # (a zarr v2 node's documents are read together: one round trip)
                docs = (f"{prefix}{sep}{d}" for d in _V2_DOCUMENTS)
                self._fetch_batch([doc for doc in docs if doc not in self._cache])
            if key not in self._cache:
                self._cache[key] = self._fetch(key)
        return self._cache[key]

    def _fetch_batch(self, keys: list[str]) -> None:
        """Fetch `keys` in one call to the mapper, caching those found or missing.

        fsspec normalizes genuine "missing key" errors to KeyError; anything else
        (timeout, connection reset, throttling, etc.) is a transient failure, not a
        "not found": those keys aren't cached, so that they're fetched again alone.
        """
        results = {}
        # use on_error='return' to get all results including missing keys, which
        # will be stored as exceptions (usually KeyErrors)
        with suppress(Exception):  # (if it fails outright, nothing is cached)
            results = self._mapper.getitems(keys, on_error="return")
        for key in keys:
            if key not in results:
                continue
            val = results[key]
            if not isinstance(val, Exception) or isinstance(val, KeyError):
                self._cache[key] = val

    def getitems(self, keys: list[str], on_error: str = "omit") -> dict[str, bytes]:
        """Batch fetch multiple items and cache them.

        This is a performance optimization for remote stores that support
        batch fetching via the getitems method.

        Parameters
        ----------
        keys : list[str]
            List of keys to fetch from the mapper.
        on_error : {'omit', 'raise'}, default='omit'
            How to handle missing keys:
            - 'omit': Skip missing keys, return only found items
            - 'raise': Raise exception for missing keys

        Returns
        -------
        dict[str, bytes]
            Dictionary mapping keys to their byte content.
            Keys that don't exist are omitted from the result.
        """
        # Check which keys are not yet cached
        uncached_keys = [k for k in keys if k not in self._cache]

        # Fetch uncached keys in batch using FSMap.getitems()
        # For HTTPS, this uses async aiohttp with concurrency up to 1280 requests
        # (stores that can't batch, e.g. local files, are read one key at a time)
        if self._batched and uncached_keys:
            self._fetch_batch(uncached_keys)
        # (and the keys the batch didn't get, one by one)
        for key in uncached_keys:
            if key not in self._cache:
                try:
                    self._cache[key] = self._fetch(key)
                except Exception:
                    if on_error == "raise":
                        raise
                    self._cache[key] = None

        # Return cached results (only keys with non-None values)
        result: dict[str, bytes] = {}
        for key in keys:
            val = self._cache.get(key)
            if val is not None and not isinstance(val, Exception):
                result[key] = val
        return result

    def list_dir(self, prefix: str) -> list[str]:
        """Return the names of the keys and prefixes directly under `prefix`.

        Empty if the store can't be listed: http and cloud stores (too slow), and
        plain mappings.
        """
        mapper = self._mapper
        if (fs := getattr(mapper, "fs", None)) is not None:
            protocol = getattr(fs, "protocol", "")
            protocols = [protocol] if isinstance(protocol, str) else list(protocol)
            if any(p in ("http", "https", "s3", "gs", "az") for p in protocols):
                return []
        try:
            if isinstance(mapper, _ZarrPythonStore):  # (list through the store itself)
                return mapper.list_dir(prefix)
            if fs is not None:
                root = getattr(mapper, "root", "")
                entries = fs.ls(f"{root}/{prefix}" if prefix else root, detail=False)
                return [entry.rstrip("/").rsplit("/", 1)[-1] for entry in entries]
        except Exception:
            return []
        return []

    def __iter__(self) -> Iterator[str]:
        """Delegate iteration to underlying mapper."""
        return iter(self._mapper)

    def __len__(self) -> int:
        """Delegate len to underlying mapper."""
        return len(self._mapper)

    def __getitem__(self, key: str) -> bytes:
        """Get item from mapper (required by Mapping protocol)."""
        result = self.get(key)
        if result is None:
            raise KeyError(key)
        return result

    def __getattr__(self, name: str) -> Any:
        """Delegate all other public attributes to the underlying mapper."""
        # Private and dunder names are never forwarded. `_mapper` may not be set yet
        # (e.g. during unpickling), and protocol hooks like `__setstate__` or
        # `__deepcopy__` must not resolve to the wrapped mapper's.
        if name.startswith("_"):
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}",
                name=name,
                obj=self,
            )
        return getattr(self._mapper, name)

    def __reduce__(self) -> tuple[type[Self], tuple[Mapping[str, bytes]]]:
        # don't pickle/copy the cache: it's shared by every node in the hierarchy
        return (type(self), (self._mapper,))


class ZarrNode:
    """Base class for zarr nodes ([ome_zarr_models.ZarrGroup][] and [ome_zarr_models._zarr.ZarrArray][]).

    This is a minimal implementation that provides access to metadata and hierarchy
    traversal without requiring a full zarr-python dependency.  You cannot read array
    data directly without depending on zarr-python or tensorstore, but you can navigate
    the tree and read metadata.
    """  # noqa: E501

    __slots__ = ("_metadata", "_path", "_store")

    def __init__(
        self,
        store: Mapping[str, bytes],
        path: str = "",
        meta: ZarrMetadata | None = None,
    ) -> None:
        """Initialize a zarr node.

        Parameters
        ----------
        store : Mapping[str, bytes]
            The mapping for the zarr store (e.g. an FSMap, or a dict).  Anything other
            than a _CachedMapper will be wrapped in one, for performance.
        path : str
            The path to this node within the zarr store (relative to the store root).
        meta : dict[str, Any] | ZarrMetadata | None
            Optional pre-loaded metadata dictionary. If not provided, it will be
            loaded from the store.
        """
        # Ensure we have a cached mapper for performance
        if not isinstance(store, _CachedMapper):
            store = _CachedMapper(store)

        self._store = store
        self._path = str(path).rstrip("/")
        if meta is None:
            self._metadata = _load_zarr_metadata(self._store, self._path)
        elif isinstance(meta, ZarrMetadata):
            if meta.node_type != self.node_type():  # pragma: no cover
                raise ValueError(
                    f"Metadata node_type '{meta.node_type}' does not match "
                    f"expected '{self.node_type()}'"
                )
            self._metadata = meta
        else:  # pragma: no cover
            raise ValueError("meta must be a ZarrMetadata instance or None")

    @property
    def attrs(self) -> Mapping[str, Any]:
        """Return attributes as a read-only mapping."""
        return MappingProxyType(self._metadata.attributes)

    @property
    def path(self) -> str:
        """Return the path of this node relative to the store root."""
        return self._path

    @property
    def metadata(self) -> ZarrMetadata:
        """Return the parsed zarr metadata."""
        return self._metadata

    @property
    def store(self) -> Mapping[str, bytes]:
        """Return the underlying store mapping (read-only)."""
        return MappingProxyType(self._store)

    def _has_uri(self) -> bool:
        """Return True if the store is backed by a filesystem (i.e. an FSMap)."""
        mapper = self._store._mapper
        return hasattr(mapper, "root") and hasattr(mapper, "fs")

    def _full_path(self) -> tuple[FSMap, str, str]:
        """Return (fsmap, full_path, protocol) for this node."""
        if not self._has_uri():
            raise TypeError(f"{self!r} is not backed by a filesystem: it has no URI.")

        mapper: FSMap = self._store._mapper  # ty: ignore[invalid-assignment]
        if self._path:
            full_path = f"{mapper.root.rstrip('/')}/{self._path}"
        else:
            full_path = mapper.root

        protocol = mapper.fs.protocol
        if isinstance(protocol, tuple):
            protocol = protocol[0]
        return mapper, full_path, protocol

    def to_zarr_python(self) -> zarr.Array | zarr.Group:
        """Convert to a zarr-python Array or Group object.

        !!!important
            Requires `zarr-python` to be installed.
        """
        try:
            import zarr
        except ImportError as e:
            raise ImportError("zarr package is required for to_zarr_python()") from e

        if isinstance(store := self._store._mapper, _ZarrPythonStore):
            # (opened from a zarr-python store: reopen that same store)
            return zarr.open(store=store.store, path=self._path, mode="r")

        mapper, full_path, protocol = self._full_path()
        # zarr's URI parsing doesn't round-trip percent-encoded characters
        # (e.g. spaces), so for local stores hand it the raw path directly.
        if protocol in ("file", "local"):
            return zarr.open(full_path, mode="r")
        # (with the store's fsspec options, if any: zarr rejects {} for memory://)
        options = mapper.fs.storage_options or None
        return zarr.open(self.store_path, mode="r", storage_options=options)

    @classmethod
    def node_type(cls) -> Literal["group", "array"]:
        """Return the node type (group or array)."""
        raise NotImplementedError("Cannot instantiate base ZarrNode")

    @property
    def store_path(self) -> str:
        """Get the URI for this zarr node.

        Returns a URI string in the standard format protocol://path,
        such as:
        - "file:///Users/user/data/array.zarr"
        - "https://example.com/data/array.zarr"
        - "s3://bucket/path/array.zarr"

        This URI can be used with TensorStore, fsspec, and other libraries.

        Returns
        -------
        str
            A URI string that follows standard protocol://path format.

        Raises
        ------
        TypeError
            If the store isn't backed by a filesystem (e.g. a dict), so has no URI.
        """
        mapper, full_path, protocol = self._full_path()

        # For local file systems, use Path.as_uri() for proper cross-platform
        # URI formatting (especially Windows which needs file:///C:/ not file://C:/)
        if protocol in ("file", "local"):
            return Path(full_path).as_uri()

        return mapper.fs.unstrip_protocol(full_path)

    @property
    def zarr_format(self) -> Literal[2, 3]:
        """Return the zarr format version (2 or 3)."""
        return self._metadata.zarr_format

    def _display_name(self) -> str:
        """Return the URI, or a name like `"<dict>/A/1"` for stores without one."""
        if self._has_uri():
            return self.store_path
        return f"{_store_name(self._store)}/{self._path}".rstrip("/")

    def __repr__(self) -> str:
        cls_name = self.__class__.__name__
        return f"<{cls_name} {self._display_name()}>"


class ZarrGroup(ZarrNode):
    """Minimal wrapper around a zarr v2/v3 group.

    !!!important
        Requires `ome_zarr_models[io]` or `fsspec` to be installed, unless the store
        is a mapping that you provide yourself, or a zarr-python group or store (see
        [`ome_zarr_models.open_group`][]).

    This class exists to provide minimal zarr group functionality, needed for hierarchy
    traversal and structural validation, without requiring a dependency on a full blown
    zarr array-writing library (which come with heavier dependencies, and python version
    limitations).

    Matches `zarr-python` behavior: expects all children to be the same
    zarr_format version as the parent. Does not support mixed hierarchies.
    """

    __slots__ = ("_ome_metadata",)

    def ome_version(self) -> str | None:
        """Return ome_version if present, else None.

        Attempt to determine version as minimally as possible without
        parsing full models. For bioformats2raw layouts, looks into child "0".
        """
        if v := self._local_ome_version():
            return v
        # special case for bioformats2raw layouts...
        # which, prior to v0.5, may not have version in the attrs, and may have no
        # other indication of version except in child "0".
        if "bioformats2raw.layout" in self._metadata.attributes:
            if "0" in self and isinstance(group := self["0"], ZarrGroup):
                return group.ome_version()
        return None

    def _local_ome_version(self) -> str | None:
        """Return ome_version from this node's attrs only (no child traversal)."""
        return self._metadata._guess_ome_version()

    def _inherited_ome_version(self) -> str | None:
        """Walk up the path tree to find the nearest ancestor with an OME version.

        Uses _store and _path to load parent metadata without requiring parent
        references. This is a lazy fallback used only when local version detection
        fails in ome_metadata().
        """
        path = self._path
        while path:
            # Get parent path
            path = path.rsplit("/", 1)[0] if "/" in path else ""
            prefix = f"{path}/" if path else ""

            # Try to load parent attrs and extract version
            attrs = _load_attrs(prefix, self._store, self._metadata.zarr_format)
            if attrs is not None:
                if isinstance(ome := attrs.get("ome"), Mapping) and "version" in ome:
                    return ome["version"]
                if ms := attrs.get("multiscales"):
                    ms0 = ms[0] if isinstance(ms, list) else None
                    return ms0.get("version") if isinstance(ms0, Mapping) else None
                if plate := attrs.get("plate"):
                    return plate.get("version") if isinstance(plate, Mapping) else None
        return None

    def validate(self, *, strict: bool | None = None) -> Self:
        """Validate the zarr group structure.

        This is a convenience method that calls
        [`ome_zarr_models.validate_zarr_store`][] on this group.

        Parameters
        ----------
        strict : bool | None
            If `True`, reject input that would otherwise be coerced to the right type
            (e.g. `"1"` for an integer). By default, such input is accepted.

        Raises
        ------
        StorageValidationError
            If the storage structure is invalid.
        """
        from ome_zarr_models._validate import validate_zarr_store

        validate_zarr_store(self, strict=strict)
        return self

    def tree(
        self, *, depth: int | None = None, max_per_level: int | None = None
    ) -> str:
        """Return a tree representation of the zarr group hierarchy.

        Parameters
        ----------
        depth : int | None, optional
            Maximum depth to traverse. None for unlimited depth.
            Using a smaller depth improves performance for large hierarchies.
        max_per_level : int | None, optional
            Maximum number of children to show at each level.
            Additional children are indicated with an ellipsis.
            None for unlimited children.

        Returns
        -------
        str
            String representation of the tree.

        Notes
        -----
        Uses rich library for enhanced rendering if available,
        otherwise falls back to plain text with Unicode box characters.

        Icons:
        - 📦 Array nodes
        - 🖼️ Image groups (multiscales)
        - 🏷️ Label image groups
        - 🅾️ Other OME-zarr group nodes
        - 📁 Regular group nodes
        - ⋯  Indicates truncated children (when max_per_level is exceeded)

        Examples
        --------
        >>> url = "https://uk1s3.embassy.ebi.ac.uk/idr/zarr/v0.5/idr0062A/6001240_labels.zarr"
        >>> group = open_group(url)
        >>> print(group.tree(depth=2, max_per_level=5))
        🖼️ 6001240_labels.zarr
        ├── zarr.json  <- v05.Image
        ├── 📦 0 (uint16, (2, 236, 275, 271))
        ├── 📦 1 (uint16, (2, 236, 137, 135))
        ├── 📦 2 (uint16, (2, 236, 68, 67))
        └── 🏷️ labels
            ├── zarr.json  <- v05.LabelsGroup
            └── 🖼️ 0
                └── zarr.json  <- v05.LabelImage
        """
        from ome_zarr_models._tree import render_tree

        return render_tree(self, depth=depth, max_per_level=max_per_level)

    def __rich__(self) -> rich.tree.Tree:
        """Rich representation for use with rich library."""
        from ome_zarr_models._tree import _build_tree, _render_rich

        tree = _build_tree(self, depth=4, max_per_level=6)
        return _render_rich(tree)

    def ome_metadata(
        self, *, version: str | None = None, strict: bool | None = None
    ) -> v06.OMEMetadata | v05.OMEMetadata | v04.OMEZarrGroupJSON | None:
        """Return the OME metadata (as a ome_zarr_models object) if present, else None.

        Parameters
        ----------
        version : str | None
            Optional OME-Zarr version to use when parsing metadata.
            If not provided (default), will attempt to infer from local or inherited
            attrs.  This determines the union of types that will be tried when casting
            metadata to a ome_zarr_models model.
        strict : bool | None
            If `True`, reject input that would otherwise be coerced to the right type
            (e.g. `"1"` for an integer). By default, such input is accepted.

        Returns
        -------
        BaseModel | None
            A ome_zarr_models OME metadata model (v0.4, v0.5 or v0.6) if found,
            else None.
        """
        if strict or not hasattr(self, "_ome_metadata"):
            meta = self._metadata
            fallback_version = (
                version or self._local_ome_version() or self._inherited_ome_version()
            )
            result = meta.ome_metadata(version=fallback_version, strict=strict)
            if strict:  # the cache holds the default (coercing) result
                return result
            self._ome_metadata = result
        return self._ome_metadata

    @classmethod
    def node_type(cls) -> Literal["group"]:
        """Return the node type (group or array)."""
        return "group"

    def prefetch_children(self, child_keys: Iterable[str]) -> None:
        """Prefetch metadata for multiple children using async batch fetching.

        For HTTPS URIs, this triggers fsspec's async batch fetching which uses
        aiohttp to fetch up to 1280 files concurrently. Results are cached in
        the _CachedMapper for subsequent access.

        This is critical for performance with remote stores - a 384-well plate
        can have 2000+ metadata files. Without batching, sequential fetches would
        take 10+ minutes; with batching, validation completes in ~80 seconds.

        Parameters
        ----------
        child_keys : list[str]
            List of child keys to prefetch.
        """
        # Build list of metadata file paths to fetch
        metadata_paths = []
        for key in child_keys:
            child_path = f"{self._path}/{key}" if self._path else key
            if self._metadata.zarr_format >= 3:
                metadata_paths.append(f"{child_path}/zarr.json")
            else:
                # For v2, we need to check .zgroup, .zarray, AND .zattrs
                # The .zattrs file contains OME metadata and must be prefetched
                # to avoid individual HTTP requests when loading group metadata
                metadata_paths.extend(f"{child_path}/{d}" for d in _V2_DOCUMENTS)

        # Batch fetch using getitems - _CachedMapper handles fallback if needed
        try:
            self._store.getitems(metadata_paths)
        except Exception:
            # If batch fetching fails, _CachedMapper will fall back to sequential
            # access when files are actually requested via __getitem__
            pass

    def __contains__(self, key: str) -> bool:
        """Check if a child node exists."""
        child_path = f"{self._path}/{key}" if self._path else key

        if self._metadata.zarr_format >= 3:
            return f"{child_path}/zarr.json" in self._store
        else:
            return (
                f"{child_path}/.zgroup" in self._store
                or f"{child_path}/.zarray" in self._store
            )

    def get(self, key: str, default: Any = None) -> ZarrGroup | ZarrArray | None:
        """Get a child node (group or array), or return default if not found."""
        try:
            return self[key]
        except KeyError:
            return default

    def __getitem__(self, key: str) -> ZarrGroup | ZarrArray:
        """Get a child node (group or array)."""
        child_path = f"{self._path}/{key}" if self._path else key
        if self._metadata.zarr_format >= 3:
            return self._getitem_v3(child_path, key)
        else:
            return self._getitem_v2(child_path, key)

    def _getitem_v3(self, child_path: str, key: str) -> ZarrGroup | ZarrArray:
        """Get a v3 child node."""
        prefix = f"{child_path}/"
        if (meta := _load_zarr_json(prefix, self._store)) is not None:
            if meta.node_type == "group":
                return ZarrGroup(self._store, child_path, meta)
            elif meta.node_type == "array":
                return ZarrArray(self._store, child_path, meta)
            else:  # pragma: no cover
                raise ValueError(f"Unknown node_type: {meta.node_type}")

        raise KeyError(key)

    def _getitem_v2(self, child_path: str, key: str) -> ZarrGroup | ZarrArray:
        """Get a v2 child node."""
        prefix = f"{child_path}/"
        if (meta := _load_zgroup(prefix, self._store)) is not None:
            return ZarrGroup(self._store, child_path, meta)

        if (meta := _load_zarray(prefix, self._store)) is not None:
            return ZarrArray(self._store, child_path, meta)

        raise KeyError(key)

    if TYPE_CHECKING:

        def to_zarr_python(self) -> zarr.Group:
            """Convert to a zarr-python Group object.

            !!!important
                Requires `zarr-python` to be installed.
            """


class ZarrArray(ZarrNode):
    """Wrapper around a zarr v2/v3 array.

    This class is not exported publicly. But you may receive this object when traversing
    a zarr group hierarchy.  It has no ability to directly read array data, but you can
    convert it to a zarr-python with `to_zarr_python()`, or use another library like
    tensorstore manually.
    """

    __slots__ = ()

    @classmethod
    def node_type(cls) -> Literal["array"]:
        """Return the node type (group or array)."""
        return "array"

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape."""
        if self._metadata.shape is None:  # pragma: no cover
            raise ValueError("Array metadata missing 'shape'")
        return self._metadata.shape

    @property
    def ndim(self) -> int:
        """Return the number of dimensions."""
        return len(self.shape)

    @property
    def dtype(self) -> str:
        """Return the data type."""
        if self._metadata.data_type is None:  # pragma: no cover
            raise ValueError("Array metadata missing 'data_type'")
        # Data type is already normalized to numpy dtype string in _load_metadata
        return self._metadata.data_type

    @property
    def dimension_names(self) -> list[str | None] | None:
        """Return the zarr v3 `dimension_names` (top-level in zarr.json), if any."""
        return getattr(self._metadata, "dimension_names", None)

    if TYPE_CHECKING:

        def to_zarr_python(self) -> zarr.Array:
            """Convert to a zarr-python Array object.

            !!!important
                Requires `zarr-python` to be installed.
            """

    def to_tensorstore(self) -> tensorstore.TensorStore:
        """Convert to a tensorstore TensorStore object.

        !!!important
            Requires `tensorstore` to be installed.
        """
        try:
            import tensorstore as ts
        except ImportError as e:
            raise ImportError(
                "tensorstore package is required for to_tensorstore()"
            ) from e

        fsmap, *_ = self._full_path()
        spec = {
            "driver": "zarr3" if self._metadata.zarr_format == 3 else "zarr",
            "kvstore": _fsmap_to_tensorstore_kvstore(fsmap, self._path),
        }
        future = ts.open(spec)
        return future.result()


def _open_group_at(mapper: Mapping[str, bytes], path: str = "") -> ZarrGroup:
    """Open the group at `path` in `mapper`, raising if it isn't a group."""
    node = ZarrNode(mapper, path)
    if node._metadata.node_type != "group":
        where = f"node at {path!r}" if path else "root node"
        raise ValueError(
            f"Expected {where} to be 'group', got '{node._metadata.node_type}'"
        )
    return ZarrGroup(node._store, node._path, node._metadata)


def _is_zarr_python(obj: object) -> bool:
    return type(obj).__module__.partition(".")[0] == "zarr"


class _ZarrPythonStore(Mapping[str, bytes]):
    """Read-only mapping of the keys of a zarr-python v3 `Store` to their bytes."""

    # (at most this many reads at once, as in fsspec's `getitems`)
    MAX_CONCURRENCY = 1280

    def __init__(self, store: Store) -> None:
        from zarr.buffer import default_buffer_prototype

        # technically this is private, but we see no easy alternative: stores like
        # `FsspecStore` must be used on zarr's own event loop
        from zarr.core.sync import sync
        from zarr.storage import FsspecStore, StorePath

        self.store = store
        self._sync = sync
        self._prototype = default_buffer_prototype()
        sync(StorePath.open(store, ""))  # (stores open lazily, e.g. a `ZipStore`)
        if isinstance(store, FsspecStore):  # (keep its URI)
            self.fs, self.root = store.fs, store.path

    def __getitem__(self, key: str) -> bytes:
        if (buf := self._sync(self.store.get(key, prototype=self._prototype))) is None:
            raise KeyError(key)
        return buf.to_bytes()

    def getitems(
        self, keys: list[str], on_error: str = "return"
    ) -> dict[str, bytes | Exception]:
        """Read `keys` concurrently, returning errors (`KeyError` if missing)."""

        async def _get_all() -> list[Any]:
            limit = asyncio.Semaphore(self.MAX_CONCURRENCY)

            async def _get(key: str) -> bytes | KeyError:
                async with limit:
                    buf = await self.store.get(key, prototype=self._prototype)
                return KeyError(key) if buf is None else buf.to_bytes()

            return await asyncio.gather(*map(_get, keys), return_exceptions=True)

        results = self._sync(_get_all())
        for result in results:  # (only errors are returned: re-raise cancellations)
            if isinstance(result, BaseException) and not isinstance(result, Exception):
                raise result
        return dict(zip(keys, results, strict=True))

    def __iter__(self) -> Iterator[str]:
        return iter(self._collect(self.store.list))

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def list_dir(self, prefix: str) -> list[str]:
        """Return the names of the keys and prefixes directly under `prefix`."""
        return self._collect(self.store.list_dir, prefix)

    def _collect(
        self, list_keys: Callable[..., AsyncIterator[str]], *args: str
    ) -> list[str]:
        # (`list_keys` is called in zarr's loop: some stores start listing right away)
        async def _list() -> list[str]:
            return [key async for key in list_keys(*args)]

        return self._sync(_list())


def _zarr_python_store(obj: object) -> tuple[Store, str] | None:
    """Return the zarr-python v3 `Store` of `obj` (a Group or Store), and its path."""
    if "zarr.abc.store" not in sys.modules:  # (zarr isn't in use)
        return None
    from zarr.abc.store import Store

    if isinstance(obj, Store):
        return obj, ""
    if _is_zarr_python(obj) and isinstance(store := getattr(obj, "store", None), Store):
        return store, getattr(obj, "path", "") or ""  # (a Group)
    return None


def open_group(
    uri: str | os.PathLike | Mapping[str, bytes] | Any,
    storage_options: dict | None = None,
) -> ZarrGroup:
    """Open a zarr v2/v3 group from a URI or a mapping.

    !!!important
        Requires `ome_zarr_models[io]` or `fsspec` to be installed to open a path
        or URI.

    Returns a small wrapper around the zarr group that allows reading metadata and
    traversing the hierarchy.

    Parameters
    ----------
    uri : str | os.PathLike | Mapping[str, bytes] | zarr.Group | zarr.abc.store.Store
        The URI of the zarr store (e.g., "https://...", "s3://...", "/path/to/file"),
        or a zarr-python (v3) Group or Store, which is read through the store itself.
        May also be any mapping of store keys to the bytes of the metadata documents
        (e.g. `{"zarr.json": b"...", "0/zarr.json": b"..."}`).  Only metadata keys are
        read, and a missing key must behave as it does for a dict: `get` returns
        `None`.
    storage_options : dict | None
        Additional storage options to pass to fsspec when opening the mapper.
        Ignored if `uri` is a mapping or a zarr-python object.

    Returns
    -------
    ZarrGroup
        The opened zarr group with caching enabled.

    Raises
    ------
    FileNotFoundError
        If no zarr metadata is found at the specified URI.
    ValueError
        If the metadata is invalid or inconsistent, or if the root node is not a group.
    """
    if isinstance(uri, ZarrGroup):
        return uri

    path = ""
    if found := _zarr_python_store(uri):  # (read through its store)
        from zarr.storage import LocalStore

        store, path = found
        if not (isinstance(store, LocalStore) and importlib.util.find_spec("fsspec")):
            return _open_group_at(_ZarrPythonStore(store), path)
        uri = store.root  # (local files are read faster directly, below)
    elif _is_zarr_python(uri):
        raise TypeError(
            "zarr-python v2 objects aren't supported: pass the path or URI instead"
        )
    elif isinstance(uri, Mapping):
        return _open_group_at(uri)

    try:
        from fsspec import FSMap, get_mapper
    except ImportError as e:
        raise ImportError(
            "fsspec package is required for open_group() with a path or URI.  "
            "Please install with `pip install ome_zarr_models[io]` or "
            "`pip install fsspec`, or pass a mapping of store keys to bytes instead."
        ) from e

    if isinstance(uri, (str, os.PathLike)):
        uri = os.path.expanduser(os.fspath(uri))
    else:  # pragma: no cover
        raise TypeError(
            "uri must be a string, os.PathLike, a mapping, or a zarr-python Group or "
            "Store"
        )

    storage_options = dict(storage_options or {})
    if str(uri).startswith("s3://"):
        storage_options.setdefault("anon", True)
    elif str(uri).startswith(("http://", "https://")):
        # Without a timeout, a hung connection can stall validation
        # indefinitely (aiohttp's own default is a 5-minute total timeout,
        # and batch fetches may queue hundreds of requests behind it).
        import aiohttp

        client_kwargs = dict(storage_options.get("client_kwargs") or {})
        storage_options["client_kwargs"] = client_kwargs
        client_kwargs.setdefault("timeout", aiohttp.ClientTimeout(total=30))
    mapper = get_mapper(uri, **storage_options)

    if not isinstance(mapper, FSMap):  # pragma: no cover
        raise TypeError(f"Expected FSMap from get_mapper, got {type(mapper)}")

    return _open_group_at(mapper, path)


# OME metadata classes of each kind, across spec versions
_IMAGE = (v04.Image, v05.Image, v06.Image)
_LABELS_GROUP = (v04.LabelsGroup, v05.LabelsGroup, v06.LabelsGroup)
_PLATE = (v04.Plate, v05.Plate, v06.Plate)
_WELL = (v04.Well, v05.Well, v06.Well)
_BF2RAW = (v04.Bf2Raw, v05.Bf2Raw, v06.Bf2Raw)
_SCENE = (v06.Scene,)


def nodes_below(model: object) -> tuple[list[str], list[str]]:
    """Return the paths of the nodes below the group that holds OME metadata `model`.

    First the nodes (groups and arrays) that it names, then those the group may also
    have, which nothing names (an image's `labels`).  A bioformats2raw collection's
    images aren't named in its metadata, so none are returned.
    """
    if isinstance(model, _IMAGE):
        paths = (ds.path for ms in model.multiscales for ds in ms.datasets)
        return list(dict.fromkeys(paths)), ["labels"]
    if isinstance(model, _PLATE):
        return list(dict.fromkeys(well.path for well in model.plate.wells)), []
    if isinstance(model, _WELL):
        return list(dict.fromkeys(image.path for image in model.well.images)), []
    if isinstance(model, _LABELS_GROUP):
        return list(dict.fromkeys(model.labels)), []
    if isinstance(model, _SCENE):
        transforms = model.scene.coordinateTransformations
        refs = (ref for t in transforms for ref in (t.input, t.output))
        paths = (ref.path for ref in refs if ref is not None and ref.path)
        return list(dict.fromkeys(paths)), []
    return [], []


def bioformats2raw_series(
    group: ZarrGroup | str | os.PathLike | Mapping[str, bytes],
) -> list[str]:
    """Return the image paths of a bioformats2raw collection, in series order.

    As the spec prescribes, if the collection is a plate, the plate metadata takes
    precedence: the paths are those of the images in its wells.  They're in the order
    of the `series` list in the metadata of the collection's `OME` group if it lists
    the same images (its order is that of the images in the OME-XML metadata), else
    well by well.

    Otherwise, the paths come from the `series` list, if present, else they are the
    consecutively numbered child nodes `0`, `1`, ..., up to the first missing number.

    This only finds the paths: it doesn't check that each one holds a valid image
    (use [`validate_zarr_store`][ome_zarr_models.validate_zarr_store] for that).

    Parameters
    ----------
    group : ZarrGroup | str | os.PathLike | Mapping[str, bytes]
        The root group of the collection, or anything `open_group` accepts.

    Returns
    -------
    list[str]
        Paths of the collection's images, relative to `group`. In a valid collection,
        each path in the list is an image group.

    Raises
    ------
    ValueError
        If `group` isn't a bioformats2raw collection, or if the metadata needed to
        find its images (a plate's wells, or else the `OME` group's `series` list) is
        invalid or missing.

    Examples
    --------
    Pass an opened group (to share its metadata cache), and prefetch the images before
    visiting them:

    ```python
    from ome_zarr_models import bioformats2raw_series, open_group

    root = open_group("path/to/collection.ome.zarr")
    paths = bioformats2raw_series(root)
    root.prefetch_children(paths)  # one batched fetch on remote stores
    for path in paths:
        image = root[path].ome_metadata()  # an Image model
    ```
    """
    group = open_group(group)
    model = group.ome_metadata()
    if isinstance(model, _PLATE):
        if model.bioformats2raw_layout is None:
            raise ValueError(f"{group!r} is not a bioformats2raw collection.")
        version = "0.4" if isinstance(model, v04.Plate) else model.version
        return _plate_images(group, model, version=version)
    if not isinstance(model, _BF2RAW):
        raise ValueError(f"{group!r} is not a bioformats2raw collection.")

    version = "0.4" if isinstance(model, v04.Bf2Raw) else model.version
    if (series := _series_model(group, version=version)) is not None:
        return list(series.series)
    return _numbered_children(group)


def _series_model(
    group: ZarrGroup, *, version: str, strict: bool | None = None
) -> v04.Series | v05.Series | v06.Series | None:
    """Return the series list in the `OME` child of a bioformats2raw group.

    `None` if there's no `OME` group, or its metadata has no `series` key (the spec's
    cue to find the images elsewhere).  Raises `ValueError` if the `OME` group's
    metadata is invalid.
    """
    group.prefetch_children(["OME"])
    if not isinstance(ome := group.get("OME"), ZarrGroup):
        return None
    # (`series` is optional: only validate the metadata if it's there)
    attrs = ome.attrs if version == "0.4" else ome.attrs.get("ome")
    if not isinstance(attrs, Mapping) or "series" not in attrs:
        return None
    model = ome.ome_metadata(version=version, strict=strict)
    return model if isinstance(model, (v04.Series, v05.Series, v06.Series)) else None


def _plate_images(
    group: ZarrGroup, plate: v04.Plate | v05.Plate | v06.Plate, *, version: str
) -> list[str]:
    """Return the paths of a plate's images.

    In the order of the `series` list if it lists the same images, else well by well.
    """
    well_paths = [well.path for well in plate.plate.wells]
    group.prefetch_children(["OME", *well_paths])  # (one batch)
    paths: list[str] = []
    for well_path in well_paths:
        meta = None
        if isinstance(well := group.get(well_path), ZarrGroup):
            meta = well.ome_metadata(version=version)
        if not isinstance(meta, _WELL):
            raise ValueError(f"Plate well {well_path!r} has no well metadata.")
        paths.extend(f"{well_path}/{image.path}" for image in meta.well.images)

    try:
        series = _series_model(group, version=version)
    except ValueError:
        series = None  # (the plate has the images: an invalid `series` isn't needed)
    if series is not None and sorted(series.series) == sorted(paths):
        return list(series.series)
    return paths


def _numbered_children(group: ZarrGroup, batch: int = 16) -> list[str]:
    """Return the children `0`, `1`, ... of `group`, up to the first missing number.

    Children are looked up in batches, starting at `batch` and doubling each time, so
    `n` children take about `log2(n / batch)` round trips on remote stores (missing
    keys are cached as missing, so `in` doesn't fetch them again).
    """
    found: list[str] = []
    while True:
        keys = [str(i) for i in range(len(found), len(found) + batch)]
        group.prefetch_children(keys)
        for key in keys:
            if key not in group:
                return found
            found.append(key)
        batch *= 2


# ---------------------------------------------------


def _fsmap_to_tensorstore_kvstore(fsmap: FSMap, path: str = "") -> dict:
    """Convert FSMap to tensorstore kvstore spec.

    Parameters
    ----------
    fsmap : fsspec.mapping.FSMap
        The fsspec mapper to convert
    path : str, optional
        Additional path relative to the FSMap root to use as prefix

    Returns
    -------
    dict
        Tensorstore kvstore spec
    """
    # Get the protocol from the filesystem
    protocol = fsmap.fs.protocol
    if isinstance(protocol, tuple):
        protocol = protocol[0]  # Take first if multiple aliases

    # Normalize the additional path (strip leading/trailing slashes)
    if path:
        path = path.strip("/")

    # Map fsspec protocols to tensorstore kvstore drivers
    if protocol in ("file", "local"):
        base_path = os.path.abspath(fsmap.root)
        if path:
            base_path = os.path.join(base_path, path)
        return {"driver": "file", "path": base_path}

    elif protocol in ("http", "https"):
        # fsmap.root already contains the full URL for http/https
        base_url = fsmap.root
        if not base_url.startswith(("http://", "https://")):
            base_url = f"{protocol}://{base_url}"

        # Append additional path to URL
        if path:
            base_url = f"{base_url.rstrip('/')}/{path}"

        return {"driver": "http", "base_url": base_url}

    elif protocol == "memory":
        return {"driver": "memory"}

    elif protocol in ("s3", "s3a"):  # pragma: no cover
        # Extract bucket and path from root
        parts = fsmap.root.split("/", 1)
        bucket = parts[0]
        base_path = parts[1] if len(parts) > 1 else ""

        # Combine base path with additional path
        if path:
            base_path = f"{base_path}/{path}" if base_path else path

        spec = {"driver": "s3", "bucket": bucket}
        if base_path:
            spec["path"] = base_path

        # Include S3 credentials if available
        if hasattr(fsmap.fs, "key") and fsmap.fs.key:
            spec["aws_credentials"] = {
                "access_key_id": fsmap.fs.key,
                "secret_access_key": fsmap.fs.secret,
            }

        return spec

    elif protocol in ("gcs", "gs"):  # pragma: no cover
        # Extract bucket and path from root
        parts = fsmap.root.split("/", 1)
        bucket = parts[0]
        base_path = parts[1] if len(parts) > 1 else ""

        # Combine base path with additional path
        if path:
            base_path = f"{base_path}/{path}" if base_path else path

        spec = {"driver": "gcs", "bucket": bucket}
        if base_path:
            spec["path"] = base_path

        return spec

    else:  # pragma: no cover
        raise ValueError(
            f"Cannot map fsspec protocol '{protocol}' to tensorstore kvstore. "
            f"Supported protocols: file, s3, gcs, http/https, memory"
        )
