"""Validators for the names of zarr nodes (dataset, field-of-view paths, ...)."""

import os
import re
from functools import partial
from typing import Annotated, Any, TypeAlias

from pydantic import AfterValidator, BeforeValidator

from ome_zarr_models._errors import warn

BAD_NODE_RE = re.compile(r"^(?:|\.+|__.*|.*\/.*)$")
"""Regular expression matching invalid Zarr node names.

- must not be the empty string ("")
- must not include the character "/"
- must not be a string composed only of period characters, e.g. "." or ".."
- must not start with the reserved prefix "__"
"""


def validate_node_name(
    path: str, field_name: str = "", allow_sep: str | None = "/"
) -> str:
    """Warn if the given Zarr node name is potentially risky.

    "risky" names include characters outside of the set [A-Za-z0-9._-/], which may
    cause issues on some filesystems or when used in URLs.

    set OZMP_ALLOW_RISKY_NODE_NAMES=1 to opt out of this warning.

    Parameters
    ----------
    path : str
        The Zarr node name to validate.
    field_name : str, optional
        The name of the field being validated (for warning messages), by default ""
    allow_sep : str | None, optional
        If provided, allows the path to *include* this separator character, in which
        case parts will be validated separately. Use when you want to allow a string
        to represent a nested path within a Zarr store, by default "/".
    """
    if allow_sep:
        # split on allow_sep to allow nested paths
        parts = path.split(allow_sep)
    else:
        parts = [path]
    for part in parts:
        if BAD_NODE_RE.match(part):
            raise ValueError(
                f"The name {path!r} is not a valid Zarr node name. See "
                "https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#node-names"
            )

        # note, we allow '/' here to support nested paths within a Zarr store
        # using logical paths rather than file system paths.
        risky_chars = re.findall(r"[^A-Za-z0-9._-]", part)
        if risky_chars and not os.getenv("OZMP_ALLOW_RISKY_NODE_NAMES"):
            for_field = f" on field '{field_name}'" if field_name else ""
            warn(
                f"The name {part!r}{for_field} contains potentially risky characters "
                f"when used as a zarr node: {set(risky_chars)}.\nConsider using only "
                "alphanumeric characters, dots (.), underscores (_), or hyphens (-) to "
                "avoid issues on some filesystems or when used in URLs. "
                "Set OZMP_ALLOW_RISKY_NODE_NAMES=1 to suppress this warning.",
                stacklevel=3,
            )
    return path


SuggestDatasetPath = AfterValidator(
    partial(validate_node_name, field_name="Dataset.path")
)


def _validate_label_path(path: str) -> str:
    # label images are *within* the labels group, so a "." or ".." segment, or a
    # path with no segments, is an error (as in zarr v2, where after normalizing
    # "if ... any path segment [is] equal to the string "." or the string ".." then
    # an error MUST be raised"; empty segments are just dropped)
    parts = [part for part in path.split("/") if part]
    if not parts or any(part in (".", "..") for part in parts):
        raise ValueError(
            f"Label path {path!r} must be a path to a group within the labels "
            "group, without '.' or '..' segments"
        )
    return path


LabelPath: TypeAlias = Annotated[str, AfterValidator(_validate_label_path)]


def _warn_non_spec_fov_name(path: Any) -> str:
    """Warning validator for FOV names.

    The NGFF spec states that FOV names should be alphanumeric only: [A-Za-z0-9].
    This is overly restrictive, so we allow a relaxed set of characters [A-Za-z0-9._-]
    but warn the user if they use characters outside of the spec.

    set OZMP_STRICT_FOV_NAMES=1 to enforce strict compliance.
    set OZMP_IGNORE_RISKY_FOV_NAMES=1 to suppress this warning.
    """
    _path = str(path)
    if os.getenv("OZMP_STRICT_FOV_NAMES"):
        strict_pattern = r"^[A-Za-z0-9]+$"
        if not re.match(strict_pattern, _path):
            raise ValueError(f"String should match pattern {strict_pattern}.")

    relaxed_pattern = r"^[A-Za-z0-9._-]+$"
    if not re.match(relaxed_pattern, _path):
        raise ValueError(f"String should match pattern {relaxed_pattern}.")

    risky_chars = re.findall(r"[^A-Za-z0-9]", _path)
    if risky_chars and not os.getenv("OZMP_IGNORE_RISKY_FOV_NAMES"):
        warn(
            f"The FieldOfView.path {_path!r} contains characters outside of the NGFF "
            f"spec ([A-Za-z0-9]): {set(risky_chars)}.\n"
            "While ome_zarr_models DOES allow these "
            "characters, they are not strictly spec-compliant and may cause "
            "compatibility issues with strict NGFF-compliant tools or libraries.\n"
            "See https://github.com/ome/ngff-spec/pull/71.",
            stacklevel=3,
        )

    return _path


RelaxedFOVPathName: TypeAlias = Annotated[str, BeforeValidator(_warn_non_spec_fov_name)]
