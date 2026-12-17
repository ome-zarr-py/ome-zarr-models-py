from typing import Annotated, Literal, TypeAlias, get_args

from pydantic import AfterValidator

from ome_zarr_models._errors import warn


def _warn_prerelease(v: str) -> str:
    # The schema also accepts the release candidate "0.6rc0" (the prose implies "0.6").
    # "0.6.dev4" isn't in the schema, but much of the 0.6 data written so far uses it,
    # and ome-zarr-models and ngff-zarr both accept it with a warning.
    if v != "0.6":
        warn(
            f"OME-Zarr version {v!r} is a pre-release of '0.6'.",
            stacklevel=2,
        )
    return v


VersionStr: TypeAlias = Annotated[
    Literal["0.6", "0.6rc0", "0.6.dev4"], AfterValidator(_warn_prerelease)
]

VERSIONS: tuple[str, ...] = get_args(get_args(VersionStr)[0])
"""All `version` strings accepted for OME-Zarr v0.6 documents."""
