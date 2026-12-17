from typing import Annotated, ClassVar, Literal

from annotated_types import Interval, Len, MinLen
from pydantic import ConfigDict, Field

from ome_zarr_models._base import _BaseModel
from ome_zarr_models._common._node_names import LabelPath
from ome_zarr_models._types import UniqueList

from ._image import Image

__all__ = [  # noqa: RUF022  (don't resort, this is used for docs ordering)
    # LabelImage and its dependencies
    "LabelImage",
    "ImageLabel",
    "LabelColor",
    "LabelProperty",
    "LabelSource",
    # LabelsGroup (container for label images)
    "LabelsGroup",
]

Int8bit = Annotated[int, Interval(ge=0, le=255)]


class LabelColor(_BaseModel):
    """Display color mapping for a label value.

    Associates a specific label value with an RGBA color for
    visualization purposes.
    """

    # "[the] `label-value` key whose value MUST be an integer specifying the pixel value
    # for that label" (label.schema says "number", but the prose wins; as in v0.5 and
    # v0.6, a float with no fractional part, like 2.0, is still read as an integer)
    label_value: Annotated[
        int,
        Field(
            description="Label value from the segmentation image",
            alias="label-value",
        ),
    ]
    rgba: Annotated[list[Int8bit], Len(min_length=4, max_length=4)] | None = Field(
        default=None,
        description="RGBA color as [red, green, blue, alpha], each 0-255",
    )


class LabelProperty(_BaseModel):
    """Custom metadata for a label value.

    Associates arbitrary key-value properties with a specific label integer.
    Different labels can have different sets of properties.

    !!! example
        ```python
        LabelProperty(label_value=1, cell_type="neuron", area=1250.5)
        LabelProperty(label_value=2, cell_type="glia", perimeter=180.3)
        ```
    """

    # "an arbitrary number of key-value pairs MAY be present for each label value"
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="allow")

    label_value: Annotated[
        int,
        Field(
            description="Integer label value from the segmentation image",
            alias="label-value",
        ),
    ]


class LabelSource(_BaseModel):
    """Reference to the source image that was segmented.

    Points back to the original intensity image from which this label
    image was derived.
    """

    # The default value is `../../` since most labeled images are stored in a
    # "labels" group that is nested within the original image group.
    image: str | None = Field(
        default="../../",
        description=(
            "Relative path to the source image group (default: '../../', "
            "pointing to the parent of the labels/ directory)"
        ),
    )


class ImageLabel(_BaseModel):
    """Metadata for a segmentation/annotation label image.

    Enhances a multiscale label image with display colors, semantic properties,
    and links back to the source intensity image. Label images are integer-valued
    arrays where each unique value represents a distinct object or region.
    """

    colors: Annotated[UniqueList[LabelColor], MinLen(1)] | None = Field(
        default=None,
        description="Color mappings for label values, used for visualization",
    )
    properties: Annotated[UniqueList[LabelProperty], MinLen(1)] | None = Field(
        default=None,
        description="Arbitrary metadata properties for individual label values",
    )
    source: LabelSource | None = Field(
        default=None,
        description="Reference to the source intensity image that was segmented",
    )
    version: Literal["0.4"] = "0.4"


# NOTE: this is described in the spec, but doesn't appear in the schema.
class LabelsGroup(_BaseModel):
    """Top-level labels collection metadata.

    This model corresponds to the `.zattrs` file (or zarr.json attributes)
    in a `labels/` directory, which acts as a container for multiple
    segmentation/annotation images.

    !!! example "Typical Structure"
        ```
        my_image/
        ├── .zattrs            # Image metadata
        ├── 0/                 # Image arrays
        └── labels/
            ├── .zattrs        # Contains this metadata {"labels": [...]}
            ├── cells/         # One label image
            └── nuclei/        # Another label image
        ```
    """

    labels: list[LabelPath] = Field(
        description="Paths to individual label image groups within this collection"
    )


class LabelImage(Image):
    """A complete label image with multiscale pyramids and label metadata.

    Combines the standard image structure (multiscale pyramids, axes, etc.)
    with label-specific metadata (colors, properties, source reference).
    Label images must use integer data types.

    !!! note "Relationship to Image"
        This is an [`Image`][ome_zarr_models.v04.Image] with additional `image-label`
        metadata. The multiscale pyramids follow the same structure as regular
        images but contain integer segmentation masks instead of intensity data.
    """

    image_label: Annotated[
        ImageLabel,
        Field(
            alias="image-label",
            description="Label-specific metadata (colors, properties, source link)",
        ),
    ]
