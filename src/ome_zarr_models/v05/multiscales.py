from __future__ import annotations

import warnings
from collections import Counter
from typing import TYPE_CHECKING, Any, Literal, Self, overload

from pydantic import (
    BaseModel,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from ome_zarr_models.base import BaseAttrs
from ome_zarr_models.common.coordinate_transformations import (
    Transform,
    ValidTransform,
    VectorScale,
    VectorTransform,
    VectorTranslation,
    _build_transforms,
    _ndim,
)
from ome_zarr_models.common.validation import (
    check_length,
    check_ordered_scales,
    unique_items_validator,
)
from ome_zarr_models.exceptions import ValidationWarning
from ome_zarr_models.v05.axes import Axes

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ome_zarr_models.v04.multiscales import Dataset as DatasetV04
    from ome_zarr_models.v04.multiscales import Multiscale as MultiscaleV04
    from ome_zarr_models.v06.coordinate_transforms import Scale as ScaleV06
    from ome_zarr_models.v06.coordinate_transforms import Sequence as SequenceV06
    from ome_zarr_models.v06.multiscales import Dataset as DatasetV06
    from ome_zarr_models.v06.multiscales import Multiscale as MultiscaleV06

__all__ = ["Dataset", "Multiscale"]


VALID_NDIM = (2, 3, 4, 5)


class Multiscale(BaseAttrs):
    """
    An element of multiscales metadata.
    """

    axes: Axes
    datasets: tuple[Dataset, ...] = Field(..., min_length=1)
    coordinateTransformations: ValidTransform | None = None
    metadata: JsonValue = None
    name: JsonValue | None = None
    type: JsonValue = None

    @overload
    def to_version(self, version: Literal["0.4"]) -> MultiscaleV04:
        pass

    @overload
    def to_version(
        self,
        version: Literal["0.6"],
        *,
        default_cs_name: str = "physical",
        output_cs_name: str = "output",
    ) -> MultiscaleV06:
        pass

    def to_version(
        self,
        version: Literal["0.4", "0.6"],
        *,
        default_cs_name: str = "physical",
        output_cs_name: str = "output",
    ) -> MultiscaleV04 | MultiscaleV06:
        """
        Convert this Multiscale metadata to the specified version.

        Currently supported conversions are
        - 0.5 -> 0.4
        - 0.5 -> 0.6

        Parameters
        ----------
        version
            The version to convert to. Must be one of "0.4" or "0.6".
        default_cs_name
            The name of the default coordinate system to use
            for the 0.5 -> 0.6 conversion. Defaults to "physical".
        output_cs_name
            The name of the output coordinate system to use
            for the 0.5 -> 0.6 conversion. Defaults to "output".
            Only used if `coordinateTransformations` are defined
            in the 0.5 metadata.

        Examples
        --------
        >>> metadata = Multiscale(
        ...     axes=({"name": "y", "type": "space"},
        ...           {"name": "x", "type": "space"}),
        ...     datasets=({
        ...         "path": "0",
        ...         "coordinateTransformations": [{"type": "scale", "scale": [2, 3]}],
        ...     },),
        ... )
        >>> converted = metadata.to_version("0.6", default_cs_name="image")
        >>> converted.intrinsic_coordinate_system.name
        'image'
        >>> converted.datasets[0].path
        '0'
        """
        if version == "0.4":
            return self._to_v04()
        elif version == "0.6":
            return self._to_v06(
                default_cs_name=default_cs_name,
                output_cs_name=output_cs_name,
            )
        else:
            raise ValueError(f"Unsupported version conversion: 0.5 -> {version}")

    def _to_v06(self, *, default_cs_name: str, output_cs_name: str) -> MultiscaleV06:
        from ome_zarr_models.v06.coordinate_transforms import (
            Axis,
            CoordinateSystem,
            CoordinateSystemIdentifier,
        )
        from ome_zarr_models.v06.multiscales import Multiscale as MultiscaleV06

        ms_v06 = MultiscaleV06(
            datasets=tuple(
                ds._to_v06(default_cs_name=default_cs_name) for ds in self.datasets
            ),
            coordinateSystems=(
                CoordinateSystem(
                    name=default_cs_name,
                    axes=tuple(ax._to_v06() for ax in self.axes),
                ),
            ),
            metadata=self.metadata,
            name=self.name,
            type=self.type,
        )
        if self.coordinateTransformations is not None:
            output_cs = CoordinateSystem(
                name=output_cs_name,
                axes=tuple(
                    Axis(name=ax.name, type=ax.type, unit=None) for ax in self.axes
                ),
            )

            ms_v06 = ms_v06.model_copy(
                update={
                    "coordinateTransformations": (
                        _v05_transform_to_v06(
                            self.coordinateTransformations
                        ).model_copy(
                            update={
                                "input": CoordinateSystemIdentifier(
                                    name=default_cs_name
                                ),
                                "output": CoordinateSystemIdentifier(
                                    name=output_cs_name
                                ),
                            }
                        ),
                    ),
                    "coordinateSystems": (
                        *ms_v06.coordinateSystems,
                        output_cs,
                    ),
                }
            )
        return ms_v06

    def _to_v04(self) -> MultiscaleV04:
        from ome_zarr_models.v04.multiscales import Multiscale as MultiscaleV04

        return MultiscaleV04(
            axes=tuple([ax._to_v04() for ax in self.axes]),
            datasets=tuple([d._to_v04() for d in self.datasets]),
            coordinateTransformations=self.coordinateTransformations,
            metadata=self.metadata,
            name=self.name,
            type=self.type,
        )

    @model_serializer(mode="wrap")
    def _serialize(
        self,
        serializer: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        d: dict[str, Any] = serializer(self)
        if self.coordinateTransformations is None:
            d.pop("coordinateTransformations", None)

        return d

    @property
    def ndim(self) -> int:
        """
        Dimensionality of the data described by this metadata.

        Determined by the length of the axes attribute.
        """
        return len(self.axes)

    @model_validator(mode="after")
    def _ensure_axes_top_transforms(data: Self) -> Self:
        """
        Ensure that the length of the axes matches the dimensionality of the transforms
        defined in the top-level coordinateTransformations, if present.
        """
        self_ndim = len(data.axes)
        if data.coordinateTransformations is not None:
            for tx in data.coordinateTransformations:
                if hasattr(tx, "ndim") and self_ndim != tx.ndim:
                    msg = (
                        f"The length of axes does not match the dimensionality of "
                        f"the {tx.type} transform in coordinateTransformations. "
                        f"Got {self_ndim} axes, but the {tx.type} transform has "
                        f"dimensionality {tx.ndim}"
                    )
                    raise ValueError(msg)
        return data

    @model_validator(mode="after")
    def _ensure_axes_dataset_transforms(data: Self) -> Self:
        """
        Ensure that the length of the axes matches the dimensionality of the transforms
        """
        for ds_idx, ds in enumerate(data.datasets):
            for tx in ds.coordinateTransformations:
                if hasattr(tx, "ndim") and data.ndim != tx.ndim:
                    msg = (
                        f"The length of axes does not match the dimensionality of "
                        f"the {tx.type} transform in "
                        f"datasets[{ds_idx}].coordinateTransformations. "
                        f"Got {data.ndim} axes, but the {tx.type} transform has "
                        f"dimensionality {tx.ndim}"
                    )
                    raise ValueError(msg)
        return data

    @field_validator("datasets", mode="after")
    @classmethod
    def _ensure_ordered_scales(cls, datasets: list[Dataset]) -> list[Dataset]:
        """
        Make sure datasets are ordered from highest resolution to smallest.
        """
        scale_transforms = [d.coordinateTransformations[0] for d in datasets]
        # Only handle scales given in metadata, not in files
        scale_vector_transforms = [
            t for t in scale_transforms if isinstance(t, VectorScale)
        ]
        check_ordered_scales(scale_vector_transforms)
        return datasets

    @field_validator("axes", mode="after")
    @classmethod
    def _ensure_axis_length(cls, axes: Axes) -> Axes:
        """
        Ensures that there are between 2 and 5 axes (inclusive)
        """
        check_length(axes, valid_lengths=VALID_NDIM, variable_name="axes")
        return axes

    @field_validator("axes", mode="after")
    @classmethod
    def _ensure_axis_types(cls, axes: Axes) -> Axes:
        """
        Ensures that the following conditions are true:

        - there are only 2 or 3 axes with type `space`
        - the axes with type `space` are last in the list of axes
        - there is only 1 axis with type `time`
        - there is only 1 axis with type `channel`
        - there is only 1 axis with a type that is not `space`, `time`, or `channel`
        """
        check_length(
            [ax for ax in axes if ax.type == "space"],
            valid_lengths=[2, 3],
            variable_name="space axes",
        )
        check_length(
            [ax for ax in axes if ax.type == "time"],
            valid_lengths=[0, 1],
            variable_name="time axes",
        )
        check_length(
            [ax for ax in axes if ax.type == "channel"],
            valid_lengths=[0, 1],
            variable_name="channel axes",
        )
        check_length(
            [ax for ax in axes if ax.type not in ["space", "time", "channel"]],
            valid_lengths=[0, 1],
            variable_name="custom axes",
        )

        axis_types = [ax.type for ax in axes]
        type_census = Counter(axis_types)
        num_spaces = type_census["space"]
        if not all(a == "space" for a in axis_types[-num_spaces:]):
            msg = (
                f"All space axes must be at the end of the axes list. "
                f"Got axes with order: {axis_types}."
            )
            raise ValueError(msg)

        num_times = type_census["time"]
        if num_times == 1 and axis_types[0] != "time":
            msg = "Time axis must be at the beginning of axis list."
            raise ValueError(msg)

        return axes

    @field_validator("axes", mode="after")
    @classmethod
    def _ensure_unique_axis_names(cls, axes: Axes) -> Axes:
        """
        Ensures that the names of the axes are unique.
        """
        try:
            unique_items_validator(axis_names := [a.name for a in axes])
        except ValueError:
            raise ValueError(f"Axis names must be unique. Got {axis_names}") from None
        return axes


class Dataset(BaseAttrs):
    """
    An element of Multiscale.datasets.
    """

    # TODO: validate that path resolves to an actual zarr array
    # TODO: can we validate that the paths must be ordered from highest resolution to
    # smallest using scale metadata?
    path: str
    coordinateTransformations: ValidTransform

    @classmethod
    def build(
        cls, *, path: str, scale: Sequence[float], translation: Sequence[float] | None
    ) -> Self:
        """
        Construct a `Dataset` from a path, a scale, and a translation.
        """
        return cls(
            path=path,
            coordinateTransformations=_build_transforms(
                scale=scale, translation=translation
            ),
        )

    @field_validator("coordinateTransformations", mode="before")
    def _ensure_scale_translation(
        transforms_obj: object,
    ) -> object:
        """
        Ensures that
        - there are only 1 or 2 transforms.
        - the first element is a scale transformation
        - the second element, if present, is a translation transform
        """
        # This is used as a before validator - to help use, we use pydantic to first
        # cast the input (which can in general anything) into a set of transformations.
        # Then we check the transformations are valid.
        #
        # This is a bit convoluted, but we do it because the default pydantic error
        # messages are a mess otherwise

        class Transforms(BaseModel):
            transforms: list[Transform]

        transforms = Transforms(transforms=transforms_obj).transforms
        check_length(transforms, valid_lengths=[1, 2], variable_name="transforms")

        transform_types = tuple(t.type for t in transforms)
        if transform_types == ("scale",) or transform_types == ("scale", "translation"):
            return transforms_obj
        elif transform_types == ("translation", "scale"):
            if isinstance(transforms[0], VectorTranslation) and isinstance(
                transforms[1], VectorScale
            ):
                # Can only do the swap if we know the vectors
                warnings.warn(
                    "Translation and scale are in the wrong order "
                    "(scale should come first). Swapping transforms.",
                    ValidationWarning,
                    stacklevel=2,
                )
                new_transforms = (
                    transforms[1],
                    VectorTranslation(
                        type="translation",
                        translation=[
                            t * s
                            for t, s in zip(
                                transforms[0].translation,
                                transforms[1].scale,
                                strict=False,
                            )
                        ],
                    ),
                )
                return new_transforms

        raise ValueError(
            "Expected a scale or (scale, translation) transform. "
            f"Got {transform_types} instead."
        )

    @field_validator("coordinateTransformations", mode="after")
    @classmethod
    def _ensure_transform_dimensionality(
        cls,
        transforms: ValidTransform,
    ) -> ValidTransform:
        """
        Ensures that the elements in the input sequence define transformations with
        identical dimensionality. If any of the transforms are defined with a path
        instead of concrete values, then no validation will be performed and the
        transforms will be returned as-is.
        """
        vector_transforms = filter(lambda v: isinstance(v, VectorTransform), transforms)
        ndims = tuple(map(_ndim, vector_transforms))  # type: ignore[arg-type]
        ndims_set = set(ndims)
        if len(ndims_set) > 1:
            msg = (
                "The transforms have inconsistent dimensionality. "
                f"Got transforms with dimensionality = {ndims}."
            )
            raise ValueError(msg)
        return transforms

    def _to_v04(self) -> DatasetV04:
        from ome_zarr_models.v04.multiscales import Dataset as DatasetV04

        return DatasetV04(
            path=self.path,
            coordinateTransformations=self.coordinateTransformations,
        )

    def _to_v06(self, *, default_cs_name: str) -> DatasetV06:
        from ome_zarr_models.v06.coordinate_transforms import CoordinateSystemIdentifier
        from ome_zarr_models.v06.multiscales import Dataset as DatasetV06

        return DatasetV06(
            path=self.path,
            coordinateTransformations=(
                _v05_transform_to_v06(self.coordinateTransformations).model_copy(
                    update={
                        "input": CoordinateSystemIdentifier(path=self.path),
                        "output": CoordinateSystemIdentifier(name=default_cs_name),
                    }
                ),
            ),
        )


def _v05_transform_to_v06(transform: ValidTransform) -> ScaleV06 | SequenceV06:
    from ome_zarr_models.common.coordinate_transformations import (
        VectorScale,
        VectorTranslation,
    )
    from ome_zarr_models.v05.coordinate_transformations import (
        PathScale,
        PathTranslation,
    )
    from ome_zarr_models.v06.coordinate_transforms import Scale as ScaleV06
    from ome_zarr_models.v06.coordinate_transforms import Sequence as SequenceV06
    from ome_zarr_models.v06.coordinate_transforms import Translation as TranslationV06

    # Scale (always present)
    if isinstance(transform[0], VectorScale):
        scale = ScaleV06(scale=tuple(transform[0].scale))
    elif isinstance(transform[0], PathScale):
        raise NotImplementedError(
            "Conversion of PathScale transforms from 0.5 to 0.6 "
            "is not currently supported."
        )

    if len(transform) == 1:
        return scale

    else:
        # Translate
        if isinstance(transform[1], VectorTranslation):
            translate = TranslationV06(translation=tuple(transform[1].translation))
        elif isinstance(transform[1], PathTranslation):
            raise NotImplementedError(
                "Conversion of PathTranslation transforms from 0.5 to 0.6 "
                "is not currently supported."
            )
        return SequenceV06(transformations=(scale, translate))
