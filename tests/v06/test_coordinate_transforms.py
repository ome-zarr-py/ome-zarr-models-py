import re

import pytest
from pydantic import ValidationError

from ome_zarr_models.v06.coordinate_transforms import (
    Affine,
    Bijection,
    ByDimension,
    ByDimensionTransform,
    CoordinateSystemIdentifier,
    Identity,
    MapAxis,
    NoAffineError,
    ProjectAxis,
    Rotation,
    Scale,
    Sequence,
    Transform,
    Translation,
)


@pytest.mark.parametrize("transform_cls", (Affine, Rotation))
def test_no_parameters(transform_cls: type[Transform]) -> None:
    # Check that errors are raised with classes that require either parameters,
    # OR paths to a Zarr array with those parameters.
    with pytest.raises(ValidationError, match=r"One of .* or 'path' must be given"):
        transform_cls()  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "transform, inverse_expected",
    [
        (Identity(), Identity()),
        (MapAxis(mapAxis=(2, 0, 1)), MapAxis(mapAxis=(1, 2, 0))),
        (Translation(translation=(-1, 23)), Translation(translation=(1, -23))),
        (Scale(scale=(-1, 2, 0.5)), Scale(scale=(-1, 0.5, 2))),
        (
            Rotation(rotation=(((0, 1), (-1, 0)))),
            Rotation(rotation=(((0, -1), (1, 0)))),
        ),
        (
            Affine(affine=((1, 0, 0, 2), (0, 1, 0, -5), (0, 0, 1, 0))),
            Affine(affine=((1, 0, 0, -2), (0, 1, 0, 5), (0, 0, 1, 0))),
        ),
        (
            Sequence(
                transformations=(
                    Scale(scale=(0.5, -2)),
                    Translation(translation=(2, -9)),
                )
            ),
            Sequence(
                transformations=(
                    Translation(translation=(-2, 9)),
                    Scale(scale=(2, -0.5)),
                )
            ),
        ),
        (
            Bijection(forward=Scale(scale=(4,)), inverse=Scale(scale=(1 / 4,))),
            Bijection(forward=Scale(scale=(1 / 4,)), inverse=Scale(scale=(4,))),
        ),
    ],
)
def test_inverse(transform: Transform, inverse_expected: Transform) -> None:
    # Manually set coordinate systems to check they're correctly swapped in inverse
    transform = transform.model_copy(
        update={
            "input": CoordinateSystemIdentifier(name="input_system"),
            "output": CoordinateSystemIdentifier(name="output_system"),
        }
    )
    inverse_expect = inverse_expected.model_copy(
        update={
            "input": CoordinateSystemIdentifier(name="output_system"),
            "output": CoordinateSystemIdentifier(name="input_system"),
        }
    )
    assert transform.get_inverse() == inverse_expect


@pytest.mark.parametrize(
    "transform, expected_point",
    (
        (Identity(), (0, 1, 2)),
        (MapAxis(mapAxis=(2, 0, 1)), (2, 0, 1)),
        (Translation(translation=(3.2, 10.2, 7.5)), (3.2, 11.2, 9.5)),
        (Scale(scale=(1, 0.5, 2)), (0, 0.5, 4)),
        (Affine(affine=((1, 0, 0, 10), (0, 1, 0, -4), (0, 0, 1, 2))), (10, -3, 4)),
        # TODO: change the rotation matrix to not the identity
        (Rotation(rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1))), (0, 1, 2)),
        # TODO: change the matrix part of the affine to not the identity
        (Affine(affine=((1, 0, 0, 2), (0, 1, 0, -5), (0, 0, 1, 0))), (2, -4, 2)),
        (
            Sequence(
                transformations=(
                    Scale(scale=(1, 0.5, 2)),
                    Translation(translation=(0, 1, 2)),
                )
            ),
            (0, 1.5, 6),
        ),
        (
            ByDimension(
                transformations=(
                    ByDimensionTransform(
                        transformation=Scale(scale=(4,)),
                        inputAxes=(2,),
                        outputAxes=(1,),
                    ),
                    ByDimensionTransform(
                        transformation=Translation(translation=(0.1, 0.3)),
                        inputAxes=(1, 0),
                        outputAxes=(0, 2),
                    ),
                )
            ),
            (1.1, 8.0, 0.3),
        ),
    ),
)
def test_transform_point(
    transform: Transform, expected_point: tuple[int, int, int]
) -> None:
    """
    Test transforming a single point.
    """
    actual_point = transform.transform_point((0, 1, 2))
    assert actual_point == expected_point


@pytest.mark.parametrize(
    "transform, expected_point",
    (
        (Identity(), (0, 1, 2)),
        (Translation(translation=(3.2, 10.2, 7.5)), (-3.2, -9.2, -5.5)),
        (Scale(scale=(1, 0.5, 2)), (0, 2, 1)),
        (
            ByDimension(
                transformations=(
                    ByDimensionTransform(
                        transformation=Scale(scale=(4,)),
                        inputAxes=(2,),
                        outputAxes=(1,),
                    ),
                    ByDimensionTransform(
                        transformation=Translation(translation=(0.1, 0.3)),
                        inputAxes=(1, 0),
                        outputAxes=(0, 2),
                    ),
                )
            ),
            (1.7, -0.1, 1 / 4),
        ),
    ),
)
def test_inverse_transform_point(
    transform: Transform, expected_point: tuple[int, int, int]
) -> None:
    """
    Test transforming a single point.
    """
    actual_point = transform.get_inverse().transform_point((0, 1, 2))
    assert actual_point == expected_point


@pytest.mark.parametrize(
    "transform, expected_affine",
    (
        (
            Translation(translation=(1, 2, 3)),
            ((1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 2.0), (0.0, 0.0, 1.0, 3.0)),
        ),
        (
            MapAxis(mapAxis=(2, 0, 1)),
            ((0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0)),
        ),
        (
            Scale(scale=(-1, 5, 0.2)),
            ((-1.0, 0.0, 0.0, 0.0), (0.0, 5.0, 0.0, 0.0), (0.0, 0.0, 0.2, 0.0)),
        ),
        (
            Rotation(rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1))),
            ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)),
        ),
        (
            Sequence(
                transformations=(
                    Scale(scale=(-1, 5, 0.2)),
                    Rotation(rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1))),
                    Translation(translation=(1, 2, 3)),
                )
            ),
            ((-1.0, 0.0, 0.0, 1.0), (0.0, 5.0, 0.0, 2.0), (0.0, 0.0, 0.2, 3.0)),
        ),
        (
            Rotation(rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1))),
            ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)),
        ),
        (
            Bijection(
                forward=Translation(translation=(1, 2, -4)),
                inverse=Translation(translation=(-1, -2, 4)),
            ),
            ((1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 2.0), (0.0, 0.0, 1.0, -4.0)),
        ),
        (
            Affine(
                affine=(
                    (1.0, 0.0, 0.0, 1.0),
                    (0.0, 1.0, 0.0, 2.0),
                    (0.0, 0.0, 1.0, -4.0),
                )
            ),
            ((1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 2.0), (0.0, 0.0, 1.0, -4.0)),
        ),
    ),
)
def test_as_affine(
    transform: Transform, expected_affine: tuple[tuple[int, ...], ...]
) -> None:
    """
    Test transforming a single point.
    """
    actual_affine = transform.as_affine()
    assert actual_affine.affine_matrix == expected_affine

    point = (-5, 2, 1)
    assert actual_affine.transform_point(point) == transform.transform_point(point)


@pytest.mark.parametrize(
    "transform",
    (
        Identity(),
        Sequence(
            transformations=(
                Translation(translation=(1,)),
                Identity(),
            )
        ),
        Bijection(
            forward=Identity(),
            inverse=Identity(),
        ),
    ),
)
def test_no_affine(transform: Transform) -> None:
    with pytest.raises(NoAffineError):
        transform.as_affine()


def test_invalid_affine() -> None:
    with pytest.raises(
        ValidationError,
        match=re.escape("Row lengths in affine matrix ([1, 2]) are not all equal."),
    ):
        Affine(affine=((1,), (1, 2)))


def test_affine_dimension_mismatch() -> None:
    # in 2, out 2
    t = Affine(affine=((1, 0, 0), (0, 1, 0)))
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Dimensionality of point (1) does not match dimensionality of transform (2)"
        ),
    ):
        t.transform_point((1,))


def test_affine_dimension_mismatch_rectangle() -> None:
    # in 2, out 3
    t = Affine(affine=((1, 0, 0), (0, 1, 0), (0, 0, 0)))
    t.transform_point((1, 1))


def test_validate_mapaxis() -> None:
    with pytest.raises(
        ValidationError, match=re.escape("Not all axes present from 0 to 2")
    ):
        MapAxis(mapAxis=(0, 3, 1))


def test_by_dimension_rotation_inverse() -> None:
    transform = ByDimension(
        transformations=(
            ByDimensionTransform(
                transformation=Rotation(rotation=((0, -1), (1, 0))),
                inputAxes=(0, 1),
                outputAxes=(0, 1),
            ),
        )
    )
    rotated = transform.transform_point((2, 3, 4))
    assert rotated == (-3, 2, 4)
    assert transform.get_inverse().transform_point(rotated) == (2, 3, 4)


def test_rectangular_rotation_has_no_inverse() -> None:
    rotation = Rotation(rotation=((1, 0, 0), (0, 1, 0)))
    assert not rotation.has_inverse


def test_none_rotation() -> None:
    with pytest.raises(
        ValidationError, match="Provided matrix is not a pure rotation matrix"
    ):
        Rotation(rotation=((0, 2), (-1, 0)))


def test_project_axis_both_none() -> None:
    """Test that ProjectAxis raises an error when both fields are None."""
    with pytest.raises(
        ValidationError,
        match=re.escape(
            "At least one of 'createdOutputs' or 'droppedInputs' must be set."
        ),
    ):
        ProjectAxis()


def test_project_axis_created_outputs_only() -> None:
    """Test that ProjectAxis accepts only createdOutputs."""
    pa = ProjectAxis(createdOutputs=(0, 1))
    assert pa.createdOutputs == (0, 1)
    assert pa.droppedInputs is None


def test_project_axis_dropped_inputs_only() -> None:
    """Test that ProjectAxis accepts only droppedInputs."""
    pa = ProjectAxis(droppedInputs=(2,))
    assert pa.droppedInputs == (2,)
    assert pa.createdOutputs is None
