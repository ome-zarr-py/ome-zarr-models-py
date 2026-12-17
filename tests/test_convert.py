from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, assert_type

import pytest
from pydantic import ValidationError

from ome_zarr_models import (
    ConversionWarning,
    convert_version,
    v04,
    v05,
    v06,
    validate_ome_object,
)

DATA = Path(__file__).parent / "data"
VERSIONS: dict[str, Any] = {"v04": "0.4", "v05": "0.5", "v06": "0.6"}
PACKAGES: dict[str, Any] = {"0.4": v04, "0.5": v05, "0.6": v06}
OME_KEYS = {
    "multiscales",
    "plate",
    "well",
    "labels",
    "series",
    "scene",
    "bioformats2raw.layout",
}


def _load(path: Path) -> Any | None:
    """Return the OME metadata model in a `.zattrs` or `zarr.json` (if it has any)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    package = path.relative_to(DATA).parts[0]
    if package != "v04":
        data = (data.get("attributes") or {}).get("ome")
    if not (isinstance(data, dict) and OME_KEYS & data.keys()):
        return None
    cls: Any = (
        v04.OMEZarrGroupJSON
        if package == "v04"
        else PACKAGES[VERSIONS[package]].OMEMetadata
    )
    return validate_ome_object(data, cls)


FIXTURES = sorted(
    path
    for package in VERSIONS
    for path in (DATA / package).rglob("*")
    if path.name in (".zattrs", "zarr.json")
)
IDS = [str(p.relative_to(DATA)) for p in FIXTURES]


def _multiscale_05(**kwargs: Any) -> dict:
    return {
        "axes": [
            {"name": "t", "type": "time", "unit": "second"},
            {"name": "y", "type": "space", "unit": "micrometer"},
            {"name": "x", "type": "space", "unit": "micrometer"},
        ],
        "datasets": [
            {
                "path": "0",
                "coordinateTransformations": [
                    {"type": "scale", "scale": [1.0, 0.5, 0.5]},
                ],
            },
            {
                "path": "1",
                "coordinateTransformations": [
                    {"type": "scale", "scale": [1.0, 1.0, 1.0]},
                    {"type": "translation", "translation": [0.0, 0.25, 0.25]},
                ],
            },
        ],
        **kwargs,
    }


def _multiscale_06(transform: dict | None = None, **kwargs: Any) -> dict:
    transform = transform or {"type": "scale", "scale": [0.5, 0.5]}
    return {
        "coordinateSystems": [
            {
                "name": "intrinsic",
                "axes": [
                    {"name": "y", "type": "space", "unit": "micrometer"},
                    {"name": "x", "type": "space", "unit": "micrometer"},
                ],
            },
        ],
        "datasets": [
            {
                "path": "0",
                "coordinateTransformations": [
                    {
                        **transform,
                        "input": {"path": "0"},
                        "output": {"name": "intrinsic"},
                    }
                ],
            }
        ],
        **kwargs,
    }


def _label_image_04(**image_label: Any) -> v04.LabelImage:
    ms = {**_multiscale_05(), "version": "0.4"}
    return v04.LabelImage.model_validate(
        {"multiscales": [ms], "image-label": {"version": "0.4", **image_label}}
    )


# ------------------------------------------------------------------------------
# All fixtures
# ------------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("path", FIXTURES, ids=IDS)
@pytest.mark.parametrize("version", VERSIONS.values())
def test_fixture_converts_to_every_version(path: Path, version: Any) -> None:
    if (obj := _load(path)) is None:
        pytest.skip("no OME metadata")
    if isinstance(obj, v06.Scene) and version != "0.6":
        with pytest.raises(ValueError, match="no equivalent"):
            convert_version(obj, version)
        return
    assert type(convert_version(obj, version)) is getattr(
        PACKAGES[version], type(obj).__name__
    )


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("path", FIXTURES, ids=IDS)
def test_fixture_round_trip_is_exact(path: Path) -> None:
    if (obj := _load(path)) is None:
        pytest.skip("no OME metadata")
    source = VERSIONS[path.relative_to(DATA).parts[0]]
    if source == "0.6":
        pytest.skip("v0.6 can hold more than older versions")
    for via in VERSIONS.values():
        back = convert_version(convert_version(obj, via), source)
        assert back.model_dump() == obj.model_dump()


def _add_unknown_keys(obj: Any, keys: list[str]) -> list[str]:
    """Add a uniquely named unknown key to every JSON object in `obj`."""
    if isinstance(obj, (dict, list)):
        for value in list(obj.values() if isinstance(obj, dict) else obj):
            _add_unknown_keys(value, keys)
    if isinstance(obj, dict):
        keys.append(f"x-unknown-{len(keys)}")
        obj[keys[-1]] = 0
    return keys


def _convert_warned(obj: Any, version: Any) -> tuple[Any, str]:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        return convert_version(obj, version), " ".join(str(x.message) for x in w)


@pytest.mark.parametrize("version", VERSIONS.values())
@pytest.mark.parametrize("path", FIXTURES, ids=IDS)
def test_fixture_unknown_keys_survive_or_warn(path: Path, version: Any) -> None:
    if (obj := _load(path)) is None or isinstance(obj, v06.Scene):
        pytest.skip("no OME metadata (or a scene, which can't be converted)")
    whole = ("coordinate system '", "multiscale coordinateTransformations")
    if any(w in _convert_warned(obj, version)[1] for w in whole):
        pytest.skip("drops whole objects (which the warning names, not their keys)")
    doc = obj.model_dump(mode="json")
    keys = _add_unknown_keys(doc, [])
    result, warned = _convert_warned(type(obj).model_validate(doc), version)
    kept = json.dumps(result.model_dump(mode="json"))
    assert [k for k in keys if f'"{k}"' not in kept and f"'{k}'" not in warned] == []


# ------------------------------------------------------------------------------
# Upgrades
# ------------------------------------------------------------------------------


def test_upgrade_moves_axes_and_transforms() -> None:
    ms = convert_version(v05.Multiscale.model_validate(_multiscale_05()), "0.6")
    assert ms.coordinateSystems[0].name == "intrinsic"
    assert [ax.name for ax in ms.axes] == ["t", "y", "x"]
    assert ms.axes[0].unit == "second"

    first, second = ms.datasets
    assert first.transform.type == "scale"
    assert first.transform.input.path == "0"
    assert first.transform.output.name == "intrinsic"
    assert second.transform.type == "sequence"
    assert second.translation_transform.translation == [0.0, 0.25, 0.25]


def test_coordinate_system_name() -> None:
    src = v05.Multiscale.model_validate(_multiscale_05())
    ms = convert_version(src, "0.6", coordinate_system="physical")
    assert ms.coordinateSystems[0].name == "physical"
    assert ms.datasets[0].output_name == "physical"


def test_coordinate_system_never_renames() -> None:
    src = v06.Multiscale.model_validate(_multiscale_06())
    assert convert_version(src, "0.6", coordinate_system="x").datasets[
        0
    ].output_name == ("intrinsic")


def test_upgrade_folds_multiscale_transforms() -> None:
    src = v05.Multiscale.model_validate(
        _multiscale_05(
            coordinateTransformations=[
                {"type": "scale", "scale": [0.1, 2.0, 2.0]},
                {"type": "translation", "translation": [5.0, 1.0, 1.0]},
            ]
        )
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ms = convert_version(src, "0.6")

    assert ms.coordinateTransformations is None
    assert len(ms.coordinateSystems) == 1
    assert ms.axes[0].unit == "second"  # units apply to the folded values

    # a dataset that had no translation gains the multiscale's
    first, second = ms.datasets
    assert first.scale_transform.scale == pytest.approx([0.1, 1.0, 1.0])
    assert first.translation_transform.translation == pytest.approx([5.0, 1.0, 1.0])
    # a dataset's own translation is scaled too: gs * t + gt
    assert second.scale_transform.scale == pytest.approx([0.1, 2.0, 2.0])
    assert second.translation_transform.translation == pytest.approx([5.0, 1.5, 1.5])


def test_upgrade_folds_multiscale_scale_without_translation() -> None:
    ms = _multiscale_05(
        coordinateTransformations=[{"type": "scale", "scale": [0.1, 2.0, 2.0]}]
    )
    first, second = convert_version(v05.Multiscale.model_validate(ms), "0.6").datasets
    assert first.transform.type == "scale"
    assert first.scale_transform.scale == pytest.approx([0.1, 1.0, 1.0])
    # a dataset's own translation is still scaled
    assert second.translation_transform.translation == pytest.approx([0.0, 0.5, 0.5])


def test_tool_version_in_metadata_survives() -> None:
    metadata = {"method": "skimage.transform.pyramid_gaussian", "version": "0.16.1"}
    src = v05.Image.model_validate(
        {"multiscales": [_multiscale_05(metadata=metadata, type="gaussian")]}
    )
    for version in ("0.4", "0.6"):
        ms = convert_version(src, version).multiscales[0]
        assert ms.metadata == metadata
        assert ms.type == "gaussian"


def test_nested_versions_are_replaced() -> None:
    src = _label_image_04(colors=[{"label-value": 1, "rgba": [1, 2, 3, 4]}])
    assert convert_version(src, "0.5").version == "0.5"
    assert convert_version(src, "0.6").version == "0.6"
    assert (
        convert_version(convert_version(src, "0.5"), "0.4").image_label.version == "0.4"
    )


def test_large_label_ids_are_exact_in_v04() -> None:
    big = 2**53 + 1  # not representable as a float
    label = {"label-value": big}
    src = v05.LabelImage.model_validate(
        {
            "multiscales": [_multiscale_05()],
            "image-label": {"colors": [label], "properties": [label]},
        }
    )
    result = convert_version(src, "0.4").model_dump()["image-label"]
    assert result["colors"] == [label]
    assert result["colors"][0]["label-value"] == result["properties"][0]["label-value"]
    assert (
        convert_version(convert_version(src, "0.4"), "0.5").model_dump()
        == src.model_dump()
    )


def test_custom_label_properties_survive() -> None:
    src = _label_image_04(properties=[{"label-value": 1, "class": "neuron"}])
    for version in ("0.5", "0.6"):
        result = convert_version(src, version)
        assert result.model_dump()["image-label"]["properties"] == [
            {"label-value": 1, "class": "neuron"}
        ]


def test_null_label_property_survives() -> None:
    src = _label_image_04(properties=[{"label-value": 1, "class": None}])
    result = convert_version(src, "0.5").model_dump(exclude_none=False)
    assert result["image-label"]["properties"] == [{"label-value": 1, "class": None}]


def test_omero_is_untouched() -> None:
    omero = {
        "version": "0.1",
        "channels": [
            {"color": "FF0000", "window": {"min": 0, "max": 1, "start": 0, "end": 1}}
        ],
    }
    src = v05.Image.model_validate({"multiscales": [_multiscale_05()], "omero": omero})
    assert convert_version(src, "0.6").omero == src.omero
    assert convert_version(src, "0.6").omero.version == "0.1"


def test_bf2raw_plate_marker_survives() -> None:
    src = v05.Plate.model_validate(
        {
            "bioformats2raw.layout": 3,
            "plate": {
                "columns": [{"name": "1"}],
                "rows": [{"name": "A"}],
                "wells": [{"path": "A/1", "rowIndex": 0, "columnIndex": 0}],
            },
        }
    )
    assert convert_version(src, "0.4").bioformats2raw_layout == 3
    assert convert_version(src, "0.6").bioformats2raw_layout == 3


# ------------------------------------------------------------------------------
# Downgrades
# ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("transform", "expected"),
    [
        (
            {"type": "scale", "scale": [0.5, 0.5]},
            [{"type": "scale", "scale": [0.5, 0.5]}],
        ),
        ({"type": "identity"}, [{"type": "scale", "scale": [1.0, 1.0]}]),
        (
            {
                "type": "sequence",
                "transformations": [
                    {"type": "scale", "scale": [0.5, 0.5]},
                    {"type": "translation", "translation": [1.0, 2.0]},
                ],
            },
            [
                {"type": "scale", "scale": [0.5, 0.5]},
                {"type": "translation", "translation": [1.0, 2.0]},
            ],
        ),
    ],
)
@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_downgrade_transforms(transform: dict, expected: list, version: Any) -> None:
    src = v06.Multiscale.model_validate(_multiscale_06(transform))
    # NOTE: a clean downgrade must not warn (pytest is configured to raise on warnings)
    ms = convert_version(src, version)
    assert ms.model_dump()["datasets"][0]["coordinateTransformations"] == expected
    assert [ax.name for ax in ms.axes] == ["y", "x"]


def test_downgrade_drops_with_a_single_warning() -> None:
    src = v06.Image.model_validate(
        {
            "multiscales": [
                _multiscale_06(
                    coordinateSystems=[
                        {
                            "name": "intrinsic",
                            "axes": [
                                {"name": "y", "type": "space", "longName": "Y axis"},
                                {"name": "x", "type": "space", "discrete": False},
                            ],
                        },
                        {
                            "name": "other",
                            "axes": [
                                {"name": "y", "type": "space"},
                                {"name": "x", "type": "space"},
                            ],
                        },
                    ],
                    coordinateTransformations=[
                        {
                            "type": "scale",
                            "scale": [2.0, 2.0],
                            "input": {"name": "intrinsic"},
                            "output": {"name": "other"},
                        }
                    ],
                )
            ]
        }
    )
    with pytest.warns(ConversionWarning) as record:
        ms = convert_version(src, "0.4").multiscales[0]
    assert len(record) == 1
    message = str(record[0].message)
    assert record[0].filename == __file__
    for text in (
        "coordinate system 'other'",
        "multiscale coordinateTransformations",
        "axis 'y' longName",
        "axis 'x' discrete",
    ):
        assert text in message
    assert [ax.name for ax in ms.axes] == ["y", "x"]
    assert ms.datasets[0].coordinateTransformations[0].scale == [0.5, 0.5]


def test_conversion_warning_can_be_an_error() -> None:
    src = v06.Multiscale.model_validate(
        _multiscale_06(
            coordinateSystems=[
                {
                    "name": "intrinsic",
                    "axes": [
                        {"name": "y", "type": "space", "longName": "Y"},
                        {"name": "x", "type": "space"},
                    ],
                }
            ]
        )
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=ConversionWarning)
        with pytest.raises(ConversionWarning):
            convert_version(src, "0.5")


def test_label_color_extras_survive() -> None:
    colors = [{"label-value": 1, "rgba": [1, 2, 3, 4], "note": "x"}]
    src = v05.LabelImage.model_validate(
        {"multiscales": [_multiscale_05()], "image-label": {"colors": colors}}
    )
    for version in ("0.4", "0.6"):  # (warnings are errors)
        converted = convert_version(src, version)
        assert converted.model_dump()["image-label"]["colors"] == colors


def test_unknown_keys_survive() -> None:
    ms = {**_multiscale_05(), "tool:key": 1}
    src = v05.Image.model_validate({"multiscales": [ms], "_creator": {"name": "me"}})
    for version in ("0.4", "0.6"):  # (warnings are errors)
        dumped = convert_version(src, version).model_dump()
        assert dumped["_creator"] == {"name": "me"}
        assert dumped["multiscales"][0]["tool:key"] == 1


def test_group_unknown_keys_survive() -> None:
    META = {"kind": "inline", "metadata": {}}
    group = v05.OMEZarrGroupJSON.model_validate(
        {
            "zarr_format": 3,
            "node_type": "group",
            "consolidated_metadata": META,
            "attributes": {
                "ome": {"version": "0.5", "multiscales": [_multiscale_05()]}
            },
        }
    )
    for version in ("0.5", "0.6"):  # (warnings are errors)
        extra = convert_version(group, version).model_extra
        assert extra == {"consolidated_metadata": META}
    with pytest.warns(ConversionWarning, match="'consolidated_metadata'"):
        convert_version(group, "0.4")


UNKNOWN_KEY = "tool:key"


def test_unknown_keys_of_dataset_input_output_warn() -> None:
    ms = _multiscale_06()
    ms["datasets"][0]["coordinateTransformations"][0]["input"][UNKNOWN_KEY] = 1
    src = v06.Image.model_validate({"multiscales": [ms]})
    with pytest.warns(ConversionWarning, match=f"'{UNKNOWN_KEY}'"):
        convert_version(src, "0.5")


def test_unknown_keys_of_intrinsic_coordinate_system_warn() -> None:
    ms = _multiscale_06()
    ms["coordinateSystems"][0][UNKNOWN_KEY] = 1
    src = v06.Image.model_validate({"multiscales": [ms]})
    with pytest.warns(ConversionWarning, match=f"'{UNKNOWN_KEY}'"):
        convert_version(src, "0.5")


def test_unknown_keys_of_dataset_transformations_survive() -> None:
    ms = _multiscale_05()
    ms["datasets"][0]["coordinateTransformations"] = [
        {"type": "scale", "scale": [1.0, 0.5, 0.5], UNKNOWN_KEY: 1},
        {"type": "translation", "translation": [0.0, 1.0, 1.0], UNKNOWN_KEY: 2},
    ]
    src = v05.Image.model_validate({"multiscales": [ms]})
    upgraded = convert_version(src, "0.6")  # (warnings are errors)
    (sequence,) = upgraded.multiscales[0].datasets[0].coordinateTransformations
    steps = sequence.transformations  # type: ignore[union-attr]
    assert [t.model_extra for t in steps] == [{UNKNOWN_KEY: 1}, {UNKNOWN_KEY: 2}]
    assert convert_version(upgraded, "0.5").model_dump() == src.model_dump()


def test_unknown_keys_of_multiscale_transformations_warn() -> None:
    # (they're folded into each dataset's transformation, so have nowhere to go)
    overall = [{"type": "scale", "scale": [1.0, 2.0, 2.0], UNKNOWN_KEY: 1}]
    src = v05.Image.model_validate(
        {"multiscales": [_multiscale_05(coordinateTransformations=overall)]}
    )
    with pytest.warns(ConversionWarning, match=f"transformation key '{UNKNOWN_KEY}'"):
        convert_version(src, "0.6")


def test_scene_cannot_be_downgraded() -> None:
    scene = v06.Scene.model_validate(
        {
            "scene": {
                "coordinateSystems": [
                    {
                        "name": "world",
                        "axes": [
                            {"name": "y", "type": "space"},
                            {"name": "x", "type": "space"},
                        ],
                    }
                ],
                "coordinateTransformations": [
                    {
                        "type": "identity",
                        "input": {"path": "a", "name": "intrinsic"},
                        "output": {"name": "world"},
                    }
                ],
            }
        }
    )
    with pytest.raises(ValueError, match="no equivalent of 'Scene'"):
        convert_version(scene, "0.5")  # type: ignore
    assert convert_version(scene, "0.6") == scene


# ------------------------------------------------------------------------------
# Things that are not representable
# ------------------------------------------------------------------------------


def test_transform_at_path() -> None:
    # (v0.4/v0.5 may store a scale in a Zarr array; v0.6 only inline)
    ts = [{"type": "scale", "path": "s"}]
    axes = [{"name": n, "type": "space"} for n in "yx"]
    src = v05.Multiscale(
        axes=axes, datasets=[{"path": "0", "coordinateTransformations": ts}]
    )
    with pytest.raises(ValueError, match="stored in a Zarr array"):
        convert_version(src, "0.6")
    assert convert_version(src, "0.4").datasets[0].scale_transform.path == "s"
    # (and a stray `path` next to an inline v0.6 scale is dropped on the way down)
    ms = _multiscale_06()
    ms["datasets"][0]["coordinateTransformations"][0]["path"] = "s"
    with pytest.warns(ConversionWarning, match="scale key 'path'"):
        down = convert_version(v06.Multiscale.model_validate(ms), "0.5")
    assert down.datasets[0].scale_transform.path is None


def test_array_axes_raise_on_downgrade() -> None:
    # (v0.6 multiscales allow these with a warning, older versions require "space")
    axes = [{"name": n, "type": "array"} for n in "yx"]
    ms = _multiscale_06(coordinateSystems=[{"name": "intrinsic", "axes": axes}])
    with pytest.warns(Warning, match="only allowed by the JSON schema"):
        src = v06.Multiscale.model_validate(ms)
    with pytest.raises(ValidationError):
        convert_version(src, "0.5")


def test_unsupported_input() -> None:
    with pytest.raises(TypeError, match="Cannot convert"):
        convert_version({"version": "0.5"}, "0.6")  # type: ignore
    src = v05.Multiscale.model_validate(_multiscale_05())
    with pytest.raises(ValueError, match="Unknown version"):
        convert_version(src, "0.7")  # type: ignore


# ------------------------------------------------------------------------------
# General behavior
# ------------------------------------------------------------------------------


def test_same_version_normalizes_prerelease_tag() -> None:
    doc = {"version": "0.6.dev4", "labels": ["a"]}
    with pytest.warns(Warning, match="pre-release"):
        src = v06.LabelsGroup.model_validate(doc)
    result = convert_version(src, "0.6")
    assert result.version == "0.6"
    assert result is not src


def test_source_is_not_modified_or_aliased() -> None:
    metadata = {"nested": {"a": 1}}
    src = v05.Image.model_validate({"multiscales": [_multiscale_05(metadata=metadata)]})
    before = src.model_dump()
    result = convert_version(src, "0.6")
    assert src.model_dump() == before
    assert result.multiscales[0].metadata == metadata
    assert result.multiscales[0].metadata is not src.multiscales[0].metadata


def test_uri_is_not_carried_over() -> None:
    src = v04.Image.model_validate(
        {"multiscales": [{**_multiscale_05(), "version": "0.4"}]}
    )
    src.uri = "/some/path/.zattrs"
    assert convert_version(src, "0.4").uri is None


def test_subclass_converts_to_its_parent_kind() -> None:
    class MyImage(v05.Image):
        datasets: list | None = None  # clashes with a key of the spec's `Multiscale`

    src = MyImage.model_validate({"multiscales": [_multiscale_05()]})
    assert type(convert_version(src, "0.6")) is v06.Image


@pytest.mark.parametrize("target", ["0.5", "0.6"])
def test_group_json_keeps_extra_attributes(target: Any) -> None:
    src = v05.OMEZarrGroupJSON.model_validate(
        {
            "attributes": {
                "other": {"keep": "me"},
                "ome": {"version": "0.5", "multiscales": [_multiscale_05()]},
            }
        }
    )
    result = convert_version(src, target)
    assert type(result) is PACKAGES[target].OMEZarrGroupJSON
    assert result.attributes.ome.version == target
    assert result.attributes.model_extra == {"other": {"keep": "me"}}


def test_group_json_to_v04_returns_the_document() -> None:
    ome = {"version": "0.5", "multiscales": [_multiscale_05()]}
    plain = v05.OMEZarrGroupJSON.model_validate({"attributes": {"ome": ome}})
    assert isinstance(convert_version(plain, "0.4"), v04.Image)

    extra = v05.OMEAttributes.model_validate({"other": 1, "ome": ome})
    with pytest.warns(ConversionWarning, match="attribute 'other'"):
        assert isinstance(convert_version(extra, "0.4"), v04.Image)


def test_static_return_types() -> None:
    image = v04.Image.model_validate(
        {"multiscales": [{**_multiscale_05(), "version": "0.4"}]}
    )
    assert_type(convert_version(image, "0.4"), v04.Image)
    assert_type(convert_version(image, "0.5"), v05.Image)
    assert_type(convert_version(image, "0.6"), v06.Image)
    label = _label_image_04()
    assert_type(convert_version(label, "0.6"), v06.LabelImage)
    assert_type(convert_version(image.multiscales[0], "0.6"), v06.Multiscale)
