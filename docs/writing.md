---
icon: material/content-save
title: Writing OME-Zarr
---

# Writing OME-Zarr

[`yaozarrs.write.v05`][] and [`yaozarrs.write.v06`][] write complete OME-Zarr
stores (metadata *and* array data) to a local directory or an S3 URI.  Both have
the same functions (use the one matching your metadata models), and v0.6 adds
[`write_scene`][yaozarrs.write.v06.write_scene] and
[`SceneBuilder`][yaozarrs.write.v06.SceneBuilder], for
[scenes](ome_zarr_guide/index.md#working-with-scenes).

Writing needs an array backend, see [Array writer backends](#array-writer-backends).
Remote destinations use the zarr-python writer by default (pass fsspec options
with `storage_options=`, as in `open_group`).  `writer="tensorstore"` is also
possible for remote destinations, but only for AWS S3 and GCS, using
tensorstore's own credential lookup: it doesn't take `storage_options`, or use
`AWS_ENDPOINT_URL` (so not for S3-compatible stores such as MinIO).
S3 destinations need the `storage` extra (`pip install "yaozarrs[storage]"`).
Other filesystems may additionally need their own fsspec package (e.g. `gcsfs`
for `gs://`).

## The general pattern

1. Build the metadata model that matches your data (see the [Guide to
   OME-Zarr](ome_zarr_guide/index.md)): an `Image`, a `Plate`, a `Bf2Raw`
   collection, or (v0.6) a `Scene`.
2. Pass your model and data to a [high level `write_*`
   function](#high-level-functions), or a [lower level
   builder](#builders).

Each `Dataset` (resolution level) in an image's multiscale becomes one array in
the store, so functions that take arrays (or `(shape, dtype)` pairs) expect one
per dataset, in the same order.

```python
import numpy as np

from yaozarrs import DimSpec, v06
from yaozarrs.write.v06 import prepare_image, write_image

dims = [
    DimSpec(name="y", scale=0.1, unit="micrometer"),
    DimSpec(name="x", scale=0.1, unit="micrometer"),
]
image = v06.Image(multiscales=[v06.Multiscale.from_dims(dims)])
data = np.zeros((256, 256), dtype=np.uint16)

# all at once
write_image("image.ome.zarr", image, data)

# or: create the hierarchy with empty arrays, and fill them yourself
path, arrays = prepare_image("prepared.ome.zarr", image, (data.shape, data.dtype))
arrays["0"][:] = data
```

## High level functions

These take all the data at once, write it, and return the path to the root of
the store. Local destinations return a `pathlib.Path`; remote destinations return
the URI string.

| Function | Writes | |
| -------- | ------ | - |
| `write_image` | an image (with optional labels) | [v0.5][yaozarrs.write.v05.write_image] · [v0.6][yaozarrs.write.v06.write_image] |
| `write_plate` | a multi-well plate | [v0.5][yaozarrs.write.v05.write_plate] · [v0.6][yaozarrs.write.v06.write_plate] |
| `write_bioformats2raw` | a bioformats2raw collection | [v0.5][yaozarrs.write.v05.write_bioformats2raw] · [v0.6][yaozarrs.write.v06.write_bioformats2raw] |
| `write_scene` | a scene of images | [v0.6][yaozarrs.write.v06.write_scene] |

## Builders

When you don't have all the data up front, or want more control over how it's
written, use `prepare_image` or a builder:

| Function | Prepares | |
| -------- | -------- | - |
| `prepare_image` | an image | [v0.5][yaozarrs.write.v05.prepare_image] · [v0.6][yaozarrs.write.v06.prepare_image] |
| `LabelsBuilder` | the label images of an image | [v0.5][yaozarrs.write.v05.LabelsBuilder] · [v0.6][yaozarrs.write.v06.LabelsBuilder] |
| `PlateBuilder` | a multi-well plate | [v0.5][yaozarrs.write.v05.PlateBuilder] · [v0.6][yaozarrs.write.v06.PlateBuilder] |
| `Bf2RawBuilder` | a bioformats2raw collection | [v0.5][yaozarrs.write.v05.Bf2RawBuilder] · [v0.6][yaozarrs.write.v06.Bf2RawBuilder] |
| `SceneBuilder` | a scene of images | [v0.6][yaozarrs.write.v06.SceneBuilder] |

`prepare_image` writes the metadata, creates empty arrays, and gives them back
to you (keyed by path) to fill however you like (chunk by chunk, in parallel,
...).  The builders can be used in three ways:

- **incremental**: write one well, label or image at a time (e.g.
  `PlateBuilder.write_well()`), and the parent's metadata (the plate, labels, or
  bioformats2raw series list) is updated after each one.
- **prepare-only**: register everything with `add_*()`, then `prepare()` creates
  the whole hierarchy with empty arrays, as `prepare_image` does.
- **create now, write later**: `Bf2RawBuilder.prepare_series()` adds one series
  at a time with empty arrays, for you to fill whenever you like.  Each series
  is listed only once its arrays exist, so the collection is valid after every
  call, and you can keep adding series (e.g. as a model's output tiles arrive).

For plates and bioformats2raw collections, the builders are usually the easier
choice.

## Array writer backends

Every function takes a `writer` argument, which picks the library that creates
the arrays:

- `"zarr"`: [zarr-python](https://github.com/zarr-developers/zarr-python),
  `pip install "yaozarrs[write-zarr]"`
- `"tensorstore"`: [tensorstore](https://github.com/google/tensorstore),
  `pip install "yaozarrs[write-tensorstore]"`
- `"auto"` (the default): tensorstore if it's installed, zarr-python otherwise
  (and always zarr-python for a remote destination)
- your own function, see [Custom writers](#custom-writers)

## Custom writers

!!! warning "Advanced"
    Not needed for most users.  Skip this if the built-in zarr-python or
    tensorstore backends work for you.

::: yaozarrs.write._common._arrays.CreateArrayFunc
      options:
        heading_level: 3
        heading: "CreateArrayFunc"
        show_root_heading: true
        show_source: false

## Types

The type hints used in the signatures of both modules.  (They aren't importable:
they're only there for type checkers, and for these docs.)

::: yaozarrs.write._common._arrays.ArrayLike
      options:
        heading_level: 3
        heading: "ArrayLike"
        show_root_heading: true

::: yaozarrs.write._common._arrays.ArrayOrPyramid
      options:
        heading_level: 3
        heading: "ArrayOrPyramid"
        show_root_heading: true

::: yaozarrs.write._common._arrays.ShapeLike
      options:
        heading_level: 3
        heading: "ShapeLike"
        show_root_heading: true

::: yaozarrs.write._common._arrays.ShapeAndDType
      options:
        heading_level: 3
        heading: "ShapeAndDType"
        show_root_heading: true

::: yaozarrs.write._common._arrays.ShapeAndDTypeOrPyramid
      options:
        heading_level: 3
        heading: "ShapeAndDTypeOrPyramid"
        show_root_heading: true

::: yaozarrs.write._common._arrays.ZarrWriter
      options:
        heading_level: 3
        heading: "ZarrWriter"
        show_root_heading: true

::: yaozarrs.write._common._arrays.WriterName
      options:
        heading_level: 3
        heading: "WriterName"
        show_root_heading: true

::: yaozarrs.write._common._arrays.CompressionName
      options:
        heading_level: 3
        heading: "CompressionName"
        show_root_heading: true

::: yaozarrs.write._common._arrays.AnyZarrArray
      options:
        heading_level: 3
        heading: "AnyZarrArray"
        show_root_heading: true

::: yaozarrs.write._common._builders.Image
      options:
        heading_level: 3
        heading: "Image"
        show_root_heading: true

::: yaozarrs.write._common._builders.LabelImage
      options:
        heading_level: 3
        heading: "LabelImage"
        show_root_heading: true

::: yaozarrs.write._common._builders.ImageWithDatasets
      options:
        heading_level: 3
        heading: "ImageWithDatasets"
        show_root_heading: true

::: yaozarrs.write._common._builders.ImageWithShapeSpecs
      options:
        heading_level: 3
        heading: "ImageWithShapeSpecs"
        show_root_heading: true
