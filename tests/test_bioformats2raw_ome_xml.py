from typing import Literal
from unittest.mock import patch

import pytest
import zarr
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync

from ome_zarr_models.v04.bioformats2raw import BioFormats2Raw as BioFormats2Rawv04
from ome_zarr_models.v05.bioformats2raw import BioFormats2Raw as BioFormats2Rawv05
from ome_zarr_models.v06.bioformats2raw import BioFormats2Raw as BioFormats2Rawv06

OME_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
  <Image ID="Image:0" Name="Synthetic">
    <Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint8"
            SizeX="2" SizeY="3" SizeZ="1" SizeC="1" SizeT="1">
      <Channel ID="Channel:0:0" SamplesPerPixel="1"/>
      <MetadataOnly/>
    </Pixels>
  </Image>
</OME>
"""


@pytest.mark.parametrize(
    ("model", "zarr_format"),
    [
        (BioFormats2Rawv04, 2),
        (BioFormats2Rawv05, 3),
        (BioFormats2Rawv06, 3),
    ],
)
def test_get_ome_xml(
    model: type[BioFormats2Rawv04 | BioFormats2Rawv05 | BioFormats2Rawv06],
    zarr_format: Literal[2, 3],
) -> None:
    root = zarr.create_group(zarr.storage.MemoryStore(), zarr_format=zarr_format)
    group = root.create_group("sample")
    sidecar = group.store_path / "OME" / "METADATA.ome.xml"
    data = default_buffer_prototype().buffer.from_bytes(OME_XML)
    sync(sidecar.set(data))

    metadata = model.get_ome_xml(group)
    assert metadata is not None
    assert metadata.images[0].name == "Synthetic"
    assert metadata.images[0].pixels.size_y == 3
    assert model.get_ome_xml(root) is None


def test_get_ome_xml_without_extra() -> None:
    group = zarr.create_group(zarr.storage.MemoryStore())
    with (
        patch.dict("sys.modules", {"ome_types": None}),
        pytest.raises(ImportError, match=r"ome-zarr-models\[ome-xml\]"),
    ):
        BioFormats2Rawv06.get_ome_xml(group)
