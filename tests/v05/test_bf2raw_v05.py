def test_bf2raw_v05():
    from ome_zarr_models.v05._bf2raw import Bf2Raw

    Bf2Raw(bioformats2raw_layout=3)
