
import os
import rasterio

SAMPLE_ID = "IMG_07_TILE_001"

PATH = os.path.join(
    "data",
    "raw",
    "oilspill-detection-dataset-lfs",
    "RASTER",
    "IMG-TIFF",
    "16-BIT",
    SAMPLE_ID + ".tiff"
)

print("=" * 55)
print("TERRAWATCH AI - ACQUISITION METADATA")
print("=" * 55)

with rasterio.open(PATH) as src:

    print("\nGENERAL METADATA")

    for key, value in src.meta.items():
        print(key, ":", value)

    print("\nTIFF TAGS")

    for key, value in src.tags().items():
        print(key, ":", value)

    print("\nALL METADATA NAMESPACES")

    for namespace in src.tag_namespaces():
        print("\nNamespace:", namespace)

        tags = src.tags(ns=namespace)

        for key, value in tags.items():
            print(key, ":", value)

print("\nINSPECTION COMPLETED")
