
import rasterio
import os

files = {
    "VV": "results/satellite/sentinel1_vv_20261209.tif",
    "VH": "results/satellite/sentinel1_vh_20261209.tif"
}

print("=" * 55)
print("TERRAWATCH AI - SENTINEL-1 METADATA INSPECTION")
print("=" * 55)

for band, path in files.items():

    print(f"\n--- {band} BAND ---")

    if not os.path.exists(path):
        print("File not found:", path)
        continue

    with rasterio.open(path) as src:

        print("Dimensions:", src.width, "x", src.height)
        print("Number of bands:", src.count)
        print("CRS:", src.crs)
        print("Bounds:", src.bounds)
        print("Data type:", src.dtypes)
        print("NoData:", src.nodata)
        print("File size:",
              round(os.path.getsize(path) / (1024 * 1024), 2),
              "MB")

print("\nMETADATA INSPECTION COMPLETED")
