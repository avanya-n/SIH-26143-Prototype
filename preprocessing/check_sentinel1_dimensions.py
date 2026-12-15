import rasterio

files = [
    "results/satellite/sentinel1_vv_20261209.tif",
    "results/satellite/sentinel1_vh_20261209.tif",
]

for file in files:
    print("\n===================================")
    print("FILE:", file)

    with rasterio.open(file) as src:
        print("Width:", src.width)
        print("Height:", src.height)
        print("Raster array shape:", src.read(1).shape)
        print("CRS:", src.crs)
        print("Transform:", src.transform)
        print("Bounds:", src.bounds)

        print("\nTIFF tags:")
        print(src.tags())

        print("\nImage structure:")
        print(src.tags(ns="IMAGE_STRUCTURE"))

print("\nDimension inspection completed.")