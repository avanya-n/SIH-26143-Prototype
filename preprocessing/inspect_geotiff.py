
import rasterio
import os

tiff_path = os.path.join(
    "data",
    "raw",
    "oilspill-detection-dataset-lfs",
    "RASTER",
    "IMG-TIFF",
    "16-BIT",
    "IMG_01_TILE_001.tiff"
)

print("=" * 50)
print("       TERRAWATCH AI")
print("       GEOTIFF METADATA INSPECTION")
print("=" * 50)

with rasterio.open(tiff_path) as src:

    print("\nFILE INFORMATION")
    print("File:", os.path.basename(tiff_path))
    print("Width:", src.width)
    print("Height:", src.height)
    print("Bands:", src.count)
    print("Data type:", src.dtypes)

    print("\nGEOGRAPHICAL INFORMATION")
    print("CRS:", src.crs)
    print("Transform:", src.transform)
    print("Bounds:", src.bounds)

    print("\nADDITIONAL INFORMATION")
    print("NoData value:", src.nodata)
    print("Resolution:", src.res)

    if src.crs is not None:
        print("\nGeographical metadata is available.")
    else:
        print("\nWARNING: No CRS information found.")

print("\nINSPECTION COMPLETED")
