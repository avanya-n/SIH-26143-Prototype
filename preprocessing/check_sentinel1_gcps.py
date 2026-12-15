
import rasterio

files = [
    "results/satellite/sentinel1_vv_20261209.tif",
    "results/satellite/sentinel1_vh_20261209.tif"
]

for path in files:
    print("\n===================================")
    print("FILE:", path)

    with rasterio.open(path) as src:
        print("Dimensions:", src.width, "x", src.height)
        print("CRS:", src.crs)
        print("Transform:", src.transform)

        gcps, gcp_crs = src.gcps

        print("GCP CRS:", gcp_crs)
        print("Number of GCPs:", len(gcps))

        for gcp in gcps[:10]:
            print(
                "Pixel:", gcp.col,
                "Line:", gcp.row,
                "Longitude:", gcp.x,
                "Latitude:", gcp.y
            )

print("\nGCP inspection completed.")
