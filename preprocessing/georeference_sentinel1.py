
import os
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import reproject, Resampling

FILES = {
    "VV": "results/satellite/sentinel1_vv_20261209.tif",
    "VH": "results/satellite/sentinel1_vh_20261209.tif"
}

OUTPUT_DIR = "results/satellite/georeferenced"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("TERRAWATCH AI")
print("SENTINEL-1 GEOREFERENCING")
print("=" * 40)

for polarization, input_path in FILES.items():

    output_path = os.path.join(
        OUTPUT_DIR,
        f"sentinel1_{polarization.lower()}_georeferenced.tif"
    )

    print(f"\nProcessing {polarization}...")

    with rasterio.open(input_path) as src:

        gcps, gcp_crs = src.gcps

        if not gcps or gcp_crs is None:
            raise ValueError(
                f"{polarization}: GCP information is missing."
            )

        # Calculate geographic extent from the actual GCPs.
        min_lon = min(gcp.x for gcp in gcps)
        max_lon = max(gcp.x for gcp in gcps)
        min_lat = min(gcp.y for gcp in gcps)
        max_lat = max(gcp.y for gcp in gcps)

        print("GCP count:", len(gcps))
        print("GCP CRS:", gcp_crs)
        print("Geographic extent:")
        print(min_lon, min_lat, max_lon, max_lat)

        width = src.width
        height = src.height

        # Destination grid covering the GCP geographic extent.
        dst_transform = from_bounds(
            min_lon,
            min_lat,
            max_lon,
            max_lat,
            width,
            height
        )

        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            crs=gcp_crs,
            transform=dst_transform,
            width=width,
            height=height,
            tiled=True,
            compress="DEFLATE",
            predictor=2,
            BIGTIFF="IF_SAFER",
            nodata=0
        )

        with rasterio.open(output_path, "w", **profile) as dst:

            reproject(
                source=rasterio.band(src, 1),
                destination=rasterio.band(dst, 1),
                src_gcps=gcps,
                src_crs=gcp_crs,
                dst_transform=dst_transform,
                dst_crs=gcp_crs,
                resampling=Resampling.bilinear,
                num_threads=2,
                init_dest_nodata=True
            )

    print("Saved:", output_path)

    with rasterio.open(output_path) as check:
        print("Verified CRS:", check.crs)
        print("Verified bounds:", check.bounds)
        print("Dimensions:", check.width, "x", check.height)

print("\nGeoreferencing process completed.")
