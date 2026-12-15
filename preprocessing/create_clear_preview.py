
import rasterio
import numpy as np

from pathlib import Path
from PIL import Image
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "results" / "satellite" / "sentinel2_clear_mosaic.tif"

OUTPUT = ROOT / "results" / "satellite" / "sentinel2_clear_preview.png"

# Original TerraWatch AI test region
BBOX = [-92.1512, 19.6374, -92.0073, 19.7453]

with rasterio.open(INPUT) as src:

    # Convert geographic bounds into the GeoTIFF CRS
    projected_bounds = transform_bounds(
        "EPSG:4326",
        src.crs,
        *BBOX
    )

    window = from_bounds(
        *projected_bounds,
        transform=src.transform
    )

    window = window.round_offsets().round_lengths()

    # Read a detailed preview
    data = src.read(
        [1, 2, 3],
        window=window,
        out_shape=(3, 1500, 1500),
        masked=True,
        resampling=Resampling.bilinear
    )

    rgb = np.moveaxis(data.data, 0, -1)

    # Identify NoData pixels
    invalid = np.any(np.ma.getmaskarray(data), axis=0)

    invalid |= np.all(rgb == 0, axis=2)

    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    # Transparent background for missing pixels
    alpha = np.where(invalid, 0, 255).astype(np.uint8)

    rgba = np.dstack((rgb, alpha))

    Image.fromarray(rgba, mode="RGBA").save(OUTPUT)

print("Clear Sentinel-2 preview created!")
print("Saved:", OUTPUT)
