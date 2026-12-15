
import os
import cv2
import rasterio
import numpy as np

SAMPLE_ID = "IMG_07_TILE_001"

BASE = "data/raw/oilspill-detection-dataset-lfs"

RGB_PATH = os.path.join(
    BASE, "IMAGES", "IMG-RGB", SAMPLE_ID + ".png"
)

TIFF_PATH = os.path.join(
    BASE, "RASTER", "IMG-TIFF", "16-BIT",
    SAMPLE_ID + ".tiff"
)

OUTPUT_PATH = os.path.join(
    "results", "geospatial",
    SAMPLE_ID + "_rgb_tiff_comparison.png"
)

# Load RGB image
rgb = cv2.imread(RGB_PATH)

if rgb is None:
    raise FileNotFoundError(RGB_PATH)

rgb_gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)

# Load TIFF using Rasterio
with rasterio.open(TIFF_PATH) as src:
    tiff = src.read(1)
    print("TIFF CRS:", src.crs)
    print("TIFF dimensions:", src.width, src.height)

if rgb_gray.shape != tiff.shape:
    raise ValueError("RGB and TIFF dimensions differ.")

# Normalize TIFF for visualization only
low, high = np.percentile(tiff, [2, 98])

if high <= low:
    raise ValueError("TIFF has no useful intensity range.")

tiff_display = np.clip(
    (tiff - low) / (high - low) * 255,
    0, 255
).astype(np.uint8)

# Add headings
rgb_view = cv2.cvtColor(rgb_gray, cv2.COLOR_GRAY2BGR)
tiff_view = cv2.cvtColor(tiff_display, cv2.COLOR_GRAY2BGR)

cv2.putText(
    rgb_view, "RGB IMAGE", (15, 30),
    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
)

cv2.putText(
    tiff_view, "GEOTIFF IMAGE", (15, 30),
    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
)

comparison = np.hstack([rgb_view, tiff_view])

cv2.imwrite(OUTPUT_PATH, comparison)

print("\nRGB-TIFF COMPARISON COMPLETED")
print("Saved:", OUTPUT_PATH)
