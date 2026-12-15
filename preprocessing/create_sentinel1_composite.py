
import os
import numpy as np
import rasterio
import cv2

VV_PATH = "results/satellite/sentinel1_vv_20261209.tif"
VH_PATH = "results/satellite/sentinel1_vh_20261209.tif"

OUTPUT_PATH = "results/satellite/sentinel1_rgb_preview.png"

print("Reading Sentinel-1 bands at preview resolution...")

# Read smaller versions directly from the GeoTIFF files.
with rasterio.open(VV_PATH) as vv_src:
    vv = vv_src.read(
        1,
        out_shape=(1, 1600, 2048),
        resampling=rasterio.enums.Resampling.average
    ).astype(np.float32)

with rasterio.open(VH_PATH) as vh_src:
    vh = vh_src.read(
        1,
        out_shape=(1, 1600, 2048),
        resampling=rasterio.enums.Resampling.average
    ).astype(np.float32)

print("Creating RGB channels...")

valid = (vv > 0) & (vh > 0)

def stretch_band(array, mask):
    values = array[mask]

    if values.size == 0:
        return np.zeros(array.shape, dtype=np.uint8)

    low, high = np.percentile(values, [2, 98])

    if high <= low:
        return np.zeros(array.shape, dtype=np.uint8)

    # Use float32 to avoid large float64 temporary arrays.
    scaled = np.clip(
        (array - np.float32(low)) /
        np.float32(high - low),
        0,
        1
    )

    result = (scaled * 255).astype(np.uint8)
    result[~mask] = 0

    return result

red = stretch_band(vv, valid)
green = stretch_band(vh, valid)

ratio = np.zeros_like(vv, dtype=np.float32)
ratio[valid] = vv[valid] / (vh[valid] + 1e-6)

blue = stretch_band(ratio, valid)

rgb = np.dstack((red, green, blue))

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

cv2.imwrite(
    OUTPUT_PATH,
    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
)

print("\nSentinel-1 RGB preview created successfully!")
print("Saved:", OUTPUT_PATH)
print("Preview dimensions:", rgb.shape[1], "x", rgb.shape[0])
