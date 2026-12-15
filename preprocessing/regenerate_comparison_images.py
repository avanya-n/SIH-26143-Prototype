
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import rasterio

# ==========================================
# TERRAWATCH AI - REGENERATE COMPARISONS
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IMAGE_PATH = os.path.join(
    BASE_DIR, "data", "processed", "test",
    "images", "IMG_07_TILE_001.png"
)

MASK_PATH = os.path.join(
    BASE_DIR, "data", "processed", "test",
    "masks", "IMG_07_TILE_001.png"
)

PREDICTION_PATH = os.path.join(
    BASE_DIR, "results", "geospatial",
    "IMG_07_TILE_001_predicted_mask.tif"
)

TIFF_PATH = os.path.join(
    BASE_DIR, "data", "raw", "oilspill-detection-dataset-lfs",
    "RASTER", "IMG-TIFF", "8-BIT", "IMG_07_TILE_001.tiff"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "results", "geospatial")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# LOAD ORIGINAL IMAGE AND MASK
# ==========================================

print("Loading original RGB image...")
rgb = np.array(Image.open(IMAGE_PATH).convert("RGB"))

print("Loading ground truth mask...")
ground_truth = np.array(Image.open(MASK_PATH).convert("L"))
ground_truth = ground_truth > 0

print("Loading U-Net prediction...")
with rasterio.open(PREDICTION_PATH) as src:
    prediction = src.read(1) > 0

print("Loading original GeoTIFF...")
with rasterio.open(TIFF_PATH) as src:
    geotiff = src.read(1).astype(np.float32)

# ==========================================
# VERIFY DIMENSIONS
# ==========================================

if not (
    rgb.shape[:2] == ground_truth.shape
    == prediction.shape == geotiff.shape
):
    raise ValueError("Image dimensions do not match!")

print("All image dimensions match:", rgb.shape[:2])

# ==========================================
# NORMALIZE GEOTIFF FOR DISPLAY
# ==========================================

valid = np.isfinite(geotiff) & (geotiff != 0)

if not np.any(valid):
    raise ValueError("GeoTIFF contains no valid pixels.")

low, high = np.percentile(geotiff[valid], [2, 98])

if high <= low:
    raise ValueError("GeoTIFF has insufficient intensity variation.")

geotiff_display = np.clip(
    (geotiff - low) / (high - low), 0, 1
)

geotiff_display[~valid] = 0

# ==========================================
# COMPARISON 1:
# ORIGINAL IMAGE VS GROUND TRUTH VS PREDICTION
# ==========================================

print("Creating ground truth comparison...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(rgb)
axes[0].set_title("Original SAR RGB Image", fontsize=14)

axes[1].imshow(ground_truth, cmap="gray", vmin=0, vmax=1)
axes[1].set_title("Ground Truth Mask", fontsize=14)

axes[2].imshow(prediction, cmap="gray", vmin=0, vmax=1)
axes[2].set_title("U-Net Predicted Mask", fontsize=14)

for ax in axes:
    ax.axis("off")

fig.suptitle(
    "TerraWatch AI - Ground Truth vs Prediction",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()

comparison_path = os.path.join(
    OUTPUT_DIR, "IMG_07_TILE_001_comparison.png"
)

plt.savefig(
    comparison_path,
    dpi=150,
    bbox_inches="tight",
    facecolor="white"
)

plt.close()

print("Saved:", comparison_path)

# ==========================================
# COMPARISON 2:
# RGB IMAGE VS GEOTIFF
# ==========================================

print("Creating RGB and GeoTIFF comparison...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].imshow(rgb)
axes[0].set_title("Original RGB Satellite Image", fontsize=14)

axes[1].imshow(geotiff_display, cmap="gray")
axes[1].set_title("Original GeoTIFF (Contrast Stretched)", fontsize=14)

for ax in axes:
    ax.axis("off")

fig.suptitle(
    "TerraWatch AI - RGB and GeoTIFF Comparison",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()

rgb_tiff_path = os.path.join(
    OUTPUT_DIR, "IMG_07_TILE_001_rgb_tiff_comparison.png"
)

plt.savefig(
    rgb_tiff_path,
    dpi=150,
    bbox_inches="tight",
    facecolor="white"
)

plt.close()

# ==========================================
# COMPLETION
# ==========================================

print("\n===================================")
print("COMPARISON IMAGES GENERATED!")
print("===================================")
print("1.", comparison_path)
print("2.", rgb_tiff_path)
print("\nExisting prediction overlay was preserved.")
