
import os
import cv2
import numpy as np

SAMPLE_ID = "IMG_07_TILE_001"

BASE = "data/raw/oilspill-detection-dataset-lfs"

IMAGE_PATH = os.path.join(
    BASE, "IMAGES", "IMG-RGB", SAMPLE_ID + ".png"
)

MASK_PATH = os.path.join(
    "results", "geospatial",
    SAMPLE_ID + "_predicted_mask.tif"
)

OUTPUT_PATH = os.path.join(
    "results", "geospatial",
    SAMPLE_ID + "_overlay.png"
)

# Load original image
image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

# Load predicted mask
mask = cv2.imread(MASK_PATH, cv2.IMREAD_GRAYSCALE)

if mask is None:
    raise FileNotFoundError(MASK_PATH)

if image.shape[:2] != mask.shape:
    raise ValueError("Image and mask dimensions do not match.")

# Create red overlay
overlay = image.copy()

red_layer = np.zeros_like(image)
red_layer[:, :, 2] = 255

overlay[mask > 0] = cv2.addWeighted(
    image[mask > 0], 0.4,
    red_layer[mask > 0], 0.6,
    0
)

# Save output
cv2.imwrite(OUTPUT_PATH, overlay)

print("VISUALIZATION COMPLETED")
print("Saved:", OUTPUT_PATH)
print("Image dimensions:", image.shape)
print("Predicted pixels:", int(np.count_nonzero(mask)))
