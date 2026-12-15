
import os
import cv2
import numpy as np

SAMPLE_ID = "IMG_07_TILE_001"

BASE = "data/raw/oilspill-detection-dataset-lfs"

image_path = os.path.join(
    BASE, "IMAGES", "IMG-RGB", SAMPLE_ID + ".png"
)

gt_path = os.path.join(
    BASE, "IMAGES", "LABELS-1D",
    SAMPLE_ID + "_1D.png"
)

pred_path = os.path.join(
    "results", "geospatial",
    SAMPLE_ID + "_predicted_mask.tif"
)

output_path = os.path.join(
    "results", "geospatial",
    SAMPLE_ID + "_comparison.png"
)

image = cv2.imread(image_path)
gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)

if image is None:
    raise FileNotFoundError(image_path)

if gt is None:
    raise FileNotFoundError(gt_path)

if pred is None:
    raise FileNotFoundError(pred_path)

if image.shape[:2] != gt.shape or image.shape[:2] != pred.shape:
    raise ValueError("Image, ground truth and prediction dimensions differ.")

# Both label values 1 and 2 represent positive classes
gt_binary = (gt > 0).astype(np.uint8)
pred_binary = (pred > 0).astype(np.uint8)

# Create coloured overlays
gt_overlay = image.copy()
gt_overlay[gt_binary == 1] = (
    0.4 * image[gt_binary == 1] +
    0.6 * np.array([0, 255, 0])
).astype(np.uint8)

pred_overlay = image.copy()
pred_overlay[pred_binary == 1] = (
    0.4 * image[pred_binary == 1] +
    0.6 * np.array([0, 0, 255])
).astype(np.uint8)

# Add headings
def add_title(img, title):
    result = img.copy()
    cv2.putText(
        result, title, (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2
    )
    return result

original_view = add_title(image, "ORIGINAL IMAGE")
gt_view = add_title(gt_overlay, "GROUND TRUTH - GREEN")
pred_view = add_title(pred_overlay, "PREDICTION - RED")

comparison = np.hstack([
    original_view, gt_view, pred_view
])

cv2.imwrite(output_path, comparison)

print("=" * 50)
print("TERRAWATCH AI - GROUND TRUTH COMPARISON")
print("=" * 50)

print("Ground truth spill pixels:", int(gt_binary.sum()))
print("Predicted spill pixels:", int(pred_binary.sum()))
print("Ground truth unique values:", np.unique(gt))
print("Comparison saved:", output_path)
print("COMPARISON COMPLETED")
