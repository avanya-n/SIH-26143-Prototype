
import cv2
import numpy as np

SAMPLE_ID = "IMG_07_TILE_001"

BASE = "data/raw/oilspill-detection-dataset-lfs"

GT_PATH = (
    f"{BASE}/IMAGES/LABELS-1D/"
    f"{SAMPLE_ID}_1D.png"
)

PRED_PATH = (
    f"results/geospatial/"
    f"{SAMPLE_ID}_predicted_mask.tif"
)

gt = cv2.imread(GT_PATH, cv2.IMREAD_GRAYSCALE)
pred = cv2.imread(PRED_PATH, cv2.IMREAD_GRAYSCALE)

if gt is None or pred is None:
    raise FileNotFoundError("Could not load ground truth or prediction.")

if gt.shape != pred.shape:
    raise ValueError("Ground truth and prediction dimensions differ.")

# Convert both masks to binary
gt = (gt > 0)
pred = (pred > 0)

TP = int(np.logical_and(gt, pred).sum())
FP = int(np.logical_and(~gt, pred).sum())
FN = int(np.logical_and(gt, ~pred).sum())
TN = int(np.logical_and(~gt, ~pred).sum())

dice = (2 * TP) / (2 * TP + FP + FN + 1e-8)
iou = TP / (TP + FP + FN + 1e-8)
precision = TP / (TP + FP + 1e-8)
recall = TP / (TP + FN + 1e-8)

print("=" * 50)
print("TERRAWATCH AI - SINGLE IMAGE EVALUATION")
print("=" * 50)

print("Image:", SAMPLE_ID)
print("Ground truth pixels:", int(gt.sum()))
print("Predicted pixels:", int(pred.sum()))

print("\nCONFUSION COUNTS")
print("True Positives:", TP)
print("False Positives:", FP)
print("False Negatives:", FN)
print("True Negatives:", TN)

print("\nEVALUATION METRICS")
print(f"Dice Score: {dice:.4f}")
print(f"IoU: {iou:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")

print("\nEVALUATION COMPLETED")
