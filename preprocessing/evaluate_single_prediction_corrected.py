
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import torch
import numpy as np
from models.unet import UNet

SAMPLE_ID = "IMG_07_TILE_001"
THRESHOLD = 0.75

BASE = "data/raw/oilspill-detection-dataset-lfs"

IMAGE_PATH = os.path.join(
    BASE, "IMAGES", "IMG-RGB", SAMPLE_ID + ".png"
)

GT_PATH = os.path.join(
    BASE, "IMAGES", "LABELS-1D",
    SAMPLE_ID + "_1D.png"
)

MODEL_PATH = "checkpoints/best_unet_old.pth"

device = torch.device("cpu")

# Load image and ground truth
image = cv2.imread(IMAGE_PATH)
gt = cv2.imread(GT_PATH, cv2.IMREAD_GRAYSCALE)

if image is None or gt is None:
    raise FileNotFoundError("Image or ground truth missing.")

# Apply the same preprocessing as training
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

image = cv2.resize(
    image, (256, 256),
    interpolation=cv2.INTER_AREA
)

gt = cv2.resize(
    gt, (256, 256),
    interpolation=cv2.INTER_NEAREST
)

gt = (gt > 0)

image = image.astype(np.float32) / 255.0

input_tensor = torch.from_numpy(
    image.transpose(2, 0, 1)
).unsqueeze(0).to(device)

# Load selected model
model = UNet().to(device)

checkpoint = torch.load(
    MODEL_PATH, map_location=device
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    checkpoint = checkpoint["model_state_dict"]
elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]

model.load_state_dict(checkpoint)
model.eval()

# Predict at 256 x 256
with torch.no_grad():
    output = model(input_tensor)
    probability = torch.sigmoid(output)
    pred = (probability >= THRESHOLD).squeeze().numpy()

pred = pred.astype(bool)

# Calculate metrics
TP = int(np.logical_and(gt, pred).sum())
FP = int(np.logical_and(~gt, pred).sum())
FN = int(np.logical_and(gt, ~pred).sum())
TN = int(np.logical_and(~gt, ~pred).sum())

dice = 2 * TP / (2 * TP + FP + FN + 1e-8)
iou = TP / (TP + FP + FN + 1e-8)
precision = TP / (TP + FP + 1e-8)
recall = TP / (TP + FN + 1e-8)

print("=" * 50)
print("TERRAWATCH AI")
print("CORRECTED SINGLE IMAGE EVALUATION")
print("=" * 50)

print("Image:", SAMPLE_ID)
print("Evaluation resolution: 256 x 256")
print("Threshold:", THRESHOLD)

print("\nCONFUSION COUNTS")
print("TP:", TP)
print("FP:", FP)
print("FN:", FN)
print("TN:", TN)

print("\nMETRICS")
print(f"Dice: {dice:.4f}")
print(f"IoU: {iou:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")

print("\nEVALUATION COMPLETED")
