
import os
import cv2
import numpy as np
import pandas as pd

# Dataset location
DATASET_PATH = os.path.join(
    "data", "raw", "oilspill-detection-dataset-lfs"
)

SPLITS_PATH = os.path.join(DATASET_PATH, "splits")

# Image and mask folders
IMAGE_FOLDER = os.path.join(DATASET_PATH, "IMAGES", "IMG-RGB")
MASK_FOLDER = os.path.join(DATASET_PATH, "IMAGES", "LABELS-1D")

# Output folders
OUTPUT_PATH = os.path.join("data", "processed")

os.makedirs(OUTPUT_PATH, exist_ok=True)

print("===== TERRAWATCH AI =====")
print("DATASET PREPARATION STARTED")

for split in ["train", "val", "test"]:

    print(f"\nProcessing {split} dataset...")

    csv_path = os.path.join(SPLITS_PATH, split + ".csv")
    df = pd.read_csv(csv_path)

    valid_pairs = 0
    missing_pairs = 0

    for _, row in df.iterrows():

        image_name = row["sample_id"] + ".png"
        mask_name = row["sample_id"] + "_1D.png"

        image_path = os.path.join(IMAGE_FOLDER, image_name)
        mask_path = os.path.join(MASK_FOLDER, mask_name)

        if not os.path.exists(image_path):
            print("Missing image:", image_name)
            missing_pairs += 1
            continue

        if not os.path.exists(mask_path):
            print("Missing mask:", mask_name)
            missing_pairs += 1
            continue

        image = cv2.imread(image_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

        if image is None or mask is None:
            print("Unable to read:", image_name)
            missing_pairs += 1
            continue

        if image.shape[:2] != mask.shape[:2]:
            print("Dimension mismatch:", image_name)
            missing_pairs += 1
            continue

        valid_pairs += 1

    print("Valid pairs:", valid_pairs)
    print("Missing pairs:", missing_pairs)

print("\n===== PREPARATION FINISHED =====")
