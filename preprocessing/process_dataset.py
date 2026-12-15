
import os
import cv2
import numpy as np
import pandas as pd

# Original dataset location
DATASET = os.path.join(
    "data", "raw", "oilspill-detection-dataset-lfs"
)

SPLITS = os.path.join(DATASET, "splits")

# New processed dataset location
OUTPUT = os.path.join("data", "processed")

print("===================================")
print("       TERRAWATCH AI")
print("       DATASET PROCESSING")
print("===================================")

for split in ["train", "val", "test"]:

    print(f"\nProcessing {split} dataset...")

    csv_path = os.path.join(SPLITS, split + ".csv")
    df = pd.read_csv(csv_path)

    image_output = os.path.join(OUTPUT, split, "images")
    mask_output = os.path.join(OUTPUT, split, "masks")

    os.makedirs(image_output, exist_ok=True)
    os.makedirs(mask_output, exist_ok=True)

    processed = 0

    for _, row in df.iterrows():

        sample_id = row["sample_id"]

        image_path = os.path.join(DATASET, row["image_path"])
        mask_path = os.path.join(DATASET, row["mask_path"])

        image = cv2.imread(image_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

        if image is None or mask is None:
            print("ERROR reading:", sample_id)
            continue

        if image.shape[:2] != mask.shape[:2]:
            print("Dimension mismatch:", sample_id)
            continue

        # Convert original labels:
        # 0 = SEA
        # 1 = OIL SPILL
        # 2 = SEEPAGE
        # Binary output:
        # 0 = SEA
        # 1 = SLICK
        binary_mask = (mask > 0).astype(np.uint8)

        # Save processed image and mask
        image_file = os.path.join(
            image_output, sample_id + ".png"
        )

        mask_file = os.path.join(
            mask_output, sample_id + ".png"
        )

        cv2.imwrite(image_file, image)
        cv2.imwrite(mask_file, binary_mask)

        processed += 1

    print("Processed images:", processed)
    print("Expected images:", len(df))

print("\n===================================")
print("DATASET PROCESSING COMPLETED")
print("===================================")
