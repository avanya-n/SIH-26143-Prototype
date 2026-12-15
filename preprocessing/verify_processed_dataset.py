
import os
import cv2
import numpy as np

OUTPUT = os.path.join("data", "processed")

print("===================================")
print("       TERRAWATCH AI")
print("       DATASET VERIFICATION")
print("===================================")

for split in ["train", "val", "test"]:

    image_dir = os.path.join(OUTPUT, split, "images")
    mask_dir = os.path.join(OUTPUT, split, "masks")

    images = os.listdir(image_dir)
    masks = os.listdir(mask_dir)

    print(f"\nChecking {split} dataset...")

    print("Images found:", len(images))
    print("Masks found:", len(masks))

    if len(images) != len(masks):
        print("ERROR: Image-mask count mismatch!")
        continue

    sample_mask = cv2.imread(
        os.path.join(mask_dir, masks[0]),
        cv2.IMREAD_GRAYSCALE
    )

    print("Mask shape:", sample_mask.shape)
    print("Mask pixel values:", np.unique(sample_mask))

    if set(np.unique(sample_mask)).issubset({0, 1}):
        print("Binary mask verification: PASSED")
    else:
        print("Binary mask verification: FAILED")

print("\n===================================")
print("VERIFICATION COMPLETED")
print("===================================")
