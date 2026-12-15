
import os
import cv2
import numpy as np

MASK_FOLDER = os.path.join(
    "data",
    "raw",
    "oilspill-detection-dataset-lfs",
    "IMAGES",
    "LABELS-1D"
)

print("===== TERRAWATCH AI =====")
print("MASK LABEL INSPECTION")
print("=========================")

mask_files = [
    f for f in os.listdir(MASK_FOLDER)
    if f.endswith(".png")
]

all_values = set()

for filename in mask_files:
    path = os.path.join(MASK_FOLDER, filename)

    mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if mask is None:
        print("Unable to read:", filename)
        continue

    values = np.unique(mask)

    all_values.update(values.tolist())

    print(filename, ":", values.tolist())

print("\nTotal masks:", len(mask_files))
print("All unique pixel values:", sorted(all_values))

print("\n===== INSPECTION COMPLETED =====")
