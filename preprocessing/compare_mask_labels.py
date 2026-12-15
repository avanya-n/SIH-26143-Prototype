
import os
import cv2
import numpy as np

DATASET = os.path.join(
    "data", "raw", "oilspill-detection-dataset-lfs"
)

MASK_FOLDER = os.path.join(DATASET, "IMAGES", "LABELS-1D")
RGB_FOLDER = os.path.join(DATASET, "IMAGES", "LABELS-RGB")

samples = [
    "IMG_01_TILE_001",
    "IMG_02_TILE_006"
]

for sample in samples:

    print("\n==============================")
    print("SAMPLE:", sample)
    print("==============================")

    mask_path = os.path.join(
        MASK_FOLDER, sample + "_1D.png"
    )

    rgb_path = os.path.join(
        RGB_FOLDER, sample + "_RGB.png"
    )

    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)

    if mask is None or rgb is None:
        print("Could not read image or mask.")
        continue

    print("Grayscale mask shape:", mask.shape)
    print("RGB label shape:", rgb.shape)

    values, counts = np.unique(mask, return_counts=True)

    print("\nGrayscale pixel values:")
    for value, count in zip(values, counts):
        print("Value:", value, "| Pixels:", count)

    colors, color_counts = np.unique(
        rgb.reshape(-1, 3),
        axis=0,
        return_counts=True
    )

    print("\nRGB colors (BGR order):")
    for color, count in zip(colors, color_counts):
        print("Color:", color.tolist(), "| Pixels:", count)

    print("\nGrayscale-to-RGB comparison:")

    if mask.shape == rgb.shape[:2]:
        for value in values:
            selected = rgb[mask == value]

            unique_colors, color_counts = np.unique(
                selected.reshape(-1, 3),
                axis=0,
                return_counts=True
            )

            print("\nMask value:", value)

            for color, count in zip(unique_colors, color_counts):
                print("RGB color:", color.tolist(),
                      "| Pixels:", count)
    else:
        print("Dimensions do not match.")

print("\n===== COMPARISON COMPLETED =====")
