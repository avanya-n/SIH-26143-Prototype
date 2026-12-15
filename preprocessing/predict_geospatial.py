import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import os
import csv
import cv2
import torch
import rasterio
import numpy as np

from rasterio.transform import xy
from models.unet import UNet

# -----------------------------------
# CONFIGURATION
# -----------------------------------

SAMPLE_ID = "IMG_07_TILE_001"
THRESHOLD = 0.75

MODEL_PATH = "checkpoints/best_unet_old.pth"

BASE = "data/raw/oilspill-detection-dataset-lfs"

RGB_PATH = os.path.join(
    BASE, "IMAGES", "IMG-RGB", SAMPLE_ID + ".png"
)

TIFF_PATH = os.path.join(
    BASE, "RASTER", "IMG-TIFF", "16-BIT",
    SAMPLE_ID + ".tiff"
)

OUTPUT_DIR = "results/geospatial"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------------
# LOAD MODEL
# -----------------------------------

print("=" * 55)
print("       TERRAWATCH AI")
print("       GEOSPATIAL SPILL DETECTION")
print("=" * 55)

device = torch.device("cpu")

model = UNet().to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    checkpoint = checkpoint["model_state_dict"]
elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]

model.load_state_dict(checkpoint)
model.eval()

print("\nU-Net model loaded successfully.")

# -----------------------------------
# LOAD RGB IMAGE
# -----------------------------------

image = cv2.imread(RGB_PATH)

if image is None:
    raise FileNotFoundError(RGB_PATH)

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

original_height, original_width = image.shape[:2]

# Same preprocessing used during training
resized = cv2.resize(
    image,
    (256, 256),
    interpolation=cv2.INTER_AREA
)

resized = resized.astype(np.float32) / 255.0

input_tensor = torch.from_numpy(
    resized.transpose(2, 0, 1)
).unsqueeze(0).to(device)

# -----------------------------------
# RUN PREDICTION
# -----------------------------------

with torch.no_grad():
    output = model(input_tensor)
    probability = torch.sigmoid(output)
    prediction = (probability >= THRESHOLD).float()

mask = prediction.squeeze().cpu().numpy().astype(np.uint8)

# Restore original image dimensions
mask = cv2.resize(
    mask,
    (original_width, original_height),
    interpolation=cv2.INTER_NEAREST
)

print("\nMODEL PREDICTION COMPLETED")
print("Original image:", original_width, "x", original_height)
print("Threshold:", THRESHOLD)
print("Predicted spill pixels:", int(mask.sum()))

# -----------------------------------
# GEOREFERENCING
# -----------------------------------

with rasterio.open(TIFF_PATH) as src:

    if src.crs is None:
        raise ValueError("TIFF has no coordinate reference system.")

    if (src.width, src.height) != (original_width, original_height):
        raise ValueError("RGB and TIFF dimensions do not match.")

    transform = src.transform

    profile = src.profile.copy()

    profile.update(
        driver="GTiff",
        count=1,
        dtype="uint8",
        compress="lzw",
        nodata=0
    )

    output_tiff = os.path.join(
        OUTPUT_DIR, SAMPLE_ID + "_predicted_mask.tif"
    )

    with rasterio.open(output_tiff, "w", **profile) as dst:
        dst.write(mask, 1)

    # -----------------------------------
    # EXTRACT SPILL REGIONS
    # -----------------------------------

    number, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
    )

    output_csv = os.path.join(
        OUTPUT_DIR, SAMPLE_ID + "_spill_coordinates.csv"
    )

    with open(output_csv, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Region",
            "Area_pixels",
            "Pixel_X",
            "Pixel_Y",
            "Longitude",
            "Latitude"
        ])

        print("\nDETECTED SPILL REGIONS")

        region_count = 0

        for i in range(1, number):

            area = int(stats[i, cv2.CC_STAT_AREA])

            center_x, center_y = centroids[i]

            longitude, latitude = xy(
                transform,
                int(round(center_y)),
                int(round(center_x))
            )

            region_count += 1

            writer.writerow([
                region_count,
                area,
                round(center_x, 2),
                round(center_y, 2),
                longitude,
                latitude
            ])

            print(
                f"Region {region_count}: "
                f"Area={area} pixels, "
                f"Longitude={longitude:.6f}, "
                f"Latitude={latitude:.6f}"
            )

print("\n" + "=" * 55)
print("GEOSPATIAL DETECTION COMPLETED")
print("Georeferenced mask:", output_tiff)
print("Coordinate CSV:", output_csv)
print("=" * 55)
