
import re
import io
import cv2
import torch
import rasterio
import numpy as np
import pandas as pd

from pathlib import Path
from rasterio.transform import xy
from rasterio.io import MemoryFile

from models.unet import UNet


# -----------------------------------
# CONFIGURATION
# -----------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "checkpoints" / "best_unet_old.pth"

OUTPUT_DIR = PROJECT_ROOT / "results" / "uploads"

THRESHOLD = 0.75
DEVICE = torch.device("cpu")


# -----------------------------------
# LOAD MODEL
# -----------------------------------

def load_model():

    model = UNet().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    model.load_state_dict(checkpoint)
    model.eval()

    return model


# -----------------------------------
# MAIN PREDICTION FUNCTION
# -----------------------------------

def predict_uploaded_image(rgb_bytes, geotiff_bytes, image_name):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Create a safe output filename
    safe_name = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        Path(image_name).stem
    )

    if not safe_name:
        safe_name = "uploaded_satellite"

    # -----------------------------------
    # READ RGB IMAGE
    # -----------------------------------

    image_array = np.frombuffer(
        rgb_bytes,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Could not read the uploaded RGB image.")

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    original_height, original_width = image.shape[:2]

    # -----------------------------------
    # READ GEOREFERENCED TIFF
    # -----------------------------------

    with MemoryFile(geotiff_bytes) as memory_file:

        with memory_file.open() as src:

            if src.crs is None:
                raise ValueError(
                    "The GeoTIFF has no coordinate reference system."
                )

            if src.transform.is_identity:
                raise ValueError(
                    "The GeoTIFF has no valid geographic transform."
                )

            if (
                src.width != original_width
                or src.height != original_height
            ):
                raise ValueError(
                    "RGB image and GeoTIFF dimensions do not match. "
                    "Upload matching images."
                )

            transform = src.transform
            crs = src.crs
            profile = src.profile.copy()

    # -----------------------------------
    # PREPROCESS IMAGE
    # -----------------------------------

    resized = cv2.resize(
        image,
        (256, 256),
        interpolation=cv2.INTER_AREA
    )

    resized = resized.astype(np.float32) / 255.0

    input_tensor = torch.from_numpy(
        resized.transpose(2, 0, 1)
    ).unsqueeze(0).to(DEVICE)

    # -----------------------------------
    # RUN U-NET
    # -----------------------------------

    model = load_model()

    with torch.no_grad():

        output = model(input_tensor)

        probability = torch.sigmoid(output)

        prediction = (
            probability >= THRESHOLD
        ).float()

    mask = (
        prediction.squeeze().cpu().numpy()
    ).astype(np.uint8)

    # Restore original dimensions
    mask = cv2.resize(
        mask,
        (original_width, original_height),
        interpolation=cv2.INTER_NEAREST
    )

    # -----------------------------------
    # SAVE PREDICTED GEOTIFF
    # -----------------------------------

    profile.update(
        driver="GTiff",
        count=1,
        dtype="uint8",
        compress="lzw",
        nodata=0
    )

    output_tiff = (
        OUTPUT_DIR / f"{safe_name}_predicted_mask.tif"
    )

    with rasterio.open(
        output_tiff,
        "w",
        **profile
    ) as dst:

        dst.write(mask, 1)

    # -----------------------------------
    # EXTRACT SPILL REGIONS
    # -----------------------------------

    number, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    regions = []

    for i in range(1, number):

        area = int(stats[i, cv2.CC_STAT_AREA])

        center_x, center_y = centroids[i]

        longitude, latitude = xy(
            transform,
            int(round(center_y)),
            int(round(center_x))
        )

        # Convert projected coordinates to WGS84
        from rasterio.warp import transform as reproject

        longitude, latitude = reproject(
            crs,
            "EPSG:4326",
            [longitude],
            [latitude]
        )

        regions.append({
            "Region": len(regions) + 1,
            "Area_pixels": area,
            "Pixel_X": round(center_x, 2),
            "Pixel_Y": round(center_y, 2),
            "Longitude": longitude[0],
            "Latitude": latitude[0]
        })

    # -----------------------------------
    # SAVE COORDINATE CSV
    # -----------------------------------

    dataframe = pd.DataFrame(
        regions,
        columns=[
            "Region",
            "Area_pixels",
            "Pixel_X",
            "Pixel_Y",
            "Longitude",
            "Latitude"
        ]
    )

    output_csv = (
        OUTPUT_DIR / f"{safe_name}_spill_coordinates.csv"
    )

    dataframe.to_csv(
        output_csv,
        index=False
    )

    return {
        "dataframe": dataframe,
        "mask": mask,
        "image": image,
        "mask_path": output_tiff,
        "csv_path": output_csv,
        "spill_pixels": int(mask.sum()),
        "region_count": len(dataframe),
        "threshold": THRESHOLD
    }
