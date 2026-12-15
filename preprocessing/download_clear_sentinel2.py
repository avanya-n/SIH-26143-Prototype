
import requests
import rasterio
import numpy as np

from pathlib import Path
from rasterio.merge import merge

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "results" / "satellite"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "https://earth-search.aws.element84.com/v1/search"

payload = {
    "collections": ["sentinel-2-l2a"],
    "bbox": [-92.1512, 19.6374, -92.0073, 19.7453],
    "datetime": "2026-11-22T00:00:00Z/2026-11-22T23:59:59Z",
    "limit": 20
}

response = requests.post(
    API_URL,
    json=payload,
    timeout=60
)
response.raise_for_status()

items = response.json()["features"]

# Select low-cloud scenes
items = [
    item for item in items
    if item.get("properties", {}).get("eo:cloud_cover", 100) < 5
]

if not items:
    raise RuntimeError("No suitable low-cloud scenes found.")

print("Selected scenes:")

downloaded_files = []

for item in items:

    scene_id = item["id"]
    cloud = item["properties"]["eo:cloud_cover"]

    print(scene_id, "| Cloud:", round(cloud, 3), "%")

    asset = item["assets"].get("visual")

    if asset is None:
        print("Visual asset unavailable. Skipping.")
        continue

    url = asset["href"]

    response = requests.get(
        url,
        stream=True,
        timeout=120
    )
    response.raise_for_status()

    path = OUTPUT_DIR / f"{scene_id}_visual.tif"

    with open(path, "wb") as file:
        for chunk in response.iter_content(1024 * 1024):
            if chunk:
                file.write(chunk)

    downloaded_files.append(path)

if len(downloaded_files) < 2:
    raise RuntimeError("Expected both matching tiles. Check the search results.")

# Combine both tiles
datasets = [
    rasterio.open(path)
    for path in downloaded_files
]

try:
    mosaic, transform = merge(datasets)

    profile = datasets[0].profile.copy()

    profile.update(
        driver="GTiff",
        height=mosaic.shape[1],
        width=mosaic.shape[2],
        transform=transform,
        count=mosaic.shape[0],
        compress="lzw"
    )

    output_path = OUTPUT_DIR / "sentinel2_clear_mosaic.tif"

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(mosaic)

finally:
    for dataset in datasets:
        dataset.close()

print("\nSentinel-2 mosaic completed!")
print("Saved:", output_path)
