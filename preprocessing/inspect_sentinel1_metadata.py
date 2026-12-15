
import requests
import json

ITEM_ID = (
    "S1C_IW_GRDH_1SDV_20261209T120032_"
    "20261209T120102_010697_01566A"
)

URL = (
    "https://earth-search.aws.element84.com/v1/"
    "collections/sentinel-1-grd/items/" + ITEM_ID
)

print("Fetching original Sentinel-1 metadata...")

response = requests.get(URL, timeout=60)

print("HTTP Status:", response.status_code)
response.raise_for_status()

item = response.json()
properties = item.get("properties", {})

print("\n========== SCENE INFORMATION ==========")
print("Scene ID:", item.get("id"))
print("Acquisition:", properties.get("datetime"))
print("Bounding Box:", item.get("bbox"))

print("\n========== PROJECTION INFORMATION ==========")

for key, value in properties.items():
    if key.startswith("proj:") or key.startswith("sar:"):
        print(key, ":", value)

print("\n========== GEOMETRY ==========")
print(json.dumps(item.get("geometry"), indent=2))

print("\n========== ASSET INFORMATION ==========")

for name, asset in item.get("assets", {}).items():
    print("\nAsset:", name)

    print("Asset URL:")
    print(asset.get("href"))

    print("Asset type:")
    print(asset.get("type"))

    print("Asset roles:")
    print(asset.get("roles"))

    for key, value in asset.items():
        if key.startswith("proj:") or key.startswith("raster:"):
            print(key, ":", value)

print("\nMetadata inspection completed.")
