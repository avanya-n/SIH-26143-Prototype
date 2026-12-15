
import requests
import xml.etree.ElementTree as ET

BASE_URL = (
    "https://sentinel-s1-l1c.s3.amazonaws.com/GRD/2026/12/9/IW/DV/"
    "S1C_IW_GRDH_1SDV_20261209T120032_20261209T120102_"
    "010697_01566A_01D1/"
)

MANIFEST_URL = BASE_URL + "manifest.safe"

print("Downloading original Sentinel-1 manifest...")

response = requests.get(MANIFEST_URL, timeout=120)

print("HTTP Status:", response.status_code)
response.raise_for_status()

manifest_path = "results/satellite/sentinel1_manifest.safe"

with open(manifest_path, "wb") as file:
    file.write(response.content)

print("Manifest saved:", manifest_path)

root = ET.fromstring(response.content)

print("\n========== ANNOTATION FILE REFERENCES ==========")

for element in root.iter():
    if element.tag.endswith("fileLocation"):
        href = element.attrib.get("href", "")

        if "annotation/" in href:
            print(href)

print("\nManifest inspection completed.")
